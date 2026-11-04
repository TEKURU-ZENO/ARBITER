"""Semantic memory index and vector retrieval for GraphRAG."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, List, Optional, Union
import numpy as np

try:
    import qdrant_client
    from qdrant_client import models
except ImportError:
    qdrant_client = None
    models = None

logger = logging.getLogger("arbiter.memory.retrieval")

VECTOR_DIM = 128


def compute_deterministic_embedding(text: str, dim: int = VECTOR_DIM) -> List[float]:
    """Compute a deterministic, normalized dense vector embedding for arbitrary text.
    
    Uses multi-hash n-gram projection with L2 normalization.
    Ensures zero external API latency, 100% offline reliability, and
    accurate cosine similarity for keyword and semantic phrase overlap.
    """
    clean = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = clean.split()
    if not tokens:
        vec = np.zeros(dim, dtype=np.float32)
        vec[0] = 1.0
        return vec.tolist()

    vec = np.zeros(dim, dtype=np.float32)
    
    # 1. Word token unigram hashes
    for token in tokens:
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) % 2 == 0) else -1.0
        vec[idx] += sign

    # 2. Bigrams
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]}_{tokens[i+1]}"
        h = int(hashlib.sha256(bigram.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) % 2 == 0) else -1.0
        vec[idx] += 1.5 * sign

    # 3. Char 3-grams for substring matching
    for i in range(len(clean) - 2):
        trigram = clean[i : i + 3]
        h = int(hashlib.md5(trigram.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        vec[idx] += 0.2

    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 1e-6:
        vec = vec / norm
    else:
        vec[0] = 1.0

    return vec.astype(float).tolist()


class SemanticMemoryRetriever:
    """Vector database retrieval engine for prompt failure memory."""

    def __init__(
        self,
        collection_name: str = "arbiter_failure_memory",
        location: str = ":memory:",
    ):
        self.collection_name = collection_name
        self.location = location
        self._qdrant = None
        self._in_memory_records: List[Dict[str, Any]] = []

        if qdrant_client is not None and models is not None:
            try:
                self._qdrant = qdrant_client.QdrantClient(location=location)
                self._qdrant.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=VECTOR_DIM, distance=models.Distance.COSINE
                    ),
                )
                logger.info("Initialized Qdrant vector memory collection '%s'", collection_name)
            except Exception as e:
                logger.warning("Failed to initialize Qdrant (%s); using internal fallback", e)
                self._qdrant = None

    def index_text(
        self,
        doc_id: Union[int, str],
        text: str,
        payload: Dict[str, Any],
    ) -> None:
        """Embed and upsert text with metadata payload."""
        vector = compute_deterministic_embedding(text)
        # Ensure doc_id is compatible with Qdrant (int or UUID string)
        point_id: Union[int, str]
        if isinstance(doc_id, int):
            point_id = doc_id
        else:
            # Map string ID to deterministic 64-bit integer
            point_id = int(hashlib.md5(str(doc_id).encode("utf-8")).hexdigest()[:15], 16)

        point_payload = {**payload, "raw_text": text, "str_id": str(doc_id)}

        if self._qdrant is not None:
            try:
                point = models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=point_payload,
                )
                self._qdrant.upsert(
                    collection_name=self.collection_name,
                    points=[point],
                )
                return
            except Exception as e:
                logger.warning("Qdrant upsert failed (%s), updating in-memory index", e)

        # In-memory fallback
        self._in_memory_records.append({
            "id": str(doc_id),
            "vector": np.array(vector, dtype=np.float32),
            "payload": point_payload,
        })

    def search(
        self,
        query_text: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Retrieve most semantically relevant memories."""
        query_vec = compute_deterministic_embedding(query_text)

        if self._qdrant is not None:
            try:
                response = self._qdrant.query_points(
                    collection_name=self.collection_name,
                    query=query_vec,
                    limit=top_k,
                )
                results = []
                for pt in response.points:
                    score = float(pt.score) if pt.score is not None else 0.0
                    if score >= min_score:
                        results.append({
                            "id": pt.payload.get("str_id", str(pt.id)),
                            "score": round(score, 4),
                            "payload": pt.payload,
                        })
                return results
            except Exception as e:
                logger.warning("Qdrant query failed (%s), searching in-memory fallback", e)

        # In-memory fallback search
        if not self._in_memory_records:
            return []

        q_vec = np.array(query_vec, dtype=np.float32)
        scored = []
        for rec in self._in_memory_records:
            doc_vec = rec["vector"]
            # Cosine similarity for normalized vectors is dot product
            cosine = float(np.dot(q_vec, doc_vec))
            if cosine >= min_score:
                scored.append({
                    "id": rec["id"],
                    "score": round(cosine, 4),
                    "payload": rec["payload"],
                })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        """Return total indexed memory items."""
        if self._qdrant is not None:
            try:
                info = self._qdrant.get_collection(self.collection_name)
                return info.points_count or 0
            except Exception:
                pass
        return len(self._in_memory_records)

    def clear(self) -> None:
        """Clear all indexed memory points."""
        self._in_memory_records.clear()
        if self._qdrant is not None:
            try:
                self._qdrant.delete_collection(self.collection_name)
                self._qdrant.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=VECTOR_DIM, distance=models.Distance.COSINE
                    ),
                )
            except Exception:
                pass
