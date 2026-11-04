"""GraphRAG Memory Engine: Links Neo4j Knowledge Graph with Vector Memory.

Enables dynamic few-shot negative constraint injection into judge prompts based on
historical evaluation failures on similar prompt topologies.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional
import uuid

from arbiter.graph.neo4j import Neo4jGraphStore
from arbiter.graph.schema import FailureNode, JudgeNode, PromptNode, RelationshipTypes
from arbiter.memory.retrieval import SemanticMemoryRetriever

logger = logging.getLogger("arbiter.memory.graphrag")


class GraphRAGMemory:
    """Orchestrates Neo4j property knowledge graph and vector retrieval.
    
    Provides historical failure memory lookup and dynamic negative constraint
    injection to prevent recurring LLM judge hallucinations and biases.
    """

    def __init__(
        self,
        graph_store: Optional[Neo4jGraphStore] = None,
        retriever: Optional[SemanticMemoryRetriever] = None,
    ):
        self.graph_store = graph_store or Neo4jGraphStore(in_memory=True)
        self.retriever = retriever or SemanticMemoryRetriever()

    def record_failure(
        self,
        judge_name: str,
        prompt_text: str,
        error_type: str,
        description: str,
        corrective_payload: str,
        domain: str = "general",
        hallucinated_claim: Optional[str] = None,
    ) -> str:
        """Record an evaluator failure into both the Neo4j graph and vector index."""
        failure_id = f"fail_{uuid.uuid4().hex[:12]}"
        prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
        prompt_id = f"prompt_{prompt_hash}"
        judge_id = f"judge_{judge_name.lower().replace(' ', '_')}"

        # 1. Commit Graph Nodes
        judge_node = JudgeNode(id=judge_id, name=judge_name)
        prompt_node = PromptNode(
            id=prompt_id,
            text_hash=prompt_hash,
            domain=domain,
            length_tokens=len(prompt_text.split()),
        )
        failure_node = FailureNode(
            id=failure_id,
            error_type=error_type.upper(),
            description=description,
            hallucinated_claim=hallucinated_claim,
            corrective_payload=corrective_payload,
        )

        self.graph_store.commit_judge(judge_node)
        self.graph_store.commit_prompt(prompt_node)
        self.graph_store.commit_failure(failure_node)

        # 2. Commit Graph Relationships
        self.graph_store.commit_relationship(
            source_id=judge_id,
            target_id=failure_id,
            rel_type=RelationshipTypes.FAILED,
        )
        if error_type.upper() == "HALLUCINATION":
            self.graph_store.commit_relationship(
                source_id=judge_id,
                target_id=failure_id,
                rel_type=RelationshipTypes.HALLUCINATED_ON,
            )
        self.graph_store.commit_relationship(
            source_id=failure_id,
            target_id=prompt_id,
            rel_type=RelationshipTypes.GENERATED_FROM,
        )

        # 3. Vector Index Upsert for Semantic Matching
        index_payload = {
            "failure_id": failure_id,
            "judge_name": judge_name,
            "judge_id": judge_id,
            "prompt_id": prompt_id,
            "domain": domain,
            "error_type": error_type.upper(),
            "description": description,
            "hallucinated_claim": hallucinated_claim,
            "corrective_payload": corrective_payload,
        }
        # Index on combination of prompt context and failure description
        indexing_text = f"{prompt_text} {description}"
        self.retriever.index_text(
            doc_id=failure_id,
            text=indexing_text,
            payload=index_payload,
        )

        logger.info(
            "Recorded failure %s for judge '%s' (type=%s)",
            failure_id,
            judge_name,
            error_type,
        )
        return failure_id

    def retrieve_relevant_failures(
        self,
        prompt_text: str,
        judge_name: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.1,
    ) -> List[Dict[str, Any]]:
        """Retrieve historical failure modes matching the prompt semantically."""
        raw_matches = self.retriever.search(
            query_text=prompt_text,
            top_k=top_k * 2,  # Query wider to allow filtering
            min_score=min_score,
        )

        results: List[Dict[str, Any]] = []
        for match in raw_matches:
            payload = match["payload"]
            if judge_name and payload.get("judge_name") != judge_name:
                continue

            results.append({
                "failure_id": payload.get("failure_id"),
                "similarity_score": match["score"],
                "judge_name": payload.get("judge_name"),
                "error_type": payload.get("error_type"),
                "description": payload.get("description"),
                "corrective_payload": payload.get("corrective_payload"),
                "hallucinated_claim": payload.get("hallucinated_claim"),
                "domain": payload.get("domain", "general"),
            })
            if len(results) >= top_k:
                break

        return results

    def inject_negative_constraints(
        self,
        prompt_text: str,
        judge_name: Optional[str] = None,
        base_system_prompt: str = "",
        top_k: int = 2,
    ) -> str:
        """Dynamically inject historical negative constraints into judge system prompt.
        
        If past failures exist for similar tasks/prompts, appends an explicit
        constraint block instructing the judge not to repeat those documented mistakes.
        """
        relevant_failures = self.retrieve_relevant_failures(
            prompt_text=prompt_text,
            judge_name=judge_name,
            top_k=top_k,
        )

        if not relevant_failures:
            return base_system_prompt

        constraint_lines = [
            "\n\n### HISTORICAL FAILURE MODES & NEGATIVE CONSTRAINTS (GraphRAG Memory):",
            "Past evaluations on structurally similar prompts revealed specific evaluator failure modes:",
        ]

        for idx, failure in enumerate(relevant_failures, start=1):
            err_type = failure.get("error_type", "EVALUATION_ERROR")
            desc = failure.get("description", "")
            rule = failure.get("corrective_payload", "")
            constraint_lines.append(f"{idx}. [ERROR: {err_type}] {desc}")
            constraint_lines.append(f"   Negative Avoidance Constraint: {rule}")

        constraint_lines.append(
            "\nCRITICAL DIRECTIVE: You MUST adhere to these constraints and NOT repeat the failure modes above."
        )

        injected_block = "\n".join(constraint_lines)
        return (base_system_prompt + injected_block).strip()

    def get_historical_hallucinations(self, judge_name: str) -> List[Dict[str, Any]]:
        """Retrieve all recorded hallucinations committed by a specific judge."""
        results = []
        for edge in self.graph_store._edges:
            if edge["type"] == RelationshipTypes.HALLUCINATED_ON:
                s_id = edge["source"]
                judge_node = self.graph_store._nodes.get(s_id)
                j_name = judge_node["properties"].get("name") if judge_node else s_id
                if j_name == judge_name or s_id == judge_name:
                    f_id = edge["target"]
                    f_node = self.graph_store._nodes.get(f_id)
                    if f_node:
                        results.append(f_node["properties"])
        return results

    def list_memories(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List all recorded failure memories."""
        results = []
        for node in self.graph_store._nodes.values():
            if "Failure" in node["labels"]:
                results.append(node["properties"])
                if len(results) >= limit:
                    break
        return results
