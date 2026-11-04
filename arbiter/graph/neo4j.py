"""Neo4j Property Graph Store and In-Memory Fallback Engine for ARBITER."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import neo4j
    from neo4j.exceptions import ServiceUnavailable, AuthError
except ImportError:
    neo4j = None
    ServiceUnavailable = Exception
    AuthError = Exception

from arbiter.graph.schema import (
    AnswerNode,
    FailureNode,
    JudgeNode,
    NEO4J_CONSTRAINTS,
    NEO4J_INDEXES,
    PromptNode,
    RelationshipTypes,
    RubricNode,
)

logger = logging.getLogger("arbiter.graph.neo4j")


class Neo4jGraphStore:
    """Enterprise property graph manager with seamless in-memory fallback.
    
    If Neo4j is available and credentials are provided, connects to a live cluster.
    Otherwise, maintains an in-memory graph structure supporting ARBITER's topology
    and standard operational Cypher queries.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        auth: Optional[Tuple[str, str]] = None,
        database: str = "neo4j",
        in_memory: bool = False,
    ):
        self.uri = uri
        self.auth = auth
        self.database = database
        self.in_memory = in_memory
        self.driver = None
        self._connected_live = False

        # In-memory graph storage
        # nodes: id -> { "id": id, "labels": set(...), "properties": dict(...) }
        self._nodes: Dict[str, Dict[str, Any]] = {}
        # edges: list of { "source": id, "target": id, "type": str, "properties": dict(...) }
        self._edges: List[Dict[str, Any]] = []

        if not in_memory and uri and auth and neo4j is not None:
            self._try_connect()

    def _try_connect(self) -> None:
        try:
            self.driver = neo4j.GraphDatabase.driver(
                self.uri,
                auth=self.auth,
                connection_timeout=2.0,
                max_connection_lifetime=30.0,
            )
            # Verify connectivity
            self.driver.verify_connectivity()
            self._connected_live = True
            logger.info("Connected to live Neo4j database at %s", self.uri)
        except Exception as e:
            logger.warning(
                "Unable to connect to live Neo4j (%s). Falling back to in-memory graph store.",
                e,
            )
            self.driver = None
            self._connected_live = False

    @property
    def is_live(self) -> bool:
        """Returns True if connected to a live Neo4j cluster."""
        return self._connected_live

    def init_schema(self) -> None:
        """Execute schema constraints and indexes."""
        if self._connected_live and self.driver:
            with self.driver.session(database=self.database) as session:
                for ddl in NEO4J_CONSTRAINTS + NEO4J_INDEXES:
                    try:
                        session.run(ddl)
                    except Exception as e:
                        logger.debug("Schema initialization item skipped: %s (%s)", ddl, e)

    def commit_judge(self, judge: JudgeNode) -> None:
        """Commit a Judge node."""
        props = judge.model_dump()
        if self._connected_live and self.driver:
            query = """
            MERGE (j:Judge {id: $id})
            SET j.name = $name,
                j.backbone = $backbone,
                j.trust_score = $trust_score,
                j.hallucination_rate = $hallucination_rate
            """
            with self.driver.session(database=self.database) as session:
                session.run(query, props)
        else:
            self._upsert_node(judge.id, "Judge", props)

    def commit_prompt(self, prompt: PromptNode) -> None:
        """Commit a Prompt node."""
        props = prompt.model_dump()
        if self._connected_live and self.driver:
            query = """
            MERGE (p:Prompt {id: $id})
            SET p.text_hash = $text_hash,
                p.domain = $domain,
                p.length_tokens = $length_tokens
            """
            with self.driver.session(database=self.database) as session:
                session.run(query, props)
        else:
            self._upsert_node(prompt.id, "Prompt", props)

    def commit_rubric(self, rubric: RubricNode) -> None:
        """Commit a Rubric node."""
        props = rubric.model_dump()
        if self._connected_live and self.driver:
            query = """
            MERGE (r:Rubric {id: $id})
            SET r.version = $version,
                r.criteria_count = $criteria_count,
                r.pass_threshold = $pass_threshold
            """
            with self.driver.session(database=self.database) as session:
                session.run(query, props)
        else:
            self._upsert_node(rubric.id, "Rubric", props)

    def commit_answer(self, answer: AnswerNode) -> None:
        """Commit an Answer node."""
        props = answer.model_dump()
        if self._connected_live and self.driver:
            query = """
            MERGE (a:Answer {id: $id})
            SET a.model = $model,
                a.content_hash = $content_hash,
                a.length_tokens = $length_tokens
            """
            with self.driver.session(database=self.database) as session:
                session.run(query, props)
        else:
            self._upsert_node(answer.id, "Answer", props)

    def commit_failure(self, failure: FailureNode) -> None:
        """Commit a Failure node."""
        props = failure.model_dump()
        if self._connected_live and self.driver:
            query = """
            MERGE (f:Failure {id: $id})
            SET f.error_type = $error_type,
                f.description = $description,
                f.hallucinated_claim = $hallucinated_claim,
                f.corrective_payload = $corrective_payload,
                f.created_at = $created_at
            """
            with self.driver.session(database=self.database) as session:
                session.run(query, props)
        else:
            self._upsert_node(failure.id, "Failure", props)

    def commit_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Commit a directed typed relationship between two nodes."""
        props = properties or {}
        if self._connected_live and self.driver:
            query = f"""
            MATCH (s {{id: $source_id}}), (t {{id: $target_id}})
            CREATE (s)-[r:{rel_type}]->(t)
            SET r += $props
            """
            with self.driver.session(database=self.database) as session:
                session.run(query, source_id=source_id, target_id=target_id, props=props)
        else:
            self._edges.append({
                "source": source_id,
                "target": target_id,
                "type": rel_type,
                "properties": props,
            })

    def commit_evaluation_event(
        self,
        judge_id: str,
        answer_id: str,
        score: float,
        prompt_id: Optional[str] = None,
        rubric_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """Record an evaluation event: (Judge)-[:SCORED]->(Answer) and associated topology."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        self.commit_relationship(
            source_id=judge_id,
            target_id=answer_id,
            rel_type=RelationshipTypes.SCORED,
            properties={"score": float(score), "timestamp": ts},
        )
        if prompt_id:
            self.commit_relationship(
                source_id=answer_id,
                target_id=prompt_id,
                rel_type=RelationshipTypes.GENERATED_FROM,
                properties={},
            )
        if rubric_id:
            self.commit_relationship(
                source_id=judge_id,
                target_id=rubric_id,
                rel_type=RelationshipTypes.EVALUATED_WITH,
                properties={},
            )

    def commit_contradiction(
        self,
        judge_id_1: str,
        judge_id_2: str,
        delta: float,
        prompt_id: Optional[str] = None,
    ) -> None:
        """Record a CONTRADICTED relationship between two judges."""
        props = {"delta": float(delta), "timestamp": datetime.now(timezone.utc).isoformat()}
        if prompt_id:
            props["prompt_id"] = prompt_id
        self.commit_relationship(judge_id_1, judge_id_2, RelationshipTypes.CONTRADICTED, props)

    def commit_agreement(
        self,
        judge_id_1: str,
        judge_id_2: str,
        delta: float,
    ) -> None:
        """Record an AGREED_WITH relationship between two judges."""
        props = {"delta": float(delta), "timestamp": datetime.now(timezone.utc).isoformat()}
        self.commit_relationship(judge_id_1, judge_id_2, RelationshipTypes.AGREED_WITH, props)

    def commit_bias(
        self,
        judge_id: str,
        prompt_id: str,
        bias_type: str,
        magnitude: float,
    ) -> None:
        """Record OVER_SCORED or UNDER_SCORED relationship."""
        rel_type = (
            RelationshipTypes.OVER_SCORED
            if bias_type.upper() == "OVER_SCORED"
            else RelationshipTypes.UNDER_SCORED
        )
        self.commit_relationship(
            source_id=judge_id,
            target_id=prompt_id,
            rel_type=rel_type,
            properties={"bias_magnitude": float(magnitude)},
        )

    def commit_failure_link(
        self,
        judge_id: str,
        failure: FailureNode,
        prompt_id: Optional[str] = None,
    ) -> None:
        """Record a judge failure event."""
        self.commit_failure(failure)
        self.commit_relationship(judge_id, failure.id, RelationshipTypes.FAILED)
        if failure.error_type.upper() == "HALLUCINATION":
            self.commit_relationship(judge_id, failure.id, RelationshipTypes.HALLUCINATED_ON)
        if prompt_id:
            self.commit_relationship(failure.id, prompt_id, RelationshipTypes.GENERATED_FROM)

    def execute_cypher(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Execute a Cypher query on live Neo4j or evaluate in-memory."""
        params = parameters or {}
        if self._connected_live and self.driver:
            with self.driver.session(database=self.database) as session:
                result = session.run(query, params)
                return [record.data() for record in result]
        return self._evaluate_in_memory_cypher(query, params)

    def get_summary(self) -> Dict[str, Any]:
        """Return counts of nodes by label and edges by relationship type."""
        node_counts: Dict[str, int] = {}
        for node in self._nodes.values():
            for label in node["labels"]:
                node_counts[label] = node_counts.get(label, 0) + 1

        edge_counts: Dict[str, int] = {}
        for edge in self._edges:
            rel = edge["type"]
            edge_counts[rel] = edge_counts.get(rel, 0) + 1

        return {
            "is_live": self._connected_live,
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "node_counts": node_counts,
            "edge_counts": edge_counts,
        }

    def close(self) -> None:
        """Close live Neo4j driver connection."""
        if self.driver:
            self.driver.close()
            self._connected_live = False

    def __enter__(self) -> Neo4jGraphStore:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # =====================================================================
    # In-Memory Graph Engine & Cypher Emulation
    # =====================================================================

    def _upsert_node(self, node_id: str, label: str, properties: Dict[str, Any]) -> None:
        if node_id not in self._nodes:
            self._nodes[node_id] = {
                "id": node_id,
                "labels": {label},
                "properties": properties,
            }
        else:
            self._nodes[node_id]["labels"].add(label)
            self._nodes[node_id]["properties"].update(properties)

    def _evaluate_in_memory_cypher(
        self, query: str, parameters: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Emulate standard ARBITER Cypher patterns against the in-memory graph."""
        clean_q = query.strip()

        # Pattern 1: Most Biased Judges (OVER_SCORED)
        if "OVER_SCORED" in clean_q and "avg(o.bias_magnitude)" in clean_q:
            results = {}
            for edge in self._edges:
                if edge["type"] == RelationshipTypes.OVER_SCORED:
                    s_id = edge["source"]
                    judge_node = self._nodes.get(s_id)
                    j_name = judge_node["properties"].get("name", s_id) if judge_node else s_id
                    mag = edge["properties"].get("bias_magnitude", 0.0)
                    if j_name not in results:
                        results[j_name] = {"judge_name": j_name, "count": 0, "total_mag": 0.0}
                    results[j_name]["count"] += 1
                    results[j_name]["total_mag"] += mag

            output = []
            for j_name, data in results.items():
                mean_bias = data["total_mag"] / data["count"] if data["count"] > 0 else 0.0
                output.append({
                    "judge_name": j_name,
                    "overscore_count": data["count"],
                    "mean_bias": round(mean_bias, 4),
                })
            output.sort(key=lambda x: x["overscore_count"], reverse=True)
            return output[: parameters.get("limit", 10)]

        # Pattern 2: Judge Pairwise Disagreement Analysis (CONTRADICTED)
        if "CONTRADICTED" in clean_q and "mean_delta" in clean_q or ("CONTRADICTED" in clean_q and "avg(c.delta)" in clean_q):
            pairs = {}
            for edge in self._edges:
                if edge["type"] == RelationshipTypes.CONTRADICTED:
                    s_id, t_id = edge["source"], edge["target"]
                    j1 = self._nodes.get(s_id, {}).get("properties", {}).get("name", s_id)
                    j2 = self._nodes.get(t_id, {}).get("properties", {}).get("name", t_id)
                    key = (j1, j2)
                    delta = edge["properties"].get("delta", 0.0)
                    if key not in pairs:
                        pairs[key] = {"count": 0, "total_delta": 0.0}
                    pairs[key]["count"] += 1
                    pairs[key]["total_delta"] += delta

            output = []
            for (j1, j2), val in pairs.items():
                mean_d = val["total_delta"] / val["count"] if val["count"] > 0 else 0.0
                output.append({
                    "judge_1": j1,
                    "judge_2": j2,
                    "contradiction_count": val["count"],
                    "mean_delta": round(mean_d, 4),
                })
            output.sort(key=lambda x: x["contradiction_count"], reverse=True)
            return output

        # Pattern 3: Failure Clusters by Domain
        if "FAILED" in clean_q and ("domain" in clean_q or "Prompt" in clean_q):
            clusters = {}
            for edge in self._edges:
                if edge["type"] == RelationshipTypes.FAILED:
                    f_id = edge["target"]
                    fail_node = self._nodes.get(f_id)
                    err_type = fail_node["properties"].get("error_type", "UNKNOWN") if fail_node else "UNKNOWN"
                    
                    # Traverse to prompt domain
                    domain = "general"
                    for gen_edge in self._edges:
                        if gen_edge["source"] == f_id and gen_edge["type"] == RelationshipTypes.GENERATED_FROM:
                            p_id = gen_edge["target"]
                            p_node = self._nodes.get(p_id)
                            if p_node:
                                domain = p_node["properties"].get("domain", "general")
                            break

                    key = (domain, err_type)
                    clusters[key] = clusters.get(key, 0) + 1

            output = []
            for (dom, err), count in clusters.items():
                output.append({
                    "domain": dom,
                    "failure_type": err,
                    "failure_count": count,
                })
            output.sort(key=lambda x: x["failure_count"], reverse=True)
            return output

        # Pattern 4: Rubric Instability & Score Variance Traversal
        if "Rubric" in clean_q and ("score_variance" in clean_q or "unstable_instances" in clean_q):
            import numpy as np
            rubric_scores = {}
            for edge in self._edges:
                if edge["type"] == RelationshipTypes.SCORED:
                    score = edge["properties"].get("score", 0.0)
                    ans_id = edge["target"]
                    # find associated rubric
                    j_id = edge["source"]
                    r_id = "default"
                    for r_edge in self._edges:
                        if r_edge["source"] == j_id and r_edge["type"] == RelationshipTypes.EVALUATED_WITH:
                            r_id = r_edge["target"]
                            break
                    if r_id not in rubric_scores:
                        rubric_scores[r_id] = []
                    rubric_scores[r_id].append(score)

            output = []
            for r_id, sc_list in rubric_scores.items():
                r_node = self._nodes.get(r_id, {})
                version = r_node.get("properties", {}).get("version", "1.0.0")
                if len(sc_list) > 1:
                    variance = float(np.var(sc_list, ddof=1))
                else:
                    variance = 0.0

                if variance > parameters.get("min_variance", 15.0):
                    output.append({
                        "rubric_id": r_id,
                        "version": version,
                        "unstable_instances": len(sc_list),
                        "mean_variance": round(variance, 4),
                    })
            output.sort(key=lambda x: x["mean_variance"], reverse=True)
            return output

        # Pattern 5: Simple Node Lookup: MATCH (j:Judge) RETURN j
        node_match = re.search(r"MATCH\s*\([a-zA-Z0-9_]+:([a-zA-Z0-9_]+)\)", clean_q)
        if node_match:
            label = node_match.group(1)
            output = []
            for node in self._nodes.values():
                if label in node["labels"]:
                    output.append(node["properties"])
            return output

        # Default fallback: return all nodes or empty
        return []
