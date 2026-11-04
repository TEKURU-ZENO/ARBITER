"""Production Cypher queries and operational analytical routines for ARBITER."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from arbiter.graph.neo4j import Neo4jGraphStore

# =====================================================================
# Production Cypher Query Strings (from Architectural Spec)
# =====================================================================

CYPHER_MOST_BIASED_JUDGES = """
MATCH (j:Judge)-[o:OVER_SCORED]->(p:Prompt)
RETURN j.name AS judge_name, count(o) AS overscore_count, avg(o.bias_magnitude) AS mean_bias
ORDER BY overscore_count DESC
LIMIT $limit;
"""

CYPHER_JUDGE_DISAGREEMENTS = """
MATCH (j1:Judge)-[c:CONTRADICTED]->(j2:Judge)
RETURN j1.name AS judge_1, j2.name AS judge_2, count(c) AS contradiction_count, avg(c.delta) AS mean_delta
ORDER BY contradiction_count DESC;
"""

CYPHER_FAILURE_CLUSTERS = """
MATCH (p:Prompt)<-[:GENERATED_FROM]-(a:Answer)<-[:SCORED]-(j:Judge)-[:FAILED]->(f:Failure)
RETURN p.domain AS domain, f.error_type AS failure_type, count(f) AS failure_count
ORDER BY failure_count DESC;
"""

CYPHER_RUBRIC_INSTABILITY = """
MATCH (r:Rubric)<-[:EVALUATED_WITH]-(run:Run)-[:HAS_ANSWER]->(a:Answer)<-[s:SCORED]-(j:Judge)
WITH r, a, stDev(s.score) AS score_variance
WHERE score_variance > $min_variance
RETURN r.id AS rubric_id, r.version AS version, count(a) AS unstable_instances, avg(score_variance) AS mean_variance
ORDER BY mean_variance DESC;
"""

CYPHER_ALL_JUDGES = """
MATCH (j:Judge)
RETURN j;
"""

CYPHER_ALL_FAILURES = """
MATCH (f:Failure)
RETURN f;
"""


# =====================================================================
# Analytical Query Operations
# =====================================================================

def find_most_biased_judges(
    graph_store: Neo4jGraphStore, limit: int = 10
) -> List[Dict[str, Any]]:
    """Retrieve judges exhibiting the highest frequency of over-scoring."""
    return graph_store.execute_cypher(CYPHER_MOST_BIASED_JUDGES, {"limit": limit})


def find_judge_disagreements(
    graph_store: Neo4jGraphStore, limit: int = 10
) -> List[Dict[str, Any]]:
    """Analyze pairwise contradiction patterns and average score discrepancies between judges."""
    return graph_store.execute_cypher(CYPHER_JUDGE_DISAGREEMENTS, {"limit": limit})


def find_failure_clusters_by_domain(
    graph_store: Neo4jGraphStore,
) -> List[Dict[str, Any]]:
    """Identify domains and failure types generating frequent evaluator failures."""
    return graph_store.execute_cypher(CYPHER_FAILURE_CLUSTERS, {})


def find_rubric_instabilities(
    graph_store: Neo4jGraphStore, min_variance: float = 15.0
) -> List[Dict[str, Any]]:
    """Detect rubrics that yield high cross-judge variance or unstable evaluations."""
    return graph_store.execute_cypher(CYPHER_RUBRIC_INSTABILITY, {"min_variance": min_variance})


def get_judge_trust_fingerprint(
    graph_store: Neo4jGraphStore, judge_name: str
) -> Dict[str, Any]:
    """Compile graph-backed trust fingerprint for a specific judge."""
    # Find judge node
    judge_props = None
    for node in graph_store._nodes.values():
        if "Judge" in node["labels"] and (
            node["properties"].get("name") == judge_name or node["id"] == judge_name
        ):
            judge_props = node["properties"]
            break

    judge_id = judge_props.get("id", judge_name) if judge_props else judge_name
    trust_score = judge_props.get("trust_score", 100.0) if judge_props else 100.0

    # Count contradictions
    contradictions = 0
    failures = 0
    hallucinations = 0
    overscores = 0

    for edge in graph_store._edges:
        if edge["source"] == judge_id or edge["source"] == judge_name:
            rel = edge["type"]
            if rel == "CONTRADICTED":
                contradictions += 1
            elif rel == "FAILED":
                failures += 1
            elif rel == "HALLUCINATED_ON":
                hallucinations += 1
            elif rel == "OVER_SCORED":
                overscores += 1

    # Compute status
    if trust_score >= 90.0 and hallucinations == 0:
        status = "Production"
    elif trust_score >= 75.0 and hallucinations <= 1:
        status = "Stable"
    elif trust_score >= 60.0:
        status = "Review"
    else:
        status = "Quarantine"

    return {
        "judge_name": judge_name,
        "judge_id": judge_id,
        "trust_score": trust_score,
        "status": status,
        "contradiction_count": contradictions,
        "failure_count": failures,
        "hallucination_count": hallucinations,
        "overscore_count": overscores,
    }
