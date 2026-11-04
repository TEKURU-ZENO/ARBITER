"""Unit and integration tests for Neo4jGraphStore and Cypher analytical queries."""

import pytest

from arbiter.graph.neo4j import Neo4jGraphStore
from arbiter.graph.queries import (
    find_failure_clusters_by_domain,
    find_judge_disagreements,
    find_most_biased_judges,
    find_rubric_instabilities,
    get_judge_trust_fingerprint,
)
from arbiter.graph.schema import (
    AnswerNode,
    FailureNode,
    JudgeNode,
    PromptNode,
    RelationshipTypes,
    RubricNode,
)


def test_neo4j_in_memory_initialization():
    store = Neo4jGraphStore(in_memory=True)
    assert not store.is_live
    summary = store.get_summary()
    assert summary["total_nodes"] == 0
    assert summary["total_edges"] == 0


def test_neo4j_commit_nodes_and_edges():
    store = Neo4jGraphStore(in_memory=True)

    judge = JudgeNode(id="judge_correctness", name="correctness-judge", trust_score=88.5)
    prompt = PromptNode(id="p_1", text_hash="hash1", domain="finance")
    answer = AnswerNode(id="a_1", model="gpt-4o", content_hash="hash_a1")
    rubric = RubricNode(id="rubric_factual", pass_threshold=75.0)

    store.commit_judge(judge)
    store.commit_prompt(prompt)
    store.commit_answer(answer)
    store.commit_rubric(rubric)

    store.commit_evaluation_event(
        judge_id="judge_correctness",
        answer_id="a_1",
        score=92.0,
        prompt_id="p_1",
        rubric_id="rubric_factual",
    )

    summary = store.get_summary()
    assert summary["total_nodes"] == 4
    assert summary["node_counts"]["Judge"] == 1
    assert summary["node_counts"]["Prompt"] == 1
    assert summary["edge_counts"][RelationshipTypes.SCORED] == 1
    assert summary["edge_counts"][RelationshipTypes.GENERATED_FROM] == 1
    assert summary["edge_counts"][RelationshipTypes.EVALUATED_WITH] == 1


def test_cypher_most_biased_judges():
    store = Neo4jGraphStore(in_memory=True)

    judge1 = JudgeNode(id="j1", name="LeniencyJudge")
    judge2 = JudgeNode(id="j2", name="StrictJudge")
    prompt1 = PromptNode(id="p1", text_hash="h1")
    prompt2 = PromptNode(id="p2", text_hash="h2")

    store.commit_judge(judge1)
    store.commit_judge(judge2)
    store.commit_prompt(prompt1)
    store.commit_prompt(prompt2)

    # j1 over-scored twice
    store.commit_bias("j1", "p1", "OVER_SCORED", 12.5)
    store.commit_bias("j1", "p2", "OVER_SCORED", 15.5)
    # j2 over-scored once
    store.commit_bias("j2", "p1", "OVER_SCORED", 8.0)

    biased = find_most_biased_judges(store, limit=5)
    assert len(biased) == 2
    assert biased[0]["judge_name"] == "LeniencyJudge"
    assert biased[0]["overscore_count"] == 2
    assert pytest.approx(biased[0]["mean_bias"], 0.01) == 14.0
    assert biased[1]["judge_name"] == "StrictJudge"
    assert biased[1]["overscore_count"] == 1


def test_cypher_judge_disagreements():
    store = Neo4jGraphStore(in_memory=True)

    store.commit_judge(JudgeNode(id="j1", name="JudgeAlpha"))
    store.commit_judge(JudgeNode(id="j2", name="JudgeBeta"))

    store.commit_contradiction("j1", "j2", delta=22.0)
    store.commit_contradiction("j1", "j2", delta=18.0)

    disagreements = find_judge_disagreements(store)
    assert len(disagreements) == 1
    assert disagreements[0]["judge_1"] == "JudgeAlpha"
    assert disagreements[0]["judge_2"] == "JudgeBeta"
    assert disagreements[0]["contradiction_count"] == 2
    assert pytest.approx(disagreements[0]["mean_delta"], 0.01) == 20.0


def test_cypher_failure_clusters_by_domain():
    store = Neo4jGraphStore(in_memory=True)

    judge = JudgeNode(id="j1", name="SafetyJudge")
    store.commit_judge(judge)
    prompt = PromptNode(id="p_bio", text_hash="h_bio", domain="biomedical")
    store.commit_prompt(prompt)

    fail1 = FailureNode(
        id="f1",
        error_type="HALLUCINATION",
        description="Falsely claimed citation was fabricated",
        corrective_payload="Check PubMed ID",
    )
    store.commit_failure_link("j1", fail1, prompt_id="p_bio")

    clusters = find_failure_clusters_by_domain(store)
    assert len(clusters) == 1
    assert clusters[0]["domain"] == "biomedical"
    assert clusters[0]["failure_type"] == "HALLUCINATION"
    assert clusters[0]["failure_count"] == 1


def test_cypher_rubric_instabilities():
    store = Neo4jGraphStore(in_memory=True)

    rubric = RubricNode(id="unstable_rubric", version="1.0.0")
    store.commit_rubric(rubric)

    # 3 scores with high variance: 95, 40, 20
    store.commit_evaluation_event("j1", "ans1", score=95.0, rubric_id="unstable_rubric")
    store.commit_evaluation_event("j2", "ans2", score=40.0, rubric_id="unstable_rubric")
    store.commit_evaluation_event("j3", "ans3", score=20.0, rubric_id="unstable_rubric")

    instabilities = find_rubric_instabilities(store, min_variance=15.0)
    assert len(instabilities) == 1
    assert instabilities[0]["rubric_id"] == "unstable_rubric"
    assert instabilities[0]["mean_variance"] > 15.0


def test_judge_trust_fingerprint():
    store = Neo4jGraphStore(in_memory=True)
    judge = JudgeNode(id="j_prod", name="ReliableJudge", trust_score=94.0)
    store.commit_judge(judge)

    fp = get_judge_trust_fingerprint(store, "ReliableJudge")
    assert fp["judge_name"] == "ReliableJudge"
    assert fp["trust_score"] == 94.0
    assert fp["status"] == "Production"
    assert fp["failure_count"] == 0
    assert fp["contradiction_count"] == 0
