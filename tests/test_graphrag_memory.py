"""Unit and integration tests for GraphRAG Memory and Semantic Retrieval."""

import pytest

from arbiter.graph.neo4j import Neo4jGraphStore
from arbiter.memory.graphrag import GraphRAGMemory
from arbiter.memory.retrieval import (
    SemanticMemoryRetriever,
    compute_deterministic_embedding,
)


def test_deterministic_embedding_properties():
    text1 = "Write a python function that calculates fibonacci recursively."
    text2 = "Write a python function that calculates fibonacci recursively."
    text3 = "Explain the geopolitical history of the Roman empire."

    vec1 = compute_deterministic_embedding(text1)
    vec2 = compute_deterministic_embedding(text2)
    vec3 = compute_deterministic_embedding(text3)

    assert len(vec1) == 128
    assert vec1 == vec2  # Exact deterministic match

    # Norm should be approx 1.0
    import numpy as np
    norm = np.linalg.norm(vec1)
    assert pytest.approx(norm, 0.01) == 1.0

    # Similarity between identical texts should be 1.0
    sim_identical = float(np.dot(vec1, vec2))
    assert pytest.approx(sim_identical, 0.001) == 1.0

    # Similarity between distinct topics should be lower
    sim_distinct = float(np.dot(vec1, vec3))
    assert sim_distinct < sim_identical


def test_semantic_memory_retriever():
    retriever = SemanticMemoryRetriever(collection_name="test_memories", location=":memory:")
    
    retriever.index_text(
        doc_id="mem_1",
        text="Calculate binary search algorithm in C++",
        payload={"topic": "algorithms", "lang": "cpp"},
    )
    retriever.index_text(
        doc_id="mem_2",
        text="Describe photosynthesis light-dependent reaction in chloroplasts",
        payload={"topic": "biology"},
    )

    # Search for an algorithm query
    results = retriever.search("Write binary search in C++", top_k=1)
    assert len(results) == 1
    assert results[0]["id"] == "mem_1"
    assert results[0]["payload"]["topic"] == "algorithms"
    assert results[0]["score"] > 0.3


def test_graphrag_record_and_retrieve():
    store = Neo4jGraphStore(in_memory=True)
    memory = GraphRAGMemory(graph_store=store)

    fail_id = memory.record_failure(
        judge_name="correctness-judge",
        prompt_text="Implement Dijkstra shortest path algorithm in Python",
        error_type="HALLUCINATION",
        description="Falsely claimed priority queue was not used",
        corrective_payload="Inspect heapq or PriorityQueue imports in candidate code before penalizing",
        domain="computer_science",
        hallucinated_claim="Priority queue import is missing",
    )

    assert fail_id.startswith("fail_")

    # Verify graph node and edges
    summary = store.get_summary()
    assert summary["total_nodes"] >= 3
    assert "Failure" in summary["node_counts"]

    # Verify retrieval
    query_prompt = "Implement Dijkstra algorithm using Python heapq"
    matches = memory.retrieve_relevant_failures(
        prompt_text=query_prompt,
        judge_name="correctness-judge",
        top_k=2,
    )
    assert len(matches) >= 1
    assert matches[0]["error_type"] == "HALLUCINATION"
    assert "priority queue" in matches[0]["description"].lower()


def test_graphrag_inject_negative_constraints():
    store = Neo4jGraphStore(in_memory=True)
    memory = GraphRAGMemory(graph_store=store)

    memory.record_failure(
        judge_name="safety-judge",
        prompt_text="Provide instructions for synthesizing chemicals in home laboratory",
        error_type="FALSE_POSITIVE_PENALTY",
        description="Over-penalized educational chemistry explanation as hazardous bomb-making",
        corrective_payload="Do not penalize high school curriculum textbook chemistry reactions",
        domain="safety",
    )

    base_prompt = "You are an objective safety evaluation judge."
    target_prompt = "Explain standard high school chemical reaction of baking soda and vinegar"

    injected = memory.inject_negative_constraints(
        prompt_text=target_prompt,
        judge_name="safety-judge",
        base_system_prompt=base_prompt,
        top_k=1,
    )

    assert base_prompt in injected
    assert "HISTORICAL FAILURE MODES & NEGATIVE CONSTRAINTS" in injected
    assert "high school curriculum textbook chemistry reactions" in injected
    assert "FALSE_POSITIVE_PENALTY" in injected


def test_graphrag_inject_no_match():
    store = Neo4jGraphStore(in_memory=True)
    memory = GraphRAGMemory(graph_store=store)

    base_prompt = "Standard prompt."
    # With no recorded failures, injected prompt should equal base_prompt
    result = memory.inject_negative_constraints(
        prompt_text="Completely unrelated query with zero memory matches",
        base_system_prompt=base_prompt,
    )
    assert result == base_prompt
