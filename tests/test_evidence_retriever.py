"""Unit tests for EvidenceRetriever and AST parsing."""

import pytest
from arbiter.verifier.evidence import EvidenceRetriever, EvidenceSnippet


def test_ast_parsing_python_code():
    code = (
        "def breadth_first_search(graph, start):\n"
        "    visited = set()\n"
        "    queue = [start]\n"
        "    while queue:\n"
        "        node = queue.pop(0)\n"
        "    return visited\n"
    )
    structures = EvidenceRetriever.inspect_python_ast(code)
    assert "def breadth_first_search" in structures
    assert "while_loop" in structures


def test_retrieve_evidence_from_code():
    response = (
        "Here is the solution using BFS:\n"
        "```python\n"
        "def bfs(graph, root):\n"
        "    queue = [root]\n"
        "    while queue:\n"
        "        pass\n"
        "```\n"
        "This algorithm visits nodes level by level."
    )
    evidence = EvidenceRetriever.retrieve_evidence(
        claim_text="The code fails to implement bfs.",
        target_concept="bfs",
        candidate_response=response,
        top_k=2,
    )
    assert len(evidence) > 0
    # The top retrieved evidence should be the code block containing def bfs
    assert any("def bfs" in e.text or "bfs" in e.text for e in evidence)


def test_retrieve_evidence_with_reference():
    response = "The capital of Australia is Canberra."
    reference = "Canberra is the federal capital of Australia."
    evidence = EvidenceRetriever.retrieve_evidence(
        claim_text="Incorrect capital",
        target_concept="Australia",
        candidate_response=response,
        reference_text=reference,
        top_k=2,
    )
    assert len(evidence) >= 1
    assert any("Canberra" in e.text for e in evidence)
