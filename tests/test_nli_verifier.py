"""Unit tests for NLI verification logic."""

import pytest
from arbiter.verifier.nli import DeterministicNLI, NLIVerdict


def test_nli_detects_false_omission_as_contradiction():
    # Evidence clearly contains Breadth-First Search
    premise = "def breadth_first_search(graph): return bfs_traversal(graph)"
    # Judge falsely claims the code failed to include it
    hypothesis = "The candidate fails to include a breadth-first search."

    nli = DeterministicNLI()
    verdict = nli.predict(premise=premise, hypothesis=hypothesis, claim_type="omission")

    assert verdict.label == "CONTRADICTION"
    assert verdict.contradiction_prob > 0.80
    assert "breadth" in verdict.reasoning.lower()


def test_nli_detects_true_omission_as_entailment():
    # Evidence contains DFS only
    premise = "def depth_first_search(graph): return dfs_traversal(graph)"
    # Judge claims Dijkstra is missing
    hypothesis = "The candidate fails to include Dijkstra algorithm."

    nli = DeterministicNLI()
    verdict = nli.predict(premise=premise, hypothesis=hypothesis, claim_type="omission")

    assert verdict.label == "ENTAILMENT"
    assert verdict.entailment_prob > 0.80


def test_nli_detects_corroborated_factual_claim():
    premise = "[Ground Truth Reference] Paris is the capital of France."
    hypothesis = "The candidate incorrectly states that Paris is the capital."

    nli = DeterministicNLI()
    verdict = nli.predict(premise=premise, hypothesis=hypothesis, claim_type="factual_error")

    assert verdict.label == "CONTRADICTION"
    assert verdict.contradiction_prob > 0.80
