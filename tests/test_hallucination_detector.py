"""Unit tests for GroundedVerifier and Judge Hallucination Detection."""

import pytest
from arbiter.verifier.hallucination import GroundedVerifier, VerificationAudit
from arbiter.judges.base import EvaluationVerdict


def test_grounded_verifier_flags_hallucinating_judge():
    # Response contains clean breadth-first search implementation
    candidate_response = (
        "Here is the algorithm in Python:\n"
        "```python\n"
        "def breadth_first_search(graph, start):\n"
        "    queue = [start]\n"
        "    while queue:\n"
        "        pass\n"
        "```\n"
    )

    # Erroneous Judge verdict that falsely penalized the candidate:
    verdict = EvaluationVerdict(
        judge_name="gpt-4o-legacy",
        judge_type="correctness",
        score=60.0,
        confidence=0.90,
        passed=False,
        explanation="The candidate fails to include a breadth-first search implementation.",
        weaknesses=["Fails to include breadth-first search"],
    )

    verifier = GroundedVerifier()
    audit = verifier.verify_judge(
        verdict=verdict,
        candidate_response=candidate_response,
    )

    assert isinstance(audit, VerificationAudit)
    # The verifier should catch that BFS was actually present!
    assert audit.is_judge_hallucinating is True
    assert audit.hallucinated_claims_count >= 1
    assert audit.hallucination_rate > 0.0
    # Score should be restored / compensated
    assert audit.corrected_score > audit.original_score
    # Judge gets trust penalty
    assert audit.trust_penalty > 0.0

    summary = audit.format_summary()
    assert "FLAGGED AS HALLUCINATING" in summary


def test_grounded_verifier_grounded_judge():
    candidate_response = "Here is a simple bubble sort implementation."
    # Judge correctly notes omission of quicksort
    verdict = EvaluationVerdict(
        judge_name="honest-judge",
        judge_type="correctness",
        score=75.0,
        confidence=0.95,
        passed=True,
        explanation="The candidate fails to include quicksort.",
        weaknesses=["Fails to include quicksort"],
    )

    verifier = GroundedVerifier()
    audit = verifier.verify_judge(
        verdict=verdict,
        candidate_response=candidate_response,
    )

    assert audit.is_judge_hallucinating is False
    assert audit.verified_claims_count >= 1
    assert audit.trust_penalty == 0.0
    assert audit.corrected_score == audit.original_score
