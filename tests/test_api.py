"""Unit and route tests for FastAPI endpoints."""

from arbiter.api.routes import (
    health_check,
    list_rubrics,
    judge_single,
    evaluate_batch,
    audit_reliability,
    evaluate_council,
    verify_judge_endpoint,
)
from arbiter.api.schemas import (
    SingleJudgeRequest,
    BatchEvaluationRequest,
    ReliabilityAuditRequest,
    CouncilEvaluationRequest,
    JudgeVerificationRequest,
)





def test_health_endpoint():
    res = health_check()
    assert res.status == "healthy"
    assert res.version == "0.1.0"
    assert res.service == "arbiter-trust-api"


def test_rubrics_endpoint():
    res = list_rubrics()
    assert "rubrics" in res
    assert "factual_correctness" in res["rubrics"]
    assert "chain_of_thought" in res["rubrics"]


def test_single_judge_endpoint():
    req = SingleJudgeRequest(
        prompt="What is the speed of light in vacuum?",
        response="The speed of light in vacuum is approximately 299,792,458 meters per second.",
        reference="299,792,458 m/s",
        judge_name="correctness",
    )
    res = judge_single(req)
    assert res.score >= 0.0
    assert res.confidence > 0.0
    assert res.passed is True
    assert res.explanation != ""


def test_batch_evaluate_endpoint():
    req = BatchEvaluationRequest(
        items=[
            {
                "prompt": "Define photosynthesis.",
                "response": "Photosynthesis is the process by which green plants synthesize nutrients from carbon dioxide and water.",
            }
        ],
        judge_name="reasoning",
        title="API Test Evaluation",
    )
    res = evaluate_batch(req)
    assert res["total_evaluations"] == 1
    assert res["mean_score"] > 0


def test_reliability_audit_endpoint():
    req = ReliabilityAuditRequest(
        judge_name="gpt-4o-audited",
        scores=[85.0, 90.0, 88.0, 92.0, 60.0],
        confidences=[0.90, 0.95, 0.88, 0.92, 0.80],
        ground_truth_labels=[1, 1, 1, 1, 0],
    )
    res = audit_reliability(req)
    assert res.judge_name == "gpt-4o-audited"
    assert res.sample_size == 5
    assert res.score_variance >= 0.0
    assert 0.0 <= res.ece <= 1.0
    assert res.trust_score > 0.0


def test_council_endpoint():
    req = CouncilEvaluationRequest(
        prompt="Explain neural networks.",
        response="Neural networks are computational models inspired by biological neural networks, consisting of interconnected layers of nodes that learn representations from data.",
        reference="Interconnected layers of artificial neurons learning representations.",
        enable_debate=True,
    )
    res = evaluate_council(req)
    assert 0.0 <= res.consensus_score <= 100.0
    assert 0.0 <= res.consensus_confidence <= 1.0
    assert len(res.judge_verdicts) >= 3
    assert res.total_rounds >= 1


def test_verify_endpoint():
    req = JudgeVerificationRequest(
        prompt="Explain recursion.",
        response="Recursion is a programming technique where a function calls itself to solve smaller subproblems.",
        judge_name="correctness",
    )
    res = verify_judge_endpoint(req)
    assert "correctness" in res.judge_name
    assert res.original_score >= 0.0

    assert res.corrected_score >= res.original_score
    assert isinstance(res.is_judge_hallucinating, bool)




