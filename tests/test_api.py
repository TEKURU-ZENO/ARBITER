"""Unit and route tests for FastAPI endpoints."""

from arbiter.api.routes import health_check, list_rubrics, judge_single, evaluate_batch
from arbiter.api.schemas import SingleJudgeRequest, BatchEvaluationRequest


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

