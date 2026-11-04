"""FastAPI route definitions for evaluation and health monitoring."""

from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException, status

from arbiter.api.schemas import (
    BatchEvaluationRequest,
    EvaluationResponse,
    HealthResponse,
    SingleJudgeRequest,
    ReliabilityAuditRequest,
    ReliabilityAuditResponse,
    CouncilEvaluationRequest,
    CouncilEvaluationResponse,
    JudgeVerificationRequest,
    JudgeVerificationResponse,
)
from arbiter.verifier.hallucination import GroundedVerifier
from arbiter.debate.council import JudgeCouncil
from arbiter.evaluation.reliability import JudgeReliabilityAnalyzer



from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.evaluation.report import EvaluationReport
from arbiter.evaluation.rubric import Rubric, RubricLoader
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.judges.rubric_judge import RubricJudge

router = APIRouter()


def _resolve_judge(judge_name: str, rubric_id: str | None = None):
    normalized = judge_name.lower()
    if normalized == "reasoning":
        return ReasoningJudge(rubric=rubric_id or "chain_of_thought")
    elif normalized == "correctness":
        return CorrectnessJudge(rubric=rubric_id or "factual_correctness")
    else:
        return RubricJudge(name=judge_name, rubric=rubric_id or "factual_correctness")


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return system health status and version."""
    return HealthResponse()


@router.get("/v1/rubrics", response_model=Dict[str, Any], tags=["Rubrics"])
def list_rubrics() -> Dict[str, Any]:
    """List all registered evaluation rubrics."""
    try:
        rubrics = RubricLoader.load_from_file("configs/rubrics.yaml")
        return {"rubrics": {k: v.model_dump() for k, v in rubrics.items()}}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load rubrics: {str(e)}",
        )


@router.post("/v1/judge", response_model=EvaluationResponse, tags=["Evaluation"])
def judge_single(req: SingleJudgeRequest) -> EvaluationResponse:
    """Evaluate a single prompt and response candidate using specified judge."""
    judge = _resolve_judge(req.judge_name, req.rubric_id)
    pipeline = EvaluationPipeline(judge=judge)

    verdict = pipeline.evaluate(
        prompt=req.prompt,
        response=req.response,
        reference=req.reference,
        context=req.context,
    )

    return EvaluationResponse(**verdict.model_dump())


@router.post("/v1/evaluate", response_model=Dict[str, Any], tags=["Evaluation"])
def evaluate_batch(req: BatchEvaluationRequest) -> Dict[str, Any]:
    """Evaluate a batch of prompt/response instances and return aggregated report."""
    if not req.items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Item list cannot be empty.",
        )

    judge = _resolve_judge(req.judge_name, req.rubric_id)
    pipeline = EvaluationPipeline(judge=judge)

    report: EvaluationReport = pipeline.evaluate_batch(
        items=req.items,
        title=req.title,
    )

    return report.model_dump()


@router.post("/v1/reliability", response_model=ReliabilityAuditResponse, tags=["Reliability"])
def audit_reliability(req: ReliabilityAuditRequest) -> ReliabilityAuditResponse:
    """Run statistical reliability audit on judge scores and confidences."""
    if len(req.scores) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Scores array cannot be empty.",
        )
    if len(req.scores) != len(req.confidences):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Scores count ({len(req.scores)}) must match confidences count ({len(req.confidences)}).",
        )

    report = JudgeReliabilityAnalyzer.analyze(
        judge_name=req.judge_name,
        predicted_scores=req.scores,
        predicted_confidences=req.confidences,
        ground_truth_labels=req.ground_truth_labels,
        pass_threshold=req.pass_threshold,
    )

    return ReliabilityAuditResponse(**report.model_dump())


@router.post("/v1/council/evaluate", response_model=CouncilEvaluationResponse, tags=["Council"])
def evaluate_council(req: CouncilEvaluationRequest) -> CouncilEvaluationResponse:
    """Evaluate target response using the Multi-Agent Council of Judges and deliberative debate."""
    council = JudgeCouncil(
        enable_debate=req.enable_debate,
        max_debate_rounds=req.max_debate_rounds,
        divergence_threshold=req.divergence_threshold,
    )

    verdict = council.evaluate(
        prompt=req.prompt,
        response=req.response,
        reference=req.reference,
    )

    return CouncilEvaluationResponse(
        consensus_score=verdict.consensus_score,
        consensus_confidence=verdict.consensus_confidence,
        passed=verdict.passed,
        is_divergent=verdict.is_divergent,
        initial_spread=verdict.initial_spread,
        final_spread=verdict.final_spread,
        total_rounds=verdict.total_rounds,
        converged=verdict.converged,
        judge_verdicts={k: EvaluationResponse(**v.model_dump()) for k, v in verdict.judge_verdicts.items()},
        weights_applied=verdict.weights_applied,
        critic_summary=verdict.critic_summary,
        latency_ms=verdict.latency_ms,
    )


@router.post("/v1/verify", response_model=JudgeVerificationResponse, tags=["Verification"])
def verify_judge_endpoint(req: JudgeVerificationRequest) -> JudgeVerificationResponse:
    """Audit and verify a judge's natural language critique against response evidence using NLI."""
    judge = _resolve_judge(req.judge_name)
    pipeline = EvaluationPipeline(judge=judge)
    verdict = pipeline.evaluate(prompt=req.prompt, response=req.response, reference=req.reference)

    verifier = GroundedVerifier()
    audit = verifier.verify_judge(
        verdict=verdict,
        candidate_response=req.response,
        reference_text=req.reference,
    )

    return JudgeVerificationResponse(
        judge_name=audit.judge_name,
        original_score=audit.original_score,
        corrected_score=audit.corrected_score,
        is_judge_hallucinating=audit.is_judge_hallucinating,
        hallucination_rate=audit.hallucination_rate,
        total_claims_analyzed=audit.total_claims_analyzed,
        verified_claims_count=audit.verified_claims_count,
        hallucinated_claims_count=audit.hallucinated_claims_count,
        trust_penalty=audit.trust_penalty,
    )




