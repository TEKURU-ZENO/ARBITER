"""Pydantic schemas for ARBITER REST API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "0.1.0"
    service: str = "arbiter-trust-api"


class SingleJudgeRequest(BaseModel):
    prompt: str
    response: str
    reference: Optional[str] = None
    judge_name: str = Field(default="correctness", description="correctness, reasoning, or custom")
    rubric_id: Optional[str] = Field(default=None, description="ID of rubric from configs/rubrics.yaml")
    context: Optional[Dict[str, Any]] = None


class BatchEvaluationRequest(BaseModel):
    items: List[Dict[str, Any]]
    judge_name: str = Field(default="correctness")
    rubric_id: Optional[str] = None
    title: str = "Batch Evaluation Request"


class EvaluationResponse(BaseModel):
    judge_name: str
    judge_type: str
    score: float
    confidence: float
    passed: bool
    explanation: str
    criteria_breakdown: Dict[str, float] = Field(default_factory=dict)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    latency_ms: float
    tokens_used: int
    created_at: str


class ReliabilityAuditRequest(BaseModel):
    judge_name: str = "custom-judge"
    scores: List[float]
    confidences: List[float]
    ground_truth_labels: Optional[List[int]] = None
    pass_threshold: float = 70.0


class ReliabilityAuditResponse(BaseModel):
    judge_name: str
    sample_size: int
    mean_score: float
    score_variance: float
    cohen_kappa: float
    agreement_rate: float
    ece: float
    bootstrap_ci: List[float]
    bayesian_credible_interval: List[float]
    calibrated_adjusted_score: float
    trust_score: float
    status: str


class CouncilEvaluationRequest(BaseModel):
    prompt: str
    response: str
    reference: Optional[str] = None
    enable_debate: bool = True
    max_debate_rounds: int = 3
    divergence_threshold: float = 10.0


class CouncilEvaluationResponse(BaseModel):
    consensus_score: float
    consensus_confidence: float
    passed: bool
    is_divergent: bool
    initial_spread: float
    final_spread: float
    total_rounds: int
    converged: bool
    judge_verdicts: Dict[str, EvaluationResponse]
    weights_applied: Dict[str, float]
    critic_summary: Optional[str] = None
    latency_ms: float


class JudgeVerificationRequest(BaseModel):
    prompt: str
    response: str
    judge_name: str = "correctness"
    reference: Optional[str] = None


class JudgeVerificationResponse(BaseModel):
    judge_name: str
    original_score: float
    corrected_score: float
    is_judge_hallucinating: bool
    hallucination_rate: float
    total_claims_analyzed: int
    verified_claims_count: int
    hallucinated_claims_count: int
    trust_penalty: float





