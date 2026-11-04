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

