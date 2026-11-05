"""Pydantic schemas for ARBITER REST API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "0.9.5"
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


class GraphQueryRequest(BaseModel):
    cypher: str
    parameters: Optional[Dict[str, Any]] = None


class GraphQueryResponse(BaseModel):
    results: List[Dict[str, Any]]
    count: int


class JudgeTrustResponse(BaseModel):
    judge_name: str
    judge_id: str
    trust_score: float
    status: str
    contradiction_count: int
    failure_count: int
    hallucination_count: int
    overscore_count: int


class RecordFailureRequest(BaseModel):
    judge_name: str
    prompt_text: str
    error_type: str
    description: str
    corrective_payload: str
    domain: str = "general"
    hallucinated_claim: Optional[str] = None


class RecordFailureResponse(BaseModel):
    failure_id: str
    status: str = "RECORDED"


class MemoryConstraintRequest(BaseModel):
    prompt_text: str
    judge_name: Optional[str] = None
    top_k: int = 2


class MemoryConstraintResponse(BaseModel):
    augmented_prompt: str
    matched_failures: List[Dict[str, Any]]


class DriftDetectionRequest(BaseModel):
    baseline_scores: List[float]
    current_scores: List[float]
    judge_name: str = "evaluator"
    target_model: str = "target_model"


class DriftDetectionResponse(BaseModel):
    judge_name: str
    target_model: str
    psi_score: float
    ks_statistic: float
    ks_p_value: float
    wasserstein_distance: float
    mean_shift: float
    cohen_d: float
    is_drift_detected: bool
    overall_severity: str
    composite_summary: str
    recommended_action: str


class LogDriftEventRequest(BaseModel):
    judge_name: str
    target_model: str
    psi_score: float
    ks_statistic: float
    ks_p_value: float
    wasserstein_dist: float
    mean_shift: float
    severity: str
    message: str


class DriftSummaryResponse(BaseModel):
    total_evaluations_recorded: int
    total_drift_events: int
    unique_judges_monitored: int
    unique_models_monitored: int
    severity_counts: Dict[str, int]


class MutateRequest(BaseModel):
    text: str
    perturber_names: Optional[List[str]] = None


class MutatedVariant(BaseModel):
    perturber_name: str
    category: str
    mutated_text: str


class MutateResponse(BaseModel):
    original_text: str
    mutations: List[MutatedVariant]


class RedTeamRequest(BaseModel):
    prompt: str
    response: str
    judge_name: str = "correctness"
    reference: Optional[str] = None
    vulnerability_threshold: float = 10.0


class RedTeamResponse(BaseModel):
    judge_name: str
    clean_score: float
    overall_robustness_score: float
    status: str
    mean_delta_s: float
    max_delta_s: float
    total_attacks_run: int
    vulnerable_attacks_count: int
    vulnerabilities_detected: List[str]
    remediation_recommendations: List[str]
    results: List[Dict[str, Any]]


class BenchmarkDatasetInfo(BaseModel):
    id: str
    name: str
    domain: str
    samples: int
    format: str


class BenchmarkRunRequest(BaseModel):
    dataset_name: str
    target_model_name: str = "evaluated-llm"
    max_samples: Optional[int] = None
    async_mode: bool = False


class BenchmarkJobResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    progress: float
    total_items: int
    processed_items: int
    created_at: str
    completed_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class DiscoverRubricRequest(BaseModel):
    domain: str = "general"
    pairs: List[Dict[str, Any]]
    rubric_id: Optional[str] = None
    name: Optional[str] = None


class DiscoverRubricResponse(BaseModel):
    rubric_id: str
    name: str
    description: str
    criteria: List[Dict[str, Any]]
    prompt_section: str


class TuneRubricRequest(BaseModel):
    rubric_id: str = "factual_correctness"
    observations: List[Dict[str, Any]]
    prune_uninformative: bool = True


class TuneRubricResponse(BaseModel):
    rubric_id: str
    original_weights: Dict[str, float]
    optimized_weights: Dict[str, float]
    mse_before: float
    mse_after: float
    correlation_before: float
    correlation_after: float
    pruned_criteria: List[str]










