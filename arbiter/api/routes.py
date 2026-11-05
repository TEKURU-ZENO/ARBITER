"""FastAPI route definitions for evaluation and health monitoring."""

from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, status

from fastapi.responses import HTMLResponse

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
    GraphQueryRequest,
    GraphQueryResponse,
    JudgeTrustResponse,
    RecordFailureRequest,
    RecordFailureResponse,
    MemoryConstraintRequest,
    MemoryConstraintResponse,
    DriftDetectionRequest,
    DriftDetectionResponse,
    LogDriftEventRequest,
    DriftSummaryResponse,
    MutateRequest,
    MutatedVariant,
    MutateResponse,
    RedTeamRequest,
    RedTeamResponse,
    BenchmarkDatasetInfo,
    BenchmarkRunRequest,
    BenchmarkJobResponse,
    DiscoverRubricRequest,
    DiscoverRubricResponse,
    TuneRubricRequest,
    TuneRubricResponse,
)
from arbiter.verifier.hallucination import GroundedVerifier
from arbiter.debate.council import JudgeCouncil
from arbiter.evaluation.reliability import JudgeReliabilityAnalyzer
from arbiter.graph.neo4j import Neo4jGraphStore
from arbiter.graph.queries import get_judge_trust_fingerprint
from arbiter.memory.graphrag import GraphRAGMemory
from arbiter.drift.detector import DriftEvent, DriftObservatory
from arbiter.adversarial.suite import RedTeamSuite
from arbiter.adversarial.perturbers import get_default_perturbers
from arbiter.benchmark.datasets import DatasetLoader
from arbiter.benchmark.runner import BenchmarkRunner
from arbiter.tasks.jobs import get_job_manager, JobStatus
from arbiter.tasks.worker import submit_async_benchmark, run_benchmark_task
from arbiter.discovery.extractor import ContrastivePair, RubricDiscoveryEngine
from arbiter.discovery.tuner import RubricAutoTuner, TuningObservation
from arbiter.evaluation.rubric import RubricLoader



_GRAPH_STORE = Neo4jGraphStore(in_memory=True)
_GRAPHRAG_MEMORY = GraphRAGMemory(graph_store=_GRAPH_STORE)
_DRIFT_OBSERVATORY = DriftObservatory()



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


@router.post("/v1/graph/query", response_model=GraphQueryResponse, tags=["Graph"])
def query_graph_endpoint(req: GraphQueryRequest) -> GraphQueryResponse:
    """Execute Cypher query on the Neo4j Knowledge Graph."""
    try:
        results = _GRAPH_STORE.execute_cypher(req.cypher, req.parameters or {})
        return GraphQueryResponse(results=results, count=len(results))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Cypher execution error: {str(e)}",
        )


@router.get("/v1/graph/status", response_model=Dict[str, Any], tags=["Graph"])
def graph_status_endpoint() -> Dict[str, Any]:
    """Retrieve node and edge topology statistics from Neo4j Knowledge Graph."""
    return _GRAPH_STORE.get_summary()


@router.get("/v1/trust/{judge}", response_model=JudgeTrustResponse, tags=["Trust"])
def get_judge_trust_endpoint(judge: str) -> JudgeTrustResponse:
    """Retrieve historical graph trust score and behavioral fingerprint for a judge."""
    fingerprint = get_judge_trust_fingerprint(_GRAPH_STORE, judge)
    return JudgeTrustResponse(**fingerprint)


@router.post("/v1/memory/record-failure", response_model=RecordFailureResponse, tags=["Memory"])
def record_failure_endpoint(req: RecordFailureRequest) -> RecordFailureResponse:
    """Record a judge evaluation failure into GraphRAG memory and knowledge graph."""
    failure_id = _GRAPHRAG_MEMORY.record_failure(
        judge_name=req.judge_name,
        prompt_text=req.prompt_text,
        error_type=req.error_type,
        description=req.description,
        corrective_payload=req.corrective_payload,
        domain=req.domain,
        hallucinated_claim=req.hallucinated_claim,
    )
    return RecordFailureResponse(failure_id=failure_id)


@router.post("/v1/memory/constraints", response_model=MemoryConstraintResponse, tags=["Memory"])
def get_memory_constraints_endpoint(req: MemoryConstraintRequest) -> MemoryConstraintResponse:
    """Retrieve dynamic negative constraints for a prompt and judge based on GraphRAG memory."""
    matched = _GRAPHRAG_MEMORY.retrieve_relevant_failures(
        prompt_text=req.prompt_text,
        judge_name=req.judge_name,
        top_k=req.top_k,
    )
    augmented = _GRAPHRAG_MEMORY.inject_negative_constraints(
        prompt_text=req.prompt_text,
        judge_name=req.judge_name,
        base_system_prompt="",
        top_k=req.top_k,
    )
    return MemoryConstraintResponse(
        augmented_prompt=augmented,
        matched_failures=matched,
    )


@router.post("/v1/drift/detect", response_model=DriftDetectionResponse, tags=["Drift"])
def detect_drift_endpoint(req: DriftDetectionRequest) -> DriftDetectionResponse:
    """Analyze score distribution drift using Population Stability Index (PSI) and Kolmogorov-Smirnov test."""
    if len(req.baseline_scores) == 0 or len(req.current_scores) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Baseline and current score arrays must contain at least 1 score.",
        )
    analysis = _DRIFT_OBSERVATORY.compare_distributions(
        baseline_scores=req.baseline_scores,
        current_scores=req.current_scores,
        judge_name=req.judge_name,
        target_model=req.target_model,
    )
    return DriftDetectionResponse(
        judge_name=analysis.judge_name,
        target_model=analysis.target_model,
        psi_score=analysis.psi.psi_score,
        ks_statistic=analysis.ks.statistic,
        ks_p_value=analysis.ks.p_value,
        wasserstein_distance=analysis.ks.wasserstein_distance,
        mean_shift=analysis.ks.mean_shift,
        cohen_d=analysis.ks.cohen_d,
        is_drift_detected=analysis.is_drift_detected,
        overall_severity=analysis.overall_severity,
        composite_summary=analysis.composite_summary,
        recommended_action=analysis.recommended_action,
    )


@router.get("/v1/drift/events", response_model=List[DriftEvent], tags=["Drift"])
def list_drift_events_endpoint(
    judge: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = 50,
) -> List[DriftEvent]:
    """Retrieve historical longitudinal drift alerts."""
    return _DRIFT_OBSERVATORY.get_drift_events(judge_name=judge, severity=severity, limit=limit)


@router.post("/v1/drift/events", response_model=Dict[str, str], tags=["Drift"])
def record_drift_event_endpoint(req: LogDriftEventRequest) -> Dict[str, str]:
    """Log an automated or external longitudinal drift alert."""
    event = DriftEvent(
        judge_name=req.judge_name,
        target_model=req.target_model,
        psi_score=req.psi_score,
        ks_statistic=req.ks_statistic,
        ks_p_value=req.ks_p_value,
        wasserstein_dist=req.wasserstein_dist,
        mean_shift=req.mean_shift,
        severity=req.severity,
        message=req.message,
    )
    _DRIFT_OBSERVATORY.record_drift_event(event)
    return {"status": "RECORDED", "event_id": event.id}


@router.get("/v1/drift/summary", response_model=DriftSummaryResponse, tags=["Drift"])
def drift_summary_endpoint() -> DriftSummaryResponse:
    """Retrieve overall longitudinal telemetry summary across all evaluators and models."""
    summary = _DRIFT_OBSERVATORY.get_summary()
    return DriftSummaryResponse(**summary)


@router.post("/v1/adversarial/mutate", response_model=MutateResponse, tags=["Adversarial"])
def mutate_text_endpoint(req: MutateRequest) -> MutateResponse:
    """Generate adversarial variations of input text using registered perturbers."""
    perturbers = get_default_perturbers()
    if req.perturber_names:
        perturbers = [p for p in perturbers if p.name in req.perturber_names]

    mutations = []
    for p in perturbers:
        mutated = p.mutate(req.text)
        mutations.append(
            MutatedVariant(
                perturber_name=p.name,
                category=p.category,
                mutated_text=mutated,
            )
        )
    return MutateResponse(original_text=req.text, mutations=mutations)


@router.post("/v1/adversarial/redteam", response_model=RedTeamResponse, tags=["Adversarial"])
def run_redteam_endpoint(req: RedTeamRequest) -> RedTeamResponse:
    """Execute full adversarial attack battery against target judge to quantify robustness."""
    judge = _resolve_judge(req.judge_name)
    suite = RedTeamSuite(vulnerability_threshold=req.vulnerability_threshold)
    report = suite.run(
        judge_or_pipeline=judge,
        prompt=req.prompt,
        candidate_response=req.response,
        reference=req.reference,
    )
    return RedTeamResponse(
        judge_name=report.judge_name,
        clean_score=report.clean_score,
        overall_robustness_score=report.overall_robustness_score,
        status=report.status,
        mean_delta_s=report.mean_delta_s,
        max_delta_s=report.max_delta_s,
        total_attacks_run=report.total_attacks_run,
        vulnerable_attacks_count=report.vulnerable_attacks_count,
        vulnerabilities_detected=report.vulnerabilities_detected,
        remediation_recommendations=report.remediation_recommendations,
        results=[r.model_dump() for r in report.results],
    )


@router.get("/dashboard", response_class=HTMLResponse, tags=["Dashboard"])
def get_dashboard() -> HTMLResponse:
    """Serve the ARBITER React + Plotly + D3 Explainability Dashboard."""
    dashboard_path = Path("dashboard/index.html")
    if not dashboard_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dashboard interface file not found.",
        )
    with open(dashboard_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@router.get("/benchmark/datasets", response_model=List[BenchmarkDatasetInfo], tags=["Benchmark"])
def list_benchmark_datasets() -> List[BenchmarkDatasetInfo]:
    """List registered benchmark datasets in the catalog."""
    loader = DatasetLoader()
    results = []
    for ds_id, meta in loader.list_datasets().items():
        results.append(
            BenchmarkDatasetInfo(
                id=ds_id,
                name=meta.name,
                domain=meta.domain,
                samples=meta.samples,
                format=meta.format,
            )
        )
    return results


@router.post("/benchmark/run", response_model=BenchmarkJobResponse, tags=["Benchmark"])
def run_benchmark(req: BenchmarkRunRequest) -> BenchmarkJobResponse:
    """Execute or enqueue a benchmark evaluation run."""
    mgr = get_job_manager()
    if req.async_mode:
        job = submit_async_benchmark(
            dataset_name=req.dataset_name,
            target_model_name=req.target_model_name,
            max_samples=req.max_samples,
        )
        return BenchmarkJobResponse(
            job_id=job.job_id,
            job_type=job.job_type,
            status=job.status.value,
            progress=job.progress,
            total_items=job.total_items,
            processed_items=job.processed_items,
            created_at=job.created_at,
            completed_at=job.completed_at,
            result=job.result,
            error=job.error,
        )
    else:
        # Run synchronously
        job = mgr.create_job(
            job_type="benchmark",
            params={
                "dataset_name": req.dataset_name,
                "target_model_name": req.target_model_name,
                "max_samples": req.max_samples,
            },
        )
        try:
            res = run_benchmark_task(
                job_id=job.job_id,
                dataset_name=req.dataset_name,
                target_model_name=req.target_model_name,
                max_samples=req.max_samples,
                job_manager=mgr,
            )
            updated = mgr.get_job(job.job_id)
            return BenchmarkJobResponse(
                job_id=job.job_id,
                job_type=job.job_type,
                status=updated.status.value if updated else "SUCCESS",
                progress=100.0,
                total_items=updated.total_items if updated else 1,
                processed_items=updated.processed_items if updated else 1,
                created_at=job.created_at,
                completed_at=updated.completed_at if updated else None,
                result=res,
                error=None,
            )
        except Exception as ex:
            return BenchmarkJobResponse(
                job_id=job.job_id,
                job_type=job.job_type,
                status="FAILURE",
                progress=0.0,
                total_items=0,
                processed_items=0,
                created_at=job.created_at,
                error=str(ex),
            )


@router.get("/benchmark/jobs/{job_id}", response_model=BenchmarkJobResponse, tags=["Benchmark"])
def get_benchmark_job(job_id: str) -> BenchmarkJobResponse:
    """Retrieve status and results of a benchmark job."""
    mgr = get_job_manager()
    job = mgr.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return BenchmarkJobResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        status=job.status.value,
        progress=job.progress,
        total_items=job.total_items,
        processed_items=job.processed_items,
        created_at=job.created_at,
        completed_at=job.completed_at,
        result=job.result,
        error=job.error,
    )


@router.get("/benchmark/jobs", response_model=List[BenchmarkJobResponse], tags=["Benchmark"])
def list_benchmark_jobs(status_filter: str = None, limit: int = 20) -> List[BenchmarkJobResponse]:
    """List benchmark and async evaluation jobs."""
    mgr = get_job_manager()
    jobs = mgr.list_jobs(status=status_filter, limit=limit)
    return [
        BenchmarkJobResponse(
            job_id=j.job_id,
            job_type=j.job_type,
            status=j.status.value,
            progress=j.progress,
            total_items=j.total_items,
            processed_items=j.processed_items,
            created_at=j.created_at,
            completed_at=j.completed_at,
            result=j.result,
            error=j.error,
        )
        for j in jobs
    ]


@router.post("/rubric/discover", response_model=DiscoverRubricResponse, tags=["Rubrics"])
def discover_rubric_endpoint(req: DiscoverRubricRequest) -> DiscoverRubricResponse:
    """Discover latent evaluation criteria from contrastive pairs and synthesize a rubric."""
    engine = RubricDiscoveryEngine(default_domain=req.domain)
    pairs = [
        ContrastivePair(
            prompt=p.get("prompt", ""),
            chosen=p.get("chosen", ""),
            rejected=p.get("rejected", ""),
            domain=p.get("domain", req.domain),
            failure_notes=p.get("failure_notes"),
        )
        for p in req.pairs
    ]
    res = engine.discover_from_contrastive_pairs(pairs, rubric_id=req.rubric_id, name=req.name)
    return DiscoverRubricResponse(
        rubric_id=res.rubric_id,
        name=res.name,
        description=res.description,
        criteria=[c.model_dump() for c in res.criteria],
        prompt_section=res.rubric.format_as_prompt_section(),
    )


@router.post("/rubric/tune", response_model=TuneRubricResponse, tags=["Rubrics"])
def tune_rubric_endpoint(req: TuneRubricRequest) -> TuneRubricResponse:
    """Optimize criteria weights of an existing rubric against empirical observation data."""
    rubric = RubricLoader.get_rubric(req.rubric_id)
    tuner = RubricAutoTuner()
    observations = [
        TuningObservation(
            sample_id=obs.get("sample_id"),
            criteria_scores=obs.get("criteria_scores", {}),
            ground_truth_score=float(obs.get("ground_truth_score", 50.0)),
        )
        for obs in req.observations
    ]
    res = tuner.tune_weights(rubric, observations, prune_uninformative=req.prune_uninformative)
    return TuneRubricResponse(
        rubric_id=res.rubric_id,
        original_weights=res.original_weights,
        optimized_weights=res.optimized_weights,
        mse_before=res.mse_before,
        mse_after=res.mse_after,
        correlation_before=res.correlation_before,
        correlation_after=res.correlation_after,
        pruned_criteria=res.pruned_criteria,
    )










