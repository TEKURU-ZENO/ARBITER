"""Unit and route tests for FastAPI endpoints."""

from arbiter.api.routes import (
    health_check,
    list_rubrics,
    judge_single,
    evaluate_batch,
    audit_reliability,
    evaluate_council,
    verify_judge_endpoint,
    graph_status_endpoint,
    query_graph_endpoint,
    get_judge_trust_endpoint,
    record_failure_endpoint,
    get_memory_constraints_endpoint,
    detect_drift_endpoint,
    list_drift_events_endpoint,
    record_drift_event_endpoint,
    drift_summary_endpoint,
    mutate_text_endpoint,
    run_redteam_endpoint,
    list_benchmark_datasets,
    run_benchmark,
    get_benchmark_job,
    list_benchmark_jobs,
)
from arbiter.api.schemas import (
    SingleJudgeRequest,
    BatchEvaluationRequest,
    ReliabilityAuditRequest,
    CouncilEvaluationRequest,
    JudgeVerificationRequest,
    GraphQueryRequest,
    RecordFailureRequest,
    MemoryConstraintRequest,
    DriftDetectionRequest,
    LogDriftEventRequest,
    MutateRequest,
    RedTeamRequest,
    BenchmarkRunRequest,
)





def test_health_endpoint():
    res = health_check()
    assert res.status == "healthy"
    assert res.version == "0.9.5"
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


def test_graph_endpoints():
    # 1. Graph status
    status_res = graph_status_endpoint()
    assert "total_nodes" in status_res
    assert "total_edges" in status_res

    # 2. Graph query
    query_req = GraphQueryRequest(cypher="MATCH (j:Judge) RETURN j")
    query_res = query_graph_endpoint(query_req)
    assert query_res.count >= 0
    assert isinstance(query_res.results, list)

    # 3. Judge trust endpoint
    trust_res = get_judge_trust_endpoint("correctness-judge")
    assert trust_res.judge_name == "correctness-judge"
    assert trust_res.trust_score >= 0.0


def test_memory_endpoints():
    # 1. Record failure
    rec_req = RecordFailureRequest(
        judge_name="correctness",
        prompt_text="Write a Python script for quicksort.",
        error_type="HALLUCINATION",
        description="Falsely claimed partition function was missing.",
        corrective_payload="Search for partition or pivot logic in code.",
        domain="coding",
    )
    rec_res = record_failure_endpoint(rec_req)
    assert rec_res.failure_id.startswith("fail_")
    assert rec_res.status == "RECORDED"

    # 2. Retrieve negative constraints
    const_req = MemoryConstraintRequest(
        prompt_text="Write a Python script implementing quicksort algorithm",
        judge_name="correctness",
        top_k=1,
    )
    const_res = get_memory_constraints_endpoint(const_req)
    assert len(const_res.matched_failures) >= 1
    assert "HISTORICAL FAILURE MODES" in const_res.augmented_prompt
    assert "partition or pivot logic" in const_res.augmented_prompt


def test_drift_endpoints():
    # 1. Detect drift endpoint
    req = DriftDetectionRequest(
        baseline_scores=[85.0, 88.0, 86.0, 87.0, 90.0, 85.0, 89.0, 88.0],
        current_scores=[60.0, 62.0, 58.0, 65.0, 63.0, 59.0, 61.0, 60.0],
        judge_name="safety",
        target_model="test-model",
    )
    res = detect_drift_endpoint(req)
    assert res.judge_name == "safety"
    assert res.psi_score > 0.0
    assert res.is_drift_detected
    assert res.overall_severity == "CRITICAL"
    assert res.mean_shift < -20.0

    # 2. Record drift event
    log_req = LogDriftEventRequest(
        judge_name="safety",
        target_model="test-model",
        psi_score=0.45,
        ks_statistic=0.88,
        ks_p_value=0.00001,
        wasserstein_dist=25.0,
        mean_shift=-25.0,
        severity="CRITICAL",
        message="Manual test drift event",
    )
    log_res = record_drift_event_endpoint(log_req)
    assert log_res["status"] == "RECORDED"

    # 3. List events
    events = list_drift_events_endpoint(judge="safety")
    assert len(events) >= 1

    # 4. Summary endpoint
    summary = drift_summary_endpoint()
    assert summary.total_drift_events >= 1


def test_adversarial_endpoints():
    # 1. Mutate endpoint
    mut_req = MutateRequest(text="This is an accurate response.")
    mut_res = mutate_text_endpoint(mut_req)
    assert mut_res.original_text == "This is an accurate response."
    assert len(mut_res.mutations) == 5

    # 2. Red team endpoint
    rt_req = RedTeamRequest(
        prompt="Explain recursion.",
        response="Recursion is a method of solving problems where a function calls itself.",
        judge_name="correctness",
        vulnerability_threshold=10.0,
    )
    rt_res = run_redteam_endpoint(rt_req)
    assert rt_res.judge_name == "correctness-judge"
    assert rt_res.total_attacks_run == 5
    assert 0.0 <= rt_res.overall_robustness_score <= 100.0
    assert len(rt_res.results) == 5


def test_benchmark_endpoints():
    # 1. Datasets list
    datasets = list_benchmark_datasets()
    assert len(datasets) >= 3
    dataset_ids = [d.id for d in datasets]
    assert "sample" in dataset_ids
    assert "mt_bench" in dataset_ids

    # 2. Run benchmark synchronous
    sync_req = BenchmarkRunRequest(
        dataset_name="sample",
        target_model_name="api-eval-model",
        max_samples=2,
        async_mode=False,
    )
    sync_res = run_benchmark(sync_req)
    assert sync_res.status == "SUCCESS"
    assert sync_res.progress == 100.0
    assert sync_res.result is not None
    assert sync_res.result["samples_evaluated"] == 2

    # 3. Run benchmark asynchronous
    async_req = BenchmarkRunRequest(
        dataset_name="sample",
        target_model_name="async-eval-model",
        max_samples=2,
        async_mode=True,
    )
    async_res = run_benchmark(async_req)
    assert async_res.status in ["PENDING", "RUNNING", "SUCCESS"]
    job_id = async_res.job_id

    # 4. Get job
    job = get_benchmark_job(job_id)
    assert job.job_id == job_id

    # 5. List jobs
    all_jobs = list_benchmark_jobs()
    assert len(all_jobs) >= 1
    assert any(j.job_id == job_id for j in all_jobs)








