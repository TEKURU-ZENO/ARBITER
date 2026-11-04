"""Unit tests for ARBITER asynchronous task queue and job management."""

import time
import pytest
from arbiter.tasks.jobs import EvaluationJob, JobManager, JobStatus, get_job_manager
from arbiter.tasks.worker import (
    AsyncWorkerPool,
    run_batch_evaluation_task,
    run_benchmark_task,
    submit_async_batch_eval,
    submit_async_benchmark,
)


def test_job_manager_lifecycle():
    mgr = JobManager()
    job = mgr.create_job(job_type="test_job", params={"key": "val"}, total_items=10)

    assert job.status == JobStatus.PENDING
    assert job.progress == 0.0
    assert job.total_items == 10

    # Start
    mgr.start_job(job.job_id)
    running_job = mgr.get_job(job.job_id)
    assert running_job.status == JobStatus.RUNNING
    assert running_job.started_at is not None

    # Update progress
    mgr.update_progress(job.job_id, processed_items=5)
    in_progress_job = mgr.get_job(job.job_id)
    assert in_progress_job.progress == 50.0

    # Complete
    mgr.complete_job(job.job_id, result={"accuracy": 0.95})
    completed_job = mgr.get_job(job.job_id)
    assert completed_job.status == JobStatus.SUCCESS
    assert completed_job.progress == 100.0
    assert completed_job.result == {"accuracy": 0.95}
    assert completed_job.completed_at is not None


def test_job_manager_failure_and_cancel():
    mgr = JobManager()
    job1 = mgr.create_job(job_type="job_fail")
    mgr.fail_job(job1.job_id, error="Fatal failure occurred")
    assert mgr.get_job(job1.job_id).status == JobStatus.FAILURE
    assert mgr.get_job(job1.job_id).error == "Fatal failure occurred"

    job2 = mgr.create_job(job_type="job_cancel")
    mgr.cancel_job(job2.job_id)
    assert mgr.get_job(job2.job_id).status == JobStatus.CANCELLED


def test_job_manager_list_and_filter():
    mgr = JobManager()
    j1 = mgr.create_job(job_type="type_a")
    j2 = mgr.create_job(job_type="type_b")
    mgr.complete_job(j1.job_id, result={})

    success_jobs = mgr.list_jobs(status=JobStatus.SUCCESS)
    assert len(success_jobs) >= 1
    assert any(j.job_id == j1.job_id for j in success_jobs)


def test_async_worker_pool_execution():
    mgr = JobManager()
    pool = AsyncWorkerPool(max_workers=2, job_manager=mgr)

    job = mgr.create_job(job_type="batch_eval", total_items=2)
    items = [
        {"prompt": "Hello", "response": "Hi there!"},
        {"prompt": "1 + 1?", "response": "2"},
    ]

    future = pool.submit_job(
        job.job_id,
        run_batch_evaluation_task,
        job_id=job.job_id,
        items=items,
        judge_name="correctness",
        job_manager=mgr,
    )

    result = future.result(timeout=5.0)
    assert result["total_evaluated"] == 2
    completed = mgr.get_job(job.job_id)
    assert completed.status == JobStatus.SUCCESS
    assert completed.progress == 100.0
    pool.shutdown(wait=False)


def test_submit_async_benchmark():
    job = submit_async_benchmark(dataset_name="sample", target_model_name="test-llm", max_samples=2)
    assert job.job_id is not None
    assert job.status in [JobStatus.PENDING, JobStatus.RUNNING, JobStatus.SUCCESS]

    # Wait for in-memory completion
    mgr = get_job_manager()
    timeout = 10.0
    start = time.time()
    while time.time() - start < timeout:
        curr = mgr.get_job(job.job_id)
        if curr.status in [JobStatus.SUCCESS, JobStatus.FAILURE]:
            break
        time.sleep(0.1)

    final_job = mgr.get_job(job.job_id)
    assert final_job.status == JobStatus.SUCCESS
    assert final_job.result is not None
    assert final_job.result["dataset"] == "sample"
