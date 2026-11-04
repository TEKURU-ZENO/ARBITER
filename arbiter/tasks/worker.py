"""Distributed and background task worker engine for ARBITER."""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from arbiter.benchmark.runner import BenchmarkRunner
from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.tasks.jobs import EvaluationJob, JobManager, JobStatus, get_job_manager

logger = logging.getLogger("arbiter.tasks.worker")


class AsyncWorkerPool:
    """In-process thread-safe worker pool for background task processing.

    Provides 100% offline fallback when external Celery/Redis brokers are unavailable.
    """

    def __init__(self, max_workers: int = 4, job_manager: Optional[JobManager] = None):
        self.max_workers = max_workers
        self.job_manager = job_manager or get_job_manager()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="arbiter-worker")
        self._futures: Dict[str, Future[Any]] = {}
        self._lock = threading.Lock()

    def submit_job(self, task_id: str, task_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        """Submit background job callable to the worker pool."""
        with self._lock:
            fut = self._executor.submit(task_fn, *args, **kwargs)
            self._futures[task_id] = fut
            return fut

    def get_job_future(self, task_id: str) -> Optional[Future[Any]]:
        with self._lock:
            return self._futures.get(task_id)


    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)


# Worker pool singleton
_WORKER_POOL: Optional[AsyncWorkerPool] = None
_WORKER_LOCK = threading.Lock()


def get_worker_pool() -> AsyncWorkerPool:
    global _WORKER_POOL
    with _WORKER_LOCK:
        if _WORKER_POOL is None:
            _WORKER_POOL = AsyncWorkerPool()
        return _WORKER_POOL


def run_benchmark_task(
    job_id: str,
    dataset_name: str,
    target_model_name: str = "evaluated-llm",
    max_samples: Optional[int] = None,
    job_manager: Optional[JobManager] = None,
) -> Dict[str, Any]:
    """Execute benchmark run synchronously inside worker thread."""
    mgr = job_manager or get_job_manager()
    mgr.start_job(job_id)

    try:
        runner = BenchmarkRunner()
        report = runner.run_benchmark(
            dataset_name=dataset_name,
            target_model_name=target_model_name,
            max_samples=max_samples,
        )
        mgr.update_progress(job_id, processed_items=report.samples_evaluated, total_items=report.samples_evaluated)
        mgr.complete_job(job_id, result=report.model_dump())
        return report.model_dump()
    except Exception as exc:
        logger.exception("Benchmark task failed for job %s: %s", job_id, exc)
        mgr.fail_job(job_id, error=str(exc))
        raise


def run_batch_evaluation_task(
    job_id: str,
    items: List[Dict[str, Any]],
    judge_name: str = "correctness",
    job_manager: Optional[JobManager] = None,
) -> Dict[str, Any]:
    """Execute batch evaluation synchronously inside worker thread."""
    mgr = job_manager or get_job_manager()
    mgr.start_job(job_id)

    total = len(items)
    mgr.update_progress(job_id, processed_items=0, total_items=total)

    judge = ReasoningJudge() if judge_name == "reasoning" else CorrectnessJudge()
    pipeline = EvaluationPipeline(judge=judge)
    results = []

    try:
        for idx, item in enumerate(items, start=1):
            prompt = item.get("prompt", "")
            response = item.get("response", "")
            reference = item.get("reference")
            verdict = pipeline.evaluate(prompt=prompt, response=response, reference=reference)
            results.append(verdict.model_dump())
            mgr.update_progress(job_id, processed_items=idx, total_items=total)

        summary = {
            "total_evaluated": total,
            "judge": judge_name,
            "verdicts": results,
            "mean_score": round(sum(r["score"] for r in results) / total, 2) if total > 0 else 0.0,
        }
        mgr.complete_job(job_id, result=summary)
        return summary
    except Exception as exc:
        logger.exception("Batch evaluation task failed for job %s: %s", job_id, exc)
        mgr.fail_job(job_id, error=str(exc))
        raise


def submit_async_benchmark(
    dataset_name: str,
    target_model_name: str = "evaluated-llm",
    max_samples: Optional[int] = None,
) -> EvaluationJob:
    """Enqueue asynchronous benchmark run."""
    mgr = get_job_manager()
    job = mgr.create_job(
        job_type="benchmark",
        params={
            "dataset_name": dataset_name,
            "target_model_name": target_model_name,
            "max_samples": max_samples,
        },
    )
    pool = get_worker_pool()
    pool.submit_job(
        job.job_id,
        run_benchmark_task,
        job_id=job.job_id,
        dataset_name=dataset_name,
        target_model_name=target_model_name,
        max_samples=max_samples,
    )
    return job


def submit_async_batch_eval(
    items: List[Dict[str, Any]],
    judge_name: str = "correctness",
) -> EvaluationJob:
    """Enqueue asynchronous batch evaluation run."""
    mgr = get_job_manager()
    job = mgr.create_job(
        job_type="batch_eval",
        params={"judge_name": judge_name, "count": len(items)},
        total_items=len(items),
    )
    pool = get_worker_pool()
    pool.submit_job(
        job.job_id,
        run_batch_evaluation_task,
        job_id=job.job_id,
        items=items,
        judge_name=judge_name,
    )
    return job


def start_worker(concurrency: int = 4) -> None:
    """Start task worker loop."""
    import time

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logger.info("ARBITER async worker pool initialized with %d threads.", concurrency)
    pool = AsyncWorkerPool(max_workers=concurrency)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("Shutting down worker pool...")
        pool.shutdown(wait=True)


if __name__ == "__main__":
    start_worker()

