"""Asynchronous Job Management and Lifecycle Tracking for ARBITER tasks."""

from __future__ import annotations

import datetime
import enum
import logging
import threading
import uuid
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("arbiter.tasks.jobs")


class JobStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    CANCELLED = "CANCELLED"


class EvaluationJob(BaseModel):
    job_id: str
    job_type: str  # "benchmark", "batch_eval", "council_eval", "drift_analysis", "redteam"
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0  # 0.0 - 100.0
    total_items: int = 0
    processed_items: int = 0
    created_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobManager:
    """Thread-safe registry for asynchronous jobs."""

    def __init__(self) -> None:
        self._jobs: Dict[str, EvaluationJob] = {}
        self._lock = threading.Lock()

    def create_job(
        self,
        job_type: str,
        params: Optional[Dict[str, Any]] = None,
        total_items: int = 0,
        job_id: Optional[str] = None,
    ) -> EvaluationJob:
        with self._lock:
            jid = job_id or f"job-{uuid.uuid4().hex[:12]}"
            job = EvaluationJob(
                job_id=jid,
                job_type=job_type,
                status=JobStatus.PENDING,
                progress=0.0,
                total_items=total_items,
                processed_items=0,
                params=params or {},
            )
            self._jobs[jid] = job
            logger.info("Created job %s of type %s", jid, job_type)
            return job

    def get_job(self, job_id: str) -> Optional[EvaluationJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(
        self,
        status: Optional[JobStatus | str] = None,
        limit: int = 50,
    ) -> List[EvaluationJob]:
        with self._lock:
            jobs = list(self._jobs.values())
            if status:
                status_str = status.value if isinstance(status, JobStatus) else str(status).upper()
                jobs = [j for j in jobs if j.status.value == status_str]
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs[:limit]

    def start_job(self, job_id: str) -> EvaluationJob:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' not found.")
            job = self._jobs[job_id]
            job.status = JobStatus.RUNNING
            job.started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            return job

    def update_progress(
        self,
        job_id: str,
        processed_items: int,
        total_items: Optional[int] = None,
    ) -> EvaluationJob:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' not found.")
            job = self._jobs[job_id]
            job.processed_items = processed_items
            if total_items is not None:
                job.total_items = total_items
            if job.total_items > 0:
                job.progress = round(min(100.0, (job.processed_items / job.total_items) * 100.0), 2)
            return job

    def complete_job(self, job_id: str, result: Dict[str, Any]) -> EvaluationJob:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' not found.")
            job = self._jobs[job_id]
            job.status = JobStatus.SUCCESS
            job.progress = 100.0
            job.result = result
            job.completed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            logger.info("Job %s completed successfully", job_id)
            return job

    def fail_job(self, job_id: str, error: str) -> EvaluationJob:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' not found.")
            job = self._jobs[job_id]
            job.status = JobStatus.FAILURE
            job.error = error
            job.completed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            logger.error("Job %s failed: %s", job_id, error)
            return job

    def cancel_job(self, job_id: str) -> EvaluationJob:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job '{job_id}' not found.")
            job = self._jobs[job_id]
            job.status = JobStatus.CANCELLED
            job.completed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            logger.warning("Job %s cancelled", job_id)
            return job

    def clear(self) -> None:
        """Reset job registry (useful in test teardown)."""
        with self._lock:
            self._jobs.clear()


# Application singleton
_GLOBAL_JOB_MANAGER: Optional[JobManager] = None
_INIT_LOCK = threading.Lock()


def get_job_manager() -> JobManager:
    global _GLOBAL_JOB_MANAGER
    with _INIT_LOCK:
        if _GLOBAL_JOB_MANAGER is None:
            _GLOBAL_JOB_MANAGER = JobManager()
        return _GLOBAL_JOB_MANAGER
