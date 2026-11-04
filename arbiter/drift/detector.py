"""Longitudinal Drift Observatory and Alerting Engine."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence
from pydantic import BaseModel, Field

from arbiter.drift.ks import KSTestResult, compute_ks_test
from arbiter.drift.psi import PSIResult, compute_psi

logger = logging.getLogger("arbiter.drift.detector")


class DriftEvent(BaseModel):
    id: str = Field(default_factory=lambda: f"drift_{uuid.uuid4().hex[:12]}")
    judge_name: str
    target_model: str
    psi_score: float
    ks_statistic: float
    ks_p_value: float
    wasserstein_dist: float
    mean_shift: float
    severity: str  # 'LOW', 'WARNING', 'CRITICAL'
    message: str
    detected_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    details: Dict[str, Any] = Field(default_factory=dict)


class DriftAnalysis(BaseModel):
    judge_name: str
    target_model: str
    psi: PSIResult
    ks: KSTestResult
    overall_severity: str  # 'LOW', 'WARNING', 'CRITICAL'
    is_drift_detected: bool
    composite_summary: str
    recommended_action: str
    analyzed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DriftObservatory:
    """Manages longitudinal evaluation score streams and automates drift alerting."""

    def __init__(self):
        # In-memory score time series buffer
        self._records: List[Dict[str, Any]] = []
        # In-memory recorded drift alerts/events
        self._events: List[DriftEvent] = []

    def add_evaluation(
        self,
        judge_name: str,
        target_model: str,
        score: float,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record an evaluation event into the longitudinal stream."""
        self._records.append({
            "id": f"rec_{uuid.uuid4().hex[:10]}",
            "judge_name": judge_name,
            "target_model": target_model,
            "score": float(score),
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        })

    def compare_distributions(
        self,
        baseline_scores: Sequence[float],
        current_scores: Sequence[float],
        judge_name: str = "evaluator",
        target_model: str = "target_model",
        auto_record_alert: bool = True,
    ) -> DriftAnalysis:
        """Execute composite drift analysis comparing baseline and current score distributions."""
        psi_res = compute_psi(baseline_scores, current_scores)
        ks_res = compute_ks_test(baseline_scores, current_scores)

        # Unified severity gating
        severities = [psi_res.severity, ks_res.severity]
        if "CRITICAL" in severities:
            overall_severity = "CRITICAL"
            recommended_action = (
                "Quarantine Evaluator: Severe score drift detected. "
                "Trigger automated human audit and recalibration."
            )
        elif "WARNING" in severities:
            overall_severity = "WARNING"
            recommended_action = (
                "Review Evaluator: Moderate score drift detected. "
                "Raise non-blocking telemetry flag and monitor closely."
            )
        else:
            overall_severity = "LOW"
            recommended_action = "Production: Evaluator distribution remains stable within nominal tolerance bounds."

        is_drift = psi_res.is_drift_detected or ks_res.is_drift_detected

        direction = "inflation" if ks_res.mean_shift > 0 else "deflation"
        composite_summary = (
            f"Drift Rating: {overall_severity} | PSI: {psi_res.psi_score:.4f} | "
            f"KS D: {ks_res.statistic:.4f} (p={ks_res.p_value:.4e}) | "
            f"Mean score {direction} of {abs(ks_res.mean_shift):.2f} pts | "
            f"Wasserstein distance: {ks_res.wasserstein_distance:.2f} pts"
        )

        analysis = DriftAnalysis(
            judge_name=judge_name,
            target_model=target_model,
            psi=psi_res,
            ks=ks_res,
            overall_severity=overall_severity,
            is_drift_detected=is_drift,
            composite_summary=composite_summary,
            recommended_action=recommended_action,
        )

        if auto_record_alert and is_drift:
            event = DriftEvent(
                judge_name=judge_name,
                target_model=target_model,
                psi_score=psi_res.psi_score,
                ks_statistic=ks_res.statistic,
                ks_p_value=ks_res.p_value,
                wasserstein_dist=ks_res.wasserstein_distance,
                mean_shift=ks_res.mean_shift,
                severity=overall_severity,
                message=composite_summary,
                details={"recommended_action": recommended_action},
            )
            self._events.append(event)
            logger.warning("Longitudinal drift event recorded: %s", event.id)

        return analysis

    def analyze_windowed_drift(
        self,
        judge_name: str,
        target_model: Optional[str] = None,
        baseline_window_size: int = 50,
        current_window_size: int = 50,
    ) -> Optional[DriftAnalysis]:
        """Split historical time-series for a judge/model into baseline and current windows."""
        filtered = [
            r["score"]
            for r in self._records
            if r["judge_name"] == judge_name
            and (target_model is None or r["target_model"] == target_model)
        ]

        min_needed = baseline_window_size + current_window_size
        if len(filtered) < min_needed:
            logger.debug(
                "Insufficient sample size (%d/%d) for windowed drift analysis of judge '%s'",
                len(filtered),
                min_needed,
                judge_name,
            )
            return None

        baseline_scores = filtered[:baseline_window_size]
        current_scores = filtered[-current_window_size:]

        return self.compare_distributions(
            baseline_scores=baseline_scores,
            current_scores=current_scores,
            judge_name=judge_name,
            target_model=target_model or "all_models",
        )

    def record_drift_event(self, event: DriftEvent) -> None:
        """Explicitly record a drift event."""
        self._events.append(event)

    def get_drift_events(
        self,
        judge_name: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 50,
    ) -> List[DriftEvent]:
        """Retrieve historical drift events matching optional filters."""
        results = []
        for ev in reversed(self._events):
            if judge_name and ev.judge_name != judge_name:
                continue
            if severity and ev.severity.upper() != severity.upper():
                continue
            results.append(ev)
            if len(results) >= limit:
                break
        return results

    def get_summary(self) -> Dict[str, Any]:
        """Return aggregated summary of longitudinal evaluations and drift alerts."""
        severities: Dict[str, int] = {"LOW": 0, "WARNING": 0, "CRITICAL": 0}
        for ev in self._events:
            sev = ev.severity.upper()
            severities[sev] = severities.get(sev, 0) + 1

        judges = set(r["judge_name"] for r in self._records)
        models = set(r["target_model"] for r in self._records)

        return {
            "total_evaluations_recorded": len(self._records),
            "total_drift_events": len(self._events),
            "unique_judges_monitored": len(judges),
            "unique_models_monitored": len(models),
            "severity_counts": severities,
        }
