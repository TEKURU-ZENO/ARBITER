"""Unit and integration tests for DriftObservatory and composite alerting."""

import numpy as np
import pytest

from arbiter.drift.detector import DriftEvent, DriftObservatory


def test_drift_observatory_compare_distributions_stable():
    np.random.seed(42)
    b_scores = np.random.normal(loc=80.0, scale=5.0, size=500).tolist()
    c_scores = np.random.normal(loc=80.0, scale=5.0, size=500).tolist()

    obs = DriftObservatory()
    analysis = obs.compare_distributions(
        baseline_scores=b_scores,
        current_scores=c_scores,
        judge_name="correctness",
        target_model="gpt-4o",
    )

    assert analysis.judge_name == "correctness"
    assert analysis.target_model == "gpt-4o"
    assert analysis.overall_severity == "LOW"
    assert not analysis.is_drift_detected
    assert "Production:" in analysis.recommended_action
    # No warning/critical alerts should be auto-recorded
    events = obs.get_drift_events()
    assert len(events) == 0


def test_drift_observatory_compare_distributions_critical():
    np.random.seed(42)
    b_scores = np.random.normal(loc=90.0, scale=3.0, size=150).tolist()
    c_scores = np.random.normal(loc=65.0, scale=3.0, size=150).tolist()

    obs = DriftObservatory()
    analysis = obs.compare_distributions(
        baseline_scores=b_scores,
        current_scores=c_scores,
        judge_name="safety",
        target_model="llama-3",
    )

    assert analysis.overall_severity == "CRITICAL"
    assert analysis.is_drift_detected
    assert "Quarantine" in analysis.recommended_action

    # Alert should be automatically recorded
    events = obs.get_drift_events()
    assert len(events) == 1
    assert events[0].judge_name == "safety"
    assert events[0].severity == "CRITICAL"


def test_drift_observatory_windowed_analysis():
    obs = DriftObservatory()

    # Add 40 baseline evaluations at ~85
    for i in range(40):
        obs.add_evaluation(judge_name="reasoning", target_model="claude-3-5", score=85.0 + (i % 3))

    # Add 40 current evaluations with deflation at ~65
    for i in range(40):
        obs.add_evaluation(judge_name="reasoning", target_model="claude-3-5", score=65.0 + (i % 3))

    analysis = obs.analyze_windowed_drift(
        judge_name="reasoning",
        target_model="claude-3-5",
        baseline_window_size=30,
        current_window_size=30,
    )
    assert analysis is not None
    assert analysis.overall_severity == "CRITICAL"
    assert analysis.ks.mean_shift < -15.0


def test_drift_observatory_summary():
    obs = DriftObservatory()
    obs.add_evaluation("j1", "m1", 80.0)
    obs.add_evaluation("j2", "m2", 90.0)

    event = DriftEvent(
        judge_name="j1",
        target_model="m1",
        psi_score=0.35,
        ks_statistic=0.42,
        ks_p_value=0.0001,
        wasserstein_dist=12.0,
        mean_shift=-10.0,
        severity="CRITICAL",
        message="Critical drift detected",
    )
    obs.record_drift_event(event)

    summary = obs.get_summary()
    assert summary["total_evaluations_recorded"] == 2
    assert summary["total_drift_events"] == 1
    assert summary["unique_judges_monitored"] == 2
    assert summary["severity_counts"]["CRITICAL"] == 1
