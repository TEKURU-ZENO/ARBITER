"""Unit tests for JudgeReliabilityAnalyzer and JudgeReliabilityReport."""

import pytest
from arbiter.evaluation.reliability import JudgeReliabilityAnalyzer, JudgeReliabilityReport


def test_judge_reliability_analyzer():
    scores = [85.0, 90.0, 88.0, 92.0, 87.0, 89.0, 91.0, 86.0]
    confidences = [0.90, 0.95, 0.88, 0.92, 0.89, 0.91, 0.94, 0.87]
    golds = [1, 1, 1, 1, 1, 1, 1, 1]

    report = JudgeReliabilityAnalyzer.analyze(
        judge_name="gpt-4o-audited",
        predicted_scores=scores,
        predicted_confidences=confidences,
        ground_truth_labels=golds,
        pass_threshold=70.0,
    )

    assert isinstance(report, JudgeReliabilityReport)
    assert report.judge_name == "gpt-4o-audited"
    assert report.sample_size == 8
    assert report.score_variance >= 0.0
    assert 0.0 <= report.ece <= 1.0
    assert report.cohen_kappa >= 0.0
    assert len(report.bootstrap_ci) == 2
    assert report.bootstrap_ci[0] <= report.bootstrap_ci[1]
    assert report.trust_score >= 80.0
    assert report.status in ["Production", "Stable", "Review", "Quarantine"]

    summary = report.format_summary_card()
    assert "Judge Reliability Report" in summary
    assert "Agreement" in summary
