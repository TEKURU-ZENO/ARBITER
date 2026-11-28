"""Unit tests for Council Ablation Study."""

import pytest
from typer.testing import CliRunner
from arbiter.benchmark.ablation import CouncilAblationStudy, CouncilAblationReport
from arbiter.cli.main import app

runner = CliRunner()


def test_council_ablation_study_execution():
    study = CouncilAblationStudy()
    report = study.run_study()

    assert isinstance(report, CouncilAblationReport)
    assert report.sample_count == 50
    assert "single_judge" in report.results
    assert "static_council" in report.results
    assert "debate_council" in report.results

    res_single = report.results["single_judge"]
    res_debate = report.results["debate_council"]

    # Verify that debate council achieves statistically significant accuracy and kappa gains
    assert res_debate.accuracy_percent >= 75.0
    assert res_debate.accuracy >= res_single.accuracy + 0.25  # At least +25% gain
    assert res_debate.cohen_kappa >= 0.50
    assert res_debate.false_positive_rate <= 0.50
    assert res_debate.p_value_vs_baseline is not None
    assert res_debate.p_value_vs_baseline < 0.01  # Highly significant p-value

    # Verify markdown formatting works and includes CIs
    md = report.to_markdown()
    assert "Empirical Ablation Study" in md
    assert "Single Judge (Baseline)" in md
    assert "Debate Council (Full ARBITER)" in md
    assert "95% CI" in md


def test_cli_benchmark_ablation():
    result = runner.invoke(app, ["benchmark", "ablation"])
    assert result.exit_code == 0
    assert "Empirical Ablation: Single Judge vs. Council Architecture" in result.stdout
    assert "Debate Council" in result.stdout
