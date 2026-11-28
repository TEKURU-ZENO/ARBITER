"""Unit tests for External Public Benchmarks (LLMBar and MT-Bench Human Agreement)."""

import pytest
from typer.testing import CliRunner
from arbiter.benchmark.external import (
    ExternalBenchmarkRunner,
    ExternalBenchmarkReport,
    ExternalPairSample,
    _compute_wilson_ci,
    _compute_mcnemar_test,
    _compute_kappa_ci,
)
from arbiter.cli.main import app

cli_runner = CliRunner()


def test_wilson_score_interval():
    ci = _compute_wilson_ci(50, 100, confidence=0.95)
    assert 40.0 <= ci[0] <= 45.0
    assert 55.0 <= ci[1] <= 60.0

    # Boundary conditions
    assert _compute_wilson_ci(0, 0) == (0.0, 0.0)
    zero_ci = _compute_wilson_ci(0, 20)
    assert zero_ci[0] == 0.0
    assert zero_ci[1] > 0.0


def test_mcnemar_test():
    # Identical predictions -> p = 1.0
    base = [True, False, True, False]
    method = [True, False, True, False]
    p_val = _compute_mcnemar_test(base, method)
    assert p_val == 1.0

    # Significant improvement
    base = [False] * 20 + [True] * 5
    method = [True] * 20 + [True] * 5
    p_val = _compute_mcnemar_test(base, method)
    assert p_val is not None
    assert p_val < 0.01


def test_external_benchmark_loader_llmbar():
    runner = ExternalBenchmarkRunner()
    samples = runner.load_llmbar(subset="manual", limit=5)

    assert len(samples) == 5
    for s in samples:
        assert isinstance(s, ExternalPairSample)
        assert s.benchmark == "LLMBar"
        assert s.subset == "manual"
        assert len(s.prompt) > 0
        assert len(s.output_1) > 0
        assert len(s.output_2) > 0
        assert s.gold_label in [1, 2]


def test_external_benchmark_loader_mt_bench():
    runner = ExternalBenchmarkRunner()
    samples = runner.load_mt_bench_human(limit=5)

    assert len(samples) == 5
    for s in samples:
        assert isinstance(s, ExternalPairSample)
        assert s.benchmark == "MT-Bench-Human"
        assert s.gold_label in [1, 2]


def test_external_benchmark_runner_execution():
    runner = ExternalBenchmarkRunner()
    samples = runner.load_llmbar(subset="manual", limit=6)
    report = runner.run_benchmark(samples, benchmark_name="LLMBar Test", subset_name="manual")

    assert isinstance(report, ExternalBenchmarkReport)
    assert report.sample_count == 6
    assert "single_judge" in report.results
    assert "static_council" in report.results
    assert "debate_council" in report.results

    md = report.to_markdown()
    assert "# External Benchmark Evaluation: LLMBar Test (MANUAL)" in md
    assert "Human Agreement (95% CI)" in md
    assert "Debate Council (Full ARBITER)" in md


def test_cli_benchmark_external_llmbar():
    result = cli_runner.invoke(app, ["benchmark", "external", "--dataset", "llmbar", "--subset", "manual", "--limit", "4"])
    assert result.exit_code == 0
    assert "Running External Benchmark: LLMBAR" in result.stdout
    assert "External Benchmark Evaluation" in result.stdout
    assert "Single Judge" in result.stdout
    assert "Debate Council" in result.stdout


def test_cli_benchmark_external_neural():
    result = cli_runner.invoke(app, ["benchmark", "external", "--dataset", "llmbar", "--subset", "manual", "--judge-type", "neural", "--limit", "2"])
    assert result.exit_code == 0
    assert "Running External Benchmark: LLMBAR" in result.stdout
    assert "Judge: NEURAL" in result.stdout


def test_cli_benchmark_external_mt_bench():
    result = cli_runner.invoke(app, ["benchmark", "external", "--dataset", "mt-bench", "--limit", "4"])
    assert result.exit_code == 0
    assert "Running External Benchmark: MT-BENCH" in result.stdout
    assert "MT-Bench Pairwise Human Judgments" in result.stdout


def test_cli_benchmark_external_invalid():
    result = cli_runner.invoke(app, ["benchmark", "external", "--dataset", "invalid_source"])
    assert result.exit_code != 0
