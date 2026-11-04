"""Unit tests for BenchmarkRunner and DatasetLoader."""

from pathlib import Path
import pytest
from arbiter.benchmark.datasets import DatasetLoader
from arbiter.benchmark.runner import BenchmarkRunner, BenchmarkRunReport


def test_dataset_loader_registry():
    loader = DatasetLoader()
    datasets = loader.list_datasets()
    assert "sample" in datasets
    assert "mt_bench" in datasets
    assert "humaneval" in datasets
    assert "gsm8k" in datasets


def test_dataset_loader_load_sample():
    loader = DatasetLoader()
    records = loader.load_dataset("sample", limit=2)
    assert len(records) == 2
    assert "prompt" in records[0]


def test_benchmark_runner_sample():
    runner = BenchmarkRunner()
    report = runner.run_benchmark(dataset_name="sample", target_model_name="test-model", max_samples=2)

    assert report.dataset == "sample"
    assert report.samples_evaluated == 2
    assert report.primary_metric == "mean_score_100"
    assert report.primary_score >= 0.0
    assert "mean_confidence" in report.details


def test_benchmark_runner_mt_bench():
    runner = BenchmarkRunner()
    report = runner.run_benchmark(dataset_name="mt_bench", target_model_name="chat-llm", max_samples=2)

    assert report.dataset == "mt_bench"
    assert report.samples_evaluated == 2
    assert report.primary_metric == "overall_mean_score_10"
    assert 1.0 <= report.primary_score <= 10.0
    assert "turn_1_average" in report.details
    assert "turn_2_average" in report.details


def test_benchmark_runner_humaneval():
    runner = BenchmarkRunner()
    report = runner.run_benchmark(dataset_name="humaneval", target_model_name="codegen-llm", max_samples=2)

    assert report.dataset == "humaneval"
    assert report.samples_evaluated == 2
    assert report.primary_metric == "pass@1"
    assert 0.0 <= report.primary_score <= 1.0


def test_benchmark_runner_gsm8k():
    runner = BenchmarkRunner()
    report = runner.run_benchmark(dataset_name="gsm8k", target_model_name="math-llm", max_samples=2)

    assert report.dataset == "gsm8k"
    assert report.samples_evaluated == 2
    assert report.primary_metric == "exact_match_accuracy"
    assert 0.0 <= report.primary_score <= 1.0


def test_benchmark_report_export(tmp_path: Path):
    report = BenchmarkRunReport(
        benchmark_id="test-bench-1",
        dataset="gsm8k",
        target_model="test-model",
        samples_evaluated=10,
        primary_metric="exact_match_accuracy",
        primary_score=0.8,
        details={"correct_count": 8},
    )
    md = report.to_markdown()
    assert "# Benchmark Report: GSM8K" in md
    assert "test-bench-1" in md

    save_path = tmp_path / "report.json"
    report.save(save_path)
    assert save_path.exists()
