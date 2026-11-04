"""Unit tests for EvaluationPipeline and report generation."""

import json
from pathlib import Path
import pytest
from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.judges.correctness import CorrectnessJudge


def test_pipeline_single_evaluation():
    pipeline = EvaluationPipeline(judge=CorrectnessJudge())
    verdict = pipeline.evaluate(
        prompt="Define entropy.",
        response="Entropy is a measure of the molecular disorder or randomness of a system.",
        reference="Entropy is a macroscopic property that measures disorder in thermodynamics."
    )
    assert verdict.score > 0
    assert verdict.explanation != ""


def test_pipeline_batch_evaluation(tmp_path):
    pipeline = EvaluationPipeline()
    items = [
        {"prompt": "What is 2+2?", "response": "4", "reference": "4"},
        {"prompt": "What is the capital of Spain?", "response": "Madrid", "reference": "Madrid"},
    ]
    report = pipeline.evaluate_batch(items, title="Test Report")
    assert report.total_evaluations == 2
    assert report.mean_score > 0
    assert report.pass_rate > 0.0

    # Test JSON export
    json_path = tmp_path / "report.json"
    report.save_json(json_path)
    assert json_path.exists()
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_evaluations"] == 2

    # Test HTML export
    html_path = tmp_path / "report.html"
    report.save_html(html_path)
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "ARBITER Evaluation Report" in content
