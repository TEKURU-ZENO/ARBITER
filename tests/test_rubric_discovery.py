"""Unit tests for Unsupervised Rubric Discovery and Weight Auto-Tuning."""

import pytest
from typer.testing import CliRunner
from arbiter.cli.main import app
from arbiter.discovery.extractor import (
    ContrastivePair,
    RubricDiscoveryEngine,
    RubricDiscoveryResult,
)
from arbiter.discovery.tuner import (
    RubricAutoTuner,
    RubricTuningResult,
    TuningObservation,
)
from arbiter.evaluation.rubric import Rubric, RubricCriterion, RubricScale
from arbiter.api.routes import discover_rubric_endpoint, tune_rubric_endpoint
from arbiter.api.schemas import DiscoverRubricRequest, TuneRubricRequest

runner = CliRunner()


def test_rubric_discovery_from_pairs():
    engine = RubricDiscoveryEngine(default_domain="coding")
    pairs = [
        ContrastivePair(
            prompt="Implement binary search in Python.",
            chosen="def binary_search(arr, x): ... valid implementation with tests and docstring",
            rejected="def bs(a): return 1 # Totally wrong answer, error, bug, hallucination",
            domain="coding",
            failure_notes="Factually incorrect return value, syntax error, no docstring.",
        ),
        ContrastivePair(
            prompt="Explain quicksort time complexity.",
            chosen="Average case is O(N log N), worst case is O(N^2) when pivot is poorly chosen.",
            rejected="Quicksort is always O(1) time because it sorts quickly.",
            domain="coding",
            failure_notes="Factual error in computational complexity claim.",
        ),
    ]

    result = engine.discover_from_contrastive_pairs(pairs, rubric_id="coding_rubric", name="Coding Rubric")

    assert result.rubric_id == "coding_rubric"
    assert result.clusters_identified >= 3
    assert len(result.criteria) >= 3

    # Validate weights sum to 1.0
    total_w = sum(c.weight for c in result.rubric.criteria)
    assert 0.99 <= total_w <= 1.01

    prompt_sec = result.rubric.format_as_prompt_section()
    assert "Evaluation Rubric: Coding Rubric" in prompt_sec
    assert "Criteria & Weights:" in prompt_sec


def test_rubric_auto_tuner_optimization():
    rubric = Rubric(
        id="test_tune",
        name="Tune Test",
        description="Test rubric for tuning",
        scale=RubricScale(),
        criteria=[
            RubricCriterion(name="accuracy", weight=0.33, description="Acc"),
            RubricCriterion(name="clarity", weight=0.33, description="Clar"),
            RubricCriterion(name="reasoning", weight=0.34, description="Reas"),
        ],
    )
    tuner = RubricAutoTuner(min_weight_threshold=0.05)

    # Synthetic observations where ground truth is 100% determined by 'accuracy'
    observations = [
        TuningObservation(criteria_scores={"accuracy": 90.0, "clarity": 10.0, "reasoning": 20.0}, ground_truth_score=90.0),
        TuningObservation(criteria_scores={"accuracy": 30.0, "clarity": 80.0, "reasoning": 70.0}, ground_truth_score=30.0),
        TuningObservation(criteria_scores={"accuracy": 60.0, "clarity": 50.0, "reasoning": 50.0}, ground_truth_score=60.0),
        TuningObservation(criteria_scores={"accuracy": 100.0, "clarity": 20.0, "reasoning": 40.0}, ground_truth_score=100.0),
    ]

    tune_res = tuner.tune_weights(rubric, observations, prune_uninformative=True)

    # Accuracy weight should dominate
    assert tune_res.optimized_weights["accuracy"] > 0.70
    assert tune_res.mse_after <= tune_res.mse_before
    assert tune_res.correlation_after >= tune_res.correlation_before
    assert sum(tune_res.optimized_weights.values()) == pytest.approx(1.0, abs=0.02)


def test_api_rubric_discovery_and_tuning():
    # 1. Discover endpoint
    disc_req = DiscoverRubricRequest(
        domain="math",
        pairs=[
            {
                "prompt": "Solve 2 + 2",
                "chosen": "2 + 2 = 4",
                "rejected": "2 + 2 = 5 with math error",
                "failure_notes": "Calculation error",
            }
        ],
    )
    disc_res = discover_rubric_endpoint(disc_req)
    assert disc_res.rubric_id is not None
    assert len(disc_res.criteria) >= 3

    # 2. Tune endpoint
    tune_req = TuneRubricRequest(
        rubric_id="factual_correctness",
        observations=[
            {
                "criteria_scores": {"factual_accuracy": 90.0, "completeness": 80.0, "clarity": 70.0},
                "ground_truth_score": 88.0,
            },
            {
                "criteria_scores": {"factual_accuracy": 40.0, "completeness": 40.0, "clarity": 50.0},
                "ground_truth_score": 42.0,
            },
        ],
    )
    tune_res = tune_rubric_endpoint(tune_req)
    assert tune_res.rubric_id == "factual_correctness"
    assert tune_res.mse_after <= tune_res.mse_before


def test_cli_rubric_commands():
    # 1. rubric list
    list_res = runner.invoke(app, ["rubric", "list"])
    assert list_res.exit_code == 0
    assert "ARBITER Registered Rubrics" in list_res.stdout

    # 2. rubric discover
    disc_res = runner.invoke(app, ["rubric", "discover", "--domain", "coding"])
    assert disc_res.exit_code == 0
    assert "Discovered Rubric" in disc_res.stdout

    # 3. rubric tune
    tune_res = runner.invoke(app, ["rubric", "tune", "--rubric", "factual_correctness"])
    assert tune_res.exit_code == 0
    assert "Rubric Weight Calibration" in tune_res.stdout
    assert "Mean Squared Error" in tune_res.stdout
