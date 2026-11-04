"""Unit tests for Rubric loading and validation."""

import pytest
from arbiter.evaluation.rubric import Rubric, RubricCriterion, RubricLoader, RubricScale


def test_rubric_loader():
    rubrics = RubricLoader.load_from_file("configs/rubrics.yaml")
    assert "factual_correctness" in rubrics
    assert "chain_of_thought" in rubrics
    assert "instruction_following" in rubrics

    correctness = rubrics["factual_correctness"]
    assert correctness.scale.pass_threshold == 70.0
    assert len(correctness.criteria) > 0


def test_rubric_weight_validation():
    # Valid weights summing to 1.0
    valid_rubric = Rubric(
        id="test_rubric",
        name="Test",
        description="Test rubric",
        scale=RubricScale(),
        criteria=[
            RubricCriterion(name="c1", weight=0.5, description="desc 1"),
            RubricCriterion(name="c2", weight=0.5, description="desc 2"),
        ]
    )
    assert len(valid_rubric.criteria) == 2

    # Invalid weights summing to 0.7
    with pytest.raises(ValueError):
        Rubric(
            id="bad_rubric",
            name="Bad",
            description="Bad rubric",
            scale=RubricScale(),
            criteria=[
                RubricCriterion(name="c1", weight=0.5, description="desc 1"),
                RubricCriterion(name="c2", weight=0.2, description="desc 2"),
            ]
        )


def test_rubric_format_as_prompt_section():
    rubric = RubricLoader.get_rubric("factual_correctness")
    formatted = rubric.format_as_prompt_section()
    assert "Evaluation Rubric" in formatted
    assert "Criteria & Weights" in formatted
