"""Unit tests for BaseJudge and specialized judges."""

import pytest
from arbiter.judges.base import EvaluationVerdict
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.judges.rubric_judge import RubricJudge


def test_correctness_judge():
    judge = CorrectnessJudge()
    verdict = judge.evaluate(
        prompt="What is 10 + 15?",
        response="10 + 15 equals 25.",
        reference="25",
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.score >= 0.0 and verdict.score <= 100.0
    assert 0.0 <= verdict.confidence <= 1.0
    assert verdict.passed is True
    assert verdict.explanation != ""
    assert verdict.judge_type == "correctness"


def test_reasoning_judge():
    judge = ReasoningJudge()
    verdict = judge.evaluate(
        prompt="Explain why all primes greater than 2 are odd.",
        response="Any even number greater than 2 is divisible by 2, meaning it has at least three distinct divisors: 1, 2, and itself.",
        reference="An even number is divisible by 2. If it is greater than 2, it cannot be prime.",
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.judge_type == "reasoning"
    assert verdict.passed is True


def test_custom_rubric_judge():
    judge = RubricJudge(name="custom-evaluator", rubric="instruction_following")
    verdict = judge.evaluate(
        prompt="Respond with only one word: YES",
        response="YES",
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.score >= 70.0
