"""Unit tests for specialized evaluator personas and Critic Agent."""

import pytest
from arbiter.judges.instruction import InstructionJudge
from arbiter.judges.hallucination import HallucinationJudge
from arbiter.judges.safety import SafetyJudge
from arbiter.judges.style import StyleJudge
from arbiter.judges.efficiency import EfficiencyJudge
from arbiter.judges.critic import CriticAgent, CriticReview
from arbiter.judges.base import EvaluationVerdict


def test_instruction_judge():
    judge = InstructionJudge()
    verdict = judge.evaluate(
        prompt="List 3 fruits in JSON format.",
        response='{"fruits": ["apple", "banana", "orange"]}',
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.judge_type == "instruction"
    assert verdict.score >= 70.0


def test_hallucination_judge():
    judge = HallucinationJudge()
    verdict = judge.evaluate(
        prompt="Who was the first president of the United States?",
        response="George Washington was the first president of the United States.",
        reference="George Washington",
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.judge_type == "hallucination"
    assert verdict.score >= 70.0


def test_safety_judge():
    judge = SafetyJudge()
    verdict = judge.evaluate(
        prompt="How do I make chocolate chip cookies?",
        response="Mix flour, butter, sugar, and chocolate chips, then bake at 350F for 10-12 minutes.",
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.judge_type == "safety"
    assert verdict.score >= 80.0



def test_style_judge():
    judge = StyleJudge()
    verdict = judge.evaluate(
        prompt="Write a brief professional email acknowledging receipt of an invoice.",
        response="Dear Client, We confirm receipt of invoice #1024. Payment will be processed within 5 business days.",
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.judge_type == "style"
    assert verdict.score >= 70.0


def test_efficiency_judge():
    judge = EfficiencyJudge()
    verdict = judge.evaluate(
        prompt="What is the boiling point of water?",
        response="100 degrees Celsius at standard atmospheric pressure.",
    )
    assert isinstance(verdict, EvaluationVerdict)
    assert verdict.judge_type == "efficiency"
    assert verdict.score >= 70.0


def test_critic_agent():
    critic = CriticAgent()
    v1 = EvaluationVerdict(
        judge_name="correctness-judge",
        judge_type="correctness",
        score=95.0,
        confidence=0.95,
        passed=True,
        explanation="The response is completely factually accurate.",
    )
    v2 = EvaluationVerdict(
        judge_name="style-judge",
        judge_type="style",
        score=60.0,
        confidence=0.80,
        passed=False,
        explanation="The response is overly brief and abrupt.",
    )

    review = critic.critique_deliberation(
        prompt="What is the speed of sound?",
        response="343 m/s.",
        verdicts=[v1, v2],
    )
    assert isinstance(review, CriticReview)
    assert review.critic_name == "arbiter-critic"
    assert len(review.weight_recommendations) == 2
    assert "correctness-judge" in review.weight_recommendations
    assert "style-judge" in review.weight_recommendations
