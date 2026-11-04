"""Unit tests for JudgeCouncil multi-agent orchestration."""

import pytest
from arbiter.debate.council import JudgeCouncil, CouncilVerdict


def test_judge_council_default():
    council = JudgeCouncil(enable_debate=True, max_debate_rounds=2)
    assert len(council.judges) == 4

    verdict = council.evaluate(
        prompt="Describe the water cycle.",
        response="The water cycle involves evaporation of water from oceans, condensation into clouds, and precipitation back to Earth.",
        reference="Evaporation, condensation, precipitation.",
    )

    assert isinstance(verdict, CouncilVerdict)
    assert 0.0 <= verdict.consensus_score <= 100.0
    assert 0.0 <= verdict.consensus_confidence <= 1.0
    assert len(verdict.judge_verdicts) == 4
    assert "correctness-judge" in verdict.judge_verdicts
    assert "reasoning-judge" in verdict.judge_verdicts
    assert "instruction-judge" in verdict.judge_verdicts
    assert "hallucination-judge" in verdict.judge_verdicts
    assert verdict.total_rounds >= 1
    assert verdict.latency_ms > 0.0
