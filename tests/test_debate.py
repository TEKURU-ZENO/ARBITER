"""Unit tests for DeliberativeDebateEngine."""

import pytest
from arbiter.debate.debate_engine import DeliberativeDebateEngine, DebateOutcome
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.judges.base import BaseJudge, EvaluationVerdict
from arbiter.models.mock import MockModelInterface


class StaticScoreJudge(BaseJudge):
    """Test judge assigning fixed score for predictable convergence testing."""
    def __init__(self, name: str, fixed_score: float):
        super().__init__(name=name, judge_type="test", model=MockModelInterface())
        self.fixed_score = fixed_score

    def evaluate(self, prompt, response, reference=None, context=None):
        return EvaluationVerdict(
            judge_name=self.name,
            judge_type=self.judge_type,
            score=self.fixed_score,
            confidence=0.90,
            passed=self.fixed_score >= 70.0,
            explanation=f"Fixed score assignment of {self.fixed_score}",
        )


def test_debate_engine_convergence():
    engine = DeliberativeDebateEngine(max_rounds=3, divergence_threshold=10.0, convergence_spread=5.0)

    # 3 judges with wide initial spread: 90 vs 60 (spread = 30)
    judges = [
        StaticScoreJudge("j_high", 90.0),
        StaticScoreJudge("j_mid", 75.0),
        StaticScoreJudge("j_low", 60.0),
    ]

    outcome = engine.run_debate(
        prompt="Explain quantum entanglement.",
        response="Quantum entanglement is a physical phenomenon where pairs of particles interact such that quantum state of each particle cannot be described independently.",
        judges=judges,
    )


    assert isinstance(outcome, DebateOutcome)
    assert outcome.initial_spread == 30.0
    # Over debate rounds, spread should contract towards consensus
    assert outcome.final_spread < outcome.initial_spread
    assert outcome.total_rounds >= 1
    assert outcome.consensus.consensus_score > 60.0
    assert outcome.consensus.consensus_score < 90.0


def test_debate_engine_already_agreed():
    # When judges naturally agree, debate terminates in 1 round without unnecessary deliberation
    engine = DeliberativeDebateEngine(divergence_threshold=10.0)
    judges = [
        StaticScoreJudge("j1", 85.0),
        StaticScoreJudge("j2", 87.0),
    ]

    outcome = engine.run_debate(
        prompt="Simple prompt",
        response="Simple response",
        judges=judges,
    )

    assert outcome.total_rounds == 1
    assert outcome.converged is True
    assert outcome.initial_spread == 2.0
