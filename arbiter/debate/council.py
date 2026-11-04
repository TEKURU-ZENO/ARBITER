"""Judge Council coordinating specialized evaluator personas with deliberative debate."""

from datetime import datetime, timezone
import time
from typing import Any, Dict, List, Optional, Sequence
from pydantic import BaseModel, Field

from arbiter.debate.consensus import ConsensusResult, compute_weighted_consensus
from arbiter.debate.debate_engine import DebateOutcome, DeliberativeDebateEngine
from arbiter.judges.base import BaseJudge, EvaluationVerdict
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.critic import CriticAgent
from arbiter.judges.hallucination import HallucinationJudge
from arbiter.judges.instruction import InstructionJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.models.interface import BaseModelInterface


class CouncilVerdict(BaseModel):
    """The unified verdict returned by the ARBITER Council of Judges."""
    consensus_score: float
    consensus_confidence: float
    passed: bool
    is_divergent: bool
    initial_spread: float
    final_spread: float
    total_rounds: int
    converged: bool
    judge_verdicts: Dict[str, EvaluationVerdict]
    weights_applied: Dict[str, float]
    critic_summary: Optional[str] = None
    latency_ms: float = 0.0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class JudgeCouncil:
    """Coordinating ensemble of specialized LLM judges with integrated debate and consensus."""

    def __init__(
        self,
        judges: Optional[Sequence[BaseJudge]] = None,
        critic: Optional[CriticAgent] = None,
        model: Optional[BaseModelInterface] = None,
        enable_debate: bool = True,
        max_debate_rounds: int = 3,
        divergence_threshold: float = 10.0,
    ):
        if judges:
            self.judges = list(judges)
        else:
            # Default Council quartet: Correctness, Reasoning, Instruction, Hallucination
            self.judges = [
                CorrectnessJudge(model=model),
                ReasoningJudge(model=model),
                InstructionJudge(model=model),
                HallucinationJudge(model=model),
            ]

        self.critic = critic or CriticAgent(model=model)
        self.enable_debate = enable_debate
        self.debate_engine = DeliberativeDebateEngine(
            critic=self.critic,
            max_rounds=max_debate_rounds if enable_debate else 0,
            divergence_threshold=divergence_threshold,
        )

    def evaluate(
        self,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> CouncilVerdict:
        """Run complete Council deliberative evaluation."""
        start_time = time.perf_counter()

        outcome: DebateOutcome = self.debate_engine.run_debate(
            prompt=prompt,
            response=response,
            judges=self.judges,
            reference=reference,
            context=context,
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        verdicts_map = {v.judge_name: v for v in outcome.final_verdicts}

        return CouncilVerdict(
            consensus_score=outcome.consensus.consensus_score,
            consensus_confidence=outcome.consensus.consensus_confidence,
            passed=outcome.consensus.passed,
            is_divergent=outcome.consensus.is_divergent,
            initial_spread=outcome.initial_spread,
            final_spread=outcome.final_spread,
            total_rounds=outcome.total_rounds,
            converged=outcome.converged,
            judge_verdicts=verdicts_map,
            weights_applied=outcome.consensus.weights_applied,
            critic_summary=outcome.critic_summary,
            latency_ms=round(elapsed_ms, 2),
        )
