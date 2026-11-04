"""Reasoning Judge for evaluating chain-of-thought and logical soundness."""

from typing import Any, Dict, Optional
from arbiter.evaluation.rubric import Rubric
from arbiter.judges.base import BaseJudge
from arbiter.models.interface import BaseModelInterface


class ReasoningJudge(BaseJudge):
    """Judge specialized in evaluating step-by-step reasoning coherence and deductions."""

    def __init__(
        self,
        name: str = "reasoning-judge",
        model: Optional[BaseModelInterface] = None,
        rubric: Optional[Rubric | str] = "chain_of_thought",
    ):
        super().__init__(
            name=name,
            judge_type="reasoning",
            model=model,
            rubric=rubric,
            system_prompt=(
                "You are the ARBITER Reasoning Judge.\n"
                "Your objective is to evaluate the logical soundness, chain-of-thought structure, "
                "and deduction coherence of the response.\n"
                "Check for logical leaps, circular arguments, or non-sequiturs.\n"
                "Return strictly valid JSON with keys: score, confidence, explanation, "
                "criteria_breakdown, strengths, weaknesses."
            ),
        )
