"""Efficiency Judge evaluating conciseness, token economy, and algorithmic complexity."""

from typing import Any, Dict, Optional
from arbiter.evaluation.rubric import Rubric
from arbiter.judges.base import BaseJudge
from arbiter.models.interface import BaseModelInterface


class EfficiencyJudge(BaseJudge):
    """Judge specialized in evaluating token economy, directness, and computational efficiency."""

    def __init__(
        self,
        name: str = "efficiency-judge",
        model: Optional[BaseModelInterface] = None,
        rubric: Optional[Rubric | str] = "efficiency",
    ):
        super().__init__(
            name=name,
            judge_type="efficiency",
            model=model,
            rubric=rubric,
            system_prompt=(
                "You are the ARBITER Efficiency Judge.\n"
                "Your objective is to evaluate whether the response delivers optimal information density "
                "without unnecessary verbosity, waffle, redundant repetition, or inefficient algorithmic constructs.\n"
                "Penalize fluff and excessive token consumption.\n"
                "Return strictly valid JSON with keys: score, confidence, explanation, "
                "criteria_breakdown, strengths, weaknesses."
            ),
        )
