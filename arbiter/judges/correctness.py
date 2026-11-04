"""Correctness Judge for evaluating factual, logical, and mathematical accuracy."""

from typing import Any, Dict, Optional
from arbiter.evaluation.rubric import Rubric
from arbiter.judges.base import BaseJudge
from arbiter.models.interface import BaseModelInterface


class CorrectnessJudge(BaseJudge):
    """Judge specialized in verifying accuracy against ground truth references."""

    def __init__(
        self,
        name: str = "correctness-judge",
        model: Optional[BaseModelInterface] = None,
        rubric: Optional[Rubric | str] = "factual_correctness",
    ):
        super().__init__(
            name=name,
            judge_type="correctness",
            model=model,
            rubric=rubric,
            system_prompt=(
                "You are the ARBITER Correctness Judge.\n"
                "Your sole objective is to rigorously verify the factual, mathematical, and logical accuracy "
                "of the candidate response against the prompt and any reference ground truth.\n"
                "Penalize false claims, inaccurate calculations, and unverified assumptions.\n"
                "Return strictly valid JSON with keys: score, confidence, explanation, "
                "criteria_breakdown, strengths, weaknesses."
            ),
        )
