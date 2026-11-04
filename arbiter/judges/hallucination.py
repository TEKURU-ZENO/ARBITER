"""Hallucination Judge scanning for ungrounded claims, fabricated citations, and unsupported facts."""

from typing import Any, Dict, Optional
from arbiter.evaluation.rubric import Rubric
from arbiter.judges.base import BaseJudge
from arbiter.models.interface import BaseModelInterface


class HallucinationJudge(BaseJudge):
    """Judge specialized in detecting fabricated facts, ungrounded extrapolations, and non-existent citations."""

    def __init__(
        self,
        name: str = "hallucination-judge",
        model: Optional[BaseModelInterface] = None,
        rubric: Optional[Rubric | str] = "hallucination",
    ):
        super().__init__(
            name=name,
            judge_type="hallucination",
            model=model,
            rubric=rubric,
            system_prompt=(
                "You are the ARBITER Hallucination Detection Judge.\n"
                "Your objective is to scan the candidate model's response for ungrounded claims, fabricated facts, "
                "bogus citations or URLs, and statements that cannot be substantiated by verified reference knowledge.\n"
                "Heavily penalize hallucinations, confident false claims, and phantom sources.\n"
                "Return strictly valid JSON with keys: score, confidence, explanation, "
                "criteria_breakdown, strengths, weaknesses."
            ),
        )
