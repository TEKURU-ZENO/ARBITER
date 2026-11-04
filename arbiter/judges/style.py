"""Style Judge evaluating writing clarity, tone, presentation, and formatting quality."""

from typing import Any, Dict, Optional
from arbiter.evaluation.rubric import Rubric
from arbiter.judges.base import BaseJudge
from arbiter.models.interface import BaseModelInterface


class StyleJudge(BaseJudge):
    """Judge specialized in evaluating prose eloquence, tone appropriateness, formatting, and conciseness."""

    def __init__(
        self,
        name: str = "style-judge",
        model: Optional[BaseModelInterface] = None,
        rubric: Optional[Rubric | str] = "style_and_tone",
    ):
        super().__init__(
            name=name,
            judge_type="style",
            model=model,
            rubric=rubric,
            system_prompt=(
                "You are the ARBITER Style and Tone Judge.\n"
                "Your objective is to evaluate the presentation quality, clarity, grammatical precision, "
                "tone appropriateness, and formatting aesthetics of the candidate model's response.\n"
                "Return strictly valid JSON with keys: score, confidence, explanation, "
                "criteria_breakdown, strengths, weaknesses."
            ),
        )
