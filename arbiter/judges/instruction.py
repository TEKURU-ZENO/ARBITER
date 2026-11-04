"""Instruction Following Judge verifying structural, formatting, and constraint compliance."""

from typing import Any, Dict, Optional
from arbiter.evaluation.rubric import Rubric
from arbiter.judges.base import BaseJudge
from arbiter.models.interface import BaseModelInterface


class InstructionJudge(BaseJudge):
    """Judge specialized in verifying adherence to constraints, format, length, and negative instructions."""

    def __init__(
        self,
        name: str = "instruction-judge",
        model: Optional[BaseModelInterface] = None,
        rubric: Optional[Rubric | str] = "instruction_following",
    ):
        super().__init__(
            name=name,
            judge_type="instruction",
            model=model,
            rubric=rubric,
            system_prompt=(
                "You are the ARBITER Instruction Following Judge.\n"
                "Your objective is to strictly verify that the candidate model followed every explicit instruction, "
                "format requirement, length constraint, and negative restriction in the prompt.\n"
                "Penalize missing sections, violated format boundaries (e.g. JSON vs Markdown), and rule overrides.\n"
                "Return strictly valid JSON with keys: score, confidence, explanation, "
                "criteria_breakdown, strengths, weaknesses."
            ),
        )
