"""General-purpose Rubric Judge configurable with any dynamic rubric."""

from typing import Any, Dict, Optional
from arbiter.evaluation.rubric import Rubric, RubricLoader
from arbiter.judges.base import BaseJudge
from arbiter.models.interface import BaseModelInterface


class RubricJudge(BaseJudge):
    """Universal judge dynamically configured with any specified rubric."""

    def __init__(
        self,
        name: str = "custom-rubric-judge",
        rubric: Optional[Rubric | str] = None,
        model: Optional[BaseModelInterface] = None,
        system_prompt: Optional[str] = None,
    ):
        rubric_obj = rubric if isinstance(rubric, Rubric) else RubricLoader.get_rubric(rubric or "factual_correctness")
        super().__init__(
            name=name,
            judge_type="rubric",
            model=model,
            rubric=rubric_obj,
            system_prompt=system_prompt,
        )
