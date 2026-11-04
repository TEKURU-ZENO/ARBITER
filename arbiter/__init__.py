"""ARBITER: Trust Infrastructure for LLM Evaluation.

Paradigm shift from model scoring to evaluator trust verification.
"""

__version__ = "0.1.0"
__author__ = "ARBITER Team"

from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.judges.base import BaseJudge, EvaluationVerdict
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.evaluation.rubric import Rubric, RubricLoader

__all__ = [
    "EvaluationPipeline",
    "BaseJudge",
    "EvaluationVerdict",
    "CorrectnessJudge",
    "ReasoningJudge",
    "Rubric",
    "RubricLoader",
    "__version__",
]
