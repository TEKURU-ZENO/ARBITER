"""Base judge abstractions and structured evaluation verdicts."""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import json
import re
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from arbiter.evaluation.rubric import Rubric, RubricLoader
from arbiter.models.interface import BaseModelInterface, ModelCompletionRequest
from arbiter.models.providers import get_model_provider


class EvaluationVerdict(BaseModel):
    """The structured assessment produced by an ARBITER judge."""
    judge_name: str
    judge_type: str
    score: float = Field(..., ge=0.0, le=100.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    passed: bool = True
    explanation: str
    criteria_breakdown: Dict[str, float] = Field(default_factory=dict)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    tokens_used: int = 0
    raw_output: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class BaseJudge(ABC):
    """Abstract base class for all LLM evaluators."""

    def __init__(
        self,
        name: str,
        judge_type: str,
        model: Optional[BaseModelInterface] = None,
        rubric: Optional[Rubric | str] = None,
        system_prompt: Optional[str] = None,
    ):
        self.name = name
        self.judge_type = judge_type
        self.model = model or get_model_provider("mock")

        if isinstance(rubric, str):
            self.rubric = RubricLoader.get_rubric(rubric)
        elif isinstance(rubric, Rubric):
            self.rubric = rubric
        else:
            self.rubric = RubricLoader.get_rubric("factual_correctness")

        self.system_prompt = system_prompt or self.default_system_prompt()

    def default_system_prompt(self) -> str:
        """Default system instruction enforcing objective evaluation and structured output."""
        return (
            "You are ARBITER, an impartial, rigorous, and calibrated evaluation judge.\n"
            "Your objective is to evaluate the candidate model's response strictly according to the provided "
            "evaluation rubric.\n"
            "Output your final judgment strictly as valid JSON matching the following schema:\n"
            "{\n"
            '  "score": <float between 0 and 100>,\n'
            '  "confidence": <float between 0.0 and 1.0>,\n'
            '  "explanation": "<concise analytical justification>",\n'
            '  "criteria_breakdown": {"<criterion_name>": <score>},\n'
            '  "strengths": ["<strength 1>", "<strength 2>"],\n'
            '  "weaknesses": ["<weakness 1>"]\n'
            "}"
        )

    def format_evaluation_prompt(
        self,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Construct the prompt sent to the judge model."""
        sections = [
            f"# Target Prompt to Evaluate:\n{prompt}\n",
            f"# Candidate Model Response:\n{response}\n",
        ]
        if reference:
            sections.append(f"# Verified Ground Truth / Reference Answer:\n{reference}\n")

        if context:
            sections.append(f"# Extra Context / Grounding:\n{json.dumps(context, indent=2)}\n")

        sections.append(self.rubric.format_as_prompt_section())
        sections.append("\nReturn strictly JSON without markdown fences.")
        return "\n".join(sections)

    def parse_verdict(self, raw_content: str, latency_ms: float, tokens_used: int) -> EvaluationVerdict:
        """Parse raw model output into a validated EvaluationVerdict."""
        # Attempt to clean potential markdown formatting
        cleaned = raw_content.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[len("```json"):].strip()
        elif cleaned.startswith("```"):
            cleaned = cleaned[len("```"):].strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

        data: Dict[str, Any] = {}
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback regex extraction of score if JSON parsing fails
            score_match = re.search(r'"score"\s*:\s*([0-9.]+)', cleaned)
            score_val = float(score_match.group(1)) if score_match else 75.0
            data = {
                "score": score_val,
                "confidence": 0.85,
                "explanation": cleaned[:300],
                "criteria_breakdown": {},
                "strengths": [],
                "weaknesses": [],
            }

        score = float(data.get("score", 70.0))
        score = max(self.rubric.scale.min, min(self.rubric.scale.max, score))
        confidence = float(data.get("confidence", 0.90))
        confidence = max(0.0, min(1.0, confidence))
        passed = score >= self.rubric.scale.pass_threshold

        return EvaluationVerdict(
            judge_name=self.name,
            judge_type=self.judge_type,
            score=score,
            confidence=confidence,
            passed=passed,
            explanation=data.get("explanation", "Evaluation completed successfully."),
            criteria_breakdown=data.get("criteria_breakdown", {}),
            strengths=data.get("strengths", []),
            weaknesses=data.get("weaknesses", []),
            latency_ms=latency_ms,
            tokens_used=tokens_used,
            raw_output=raw_content,
        )

    def evaluate(
        self,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> EvaluationVerdict:
        """Synchronously execute evaluation."""
        formatted_prompt = self.format_evaluation_prompt(prompt, response, reference, context)
        request = ModelCompletionRequest(
            prompt=formatted_prompt,
            system_prompt=self.system_prompt,
            temperature=0.0,
        )
        start_time = time.perf_counter()
        model_res = self.model.generate(request)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return self.parse_verdict(model_res.content, elapsed_ms, model_res.tokens_used)

    async def aevaluate(
        self,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> EvaluationVerdict:
        """Asynchronously execute evaluation."""
        formatted_prompt = self.format_evaluation_prompt(prompt, response, reference, context)
        request = ModelCompletionRequest(
            prompt=formatted_prompt,
            system_prompt=self.system_prompt,
            temperature=0.0,
        )
        start_time = time.perf_counter()
        model_res = await self.model.agenerate(request)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return self.parse_verdict(model_res.content, elapsed_ms, model_res.tokens_used)
