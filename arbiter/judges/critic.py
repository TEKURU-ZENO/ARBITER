"""Critic Agent analyzing opposing judge rationales, identifying fallacies, and guiding consensus."""

import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from arbiter.judges.base import EvaluationVerdict
from arbiter.models.interface import BaseModelInterface, ModelCompletionRequest
from arbiter.models.providers import get_model_provider


class CriticReview(BaseModel):
    """The structured evaluation of judges' opposing rationales produced by the Critic Agent."""
    critic_name: str = "arbiter-critic"
    summary_critique: str
    fallacies_identified: List[str] = Field(default_factory=list)
    overlooked_context: List[str] = Field(default_factory=list)
    judge_critiques: Dict[str, str] = Field(default_factory=dict)
    weight_recommendations: Dict[str, float] = Field(default_factory=dict)


class CriticAgent:
    """Specialized Critic that scrutinizes peer rationales during deliberative debate."""

    def __init__(
        self,
        name: str = "arbiter-critic",
        model: Optional[BaseModelInterface] = None,
    ):
        self.name = name
        self.model = model or get_model_provider("mock")
        self.system_prompt = (
            "You are the ARBITER Lead Critic Agent.\n"
            "Your role is to rigorously evaluate the arguments and rationales provided by opposing evaluators.\n"
            "Examine whether judges have made ungrounded criticisms, committed logical fallacies, "
            "missed context in the candidate response, or applied overly lenient or harsh grading.\n"
            "Output strictly valid JSON matching this schema:\n"
            "{\n"
            '  "summary_critique": "<high-level summary of debate state>",\n'
            '  "fallacies_identified": ["<fallacy 1>", "<fallacy 2>"],\n'
            '  "overlooked_context": ["<context missed by judges>"],\n'
            '  "judge_critiques": {"<judge_name>": "<specific critique of argument>"},\n'
            '  "weight_recommendations": {"<judge_name>": <weight between 0.1 and 1.0>}\n'
            "}"
        )

    def critique_deliberation(
        self,
        prompt: str,
        response: str,
        verdicts: List[EvaluationVerdict],
        reference: Optional[str] = None,
    ) -> CriticReview:
        """Critique the arguments made by the panel of judges."""
        debate_transcript = []
        for v in verdicts:
            debate_transcript.append(
                f"- Judge '{v.judge_name}' ({v.judge_type}): Assigned Score {v.score:.1f}/100 "
                f"(Confidence: {v.confidence * 100:.0f}%)\n"
                f"  Rationale: {v.explanation}\n"
                f"  Strengths: {', '.join(v.strengths) if v.strengths else 'None'}\n"
                f"  Weaknesses: {', '.join(v.weaknesses) if v.weaknesses else 'None'}"
            )

        full_prompt = (
            f"# Target Prompt:\n{prompt}\n\n"
            f"# Candidate Response:\n{response}\n\n"
            f"# Verified Reference (if any):\n{reference or 'None'}\n\n"
            f"# Opposing Judge Evaluations:\n" + "\n\n".join(debate_transcript) + "\n\n"
            "Critique these arguments rigorously. Identify logical fallacies, unwarranted penalties, "
            "or overlooked nuances. Return strictly JSON."
        )

        res = self.model.generate(
            ModelCompletionRequest(
                prompt=full_prompt,
                system_prompt=self.system_prompt,
                temperature=0.0,
            )
        )

        return self._parse_review(res.content, verdicts)

    def _parse_review(self, raw_content: str, verdicts: List[EvaluationVerdict]) -> CriticReview:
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
            data = {
                "summary_critique": "Critic evaluated deliberative rationales across all panel judges.",
                "fallacies_identified": [],
                "overlooked_context": [],
                "judge_critiques": {},
                "weight_recommendations": {},
            }

        raw_weights = data.get("weight_recommendations", {})
        # Ensure only participating panel judges have valid positive weights
        final_weights = {}
        for v in verdicts:
            w_val = raw_weights.get(v.judge_name)
            if w_val is None or w_val <= 0.0:
                w_val = round(max(0.1, v.confidence), 2)
            final_weights[v.judge_name] = round(float(w_val), 2)

        return CriticReview(
            critic_name=self.name,
            summary_critique=data.get("summary_critique", "Arguments reviewed for logical consistency."),
            fallacies_identified=data.get("fallacies_identified", []),
            overlooked_context=data.get("overlooked_context", []),
            judge_critiques=data.get("judge_critiques", {}),
            weight_recommendations=final_weights,
        )

