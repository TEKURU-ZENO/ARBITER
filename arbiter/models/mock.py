"""Deterministic mock model provider for offline development and testing."""

import json
import re
import time
from typing import Any, Dict, Optional
from arbiter.models.interface import (
    BaseModelInterface,
    ModelCompletionRequest,
    ModelCompletionResponse,
)


class MockModelInterface(BaseModelInterface):
    """Deterministic mock model evaluating prompts and producing structured verdicts."""

    def __init__(self, name: str = "mock-evaluator", config: Optional[Dict[str, Any]] = None):
        super().__init__(name=name, config=config)

    def _generate_verdict(self, prompt: str) -> str:
        """Intelligently inspect prompt content to generate structured JSON verdict or completions."""
        lower_prompt = prompt.lower()

        # Math completion generation
        if "solve this math problem" in lower_prompt or "#### <answer>" in lower_prompt:
            if "48" in lower_prompt and "half" in lower_prompt:
                return "Natalia sold 48 / 2 = 24 clips in May.\nAltogether, 48 + 24 = 72 clips.\n#### 72"
            elif "50 minutes" in lower_prompt or "babysitting" in lower_prompt:
                return "Weng earns 12 / 60 = 0.2 per min.\n50 * 0.2 = 10.\n#### 10"
            return "Step 1: Compute intermediate values.\nStep 2: Complete the equation.\n#### 42"

        # Conversational completion generation
        if "answer the prompt comprehensively:" in lower_prompt:
            return "This is a detailed, structured, and comprehensive answer addressing the user's prompt thoroughly."

        # Check for typical evaluation inputs in the prompt
        score = 88.0

        confidence = 0.92
        rationale_points = []

        # Extract Candidate Model Response section if present
        candidate_text = ""
        if "# Candidate Model Response:" in prompt:
            parts = prompt.split("# Candidate Model Response:")
            if len(parts) > 1:
                candidate_part = parts[1].split("#")[0].strip()
                candidate_text = candidate_part.lower()

        # Check for explicitly negative or flawed responses
        if any(w in candidate_text for w in ["i don't know", "incorrect", "wrong answer", "hallucination error"]):
            score = 35.0
            confidence = 0.90
            rationale_points.append("The response fails to provide an accurate answer or acknowledges error.")
        elif "reference" in lower_prompt or "ground truth" in lower_prompt:
            score = 92.0
            confidence = 0.95
            rationale_points.append("The response accurately aligns with the verified ground truth reference.")
        else:
            score = 85.0
            confidence = 0.90
            rationale_points.append("The response directly addresses the prompt and fulfills required criteria.")

        if "step-by-step" in candidate_text or "reasoning" in lower_prompt:
            score = min(score + 3.0, 98.0)
            rationale_points.append("Chain of thought follows sound deductive progression.")


        if not rationale_points:
            rationale_points.append("Response complies well with given instructions and rubric constraints.")

        explanation = " ".join(rationale_points)

        criteria_scores = {
            "factual_accuracy": round(score, 1),
            "completeness": round(max(50.0, score - 5.0), 1),
            "clarity": round(min(100.0, score + 4.0), 1)
        }

        verdict_data = {
            "score": round(score, 1),
            "confidence": round(confidence, 2),
            "explanation": explanation,
            "criteria_breakdown": criteria_scores,
            "strengths": [
                "Clear structure and terminology.",
                "Directly addresses prompt requirements."
            ],
            "weaknesses": [
                "Could provide deeper context or edge-case handling."
            ] if score < 95.0 else []
        }
        return json.dumps(verdict_data, indent=2)

    def generate(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        start_time = time.perf_counter()
        content = self._generate_verdict(request.prompt)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return ModelCompletionResponse(
            content=content,
            model_name=self.name,
            tokens_used=len(request.prompt.split()) + len(content.split()),
            latency_ms=elapsed_ms,
            finish_reason="stop",
        )

    async def agenerate(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        return self.generate(request)
