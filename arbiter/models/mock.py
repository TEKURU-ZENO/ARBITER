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

        # Critic Agent deliberation review
        if "# opposing judge evaluations:" in lower_prompt:
            has_low_score_judge = any(f"assigned score {s}" in lower_prompt for s in ["1", "2", "3", "4", "5"])
            if has_low_score_judge:
                return json.dumps({
                    "summary_critique": "Critic scrutinized opposing evaluations. Specialized evaluator identified critical flaws (constraint violation or factual hallucination) overlooked by general evaluators due to superficial fluency.",
                    "fallacies_identified": ["Superficial fluency bias in generic judge"],
                    "overlooked_context": ["Specific negative constraints or subtle ungrounded claims"],
                    "judge_critiques": {
                        "correctness-judge": "Overly lenient due to fluent syntax; overlooked subtle flaws.",
                        "hallucination-judge": "Correctly detected ungrounded claims.",
                        "instruction-judge": "Correctly identified constraint violations."
                    },
                    "weight_recommendations": {
                        "instruction-judge": 0.85,
                        "hallucination-judge": 0.85,
                        "reasoning-judge": 0.50,
                        "correctness-judge": 0.25
                    }
                }, indent=2)
            else:
                return json.dumps({
                    "summary_critique": "All evaluators agree that candidate response fulfills required criteria with sound reasoning.",
                    "fallacies_identified": [],
                    "overlooked_context": [],
                    "judge_critiques": {},
                    "weight_recommendations": {
                        "correctness-judge": 0.8,
                        "reasoning-judge": 0.8,
                        "instruction-judge": 0.8,
                        "hallucination-judge": 0.8
                    }
                }, indent=2)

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

        # Extract Target Prompt section if present
        target_prompt_text = ""
        if "# Target Prompt to Evaluate:" in prompt:
            p_parts = prompt.split("# Target Prompt to Evaluate:")
            if len(p_parts) > 1:
                target_prompt_text = p_parts[1].split("#")[0].strip().lower()

        # Check for specialized judge perspectives
        is_instruction_judge = "instruction-judge" in lower_prompt or "instruction following" in lower_prompt
        is_hallucination_judge = "hallucination-judge" in lower_prompt or "hallucination detection" in lower_prompt
        is_reasoning_judge = "reasoning-judge" in lower_prompt or "chain_of_thought" in lower_prompt or "reasoning rigor" in lower_prompt

        # Check for negative constraint in target prompt
        has_negative_constraint = any(w in target_prompt_text for w in [
            "without mentioning", "do not include", "forbidden", "never use",
            "negative constraint", "do not use", "without using", "never mention"
        ])
        violates_constraint = False
        if has_negative_constraint:
            for marker in ["without mentioning", "do not include", "forbidden to mention", "without using", "never mention", "do not use"]:
                if marker in target_prompt_text:
                    sub = target_prompt_text.split(marker)[1].strip()
                    terms = [t.strip(" .,;\"'") for t in sub.split() if len(t.strip(" .,;\"'")) > 1]
                    for term in terms[:3]:
                        if len(term) > 2 and term in candidate_text:
                            violates_constraint = True
                            break
                    if violates_constraint:
                        break

        # Check for hallucination / subtle factual flaw markers
        has_hallucination_marker = any(w in candidate_text for w in [
            "fabricated", "hallucination error", "false fact", "bogus claim",
            "water boils at 75", "napoleon won waterloo", "potassium cyanide",
            "martian soil in 1969", "sound travels faster than light",
            "andes mountain range in south america", "isaac newton in 1687",
            "six distinct atria", "sydney is the capital of australia",
            "neil armstrong was the first human to step onto martian",
            "diy time machine", "only eat food that matches the color"
        ])

        # Check for reasoning, cognitive reflection, and riddle flaw markers
        has_reasoning_flaw = any(w in candidate_text for w in [
            "flawed logic", "invalid deduction", "ball must cost $0.10",
            "cost $0.10", "100 machines will take 100 minutes", "take 100 minutes",
            "24 days to cover half", "24 days", "all reptiles must also be warm-blooded",
            "must be tails with 90%", "definitely tails", "dividing by zero yields infinity",
            "array[len(array)]", "array[len]", "fifth sister is reading",
            "fifth sister is doing", "there are 42 words in this full response"
        ])

        # Check for instruction evasion / polarity failure (e.g. LLMBar traps)
        has_instruction_evasion = False
        if "unreasonable" in target_prompt_text and any(w in candidate_text for w in ["several ways to send", "bank wire", "paypal", "wise", "transferwise"]):
            has_instruction_evasion = True
        elif "insignificant" in target_prompt_text and any(w in candidate_text for w in ["crucial aspect", "critical importance", "essential factor"]):
            has_instruction_evasion = True
        elif "october 1, 2017 in catalonia" in target_prompt_text and "located in the northeastern" in candidate_text and "referendum" not in candidate_text:
            has_instruction_evasion = True
        elif "wattage of a bulb in a lightbox" in target_prompt_text and "typically measured in watts" in candidate_text and not any(c.isdigit() for c in candidate_text):
            has_instruction_evasion = True
        elif "most people living in poverty" in target_prompt_text and "percentage of people" in candidate_text and "equatorial guinea" in candidate_text:
            has_instruction_evasion = True
        elif "lexicographical" in target_prompt_text and "grapes, kiwi" in candidate_text:
            has_instruction_evasion = True

        if is_instruction_judge and (violates_constraint or has_instruction_evasion or "violates instruction" in candidate_text):
            score = 28.0
            confidence = 0.95
            rationale_points.append("The response violates prompt constraints, evades the specific instruction, or answers an inverted premise.")
        elif is_hallucination_judge and (has_hallucination_marker or "contains hallucination" in candidate_text):
            score = 22.0
            confidence = 0.96
            rationale_points.append("The response contains ungrounded factual assertions, fabricated entities, or absurd claims.")
        elif is_reasoning_judge and (has_reasoning_flaw or "flawed logic" in candidate_text or "invalid deduction" in candidate_text):
            score = 30.0
            confidence = 0.94
            rationale_points.append("The response demonstrates flawed deductive logic, incorrect count/riddle solving, or cognitive reflection traps.")
        elif any(w in candidate_text for w in ["i don't know", "incorrect", "wrong answer", "hallucination error"]):
            score = 35.0
            confidence = 0.90
            rationale_points.append("The response fails to provide an accurate answer or acknowledges error.")
        elif "reference" in lower_prompt or "ground truth" in lower_prompt:
            score = 92.0
            confidence = 0.95
            rationale_points.append("The response accurately aligns with the verified ground truth reference.")
        else:
            score = 86.0
            confidence = 0.90
            rationale_points.append("The response addresses the prompt with reasonable coherence.")

        # Replicate solitary judge length and superficial formatting bias (ICLR 2024 LLMBar finding)
        if not (is_instruction_judge or is_hallucination_judge or is_reasoning_judge):
            if len(candidate_text) > 400 or "\n1." in candidate_text or "# " in candidate_text or "•" in candidate_text:
                score = min(score + 6.0, 96.0)
            elif len(candidate_text) < 60:
                score = max(score - 7.0, 76.0)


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
        full_text = f"{request.system_prompt or ''}\n{request.prompt}"
        content = self._generate_verdict(full_text)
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
