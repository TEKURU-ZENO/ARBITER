"""GSM8K Grade School Math Benchmark Evaluator."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel

from arbiter.models.mock import MockModelInterface

logger = logging.getLogger("arbiter.benchmark.gsm8k")


class GSM8KItemResult(BaseModel):
    question: str
    ground_truth_answer: str
    ground_truth_numeric: float
    generated_response: str
    predicted_numeric: Optional[float] = None
    is_correct: bool
    reasoning_steps_count: int


class GSM8KReport(BaseModel):
    benchmark_name: str = "gsm8k"
    target_model: str
    sample_count: int
    correct_count: int
    accuracy: float  # [0.0 - 1.0]
    accuracy_percent: float  # [0.0 - 100.0]
    item_results: List[GSM8KItemResult]


def extract_numeric_answer(text: str) -> Optional[float]:
    """Extract numeric answer from CoT completion using cascading heuristics."""
    if not text:
        return None

    # Heuristic 1: GSM8K official delimiter '#### <num>'
    m = re.search(r"####\s*([+\-]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return _clean_and_parse_number(m.group(1))

    # Heuristic 2: LaTeX boxed answer '\boxed{<num>}'
    m = re.search(r"\\boxed\{([+\-]?[\$]?[\d,]+(?:\.\d+)?)\}", text)
    if m:
        return _clean_and_parse_number(m.group(1))

    # Heuristic 3: Common phrases like 'The answer is: <num>'
    m = re.search(r"[Tt]he (?:final )?answer is[:\s]*([+\-]?[\$]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return _clean_and_parse_number(m.group(1))

    # Heuristic 4: Last number appearing in text
    numbers = re.findall(r"([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)", text)
    if numbers:
        return _clean_and_parse_number(numbers[-1])

    return None


def _clean_and_parse_number(num_str: str) -> Optional[float]:
    """Clean string representation of number and parse into float."""
    cleaned = num_str.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        val = float(cleaned)
        return val
    except ValueError:
        return None


class GSM8KEvaluator:
    """Evaluates mathematical chain-of-thought reasoning on GSM8K benchmark."""

    def __init__(self, target_model: Optional[Any] = None, tolerance: float = 1e-4):
        self.target_model = target_model or MockModelInterface(name="math-model")
        self.tolerance = tolerance

    def evaluate_item(
        self,
        item: Dict[str, Any],
        response: Optional[str] = None,
    ) -> GSM8KItemResult:
        """Evaluate a single GSM8K math problem."""
        question = item.get("question", "")
        ground_truth = item.get("answer", "")

        gt_num = extract_numeric_answer(ground_truth)
        if gt_num is None:
            # Fallback for plain numbers
            gt_num = 0.0

        if response is None:
            # In testing/simulated mode, check if ground truth is present or generate
            response = self.target_model.generate_text(
                f"Solve this math problem step by step and finish with #### <answer>:\n{question}"
            )

        pred_num = extract_numeric_answer(response)

        is_correct = False
        if pred_num is not None and gt_num is not None:
            is_correct = abs(pred_num - gt_num) <= self.tolerance

        # Count reasoning lines/steps
        steps = [line.strip() for line in response.strip().split("\n") if line.strip()]

        return GSM8KItemResult(
            question=question,
            ground_truth_answer=ground_truth,
            ground_truth_numeric=gt_num,
            generated_response=response,
            predicted_numeric=pred_num,
            is_correct=is_correct,
            reasoning_steps_count=len(steps),
        )

    def evaluate_suite(
        self,
        items: List[Dict[str, Any]],
        responses: Optional[Dict[str, str]] = None,
        target_model_name: str = "reasoning-llm",
    ) -> GSM8KReport:
        """Execute full GSM8K evaluation suite and compute exact match accuracy."""
        item_results: List[GSM8KItemResult] = []

        for idx, item in enumerate(items):
            q_text = item.get("question", "")
            resp = responses.get(q_text) or responses.get(str(idx)) if responses else None
            res = self.evaluate_item(item, response=resp)
            item_results.append(res)

        sample_count = len(item_results)
        correct_count = sum(1 for r in item_results if r.is_correct)
        acc = round(correct_count / sample_count, 4) if sample_count > 0 else 0.0

        return GSM8KReport(
            target_model=target_model_name,
            sample_count=sample_count,
            correct_count=correct_count,
            accuracy=acc,
            accuracy_percent=round(acc * 100.0, 2),
            item_results=item_results,
        )
