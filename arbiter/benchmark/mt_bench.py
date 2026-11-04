"""MT-Bench Multi-Turn Conversation Benchmark Evaluator."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel

from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.judges.base import BaseJudge
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.models.mock import MockModelInterface

logger = logging.getLogger("arbiter.benchmark.mt_bench")


class MTBenchTurnResult(BaseModel):
    turn_index: int
    prompt: str
    response: str
    score: float  # [1.0 - 10.0]
    explanation: str


class MTBenchItemResult(BaseModel):
    question_id: int
    category: str
    turn_1_score: float
    turn_2_score: float
    mean_score: float
    turns: List[MTBenchTurnResult]


class MTBenchReport(BaseModel):
    benchmark_name: str = "mt_bench"
    target_model: str
    sample_count: int
    overall_mean_score: float  # [1.0 - 10.0]
    turn_1_average: float
    turn_2_average: float
    category_averages: Dict[str, float]
    item_results: List[MTBenchItemResult]


class MTBenchEvaluator:
    """Evaluates multi-turn conversational capabilities on MT-Bench benchmark."""

    def __init__(self, judge: Optional[BaseJudge] = None):
        self.judge = judge or CorrectnessJudge()
        self.pipeline = EvaluationPipeline(judge=self.judge)
        self.target_model_sim = MockModelInterface(name="candidate-model")

    def evaluate_turn(self, prompt: str, response: Optional[str] = None) -> MTBenchTurnResult:
        """Evaluate a single turn, generating candidate response if not provided."""
        if not response:
            comp = self.target_model_sim.generate_text(f"Answer the prompt comprehensively:\n{prompt}")
            resp_text = comp
        else:
            resp_text = response

        verdict = self.pipeline.evaluate(prompt=prompt, response=resp_text)
        # Convert 100-point scale to MT-Bench standard 1-10 scale
        mt_score = round(max(1.0, min(10.0, verdict.score / 10.0)), 2)

        return MTBenchTurnResult(
            turn_index=1,
            prompt=prompt,
            response=resp_text,
            score=mt_score,
            explanation=verdict.explanation,
        )

    def evaluate_item(self, item: Dict[str, Any]) -> MTBenchItemResult:
        """Evaluate both turns of an MT-Bench question item."""
        q_id = int(item.get("question_id", 0))
        cat = item.get("category", "general")
        turns_prompts = item.get("turns", [])

        turn_results: List[MTBenchTurnResult] = []
        conversation_history = ""

        for idx, t_prompt in enumerate(turns_prompts, start=1):
            full_prompt = f"{conversation_history}\nUser: {t_prompt}".strip()
            # Generate or evaluate response
            resp_comp = self.target_model_sim.generate_text(full_prompt)
            verdict = self.pipeline.evaluate(prompt=t_prompt, response=resp_comp)
            score = round(max(1.0, min(10.0, verdict.score / 10.0)), 2)

            turn_res = MTBenchTurnResult(
                turn_index=idx,
                prompt=t_prompt,
                response=resp_comp,
                score=score,
                explanation=verdict.explanation,
            )
            turn_results.append(turn_res)
            conversation_history += f"\nUser: {t_prompt}\nAssistant: {resp_comp}"

        t1_score = turn_results[0].score if len(turn_results) > 0 else 0.0
        t2_score = turn_results[1].score if len(turn_results) > 1 else t1_score
        mean_sc = round((t1_score + t2_score) / 2.0, 2)

        return MTBenchItemResult(
            question_id=q_id,
            category=cat,
            turn_1_score=t1_score,
            turn_2_score=t2_score,
            mean_score=mean_sc,
            turns=turn_results,
        )

    def evaluate_suite(
        self, items: List[Dict[str, Any]], target_model_name: str = "generic-llm"
    ) -> MTBenchReport:
        """Execute full MT-Bench evaluation suite and compute category breakdown."""
        item_results = [self.evaluate_item(it) for it in items]

        if not item_results:
            return MTBenchReport(
                target_model=target_model_name,
                sample_count=0,
                overall_mean_score=0.0,
                turn_1_average=0.0,
                turn_2_average=0.0,
                category_averages={},
                item_results=[],
            )

        t1_scores = [r.turn_1_score for r in item_results]
        t2_scores = [r.turn_2_score for r in item_results]
        all_means = [r.mean_score for r in item_results]

        # Category breakdowns
        cats: Dict[str, List[float]] = {}
        for r in item_results:
            if r.category not in cats:
                cats[r.category] = []
            cats[r.category].append(r.mean_score)

        cat_avgs = {c: round(float(np.mean(scs)), 2) for c, scs in cats.items()}

        return MTBenchReport(
            target_model=target_model_name,
            sample_count=len(item_results),
            overall_mean_score=round(float(np.mean(all_means)), 2),
            turn_1_average=round(float(np.mean(t1_scores)), 2),
            turn_2_average=round(float(np.mean(t2_scores)), 2),
            category_averages=cat_avgs,
            item_results=item_results,
        )
