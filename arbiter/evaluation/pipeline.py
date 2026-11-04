"""Core evaluation pipeline orchestrating Prompt -> Answer -> Judge -> Score -> Explanation."""

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from arbiter.evaluation.report import EvaluationReport
from arbiter.evaluation.rubric import Rubric, RubricLoader
from arbiter.judges.base import BaseJudge, EvaluationVerdict
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.utils.logging import get_logger

logger = get_logger("arbiter.pipeline")


class EvaluationPipeline:
    """End-to-end evaluation pipeline coordinating inputs, judges, and reports."""

    def __init__(
        self,
        judge: Optional[BaseJudge] = None,
        rubric: Optional[Rubric | str] = None,
        name: str = "default-pipeline",
    ):
        self.name = name
        if rubric:
            rubric_obj = rubric if isinstance(rubric, Rubric) else RubricLoader.get_rubric(rubric)
        else:
            rubric_obj = None

        self.judge = judge or CorrectnessJudge(rubric=rubric_obj)

    def evaluate(
        self,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> EvaluationVerdict:
        """Run single evaluation through the pipeline."""
        logger.info(f"Executing evaluation using judge: [bold cyan]{self.judge.name}[/bold cyan]")
        verdict = self.judge.evaluate(
            prompt=prompt,
            response=response,
            reference=reference,
            context=context,
        )
        logger.info(
            f"Evaluation complete. Score: [bold green]{verdict.score:.1f}[/bold green] "
            f"(Passed: {verdict.passed})"
        )
        return verdict

    async def aevaluate(
        self,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> EvaluationVerdict:
        """Asynchronously run single evaluation."""
        return await self.judge.aevaluate(
            prompt=prompt,
            response=response,
            reference=reference,
            context=context,
        )

    def evaluate_batch(
        self,
        items: List[Dict[str, Any]],
        title: str = "ARBITER Batch Evaluation Report",
    ) -> EvaluationReport:
        """Synchronously evaluate a list of items and return a structured report."""
        verdicts: List[EvaluationVerdict] = []
        for item in items:
            v = self.evaluate(
                prompt=item["prompt"],
                response=item["response"],
                reference=item.get("reference"),
                context=item.get("context"),
            )
            verdicts.append(v)

        return self._compile_report(verdicts, title=title)

    async def aevaluate_batch(
        self,
        items: List[Dict[str, Any]],
        title: str = "ARBITER Batch Evaluation Report",
        concurrency: int = 4,
    ) -> EvaluationReport:
        """Asynchronously evaluate batch items with concurrency control."""
        semaphore = asyncio.Semaphore(concurrency)

        async def _run_item(item: Dict[str, Any]) -> EvaluationVerdict:
            async with semaphore:
                return await self.aevaluate(
                    prompt=item["prompt"],
                    response=item["response"],
                    reference=item.get("reference"),
                    context=item.get("context"),
                )

        tasks = [_run_item(it) for it in items]
        verdicts = await asyncio.gather(*tasks)
        return self._compile_report(list(verdicts), title=title)

    def _compile_report(self, verdicts: List[EvaluationVerdict], title: str) -> EvaluationReport:
        """Aggregate verdicts into an EvaluationReport."""
        if not verdicts:
            return EvaluationReport(
                title=title,
                timestamp=datetime.now(timezone.utc).isoformat(),
                total_evaluations=0,
                mean_score=0.0,
                mean_confidence=0.0,
                pass_rate=0.0,
                verdicts=[],
            )

        mean_score = sum(v.score for v in verdicts) / len(verdicts)
        mean_conf = sum(v.confidence for v in verdicts) / len(verdicts)
        pass_count = sum(1 for v in verdicts if v.passed)
        pass_rate = pass_count / len(verdicts)

        return EvaluationReport(
            title=title,
            timestamp=datetime.now(timezone.utc).isoformat(),
            total_evaluations=len(verdicts),
            mean_score=round(mean_score, 2),
            mean_confidence=round(mean_conf, 3),
            pass_rate=round(pass_rate, 3),
            verdicts=verdicts,
            metadata={"judge": self.judge.name, "judge_type": self.judge.judge_type},
        )
