"""Benchmark Runner coordinating standardized suite executions."""

from __future__ import annotations

import csv
import datetime
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field

from arbiter.benchmark.datasets import DatasetLoader, DatasetMeta
from arbiter.benchmark.gsm8k import GSM8KEvaluator, GSM8KReport
from arbiter.benchmark.humaneval import HumanEvalEvaluator, HumanEvalReport
from arbiter.benchmark.mt_bench import MTBenchEvaluator, MTBenchReport
from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge

logger = logging.getLogger("arbiter.benchmark.runner")


class BenchmarkRunReport(BaseModel):
    benchmark_id: str
    dataset: str
    target_model: str
    status: str = "completed"
    samples_evaluated: int
    primary_metric: str
    primary_score: float
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def to_markdown(self) -> str:
        """Render markdown summary report."""
        md = [
            f"# Benchmark Report: {self.dataset.upper()}",
            f"- **Benchmark ID**: `{self.benchmark_id}`",
            f"- **Target Model**: `{self.target_model}`",
            f"- **Evaluated Samples**: {self.samples_evaluated}",
            f"- **Primary Metric ({self.primary_metric})**: **{self.primary_score}**",
            f"- **Timestamp**: {self.timestamp}",
            "",
            "## Summary Details",
            "```json",
            json.dumps(self.details, indent=2),
            "```",
        ]
        return "\n".join(md)

    def save(self, filepath: str | Path) -> None:
        """Save report to disk in json format."""
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2)


class BenchmarkRunner:
    """Coordinates execution of standardized benchmarks (MT-Bench, HumanEval, GSM8K, Custom)."""

    def __init__(self, dataset_loader: Optional[DatasetLoader] = None):
        self.dataset_loader = dataset_loader or DatasetLoader()

    def run_benchmark(
        self,
        dataset_name: str,
        target_model_name: str = "evaluated-llm",
        max_samples: Optional[int] = None,
        judges: Optional[List[str]] = None,
        completions_or_responses: Optional[Dict[str, str]] = None,
    ) -> BenchmarkRunReport:
        """Execute benchmark on specified dataset and return unified run report."""
        run_id = f"bench-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d%H%M%S')}-{dataset_name}"
        records = self.dataset_loader.load_dataset(dataset_name, limit=max_samples)

        if not records:
            raise ValueError(f"No records found for dataset '{dataset_name}'.")

        logger.info("Executing benchmark '%s' on %d items for '%s'", dataset_name, len(records), target_model_name)

        if dataset_name.lower() == "mt_bench":
            evaluator = MTBenchEvaluator()
            report: MTBenchReport = evaluator.evaluate_suite(records, target_model_name=target_model_name)
            return BenchmarkRunReport(
                benchmark_id=run_id,
                dataset="mt_bench",
                target_model=target_model_name,
                samples_evaluated=report.sample_count,
                primary_metric="overall_mean_score_10",
                primary_score=report.overall_mean_score,
                details={
                    "turn_1_average": report.turn_1_average,
                    "turn_2_average": report.turn_2_average,
                    "category_averages": report.category_averages,
                },
            )

        elif dataset_name.lower() == "humaneval":
            evaluator = HumanEvalEvaluator()
            h_report: HumanEvalReport = evaluator.evaluate_suite(
                records,
                completions=completions_or_responses,
                target_model_name=target_model_name,
            )
            return BenchmarkRunReport(
                benchmark_id=run_id,
                dataset="humaneval",
                target_model=target_model_name,
                samples_evaluated=h_report.sample_count,
                primary_metric="pass@1",
                primary_score=h_report.pass_at_1,
                details={
                    "passed_count": h_report.passed_count,
                    "pass_at_1_percent": h_report.pass_at_1_percent,
                },
            )

        elif dataset_name.lower() == "gsm8k":
            g_evaluator = GSM8KEvaluator()
            g_report: GSM8KReport = g_evaluator.evaluate_suite(
                records,
                responses=completions_or_responses,
                target_model_name=target_model_name,
            )
            return BenchmarkRunReport(
                benchmark_id=run_id,
                dataset="gsm8k",
                target_model=target_model_name,
                samples_evaluated=g_report.sample_count,
                primary_metric="exact_match_accuracy",
                primary_score=g_report.accuracy,
                details={
                    "correct_count": g_report.correct_count,
                    "accuracy_percent": g_report.accuracy_percent,
                },
            )

        else:
            # General / Custom evaluation using ARBITER EvaluationPipeline
            pipeline = EvaluationPipeline(judge=CorrectnessJudge())
            scores: List[float] = []
            confidences: List[float] = []

            for row in records:
                prompt = row.get("prompt", row.get("question", str(row)))
                response = row.get("response", row.get("completion", "Sample response"))
                reference = row.get("reference", row.get("ground_truth"))

                verdict = pipeline.evaluate(prompt=prompt, response=response, reference=reference)
                scores.append(verdict.score)
                confidences.append(verdict.confidence)

            mean_score = round(float(np.mean(scores)), 2) if scores else 0.0
            mean_conf = round(float(np.mean(confidences)), 2) if confidences else 0.0

            return BenchmarkRunReport(
                benchmark_id=run_id,
                dataset=dataset_name,
                target_model=target_model_name,
                samples_evaluated=len(scores),
                primary_metric="mean_score_100",
                primary_score=mean_score,
                details={
                    "mean_score": mean_score,
                    "mean_confidence": mean_conf,
                    "score_std": round(float(np.std(scores)), 2) if scores else 0.0,
                },
            )
