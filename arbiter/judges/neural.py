"""Trained PyTorch Neural Judge implementation for ARBITER."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import torch

from arbiter.evaluation.rubric import Rubric
from arbiter.judges.base import BaseJudge, EvaluationVerdict
from arbiter.training.neural_judge import NeuralJudgeModel
from arbiter.training.trainer import _load_embedder


class NeuralJudge(BaseJudge):
    """Calibrated PyTorch Neural Judge evaluating responses via deep residual interaction heads."""

    def __init__(
        self,
        name: str = "neural-judge",
        checkpoint_path: Optional[Union[str, Path]] = "checkpoints/neural_judge.pt",
        neural_model: Optional[NeuralJudgeModel] = None,
        device: str = "auto",
        rubric: Optional[Union[Rubric, str]] = None,
        min_pass_score: float = 60.0,
    ):
        super().__init__(name=name, judge_type="neural", rubric=rubric)
        self.min_pass_score = min_pass_score

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if neural_model is not None:
            self.neural_model = neural_model.to(self.device)
        elif checkpoint_path and Path(checkpoint_path).exists():
            self.neural_model = NeuralJudgeModel.load_checkpoint(checkpoint_path, device=self.device)
        else:
            # Initialize fresh model if checkpoint not yet trained
            self.neural_model = NeuralJudgeModel(embedding_dim=384).to(self.device)

        self._embedder = None
        self.backbone_name = getattr(self.neural_model, "backbone_name", "sentence-transformers/all-MiniLM-L6-v2")

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = _load_embedder(self.backbone_name, self.device)
        return self._embedder

    def evaluate(
        self,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
        rubric: Optional[Rubric] = None,
        context: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> EvaluationVerdict:
        """Run real neural forward pass on prompt and candidate response."""
        start_time = time.perf_counter()
        embedder = self._get_embedder()

        # Encode prompt and response
        prompt_emb = embedder.encode(prompt, convert_to_tensor=True, device=self.device, show_progress_bar=False)
        resp_emb = embedder.encode(response, convert_to_tensor=True, device=self.device, show_progress_bar=False)

        score, std_dev = self.neural_model.predict_score(prompt_emb, resp_emb)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        # Calibration: higher uncertainty reduces confidence
        # std_dev is bounded typically [1.0, 30.0]
        confidence = max(0.1, min(0.99, round(1.0 - (std_dev / 40.0), 3)))
        passed = score >= self.min_pass_score

        explanation = (
            f"PyTorch Neural Judge evaluated response on {self.device.upper()}. "
            f"Predicted Score: {score:.1f}/100.0, Aleatoric Uncertainty (std): {std_dev:.2f}, "
            f"Calibrated Confidence: {confidence:.2f}."
        )

        return EvaluationVerdict(
            judge_name=self.name,
            judge_type=self.judge_type,
            score=round(score, 1),
            confidence=confidence,
            passed=passed,
            explanation=explanation,
            criteria_breakdown={"neural_alignment": round(score, 1)},
            strengths=["Neural latent feature alignment confirmed" if passed else "Cohesive syntax"],
            weaknesses=[] if passed else ["Latent deviation from expected task criteria"],
            latency_ms=round(latency_ms, 2),
            tokens_used=len(prompt.split()) + len(response.split()),
        )
