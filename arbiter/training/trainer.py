"""PyTorch Neural Judge Trainer on CUDA GPU with Heteroscedastic Calibration."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from arbiter.metrics.cohen import compute_cohen_kappa
from arbiter.training.dataset import EvaluationDataset, EvaluationSample
from arbiter.training.neural_judge import NeuralJudgeModel

logger = logging.getLogger("arbiter.training.trainer")


class TrainingConfig(BaseModel):
    """Hyperparameters for neural judge training."""
    epochs: int = 15
    batch_size: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "auto"  # 'auto', 'cuda', 'cpu'
    checkpoint_path: str = "checkpoints/neural_judge.pt"
    min_pass_score: float = 60.0
    backbone_name: str = "sentence-transformers/all-MiniLM-L6-v2"


class TrainingResult(BaseModel):
    """Summary of training metrics and evaluation."""
    epochs_trained: int
    final_train_loss: float
    final_mse: float
    final_mae: float
    final_cohen_kappa: float
    device_used: str
    training_time_seconds: float
    checkpoint_saved_to: str
    epoch_history: List[Dict[str, float]] = Field(default_factory=list)


def _load_embedder(backbone_name: str, device: str) -> Any:
    """Load cached SentenceTransformer embedder without network access."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    # Check local cache snapshot
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    sanitized = "models--" + backbone_name.replace("/", "--")
    model_dir = cache_root / sanitized / "snapshots"
    if model_dir.exists():
        snapshots = list(model_dir.glob("*"))
        if snapshots:
            return SentenceTransformer(str(snapshots[0]), device=device)

    # Fallback to direct name
    return SentenceTransformer(backbone_name, device=device)


class NeuralJudgeTrainer:
    """Trains a NeuralJudgeModel on evaluation samples."""

    def __init__(self, config: Optional[TrainingConfig] = None):
        self.config = config or TrainingConfig()

        # Resolve device
        if self.config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device

    def prepare_tensors(
        self, dataset: EvaluationDataset
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert text dataset into prompt embeddings, response embeddings, and gold targets."""
        logger.info(f"Encoding {len(dataset)} samples using {self.config.backbone_name} on {self.device}...")
        embedder = _load_embedder(self.config.backbone_name, self.device)

        prompts = [s.prompt for s in dataset.samples]
        responses = [s.response for s in dataset.samples]
        scores = [s.gold_score for s in dataset.samples]

        prompt_embeddings = embedder.encode(
            prompts, convert_to_tensor=True, device=self.device, show_progress_bar=False
        )
        response_embeddings = embedder.encode(
            responses, convert_to_tensor=True, device=self.device, show_progress_bar=False
        )
        target_scores = torch.tensor(scores, dtype=torch.float32, device=self.device)

        return prompt_embeddings, response_embeddings, target_scores

    def train(
        self,
        dataset: EvaluationDataset,
        val_dataset: Optional[EvaluationDataset] = None,
    ) -> Tuple[NeuralJudgeModel, TrainingResult]:
        """Execute full training loop on GPU."""
        start_time = time.perf_counter()
        N = len(dataset)
        if N == 0:
            raise ValueError("Training dataset cannot be empty.")

        prompt_emb, resp_emb, targets = self.prepare_tensors(dataset)
        embedding_dim = prompt_emb.shape[-1]

        model = NeuralJudgeModel(
            embedding_dim=embedding_dim,
            backbone_name=self.config.backbone_name,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        torch_dataset = TensorDataset(prompt_emb, resp_emb, targets)
        batch_size = min(self.config.batch_size, N)
        dataloader = DataLoader(torch_dataset, batch_size=batch_size, shuffle=True)

        history: List[Dict[str, float]] = []

        logger.info(f"Starting neural judge training for {self.config.epochs} epochs on {self.device}...")

        for epoch in range(1, self.config.epochs + 1):
            model.train()
            epoch_loss = 0.0

            for p_batch, r_batch, y_batch in dataloader:
                optimizer.zero_grad()
                pred_scores, log_vars = model(p_batch, r_batch)

                # Heteroscedastic Gaussian Negative Log-Likelihood Loss:
                # Loss = 0.5 * exp(-log_var) * (y - pred)^2 + 0.5 * log_var
                precision = torch.exp(-log_vars)
                diff_sq = (y_batch - pred_scores) ** 2
                loss = torch.mean(0.5 * precision * diff_sq + 0.5 * log_vars)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(y_batch)

            epoch_loss /= N

            # Validation metrics
            model.eval()
            with torch.no_grad():
                preds, _ = model(prompt_emb, resp_emb)
                preds_np = preds.cpu().numpy()
                targets_np = targets.cpu().numpy()

                mse = float(np.mean((preds_np - targets_np) ** 2))
                mae = float(np.mean(np.abs(preds_np - targets_np)))

                pred_labels = ["PASS" if p >= self.config.min_pass_score else "FAIL" for p in preds_np]
                gold_labels = ["PASS" if g >= self.config.min_pass_score else "FAIL" for g in targets_np]
                kappa = compute_cohen_kappa(pred_labels, gold_labels)

            history.append(
                {
                    "epoch": epoch,
                    "loss": round(epoch_loss, 4),
                    "mse": round(mse, 4),
                    "mae": round(mae, 4),
                    "kappa": round(kappa, 4),
                }
            )

        training_time = time.perf_counter() - start_time

        # Save checkpoint
        checkpoint_file = Path(self.config.checkpoint_path)
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        model.save_checkpoint(checkpoint_file)

        result = TrainingResult(
            epochs_trained=self.config.epochs,
            final_train_loss=history[-1]["loss"],
            final_mse=history[-1]["mse"],
            final_mae=history[-1]["mae"],
            final_cohen_kappa=history[-1]["kappa"],
            device_used=self.device,
            training_time_seconds=round(training_time, 2),
            checkpoint_saved_to=str(checkpoint_file),
            epoch_history=history,
        )

        return model, result
