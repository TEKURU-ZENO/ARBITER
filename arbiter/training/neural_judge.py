"""PyTorch Neural Judge architecture with calibrated uncertainty estimation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibratedScoringHead(nn.Module):
    """Deep residual regression head outputting expected score and aleatoric log-variance."""

    def __init__(self, input_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Dual outputs: mean score [0, 100] and aleatoric log-variance
        self.score_head = nn.Linear(hidden_dim, 1)
        self.var_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = self.dropout(h)
        h = h + F.gelu(self.ln2(self.fc2(h)))
        
        # Sigmoid scaled to [0, 100]
        score = torch.sigmoid(self.score_head(h)) * 100.0
        log_var = self.var_head(h)
        return score.squeeze(-1), log_var.squeeze(-1)


class NeuralJudgeModel(nn.Module):
    """End-to-end Neural Judge incorporating text embeddings and calibrated regression."""

    def __init__(
        self,
        embedding_dim: int = 384,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        backbone_name: Optional[str] = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        # Concatenated features: prompt_emb, response_emb, diff_emb, prod_emb = 4 * embedding_dim
        input_feature_dim = embedding_dim * 4
        self.head = CalibratedScoringHead(input_dim=input_feature_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.backbone_name = backbone_name
        self._embedder = None

    def get_feature_vector(self, prompt_emb: torch.Tensor, resp_emb: torch.Tensor) -> torch.Tensor:
        """Construct rich interaction representations: [u, v, |u - v|, u * v]."""
        diff = torch.abs(prompt_emb - resp_emb)
        prod = prompt_emb * resp_emb
        return torch.cat([prompt_emb, resp_emb, diff, prod], dim=-1)

    def forward(self, prompt_emb: torch.Tensor, resp_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.get_feature_vector(prompt_emb, resp_emb)
        return self.head(features)

    def predict_score(
        self, prompt_emb: torch.Tensor, resp_emb: torch.Tensor
    ) -> Tuple[float, float]:
        """Predict calibrated score and standard error for a single sample."""
        self.eval()
        with torch.no_grad():
            if prompt_emb.dim() == 1:
                prompt_emb = prompt_emb.unsqueeze(0)
            if resp_emb.dim() == 1:
                resp_emb = resp_emb.unsqueeze(0)
            score, log_var = self.forward(prompt_emb, resp_emb)
            std = torch.exp(0.5 * log_var).item()
            return float(score.item()), float(std)

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        """Save model weights and metadata."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "embedding_dim": self.embedding_dim,
                "backbone_name": self.backbone_name,
                "state_dict": self.state_dict(),
            },
            str(file_path),
        )

    @classmethod
    def load_checkpoint(cls, path: Union[str, Path], device: str = "cpu") -> NeuralJudgeModel:
        """Load model from saved checkpoint."""
        file_path = Path(path)
        checkpoint = torch.load(str(file_path), map_location=device, weights_only=False)
        model = cls(
            embedding_dim=checkpoint.get("embedding_dim", 384),
            backbone_name=checkpoint.get("backbone_name", "sentence-transformers/all-MiniLM-L6-v2"),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        return model
