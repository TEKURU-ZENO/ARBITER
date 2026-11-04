"""Rubric Weight Auto-Tuning and Calibration Engine.

Optimizes criterion weights against empirical gold labels or human preferences
using constrained convex optimization.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import minimize

from arbiter.evaluation.rubric import Rubric, RubricCriterion
from arbiter.metrics.cohen import compute_cohen_kappa

logger = logging.getLogger("arbiter.discovery.tuner")


class TuningObservation(BaseModel):
    """A single evaluation record with component criteria scores and gold target score."""
    sample_id: Optional[str] = None
    criteria_scores: Dict[str, float]  # criterion_name -> score [0.0 - 100.0]
    ground_truth_score: float  # [0.0 - 100.0]


class RubricTuningResult(BaseModel):
    rubric_id: str
    original_weights: Dict[str, float]
    optimized_weights: Dict[str, float]
    mse_before: float
    mse_after: float
    correlation_before: float
    correlation_after: float
    pruned_criteria: List[str] = Field(default_factory=list)
    tuned_rubric: Rubric


class RubricAutoTuner:
    """Optimizes rubric criteria weights to maximize alignment with human/gold ratings."""

    def __init__(self, min_weight_threshold: float = 0.05):
        self.min_weight_threshold = min_weight_threshold

    def tune_weights(
        self,
        rubric: Rubric,
        observations: List[TuningObservation],
        prune_uninformative: bool = True,
    ) -> RubricTuningResult:
        """Fit optimal criteria weights via constrained convex least-squares."""
        if not observations:
            raise ValueError("Tuning requires at least one observation.")

        criterion_names = [c.name for c in rubric.criteria]
        K = len(criterion_names)
        if K == 0:
            raise ValueError("Rubric has no criteria to optimize.")

        orig_w = {c.name: c.weight for c in rubric.criteria}
        w0 = np.array([orig_w[name] for name in criterion_names], dtype=float)

        # Build design matrix C of shape (N, K) and target vector y of shape (N,)
        N = len(observations)
        C_matrix = np.zeros((N, K), dtype=float)
        y_vec = np.zeros(N, dtype=float)

        for i, obs in enumerate(observations):
            y_vec[i] = obs.ground_truth_score
            for j, name in enumerate(criterion_names):
                C_matrix[i, j] = obs.criteria_scores.get(name, 50.0)

        # Objective function: MSE = || C * w - y ||^2 / N
        def objective(w: np.ndarray) -> float:
            pred = C_matrix @ w
            return float(np.mean((pred - y_vec) ** 2))

        # Constraints: sum(w) == 1.0, w >= 0.0
        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0) for _ in range(K)]

        res = minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"disp": False, "ftol": 1e-8},
        )

        w_opt = res.x if res.success else w0

        # Diagnostics before and after
        pred_before = C_matrix @ w0
        pred_after = C_matrix @ w_opt

        mse_before = float(np.mean((pred_before - y_vec) ** 2))
        mse_after = float(np.mean((pred_after - y_vec) ** 2))

        corr_before = float(np.corrcoef(pred_before, y_vec)[0, 1]) if np.std(pred_before) > 1e-6 and np.std(y_vec) > 1e-6 else 0.0
        corr_after = float(np.corrcoef(pred_after, y_vec)[0, 1]) if np.std(pred_after) > 1e-6 and np.std(y_vec) > 1e-6 else 0.0

        # Pruning redundant criteria
        pruned_names: List[str] = []
        final_names: List[str] = []
        final_weights: List[float] = []

        for name, w_val in zip(criterion_names, w_opt):
            if prune_uninformative and w_val < self.min_weight_threshold and K > 1:
                pruned_names.append(name)
            else:
                final_names.append(name)
                final_weights.append(float(w_val))

        # If all were pruned (edge case), keep the top one
        if not final_names:
            best_idx = int(np.argmax(w_opt))
            final_names.append(criterion_names[best_idx])
            final_weights.append(1.0)

        # Renormalize final weights so they sum strictly to 1.0
        weight_sum = sum(final_weights)
        norm_weights = [round(w / weight_sum, 2) for w in final_weights]
        diff = round(1.0 - sum(norm_weights), 2)
        norm_weights[0] = round(norm_weights[0] + diff, 2)

        opt_w_dict = {name: norm_weights[i] for i, name in enumerate(final_names)}

        # Build tuned rubric
        new_criteria = []
        for name in final_names:
            # find original description
            orig_c = next(c for c in rubric.criteria if c.name == name)
            new_criteria.append(
                RubricCriterion(
                    name=name,
                    weight=opt_w_dict[name],
                    description=orig_c.description,
                )
            )

        tuned_rubric = Rubric(
            id=f"{rubric.id}_tuned",
            name=f"{rubric.name} (Tuned)",
            description=f"{rubric.description} [Optimized on {N} empirical observations]",
            scale=rubric.scale,
            criteria=new_criteria,
            version=rubric.version,
        )

        return RubricTuningResult(
            rubric_id=rubric.id,
            original_weights={c.name: c.weight for c in rubric.criteria},
            optimized_weights=opt_w_dict,
            mse_before=round(mse_before, 4),
            mse_after=round(mse_after, 4),
            correlation_before=round(corr_before, 4) if not np.isnan(corr_before) else 0.0,
            correlation_after=round(corr_after, 4) if not np.isnan(corr_after) else 0.0,
            pruned_criteria=pruned_names,
            tuned_rubric=tuned_rubric,
        )
