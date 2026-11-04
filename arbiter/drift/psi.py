"""Population Stability Index (PSI) calculation engine for distribution drift."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger("arbiter.drift.psi")


class BinContribution(BaseModel):
    bin_index: int
    lower_bound: float
    upper_bound: float
    baseline_count: int
    target_count: int
    baseline_prop: float
    target_prop: float
    psi_contribution: float


class PSIResult(BaseModel):
    psi_score: float
    severity: str  # 'LOW', 'WARNING', 'CRITICAL'
    is_drift_detected: bool
    num_bins: int
    baseline_size: int
    target_size: int
    bin_contributions: List[BinContribution] = Field(default_factory=list)
    interpretation: str


def compute_psi(
    baseline: Sequence[float],
    target: Sequence[float],
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> PSIResult:
    """Calculate Population Stability Index (PSI) between baseline and target distributions.
    
    Formula:
        PSI = sum_{k=1}^K (P_k - Q_k) * ln(P_k / Q_k)
    where:
        P_k: Proportion of scores in bin k during baseline window
        Q_k: Proportion of scores in bin k during target window
    
    Interpretation:
        - PSI < 0.10: NO_CHANGE / LOW (stable; no significant drift)
        - 0.10 <= PSI < 0.25: MODERATE_SHIFT / WARNING (slight drift detected)
        - PSI >= 0.25: SIGNIFICANT_SHIFT / CRITICAL (severe distributional shift)
    """
    b_arr = np.asarray(baseline, dtype=float)
    t_arr = np.asarray(target, dtype=float)

    if len(b_arr) == 0 or len(t_arr) == 0:
        raise ValueError("Baseline and target arrays must both contain at least 1 sample.")

    # Edge case: If both arrays contain identical single values or zero variance
    if np.all(b_arr == b_arr[0]) and np.all(t_arr == b_arr[0]):
        return PSIResult(
            psi_score=0.0,
            severity="LOW",
            is_drift_detected=False,
            num_bins=1,
            baseline_size=len(b_arr),
            target_size=len(t_arr),
            bin_contributions=[],
            interpretation="Identical constant distributions; PSI = 0.0",
        )

    # Determine bin boundaries using baseline quantiles (quantile binning)
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(b_arr, quantiles)
    # Ensure strictly increasing bin edges to avoid zero-width bins
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) <= 1:
        # Fallback to uniform linspace over combined min/max
        combined_min = min(float(np.min(b_arr)), float(np.min(t_arr)))
        combined_max = max(float(np.max(b_arr)), float(np.max(t_arr)))
        if combined_min == combined_max:
            combined_max += 1.0
        bin_edges = np.linspace(combined_min, combined_max, num_bins + 1)

    effective_bins = len(bin_edges) - 1

    # Count occurrences in each bin
    # We include left edge for first bin and right edge for all
    b_counts = np.zeros(effective_bins, dtype=int)
    t_counts = np.zeros(effective_bins, dtype=int)

    for i in range(effective_bins):
        low = bin_edges[i]
        high = bin_edges[i + 1]
        if i == 0:
            b_mask = (b_arr >= low) & (b_arr <= high)
            t_mask = (t_arr >= low) & (t_arr <= high)
        else:
            b_mask = (b_arr > low) & (b_arr <= high)
            t_mask = (t_arr > low) & (t_arr <= high)
        b_counts[i] = int(np.sum(b_mask))
        t_counts[i] = int(np.sum(t_mask))

    # Also capture samples outside baseline min/max in first/last bins
    b_counts[0] += int(np.sum(b_arr < bin_edges[0]))
    b_counts[-1] += int(np.sum(b_arr > bin_edges[-1]))
    t_counts[0] += int(np.sum(t_arr < bin_edges[0]))
    t_counts[-1] += int(np.sum(t_arr > bin_edges[-1]))

    # Calculate proportions with smoothing for zero bins
    b_total = len(b_arr)
    t_total = len(t_arr)

    b_props = b_counts / b_total
    t_props = t_counts / t_total

    # Apply epsilon smoothing for empty bins
    b_props = np.where(b_props == 0, epsilon, b_props)
    t_props = np.where(t_props == 0, epsilon, t_props)

    # Re-normalize proportions
    b_props = b_props / np.sum(b_props)
    t_props = t_props / np.sum(t_props)

    # Calculate PSI per bin: (P_k - Q_k) * ln(P_k / Q_k)
    # Here P_k is baseline, Q_k is target
    contributions = (b_props - t_props) * np.log(b_props / t_props)
    total_psi = float(np.sum(contributions))
    # PSI is mathematically non-negative; clip numerical precision artifacts
    total_psi = max(0.0, total_psi)

    # Severity categorization
    if total_psi < 0.10:
        severity = "LOW"
        is_drift = False
        interpretation = "Distribution is stable; no significant longitudinal shift detected."
    elif total_psi < 0.25:
        severity = "WARNING"
        is_drift = True
        interpretation = "Moderate distributional drift detected; increased monitoring recommended."
    else:
        severity = "CRITICAL"
        is_drift = True
        interpretation = "Significant distributional drift detected; active evaluator recalibration required."

    bin_list = []
    for i in range(effective_bins):
        bin_list.append(
            BinContribution(
                bin_index=i + 1,
                lower_bound=round(float(bin_edges[i]), 2),
                upper_bound=round(float(bin_edges[i + 1]), 2),
                baseline_count=int(b_counts[i]),
                target_count=int(t_counts[i]),
                baseline_prop=round(float(b_props[i]), 4),
                target_prop=round(float(t_props[i]), 4),
                psi_contribution=round(float(contributions[i]), 4),
            )
        )

    return PSIResult(
        psi_score=round(total_psi, 4),
        severity=severity,
        is_drift_detected=is_drift,
        num_bins=effective_bins,
        baseline_size=b_total,
        target_size=t_total,
        bin_contributions=bin_list,
        interpretation=interpretation,
    )
