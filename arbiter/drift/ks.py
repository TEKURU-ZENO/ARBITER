"""Two-Sample Kolmogorov-Smirnov Test and Wasserstein Distance for continuous drift detection."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence
import numpy as np
from pydantic import BaseModel
from scipy import stats

logger = logging.getLogger("arbiter.drift.ks")


class KSTestResult(BaseModel):
    statistic: float  # Kolmogorov-Smirnov D statistic
    p_value: float    # Asymptotic p-value
    alpha: float
    wasserstein_distance: float
    baseline_mean: float
    target_mean: float
    mean_shift: float
    baseline_std: float
    target_std: float
    cohen_d: float
    is_drift_detected: bool
    severity: str     # 'LOW', 'WARNING', 'CRITICAL'
    interpretation: str


def compute_ks_test(
    baseline: Sequence[float],
    target: Sequence[float],
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> KSTestResult:
    """Execute Two-Sample Kolmogorov-Smirnov test and Wasserstein distance.
    
    Tests the null hypothesis H_0 that baseline and target score distributions
    are drawn from the identical continuous population.
    
    Returns test statistic D, p-value, Wasserstein metric, effect size (Cohen's d),
    and categorical severity rating.
    """
    b_arr = np.asarray(baseline, dtype=float)
    t_arr = np.asarray(target, dtype=float)

    if len(b_arr) == 0 or len(t_arr) == 0:
        raise ValueError("Baseline and target arrays must both contain at least 1 sample.")

    b_mean = float(np.mean(b_arr))
    t_mean = float(np.mean(t_arr))
    mean_shift = t_mean - b_mean

    b_std = float(np.std(b_arr, ddof=1)) if len(b_arr) > 1 else 0.0
    t_std = float(np.std(t_arr, ddof=1)) if len(t_arr) > 1 else 0.0

    # Calculate pooled standard deviation and Cohen's d
    if len(b_arr) > 1 and len(t_arr) > 1:
        n1, n2 = len(b_arr), len(t_arr)
        pooled_var = ((n1 - 1) * (b_std ** 2) + (n2 - 1) * (t_std ** 2)) / (n1 + n2 - 2)
        pooled_std = float(np.sqrt(pooled_var)) if pooled_var > 1e-9 else 1e-5
        cohen_d = mean_shift / pooled_std
    else:
        cohen_d = 0.0

    # Two-sample Kolmogorov-Smirnov test
    ks_res = stats.ks_2samp(b_arr, t_arr, alternative=alternative)
    d_stat = float(ks_res.statistic)
    p_val = float(ks_res.pvalue)

    # Earth Mover's / Wasserstein Distance
    w_dist = float(stats.wasserstein_distance(b_arr, t_arr))

    # Determine drift detection and severity
    is_drift = bool(p_val < alpha)

    if p_val < 0.01 and d_stat >= 0.25:
        severity = "CRITICAL"
        interpretation = (
            f"Statistically significant large distribution shift (D={d_stat:.3f}, p={p_val:.4e}). "
            f"Mean score shifted by {mean_shift:+.2f} points (Cohen's d={cohen_d:.2f})."
        )
    elif p_val < alpha:
        severity = "WARNING"
        interpretation = (
            f"Moderate distribution shift detected (D={d_stat:.3f}, p={p_val:.4e}). "
            f"Mean score shifted by {mean_shift:+.2f} points."
        )
    else:
        severity = "LOW"
        interpretation = (
            f"No statistically significant distribution difference (D={d_stat:.3f}, p={p_val:.3f} >= {alpha})."
        )

    return KSTestResult(
        statistic=round(d_stat, 4),
        p_value=round(p_val, 6),
        alpha=alpha,
        wasserstein_distance=round(w_dist, 4),
        baseline_mean=round(b_mean, 2),
        target_mean=round(t_mean, 2),
        mean_shift=round(mean_shift, 2),
        baseline_std=round(b_std, 2),
        target_std=round(t_std, 2),
        cohen_d=round(cohen_d, 3),
        is_drift_detected=is_drift,
        severity=severity,
        interpretation=interpretation,
    )
