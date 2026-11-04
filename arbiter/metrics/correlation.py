"""Ranking and correlation metrics (Kendall's Tau, Spearman's Rho, Pearson)."""

from typing import NamedTuple, Sequence
import numpy as np
from scipy import stats


class CorrelationResult(NamedTuple):
    kendall_tau: float
    kendall_p_value: float
    spearman_rho: float
    spearman_p_value: float
    pearson_r: float
    pearson_p_value: float
    concordant_pairs_ratio: float


def compute_correlations(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> CorrelationResult:
    """Compute comprehensive rank and linear correlation coefficients between two evaluators.

    Args:
        scores_a: First set of scalar ratings or rankings.
        scores_b: Second set of scalar ratings or rankings.

    Returns:
        CorrelationResult with Kendall's Tau, Spearman's Rho, Pearson's R, and concordant pair ratio.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)

    if len(a) != len(b):
        raise ValueError(f"Lengths must match: {len(a)} vs {len(b)}")
    if len(a) < 2:
        return CorrelationResult(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

    # Kendall's Tau
    k_res = stats.kendalltau(a, b)
    tau = float(k_res.statistic) if not np.isnan(k_res.statistic) else 0.0
    tau_p = float(k_res.pvalue) if not np.isnan(k_res.pvalue) else 1.0

    # Spearman's Rho
    s_res = stats.spearmanr(a, b)
    rho = float(s_res.statistic) if not np.isnan(s_res.statistic) else 0.0
    rho_p = float(s_res.pvalue) if not np.isnan(s_res.pvalue) else 1.0

    # Pearson's r
    p_res = stats.pearsonr(a, b)
    r = float(p_res.statistic) if not np.isnan(p_res.statistic) else 0.0
    r_p = float(p_res.pvalue) if not np.isnan(p_res.pvalue) else 1.0

    # Concordant pairs ratio
    n = len(a)
    concordant = 0
    discordant = 0
    total_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            if da * db > 0:
                concordant += 1
            elif da * db < 0:
                discordant += 1
            total_pairs += 1

    concordant_ratio = (concordant / total_pairs) if total_pairs > 0 else 1.0

    return CorrelationResult(
        kendall_tau=round(tau, 4),
        kendall_p_value=round(tau_p, 5),
        spearman_rho=round(rho, 4),
        spearman_p_value=round(rho_p, 5),
        pearson_r=round(r, 4),
        pearson_p_value=round(r_p, 5),
        concordant_pairs_ratio=round(concordant_ratio, 4),
    )
