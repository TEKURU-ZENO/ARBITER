"""Score variance, dispersion, and variance decomposition models."""

from typing import Dict, List, NamedTuple, Sequence
import numpy as np


class VarianceSummary(NamedTuple):
    mean: float
    variance: float
    std_dev: float
    sem: float  # Standard error of the mean
    min: float
    max: float
    median: float
    iqr: float  # Interquartile range


class VarianceDecompositionResult(NamedTuple):
    sigma2_test: float
    sigma2_judge: float
    sigma2_calibration: float
    combined_se: float
    total_variance: float


def compute_score_variance(scores: Sequence[float]) -> VarianceSummary:
    """Compute comprehensive statistical dispersion metrics on scores."""
    arr = np.asarray(scores, dtype=np.float64)
    if len(arr) == 0:
        return VarianceSummary(mean=0.0, variance=0.0, std_dev=0.0, sem=0.0, min=0.0, max=0.0, median=0.0, iqr=0.0)

    n = len(arr)
    mean = float(np.mean(arr))
    var = float(np.var(arr, ddof=1)) if n > 1 else 0.0
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 0 else 0.0
    q75, q25 = np.percentile(arr, [75, 25])
    iqr = float(q75 - q25)

    return VarianceSummary(
        mean=round(mean, 3),
        variance=round(var, 3),
        std_dev=round(std, 3),
        sem=round(sem, 4),
        min=round(float(np.min(arr)), 3),
        max=round(float(np.max(arr)), 3),
        median=round(float(np.median(arr)), 3),
        iqr=round(iqr, 3),
    )


def compute_intra_judge_variance(replicates_per_item: List[Sequence[float]]) -> float:
    """Compute average stochastic variance across repeated trials of the same items.

    Args:
        replicates_per_item: List of repeated score evaluations, e.g. [[80, 85, 82], [90, 91, 89], ...].

    Returns:
        float: Pooled intra-judge stochastic variance.
    """
    if not replicates_per_item:
        return 0.0

    variances = []
    for reps in replicates_per_item:
        arr = np.asarray(reps, dtype=np.float64)
        if len(arr) > 1:
            variances.append(np.var(arr, ddof=1))

    if not variances:
        return 0.0
    return float(np.mean(variances))


def decompose_variance(
    test_scores: Sequence[float],
    judge_replicates: List[Sequence[float]] | None = None,
    calibration_scores: Sequence[float] | None = None,
) -> VarianceDecompositionResult:
    """Decompose evaluation variance into dataset sampling, judge stochastic, and calibration components.

    Formula from ARBITER specification:
        SE_combined^2 = sigma^2_test / N_test + sigma^2_judge / N_reps + sigma^2_calibration / N_cal
    """
    test_arr = np.asarray(test_scores, dtype=np.float64)
    n_test = len(test_arr)
    var_test = float(np.var(test_arr, ddof=1)) if n_test > 1 else 0.0
    se2_test = var_test / max(1, n_test)

    if judge_replicates:
        var_judge = compute_intra_judge_variance(judge_replicates)
        avg_reps = np.mean([len(r) for r in judge_replicates]) if judge_replicates else 1.0
        se2_judge = var_judge / max(1.0, avg_reps)
    else:
        var_judge = 0.0
        se2_judge = 0.0

    if calibration_scores is not None and len(calibration_scores) > 1:
        cal_arr = np.asarray(calibration_scores, dtype=np.float64)
        var_cal = float(np.var(cal_arr, ddof=1))
        se2_cal = var_cal / len(cal_arr)
    else:
        var_cal = 0.0
        se2_cal = 0.0

    combined_se2 = se2_test + se2_judge + se2_cal
    combined_se = float(np.sqrt(combined_se2))
    total_variance = var_test + var_judge + var_cal

    return VarianceDecompositionResult(
        sigma2_test=round(var_test, 4),
        sigma2_judge=round(var_judge, 4),
        sigma2_calibration=round(var_cal, 4),
        combined_se=round(combined_se, 4),
        total_variance=round(total_variance, 4),
    )
