"""Expected Calibration Error (ECE) and reliability diagram computations."""

from typing import Dict, List, NamedTuple, Sequence, Tuple
import numpy as np


class CalibrationBin(NamedTuple):
    bin_index: int
    lower: float
    upper: float
    accuracy: float
    confidence: float
    count: int
    gap: float


class CalibrationResult(NamedTuple):
    ece: float
    mce: float
    rmsce: float
    bins: List[CalibrationBin]


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[int | bool],
    num_bins: int = 10,
) -> CalibrationResult:
    """Compute Expected Calibration Error (ECE) across confidence bins.

    Args:
        confidences: Predicted probability or judge confidence scores in [0.0, 1.0].
        correctness: Ground truth binary indicators (1 for correct, 0 for incorrect).
        num_bins: Number of equally spaced confidence intervals (default: 10).

    Returns:
        CalibrationResult with ECE, MCE, RMSCE, and detailed bin statistics.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.int64)

    if len(conf) != len(corr):
        raise ValueError(f"Lengths mismatch: confidences ({len(conf)}) vs correctness ({len(corr)})")
    if len(conf) == 0:
        return CalibrationResult(ece=0.0, mce=0.0, rmsce=0.0, bins=[])

    # Ensure confidences are clipped to [0, 1]
    conf = np.clip(conf, 0.0, 1.0)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    n_total = len(conf)

    ece = 0.0
    mce = 0.0
    sum_sq_err = 0.0
    bins_detail: List[CalibrationBin] = []

    for i in range(num_bins):
        b_low = bin_boundaries[i]
        b_high = bin_boundaries[i + 1]

        # Handle the upper boundary inclusion for the final bin
        if i == num_bins - 1:
            in_bin = (conf >= b_low) & (conf <= b_high)
        else:
            in_bin = (conf >= b_low) & (conf < b_high)

        count = int(np.sum(in_bin))
        if count > 0:
            acc = float(np.mean(corr[in_bin]))
            avg_conf = float(np.mean(conf[in_bin]))
            gap = abs(acc - avg_conf)

            weight = count / n_total
            ece += weight * gap
            mce = max(mce, gap)
            sum_sq_err += weight * (gap ** 2)
        else:
            acc = 0.0
            avg_conf = (b_low + b_high) / 2.0
            gap = 0.0

        bins_detail.append(
            CalibrationBin(
                bin_index=i,
                lower=round(float(b_low), 3),
                upper=round(float(b_high), 3),
                accuracy=round(acc, 4),
                confidence=round(avg_conf, 4),
                count=count,
                gap=round(gap, 4),
            )
        )

    rmsce = float(np.sqrt(sum_sq_err))
    return CalibrationResult(
        ece=round(float(ece), 4),
        mce=round(float(mce), 4),
        rmsce=round(rmsce, 4),
        bins=bins_detail,
    )
