"""Cohen's Kappa and Weighted Kappa for chance-adjusted pairwise agreement."""

from typing import List, Sequence, Tuple, Union
import numpy as np


def compute_cohen_kappa(
    rater1: Sequence[Union[int, str]],
    rater2: Sequence[Union[int, str]],
    weights: str | None = None,
) -> float:
    """Compute Cohen's Kappa for chance-adjusted agreement between two raters.

    Args:
        rater1: Sequence of categorical ratings from judge 1.
        rater2: Sequence of categorical ratings from judge 2.
        weights: None for standard unweighted kappa, 'linear', or 'quadratic' for ordinal agreement.

    Returns:
        float: Cohen's Kappa score in [-1.0, 1.0].
    """
    if len(rater1) != len(rater2):
        raise ValueError(f"Ratings must have identical length: {len(rater1)} vs {len(rater2)}")
    if len(rater1) == 0:
        return 1.0

    # Extract common unique categories
    categories = sorted(list(set(rater1) | set(rater2)))
    k = len(categories)
    if k <= 1:
        return 1.0

    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    r1_idx = np.array([cat_to_idx[r] for r in rater1])
    r2_idx = np.array([cat_to_idx[r] for r in rater2])

    # Construct confusion matrix
    cm = np.zeros((k, k), dtype=np.float64)
    for i in range(len(r1_idx)):
        cm[r1_idx[i], r2_idx[i]] += 1.0

    n = np.sum(cm)
    if n == 0:
        return 1.0

    # Marginal probabilities
    p1 = np.sum(cm, axis=1) / n
    p2 = np.sum(cm, axis=0) / n

    if weights is None:
        # Standard unweighted Kappa
        po = np.trace(cm) / n
        pe = np.sum(p1 * p2)
        if pe == 1.0:
            return 1.0
        kappa = (po - pe) / (1.0 - pe)
        return float(np.clip(kappa, -1.0, 1.0))

    # Weight matrix
    w = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if weights == "linear":
                w[i, j] = 1.0 - abs(i - j) / (k - 1)
            elif weights == "quadratic":
                w[i, j] = 1.0 - ((i - j) ** 2) / ((k - 1) ** 2)
            else:
                raise ValueError(f"Unknown weights: {weights}. Choose 'linear' or 'quadratic'.")

    po = np.sum(w * cm) / n
    pe_matrix = np.outer(p1, p2)
    pe = np.sum(w * pe_matrix)

    if pe == 1.0:
        return 1.0
    kappa = (po - pe) / (1.0 - pe)
    return float(np.clip(kappa, -1.0, 1.0))


def cohen_kappa_details(
    rater1: Sequence[Union[int, str]],
    rater2: Sequence[Union[int, str]],
) -> Tuple[float, float, float]:
    """Return Cohen's Kappa alongside observed agreement (po) and chance agreement (pe)."""
    categories = sorted(list(set(rater1) | set(rater2)))
    k = len(categories)
    if k <= 1 or len(rater1) == 0:
        return 1.0, 1.0, 1.0

    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    cm = np.zeros((k, k), dtype=np.float64)
    for r1, r2 in zip(rater1, rater2):
        cm[cat_to_idx[r1], cat_to_idx[r2]] += 1.0

    n = np.sum(cm)
    po = float(np.trace(cm) / n)
    p1 = np.sum(cm, axis=1) / n
    p2 = np.sum(cm, axis=0) / n
    pe = float(np.sum(p1 * p2))

    if pe == 1.0:
        kappa = 1.0
    else:
        kappa = float(np.clip((po - pe) / (1.0 - pe), -1.0, 1.0))

    return kappa, po, pe
