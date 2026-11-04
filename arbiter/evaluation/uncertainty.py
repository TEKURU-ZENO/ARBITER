"""Bayesian and Bootstrap uncertainty estimation routines."""

from typing import Callable, NamedTuple, Sequence, Tuple
import numpy as np
from scipy import stats


class ConfidenceInterval(NamedTuple):
    estimate: float
    lower: float
    upper: float
    confidence_level: float
    method: str


def compute_bootstrap_ci(
    data: Sequence[float],
    statistic_fn: Callable[[np.ndarray], float] = np.mean,
    num_resamples: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> ConfidenceInterval:
    """Compute non-parametric bootstrap confidence interval via empirical percentile method.

    Args:
        data: Observed sample values.
        statistic_fn: Function mapping sample array to a scalar statistic (default: mean).
        num_resamples: Number of bootstrap draws with replacement.
        confidence_level: Confidence coverage (e.g. 0.95 for 95% CI).
        random_seed: Seed for reproducible bootstrap sampling.

    Returns:
        ConfidenceInterval with point estimate, lower bound, and upper bound.
    """
    arr = np.asarray(data, dtype=np.float64)
    if len(arr) == 0:
        return ConfidenceInterval(0.0, 0.0, 0.0, confidence_level, "bootstrap")

    point_estimate = float(statistic_fn(arr))
    if len(arr) == 1:
        return ConfidenceInterval(point_estimate, point_estimate, point_estimate, confidence_level, "bootstrap")

    rng = np.random.default_rng(random_seed)
    n = len(arr)
    # Vectorized bootstrap resampling
    indices = rng.integers(0, n, size=(num_resamples, n))
    bootstrap_samples = arr[indices]

    boot_stats = np.empty(num_resamples, dtype=np.float64)
    for i in range(num_resamples):
        boot_stats[i] = statistic_fn(bootstrap_samples[i])

    alpha = 1.0 - confidence_level
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    lower = float(np.percentile(boot_stats, lower_pct))
    upper = float(np.percentile(boot_stats, upper_pct))

    return ConfidenceInterval(
        estimate=round(point_estimate, 3),
        lower=round(lower, 3),
        upper=round(upper, 3),
        confidence_level=confidence_level,
        method="bootstrap_percentile",
    )


def compute_bayesian_beta_binomial_ci(
    successes: int,
    total: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    credible_level: float = 0.95,
) -> ConfidenceInterval:
    """Compute exact Bayesian posterior credible interval using Beta-Binomial conjugate model.

    Args:
        successes: Number of successful/passed evaluations (k).
        total: Total number of evaluated instances (n).
        prior_alpha: Shape alpha parameter for Beta prior (default 1.0 = uniform prior).
        prior_beta: Shape beta parameter for Beta prior (default 1.0 = uniform prior).
        credible_level: Posterior probability mass (e.g. 0.95).

    Returns:
        ConfidenceInterval with posterior mean, lower credible bound, and upper credible bound.
    """
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid inputs: successes={successes}, total={total}")

    post_alpha = prior_alpha + successes
    post_beta = prior_beta + (total - successes)

    # Posterior mean: E[theta] = alpha / (alpha + beta)
    post_mean = post_alpha / (post_alpha + post_beta)

    alpha = 1.0 - credible_level
    lower = stats.beta.ppf(alpha / 2.0, post_alpha, post_beta)
    upper = stats.beta.ppf(1.0 - alpha / 2.0, post_alpha, post_beta)

    return ConfidenceInterval(
        estimate=round(float(post_mean), 4),
        lower=round(float(lower), 4),
        upper=round(float(upper), 4),
        confidence_level=credible_level,
        method="bayesian_beta_binomial",
    )


def compute_bayesian_normal_ci(
    data: Sequence[float],
    credible_level: float = 0.95,
) -> ConfidenceInterval:
    """Compute Bayesian credible interval for continuous score distribution under uninformative prior."""
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return ConfidenceInterval(0.0, 0.0, 0.0, credible_level, "bayesian_normal")
    if n == 1:
        val = float(arr[0])
        return ConfidenceInterval(val, val, val, credible_level, "bayesian_normal")

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    sem = std / np.sqrt(n)

    # Under non-informative prior, posterior for mean is Student's t with df = n - 1
    df = n - 1
    crit = float(stats.t.ppf(1.0 - (1.0 - credible_level) / 2.0, df=df))

    lower = mean - crit * sem
    upper = mean + crit * sem

    return ConfidenceInterval(
        estimate=round(mean, 3),
        lower=round(lower, 3),
        upper=round(upper, 3),
        confidence_level=credible_level,
        method="bayesian_student_t",
    )
