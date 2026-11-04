"""ARBITER Statistical Reliability & Calibration Metrics."""

from arbiter.metrics.cohen import compute_cohen_kappa, cohen_kappa_details
from arbiter.metrics.fleiss import compute_fleiss_kappa
from arbiter.metrics.ece import compute_ece, CalibrationResult, CalibrationBin
from arbiter.metrics.variance import (
    compute_score_variance,
    compute_intra_judge_variance,
    decompose_variance,
    VarianceSummary,
    VarianceDecompositionResult,
)
from arbiter.metrics.correlation import compute_correlations, CorrelationResult
from arbiter.metrics.bias import (
    compute_confusion_matrix,
    compute_plugin_bias_adjustment,
    ConfusionMatrixResult,
    BiasCorrectionResult,
)

__all__ = [
    "compute_cohen_kappa",
    "cohen_kappa_details",
    "compute_fleiss_kappa",
    "compute_ece",
    "CalibrationResult",
    "CalibrationBin",
    "compute_score_variance",
    "compute_intra_judge_variance",
    "decompose_variance",
    "VarianceSummary",
    "VarianceDecompositionResult",
    "compute_correlations",
    "CorrelationResult",
    "compute_confusion_matrix",
    "compute_plugin_bias_adjustment",
    "ConfusionMatrixResult",
    "BiasCorrectionResult",
]
