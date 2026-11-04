"""Classification bias, confusion matrix, and Rogan-Gladen Sensitivity/Specificity Plug-in Bias Correction."""

from typing import NamedTuple, Sequence, Tuple
import numpy as np


class ConfusionMatrixResult(NamedTuple):
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float  # Sensitivity
    specificity: float
    f1_score: float
    fpr: float  # False Positive Rate
    fnr: float  # False Negative Rate


class BiasCorrectionResult(NamedTuple):
    naive_p: float
    adjusted_p: float
    sensitivity: float
    specificity: float
    variance: float
    standard_error: float
    ci_lower: float
    ci_upper: float


def compute_confusion_matrix(
    predictions: Sequence[int | bool],
    ground_truth: Sequence[int | bool],
) -> ConfusionMatrixResult:
    """Compute binary classification metrics and confusion matrix."""
    y_pred = np.asarray(predictions, dtype=bool)
    y_true = np.asarray(ground_truth, dtype=bool)

    if len(y_pred) != len(y_true):
        raise ValueError("predictions and ground_truth must have equal length.")

    tp = int(np.sum(y_pred & y_true))
    fp = int(np.sum(y_pred & ~y_true))
    tn = int(np.sum(~y_pred & ~y_true))
    fn = int(np.sum(~y_pred & y_true))

    total = len(y_true)
    if total == 0:
        return ConfusionMatrixResult(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    acc = (tp + tn) / total
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Sensitivity
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    return ConfusionMatrixResult(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        specificity=round(spec, 4),
        f1_score=round(f1, 4),
        fpr=round(fpr, 4),
        fnr=round(fnr, 4),
    )


def compute_plugin_bias_adjustment(
    naive_positive_rate: float,
    sensitivity: float,
    specificity: float,
    n_eval: int,
    n_cal_positive: int = 100,
    n_cal_negative: int = 100,
    confidence_level: float = 0.95,
) -> BiasCorrectionResult:
    """Apply Rogan-Gladen plug-in estimator to correct for imperfect judge sensitivity and specificity.

    Formula:
        p_adj = (p_naive + Sp - 1) / (Se + Sp - 1)

    Asymptotic Variance (Delta Method):
        Var(p_adj) = [p_naive * (1 - p_naive)] / [N_eval * (Se + Sp - 1)^2]
                   + [(1 - p_adj)^2 * Var(Se) + p_adj^2 * Var(Sp)] / (Se + Sp - 1)^2
    """
    p_hat = np.clip(naive_positive_rate, 0.0, 1.0)
    se = np.clip(sensitivity, 0.0, 1.0)
    sp = np.clip(specificity, 0.0, 1.0)
    denominator = float(se + sp - 1.0)

    if abs(denominator) < 1e-5:
        # Denominator degenerate (judge behaves randomly like a coin flip)
        return BiasCorrectionResult(
            naive_p=float(p_hat),
            adjusted_p=float(p_hat),
            sensitivity=float(se),
            specificity=float(sp),
            variance=0.0,
            standard_error=0.0,
            ci_lower=float(p_hat),
            ci_upper=float(p_hat),
        )

    # Plug-in adjustment
    p_adj = (p_hat + sp - 1.0) / denominator
    p_adj_bounded = float(np.clip(p_adj, 0.0, 1.0))


    # Variance of sensitivity and specificity from calibration sample sizes
    var_se = (se * (1.0 - se)) / max(1, n_cal_positive)
    var_sp = (sp * (1.0 - sp)) / max(1, n_cal_negative)

    # Delta method variance
    term1 = (p_hat * (1.0 - p_hat)) / (max(1, n_eval) * (denominator ** 2))
    term2 = (((1.0 - p_adj_bounded) ** 2) * var_se + (p_adj_bounded ** 2) * var_sp) / (denominator ** 2)
    var_adj = float(term1 + term2)
    se_adj = float(np.sqrt(max(0.0, var_adj)))

    # Critical z value for two-tailed confidence interval (e.g. 1.96 for 95%)
    from scipy.stats import norm
    z = float(norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))

    ci_lower = float(np.clip(p_adj_bounded - z * se_adj, 0.0, 1.0))
    ci_upper = float(np.clip(p_adj_bounded + z * se_adj, 0.0, 1.0))

    return BiasCorrectionResult(
        naive_p=round(float(p_hat), 4),
        adjusted_p=round(p_adj_bounded, 4),
        sensitivity=round(float(se), 4),
        specificity=round(float(sp), 4),
        variance=round(var_adj, 6),
        standard_error=round(se_adj, 4),
        ci_lower=round(ci_lower, 4),
        ci_upper=round(ci_upper, 4),
    )
