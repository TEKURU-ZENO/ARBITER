"""Judge reliability analysis engine producing comprehensive statistical audits."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence
from pydantic import BaseModel, Field

from arbiter.metrics.bias import (
    compute_confusion_matrix,
    compute_plugin_bias_adjustment,
)
from arbiter.metrics.cohen import cohen_kappa_details, compute_cohen_kappa
from arbiter.metrics.ece import compute_ece
from arbiter.metrics.fleiss import compute_fleiss_kappa
from arbiter.metrics.variance import compute_score_variance
from arbiter.evaluation.uncertainty import (
    compute_bayesian_beta_binomial_ci,
    compute_bayesian_normal_ci,
    compute_bootstrap_ci,
)


class JudgeReliabilityReport(BaseModel):
    """Holistic statistical reliability audit for an evaluator."""
    judge_name: str
    sample_size: int
    mean_score: float
    score_variance: float
    score_std_dev: float
    # Agreement
    agreement_rate: float  # Observed agreement %
    cohen_kappa: float
    fleiss_kappa: Optional[float] = None
    # Calibration
    ece: float  # Expected Calibration Error
    mce: float  # Maximum Calibration Error
    # Confidence Intervals
    bootstrap_ci: List[float] = Field(default_factory=list)  # [lower, upper]
    bayesian_credible_interval: List[float] = Field(default_factory=list)
    # Diagnostic Bias
    sensitivity: float
    specificity: float
    false_positive_rate: float
    false_negative_rate: float
    calibrated_adjusted_score: float
    # Trust Score & Tier
    trust_score: float  # 0 to 100
    status: str  # Production, Stable, Review, Quarantine
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def format_summary_card(self) -> str:
        """Render a concise markdown / text scorecard summary."""
        return (
            f"Judge Reliability Report: {self.judge_name}\n"
            f"-----------------------------------------\n"
            f"Agreement (Cohen's Kappa): {self.cohen_kappa * 100:.1f}%\n"
            f"Variance:                  {self.score_variance:.2f}\n"
            f"ECE:                       {self.ece:.4f}\n"
            f"Bootstrap 95% CI:          [{self.bootstrap_ci[0]:.1f}, {self.bootstrap_ci[1]:.1f}]\n"
            f"Calibrated Score:          {self.calibrated_adjusted_score:.1f}%\n"
            f"Composite Trust Score:     {self.trust_score:.1f}/100 ({self.status})\n"
        )


class JudgeReliabilityAnalyzer:
    """Computes rigorous statistical reliability metrics for LLM judges."""

    @classmethod
    def analyze(
        cls,
        judge_name: str,
        predicted_scores: Sequence[float],
        predicted_confidences: Sequence[float],
        reference_scores: Optional[Sequence[float]] = None,
        ground_truth_labels: Optional[Sequence[int | bool]] = None,
        multi_judge_matrix: Optional[Sequence[Sequence[Any]]] = None,
        pass_threshold: float = 70.0,
    ) -> JudgeReliabilityReport:
        """Run full statistical audit on an evaluator's predictions."""
        n_samples = len(predicted_scores)
        if n_samples == 0:
            raise ValueError("Evaluation sample cannot be empty.")

        # Variance & dispersion
        var_summary = compute_score_variance(predicted_scores)

        # Confidence intervals
        boot_ci = compute_bootstrap_ci(predicted_scores)
        bayes_ci = compute_bayesian_normal_ci(predicted_scores)

        # Binary passes for agreement & calibration
        pred_passes = [1 if s >= pass_threshold else 0 for s in predicted_scores]

        # Ground truth / Reference comparison
        if ground_truth_labels is not None:
            gold = [1 if g else 0 for g in ground_truth_labels]
        elif reference_scores is not None:
            gold = [1 if s >= pass_threshold else 0 for s in reference_scores]
        else:
            # Synthetic neutral baseline if no reference provided
            gold = pred_passes

        # Agreement metrics
        kappa, po, pe = cohen_kappa_details(pred_passes, gold)

        # Multi-judge Fleiss' Kappa if matrix provided
        fleiss_val = None
        if multi_judge_matrix is not None and len(multi_judge_matrix) > 0:
            try:
                fleiss_val = compute_fleiss_kappa(multi_judge_matrix)
            except Exception:
                fleiss_val = None

        # Calibration metrics
        cal_res = compute_ece(predicted_confidences, [p == g for p, g in zip(pred_passes, gold)])

        # Bias & Diagnostic metrics
        cm = compute_confusion_matrix(pred_passes, gold)
        naive_pos = sum(pred_passes) / n_samples
        bias_adj = compute_plugin_bias_adjustment(
            naive_positive_rate=naive_pos,
            sensitivity=cm.recall if cm.recall > 0 else 0.85,
            specificity=cm.specificity if cm.specificity > 0 else 0.85,
            n_eval=n_samples,
        )

        # Composite Trust Score (from docs/evaluation_protocols.md Layer 11)
        # T = 100 * [w1(1 - ECE) + w2(kappa) + w3(1 - FPR) + w4(1 - FNR)]
        kappa_norm = max(0.0, kappa)
        trust = 100.0 * (
            0.35 * max(0.0, 1.0 - cal_res.ece)
            + 0.35 * kappa_norm
            + 0.15 * (1.0 - cm.fpr)
            + 0.15 * (1.0 - cm.fnr)
        )
        trust = round(float(max(0.0, min(100.0, trust))), 1)

        # Operational gating status
        if trust >= 95.0:
            status_tier = "Production"
        elif trust >= 90.0:
            status_tier = "Stable"
        elif trust >= 80.0:
            status_tier = "Review"
        else:
            status_tier = "Quarantine"

        return JudgeReliabilityReport(
            judge_name=judge_name,
            sample_size=n_samples,
            mean_score=var_summary.mean,
            score_variance=var_summary.variance,
            score_std_dev=var_summary.std_dev,
            agreement_rate=round(po * 100.0, 2),
            cohen_kappa=round(kappa, 4),
            fleiss_kappa=round(fleiss_val, 4) if fleiss_val is not None else None,
            ece=cal_res.ece,
            mce=cal_res.mce,
            bootstrap_ci=[boot_ci.lower, boot_ci.upper],
            bayesian_credible_interval=[bayes_ci.lower, bayes_ci.upper],
            sensitivity=cm.recall,
            specificity=cm.specificity,
            false_positive_rate=cm.fpr,
            false_negative_rate=cm.fnr,
            calibrated_adjusted_score=round(bias_adj.adjusted_p * 100.0, 2),
            trust_score=trust,
            status=status_tier,
        )
