"""Consensus mechanisms: Majority Voting, Confidence-Weighted, and Bias-Adjusted Consensus."""

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple
import numpy as np

from arbiter.judges.base import EvaluationVerdict


class ConsensusResult(NamedTuple):
    consensus_score: float
    consensus_confidence: float
    passed: bool
    method: str
    weights_applied: Dict[str, float]
    inter_judge_variance: float
    score_spread: float
    is_divergent: bool


def check_divergence(
    verdicts: Sequence[EvaluationVerdict],
    spread_threshold: float = 10.0,
    variance_threshold: float = 25.0,
) -> Tuple[bool, float, float]:
    """Check whether judge scores exhibit significant disagreement/divergence.

    Returns:
        (is_divergent, score_spread, variance)
    """
    if len(verdicts) <= 1:
        return False, 0.0, 0.0

    scores = [v.score for v in verdicts]
    spread = float(max(scores) - min(scores))
    var = float(np.var(scores, ddof=1)) if len(scores) > 1 else 0.0
    is_divergent = bool(spread >= spread_threshold or var >= variance_threshold)
    return is_divergent, round(spread, 2), round(var, 2)


def compute_majority_consensus(
    verdicts: Sequence[EvaluationVerdict],
    pass_threshold: float = 70.0,
) -> ConsensusResult:
    """Compute consensus via unweighted arithmetic mean and majority vote."""
    if not verdicts:
        raise ValueError("Cannot compute consensus on empty verdicts.")

    scores = [v.score for v in verdicts]
    confidences = [v.confidence for v in verdicts]
    passes = [1 if v.score >= pass_threshold else 0 for v in verdicts]

    mean_score = float(np.mean(scores))
    mean_conf = float(np.mean(confidences))
    passed = bool(sum(passes) > len(passes) / 2.0)

    is_div, spread, var = check_divergence(verdicts)
    weights = {v.judge_name: 1.0 / len(verdicts) for v in verdicts}

    return ConsensusResult(
        consensus_score=round(mean_score, 2),
        consensus_confidence=round(mean_conf, 3),
        passed=passed,
        method="majority_voting",
        weights_applied=weights,
        inter_judge_variance=var,
        score_spread=spread,
        is_divergent=is_div,
    )


def compute_weighted_consensus(
    verdicts: Sequence[EvaluationVerdict],
    weights: Optional[Dict[str, float]] = None,
    historical_biases: Optional[Dict[str, float]] = None,
    pass_threshold: float = 70.0,
) -> ConsensusResult:
    """Compute weighted consensus down-weighting biased or uncertain judges.

    Formula:
        W_i = w_prior * conf_i * (1.0 - bias_magnitude_i)
    """
    if not verdicts:
        raise ValueError("Cannot compute consensus on empty verdicts.")

    computed_weights: Dict[str, float] = {}
    for v in verdicts:
        base_w = weights.get(v.judge_name, 1.0) if weights else 1.0
        conf_w = max(0.1, v.confidence)
        bias_penalty = 0.0
        if historical_biases and v.judge_name in historical_biases:
            bias_penalty = min(0.5, abs(historical_biases[v.judge_name]))
        computed_weights[v.judge_name] = max(0.05, base_w * conf_w * (1.0 - bias_penalty))

    total_w = sum(computed_weights.values())
    normalized_weights = {k: v / total_w for k, v in computed_weights.items()}

    weighted_score = sum(v.score * normalized_weights[v.judge_name] for v in verdicts)
    weighted_conf = sum(v.confidence * normalized_weights[v.judge_name] for v in verdicts)
    passed = bool(weighted_score >= pass_threshold)

    is_div, spread, var = check_divergence(verdicts)

    return ConsensusResult(
        consensus_score=round(float(weighted_score), 2),
        consensus_confidence=round(float(weighted_conf), 3),
        passed=passed,
        method="confidence_and_bias_weighted",
        weights_applied={k: round(w, 4) for k, w in normalized_weights.items()},
        inter_judge_variance=var,
        score_spread=spread,
        is_divergent=is_div,
    )
