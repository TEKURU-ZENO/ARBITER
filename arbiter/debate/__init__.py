"""ARBITER Multi-Agent Debate and Consensus Engine."""

from arbiter.debate.consensus import (
    ConsensusResult,
    compute_majority_consensus,
    compute_weighted_consensus,
    check_divergence,
)
from arbiter.debate.debate_engine import (
    DeliberativeDebateEngine,
    DebateOutcome,
    DebateRound,
)
from arbiter.debate.council import JudgeCouncil, CouncilVerdict

__all__ = [
    "ConsensusResult",
    "compute_majority_consensus",
    "compute_weighted_consensus",
    "check_divergence",
    "DeliberativeDebateEngine",
    "DebateOutcome",
    "DebateRound",
    "JudgeCouncil",
    "CouncilVerdict",
]
