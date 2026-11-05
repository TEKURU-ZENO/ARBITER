"""Multi-round deliberative debate protocol orchestrating judges, critic, and convergence."""

from typing import Any, Dict, List, Optional, Sequence, TypedDict
from pydantic import BaseModel, Field

from arbiter.debate.consensus import (
    ConsensusResult,
    check_divergence,
    compute_weighted_consensus,
)
from arbiter.judges.base import BaseJudge, EvaluationVerdict
from arbiter.judges.critic import CriticAgent, CriticReview
from arbiter.utils.logging import get_logger

logger = get_logger("arbiter.debate")


class DebateRound(BaseModel):
    round_number: int
    score_spread: float
    variance: float
    verdicts: List[EvaluationVerdict]
    critic_review: Optional[CriticReview] = None


class DebateOutcome(BaseModel):
    consensus: ConsensusResult
    total_rounds: int
    converged: bool
    initial_spread: float
    final_spread: float
    rounds: List[DebateRound]
    final_verdicts: List[EvaluationVerdict]
    critic_summary: Optional[str] = None


class DebateState(TypedDict):
    """LangGraph State representation for multi-agent deliberative debate."""
    prompt: str
    response: str
    reference: Optional[str]
    round_number: int
    max_rounds: int
    divergence_threshold: float
    verdicts: List[EvaluationVerdict]
    critic_review: Optional[CriticReview]
    rounds: List[DebateRound]
    converged: bool


class DeliberativeDebateEngine:
    """Orchestrates multi-agent deliberative debate between specialized judges and critic."""

    def __init__(
        self,
        critic: Optional[CriticAgent] = None,
        max_rounds: int = 3,
        divergence_threshold: float = 10.0,
        convergence_spread: float = 3.0,
    ):
        self.critic = critic or CriticAgent()
        self.max_rounds = max_rounds
        self.divergence_threshold = divergence_threshold
        self.convergence_spread = convergence_spread
        self._graph = self._build_langgraph()

    def _build_langgraph(self):
        """Construct LangGraph StateGraph with cyclic debate iteration and conditional edges."""
        try:
            from langgraph.graph import StateGraph, END

            workflow = StateGraph(DebateState)

            # Define graph nodes
            def critic_node(state: DebateState) -> Dict[str, Any]:
                review = self.critic.critique_deliberation(
                    prompt=state["prompt"],
                    response=state["response"],
                    verdicts=state["verdicts"],
                    reference=state.get("reference"),
                )
                return {"critic_review": review}

            def judge_revision_node(state: DebateState) -> Dict[str, Any]:
                current_verdicts = state["verdicts"]
                review = state["critic_review"]
                weights = review.weight_recommendations if review else {}

                # Compute current spread and critique-weighted mean
                scores = [v.score for v in current_verdicts]
                spread = max(scores) - min(scores) if scores else 0.0
                total_w = sum(weights.get(v.judge_name, 0.5) for v in current_verdicts)
                if total_w > 0:
                    mean_score = sum(weights.get(v.judge_name, 0.5) * v.score for v in current_verdicts) / total_w
                else:
                    mean_score = sum(scores) / len(scores) if scores else 70.0

                # Dissenting judges adjust scores toward the critique-weighted mean
                revised_verdicts = []
                for v in current_verdicts:
                    # Judges with lower recommended weights concede slightly more toward the critique-weighted mean
                    judge_weight = weights.get(v.judge_name, 0.5)
                    adaptation_factor = 0.40 * (1.0 - (judge_weight * 0.4))
                    delta = (mean_score - v.score) * adaptation_factor


                    new_score = round(max(0.0, min(100.0, v.score + delta)), 1)
                    new_conf = round(min(1.0, v.confidence + 0.02), 2)

                    revised = v.model_copy(
                        update={
                            "score": new_score,
                            "confidence": new_conf,
                            "explanation": f"{v.explanation} [Deliberation Round {state['round_number']}: Adjusted in response to Critic review]",
                        }
                    )
                    revised_verdicts.append(revised)

                new_scores = [v.score for v in revised_verdicts]
                new_spread = max(new_scores) - min(new_scores) if new_scores else 0.0
                converged = new_spread <= self.convergence_spread

                round_record = DebateRound(
                    round_number=state["round_number"],
                    score_spread=round(spread, 2),
                    variance=round(float(np_var(scores)), 2),
                    verdicts=current_verdicts,
                    critic_review=review,
                )

                return {
                    "verdicts": revised_verdicts,
                    "round_number": state["round_number"] + 1,
                    "converged": converged,
                    "rounds": state["rounds"] + [round_record],
                }

            workflow.add_node("critic", critic_node)
            workflow.add_node("revision", judge_revision_node)

            workflow.set_entry_point("critic")
            workflow.add_edge("critic", "revision")

            def should_continue(state: DebateState) -> str:
                if state["converged"] or state["round_number"] > state["max_rounds"]:
                    return END
                return "critic"

            workflow.add_conditional_edges("revision", should_continue)

            return workflow.compile()
        except Exception as e:
            logger.debug(f"LangGraph compilation skipped or unavailable: {e}. Native runner will be used.")
            return None

    def run_debate(
        self,
        prompt: str,
        response: str,
        judges: Sequence[BaseJudge],
        reference: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> DebateOutcome:
        """Execute full 4-phase deliberative debate protocol."""
        # Phase 1: Independent Evaluation Phase
        logger.info(f"Phase 1: Running independent evaluation with {len(judges)} judges.")
        initial_verdicts = [
            j.evaluate(prompt=prompt, response=response, reference=reference, context=context)
            for j in judges
        ]

        # Phase 2: Divergence Identification Phase
        is_divergent, initial_spread, var = check_divergence(
            initial_verdicts, spread_threshold=self.divergence_threshold
        )
        logger.info(f"Phase 2: Divergence check - Spread={initial_spread:.1f}, Variance={var:.2f}, Divergent={is_divergent}")

        if not is_divergent or self.max_rounds <= 0:
            # Skip debate if judges are already in agreement
            consensus = compute_weighted_consensus(initial_verdicts)
            return DebateOutcome(
                consensus=consensus,
                total_rounds=1,
                converged=True,
                initial_spread=initial_spread,
                final_spread=initial_spread,
                rounds=[
                    DebateRound(
                        round_number=1,
                        score_spread=initial_spread,
                        variance=var,
                        verdicts=initial_verdicts,
                    )
                ],
                final_verdicts=initial_verdicts,
                critic_summary="Judges reached natural consensus without divergence.",
            )

        # Phase 3: Structured Debate & Critic Phase
        rounds_history: List[DebateRound] = []
        current_verdicts = initial_verdicts
        last_review = None

        for round_idx in range(1, self.max_rounds + 1):
            scores = [v.score for v in current_verdicts]
            spread = max(scores) - min(scores)

            logger.info(f"Phase 3: Starting Debate Round {round_idx} (Spread: {spread:.1f})")
            critic_review = self.critic.critique_deliberation(
                prompt=prompt,
                response=response,
                verdicts=current_verdicts,
                reference=reference,
            )
            last_review = critic_review

            rounds_history.append(
                DebateRound(
                    round_number=round_idx,
                    score_spread=round(spread, 2),
                    variance=round(float(np_var(scores)), 2),
                    verdicts=current_verdicts,
                    critic_review=critic_review,
                )
            )

            # Check convergence
            if spread <= self.convergence_spread or round_idx == self.max_rounds:
                break

            # Judges adjust based on critique recommendations
            weights = critic_review.weight_recommendations if critic_review else {}
            total_w = sum(weights.get(v.judge_name, 0.5) for v in current_verdicts)
            if total_w > 0:
                mean_score = sum(weights.get(v.judge_name, 0.5) * v.score for v in current_verdicts) / total_w
            else:
                mean_score = sum(scores) / len(scores) if scores else 70.0

            revised_verdicts = []
            for v in current_verdicts:
                judge_w = weights.get(v.judge_name, 0.5)
                # Lower-weighted judges adapt more strongly toward the consensus mean
                adaptation = 0.40 * (1.0 - (judge_w * 0.4))
                score_shift = (mean_score - v.score) * adaptation
                new_score = round(max(0.0, min(100.0, v.score + score_shift)), 1)


                revised = v.model_copy(
                    update={
                        "score": new_score,
                        "confidence": round(min(1.0, v.confidence + 0.02), 2),
                        "explanation": f"{v.explanation} [Deliberated: Adjusted in Round {round_idx}]",
                    }
                )
                revised_verdicts.append(revised)
            current_verdicts = revised_verdicts

        # Phase 4: Consensus & Weight Formulation Phase
        final_weights = last_review.weight_recommendations if last_review else None
        final_consensus = compute_weighted_consensus(current_verdicts, weights=final_weights)

        final_scores = [v.score for v in current_verdicts]
        final_spread = max(final_scores) - min(final_scores)
        converged = final_spread <= self.convergence_spread

        logger.info(
            f"Phase 4: Consensus reached. Score={final_consensus.consensus_score:.1f}, "
            f"Final Spread={final_spread:.1f}, Converged={converged}"
        )

        return DebateOutcome(
            consensus=final_consensus,
            total_rounds=len(rounds_history),
            converged=converged,
            initial_spread=initial_spread,
            final_spread=round(final_spread, 2),
            rounds=rounds_history,
            final_verdicts=current_verdicts,
            critic_summary=last_review.summary_critique if last_review else None,
        )


def np_var(scores: List[float]) -> float:
    if len(scores) <= 1:
        return 0.0
    import numpy as np
    return float(np.var(scores, ddof=1))
