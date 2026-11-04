"""Judge Hallucination Detector and Grounded Verification Audit."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from arbiter.judges.base import EvaluationVerdict
from arbiter.verifier.claim_extractor import AtomicClaim, CritiqueClaimExtractor
from arbiter.verifier.evidence import EvidenceRetriever, EvidenceSnippet
from arbiter.verifier.nli import BaseNLIEngine, CrossEncoderNLI, DeterministicNLI, NLIVerdict


class VerifiedClaimRecord(BaseModel):
    """The complete verification trail for a single critique claim."""
    claim: AtomicClaim
    evidence_snippets: List[EvidenceSnippet]
    nli_verdict: NLIVerdict
    is_hallucination: bool


class VerificationAudit(BaseModel):
    """The aggregate audit result verifying a judge's natural language critique."""
    judge_name: str
    original_score: float
    corrected_score: float
    is_judge_hallucinating: bool
    hallucination_rate: float
    total_claims_analyzed: int
    verified_claims_count: int
    hallucinated_claims_count: int
    neutral_claims_count: int
    records: List[VerifiedClaimRecord]
    trust_penalty: float
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def format_summary(self) -> str:
        """Render a concise summary of the verification audit."""
        status = "FLAGGED AS HALLUCINATING" if self.is_judge_hallucinating else "VERIFIED GROUNDED"
        return (
            f"Judge Verification Audit: {self.judge_name} [{status}]\n"
            f"---------------------------------------------------\n"
            f"Original Score:       {self.original_score:.1f} / 100\n"
            f"Corrected Score:      {self.corrected_score:.1f} / 100\n"
            f"Hallucination Rate:   {self.hallucination_rate * 100:.1f}%\n"
            f"Claims Analyzed:      {self.total_claims_analyzed} (Verified: {self.verified_claims_count}, Hallucinated: {self.hallucinated_claims_count})\n"
            f"Judge Trust Penalty:  -{self.trust_penalty:.1f} pts\n"
        )


class GroundedVerifier:
    """Verifies LLM judge critiques against target response evidence using NLI."""

    def __init__(self, nli_engine: Optional[BaseNLIEngine] = None):
        self.nli = nli_engine or DeterministicNLI()

    def verify_judge(
        self,
        verdict: EvaluationVerdict,
        candidate_response: str,
        reference_text: Optional[str] = None,
    ) -> VerificationAudit:
        """Execute full grounded verification loop on a judge's evaluation verdict."""
        # 1. Extract Atomic Claims
        claims = CritiqueClaimExtractor.extract_claims(
            critique_text=verdict.explanation,
            weaknesses=verdict.weaknesses,
        )

        if not claims:
            return VerificationAudit(
                judge_name=verdict.judge_name,
                original_score=verdict.score,
                corrected_score=verdict.score,
                is_judge_hallucinating=False,
                hallucination_rate=0.0,
                total_claims_analyzed=0,
                verified_claims_count=0,
                hallucinated_claims_count=0,
                neutral_claims_count=0,
                records=[],
                trust_penalty=0.0,
            )

        records: List[VerifiedClaimRecord] = []
        hallucinated_count = 0
        verified_count = 0
        neutral_count = 0

        # 2. For each claim, retrieve evidence and run NLI
        for claim in claims:
            evidence = EvidenceRetriever.retrieve_evidence(
                claim_text=claim.text,
                target_concept=claim.target_entity_or_concept,
                candidate_response=candidate_response,
                reference_text=reference_text,
                top_k=2,
            )

            # Combine evidence texts as premise
            premise = " ".join([e.text for e in evidence]) if evidence else candidate_response
            nli_res = self.nli.predict(premise=premise, hypothesis=claim.text, claim_type=claim.claim_type)

            is_hallucination = (nli_res.label == "CONTRADICTION")
            if is_hallucination:
                hallucinated_count += 1
            elif nli_res.label == "ENTAILMENT":
                verified_count += 1
            else:
                neutral_count += 1

            records.append(
                VerifiedClaimRecord(
                    claim=claim,
                    evidence_snippets=evidence,
                    nli_verdict=nli_res,
                    is_hallucination=is_hallucination,
                )
            )

        total = len(claims)
        hal_rate = hallucinated_count / total
        is_hal = hallucinated_count > 0

        # If judge hallucinated false penalties, restore candidate score
        # e.g. add back 10 points per hallucinated penalty, capped at 100
        score_boost = hallucinated_count * 12.0
        corrected_score = round(min(100.0, verdict.score + score_boost), 1)

        # Judge receives trust penalty for hallucinating false critiques
        trust_penalty = round(hallucinated_count * 8.5, 1)

        return VerificationAudit(
            judge_name=verdict.judge_name,
            original_score=verdict.score,
            corrected_score=corrected_score,
            is_judge_hallucinating=is_hal,
            hallucination_rate=round(hal_rate, 3),
            total_claims_analyzed=total,
            verified_claims_count=verified_count,
            hallucinated_claims_count=hallucinated_count,
            neutral_claims_count=neutral_count,
            records=records,
            trust_penalty=trust_penalty,
        )
