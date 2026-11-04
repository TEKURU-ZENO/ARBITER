"""ARBITER Grounded Evidence Verification and Judge Hallucination Detection Module."""

from arbiter.verifier.claim_extractor import AtomicClaim, CritiqueClaimExtractor
from arbiter.verifier.evidence import EvidenceRetriever, EvidenceSnippet
from arbiter.verifier.nli import (
    BaseNLIEngine,
    CrossEncoderNLI,
    DeterministicNLI,
    NLILabel,
    NLIVerdict,
)
from arbiter.verifier.hallucination import (
    GroundedVerifier,
    VerificationAudit,
    VerifiedClaimRecord,
)

__all__ = [
    "AtomicClaim",
    "CritiqueClaimExtractor",
    "EvidenceRetriever",
    "EvidenceSnippet",
    "BaseNLIEngine",
    "DeterministicNLI",
    "CrossEncoderNLI",
    "NLILabel",
    "NLIVerdict",
    "GroundedVerifier",
    "VerificationAudit",
    "VerifiedClaimRecord",
]
