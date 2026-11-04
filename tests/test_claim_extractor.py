"""Unit tests for CritiqueClaimExtractor."""

import pytest
from arbiter.verifier.claim_extractor import CritiqueClaimExtractor, AtomicClaim


def test_extract_omission_claims():
    critique = (
        "The model fails to include a Breadth-First Search implementation. "
        "Furthermore, it omits proper error handling for negative integers."
    )
    claims = CritiqueClaimExtractor.extract_claims(critique)
    assert len(claims) >= 2
    omissions = [c for c in claims if c.claim_type == "omission"]
    assert len(omissions) >= 2
    assert any("breadth-first search" in c.text.lower() for c in omissions)


def test_extract_factual_error_claims():
    critique = "The model incorrectly states that Paris is in Germany. It contradicts the verified reference."
    claims = CritiqueClaimExtractor.extract_claims(critique)
    assert len(claims) >= 1
    assert any(c.claim_type == "factual_error" for c in claims)


def test_extract_from_weaknesses_list():
    weaknesses = [
        "Fails to provide unit tests.",
        "Lacks docstrings for helper functions."
    ]
    claims = CritiqueClaimExtractor.extract_claims(critique_text="General summary.", weaknesses=weaknesses)
    assert len(claims) >= 2
    assert all(isinstance(c, AtomicClaim) for c in claims)
