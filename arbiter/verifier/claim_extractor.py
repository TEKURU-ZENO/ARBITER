"""Critique Claim Extractor parsing judge rationales into atomic, testable assertions."""

import re
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class AtomicClaim(BaseModel):
    """An individual verifiable claim or critique extracted from judge output."""
    claim_id: str
    text: str
    claim_type: Literal["omission", "factual_error", "hallucination_allegation", "general_critique"]
    target_entity_or_concept: Optional[str] = None
    polarity: Literal["negative_penalty", "positive_praise", "neutral"] = "negative_penalty"


class CritiqueClaimExtractor:
    """Parses natural language critiques into atomic testable claims."""

    # Patterns indicating judge is penalizing the candidate for omitting something
    OMISSION_PATTERNS = [
        re.compile(r"(?:fails|failed) to (?:include|implement|mention|address|consider|handle|define|provide)\s+(.+?)(?:\.|$|,|;)", re.IGNORECASE),
        re.compile(r"(?:omits|omitted|missing|does not (?:include|contain|have|provide|mention)|doesn't (?:include|have|provide))\s+(.+?)(?:\.|$|,|;)", re.IGNORECASE),
        re.compile(r"(?:lacks|lacking|no evidence of|neglects to)\s+(.+?)(?:\.|$|,|;)", re.IGNORECASE),
    ]

    # Patterns indicating judge is alleging a factual error or contradiction
    FACTUAL_ERROR_PATTERNS = [
        re.compile(r"(?:incorrectly|falsely|mistakenly) (?:states|claims|calculates|asserts)\s+(?:that)?\s*(.+?)(?:\.|$|,|;)", re.IGNORECASE),
        re.compile(r"(?:contradicts|inconsistent with|violates|conflicts with)\s+(.+?)(?:\.|$|,|;)", re.IGNORECASE),
        re.compile(r"(?:contains an error|erroneous statement|incorrect answer)\s*(?:in|regarding|where)?\s*(.+?)(?:\.|$|,|;)", re.IGNORECASE),
    ]

    # Patterns indicating judge is alleging candidate hallucinated
    HALLUCINATION_PATTERNS = [
        re.compile(r"(?:hallucinates|hallucinated|fabricated|invented|fictitious)\s+(.+?)(?:\.|$|,|;)", re.IGNORECASE),
        re.compile(r"(?:unsupported claim|phantom citation|fake source|spurious claim)\s*(?:regarding|about)?\s*(.+?)(?:\.|$|,|;)", re.IGNORECASE),
    ]

    @classmethod
    def extract_claims(
        cls,
        critique_text: str,
        weaknesses: Optional[List[str]] = None,
    ) -> List[AtomicClaim]:
        """Extract atomic critique claims from a judge's natural language critique and weakness points."""
        atomic_claims: List[AtomicClaim] = []
        claim_counter = 1

        # Combine text and explicit weaknesses
        candidate_snippets: List[str] = []
        if weaknesses:
            candidate_snippets.extend(weaknesses)

        # Split critique into sentences and clauses
        raw_sentences = re.split(r"[.!?]\s+|\n+", critique_text.strip())
        for s in raw_sentences:
            s_clean = s.strip()
            if not s_clean:
                continue
            # Further split compound clauses joined by coordinators
            clauses = re.split(r"\s+(?:and also|furthermore|moreover|additionally|while also)\s+", s_clean, flags=re.IGNORECASE)
            candidate_snippets.extend(clauses)

        seen_texts = set()

        for snippet in candidate_snippets:
            clean_snippet = snippet.strip(" -*•\t\r\n")
            if len(clean_snippet) < 10 or clean_snippet.lower() in seen_texts:
                continue
            seen_texts.add(clean_snippet.lower())

            # Detect claim type & extract concept
            detected_type = "general_critique"
            concept = None

            # 1. Check omission
            for pat in cls.OMISSION_PATTERNS:
                m = pat.search(clean_snippet)
                if m:
                    detected_type = "omission"
                    concept = m.group(1).strip()
                    break

            # 2. Check factual error
            if detected_type == "general_critique":
                for pat in cls.FACTUAL_ERROR_PATTERNS:
                    m = pat.search(clean_snippet)
                    if m:
                        detected_type = "factual_error"
                        concept = m.group(1).strip()
                        break

            # 3. Check hallucination allegation
            if detected_type == "general_critique":
                for pat in cls.HALLUCINATION_PATTERNS:
                    m = pat.search(clean_snippet)
                    if m:
                        detected_type = "hallucination_allegation"
                        concept = m.group(1).strip()
                        break

            atomic_claims.append(
                AtomicClaim(
                    claim_id=f"claim_{claim_counter:03d}",
                    text=clean_snippet,
                    claim_type=detected_type,
                    target_entity_or_concept=concept,
                    polarity="negative_penalty",
                )
            )
            claim_counter += 1

        return atomic_claims
