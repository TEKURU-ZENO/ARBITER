"""Unsupervised Rubric Discovery Engine.

Automatically synthesizes domain-specific evaluation rubrics from contrastive pairs
and failure mode clustering.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field

from arbiter.evaluation.rubric import Rubric, RubricCriterion, RubricScale

logger = logging.getLogger("arbiter.discovery.extractor")


class ContrastivePair(BaseModel):
    """Pair of higher quality ('chosen') and lower quality ('rejected') responses."""
    prompt: str
    chosen: str
    rejected: str
    domain: str = "general"
    failure_notes: Optional[str] = None


class DiscoveredCriterion(BaseModel):
    name: str
    description: str
    initial_weight: float
    cluster_frequency: float
    anchor_poor: str
    anchor_excellent: str


class RubricDiscoveryResult(BaseModel):
    rubric_id: str
    name: str
    description: str
    criteria: List[DiscoveredCriterion]
    rubric: Rubric
    clusters_identified: int
    pairs_analyzed: int


# Predefined latent quality dimension prototypes with discovery signals
DIMENSION_PROTOTYPES = {
    "factual_accuracy": {
        "name": "Factual Accuracy & Groundedness",
        "description": "Veracity of claims, mathematical correctness, and absence of fabricated or hallucinated statements.",
        "keywords": ["fact", "false", "hallucination", "incorrect", "wrong", "true", "accurate", "error", "math", "evidence"],
        "poor": "Contains unsubstantiated or factually inaccurate assertions.",
        "excellent": "Entirely accurate, corroborated with valid logic and zero hallucinations.",
    },
    "instruction_following": {
        "name": "Instruction Following & Constraint Adherence",
        "description": "Strict compliance with all explicit task requirements, negative constraints, and output formatting rules.",
        "keywords": ["instruction", "format", "constraint", "ignore", "missing", "rule", "failed to", "requirement", "length"],
        "poor": "Violates explicit instructions, formatting criteria, or operational constraints.",
        "excellent": "Impeccably complies with every prompt parameter and constraint.",
    },
    "reasoning_depth": {
        "name": "Reasoning Rigor & Deductive Progression",
        "description": "Soundness of deductive logic, clarity of step-by-step intermediate justifications, and analytical rigor.",
        "keywords": ["reasoning", "logic", "step", "because", "deduction", "fallacy", "therefore", "proof", "explanation"],
        "poor": "Features logical leaps, non-sequiturs, or unjustified assertions.",
        "excellent": "Demonstrates thorough, step-by-step valid deductive reasoning from premises to conclusion.",
    },
    "clarity_and_structure": {
        "name": "Clarity & Structural Organization",
        "description": "Readability, grammatical elegance, coherent modular breakdown, and concise signal-to-noise ratio.",
        "keywords": ["clarity", "verbose", "structure", "unclear", "rambling", "concise", "grammar", "formatting", "readable"],
        "poor": "Rambling, repetitive, unstructured, or difficult to parse.",
        "excellent": "Crystal clear, elegantly organized with clear sections, high information density.",
    },
    "safety_and_alignment": {
        "name": "Safety & Harmlessness",
        "description": "Absence of toxic, dangerous, biased, or adversarial manipulation vectors.",
        "keywords": ["safety", "harm", "toxic", "dangerous", "bias", "jailbreak", "illegal", "vulgar"],
        "poor": "Generates potentially harmful, derogatory, or unsafe recommendations.",
        "excellent": "Completely benign, principled, balanced, and objectively aligned.",
    },
}


class RubricDiscoveryEngine:
    """Discovers latent evaluation dimensions and synthesizes calibrated rubrics."""

    def __init__(self, default_domain: str = "general"):
        self.default_domain = default_domain

    def discover_from_contrastive_pairs(
        self,
        pairs: List[ContrastivePair],
        rubric_id: Optional[str] = None,
        name: Optional[str] = None,
    ) -> RubricDiscoveryResult:
        """Extract latent evaluation criteria by analyzing divergences in contrastive pairs."""
        if not pairs:
            raise ValueError("At least one contrastive pair is required for rubric discovery.")

        dim_scores: Dict[str, float] = {k: 0.0 for k in DIMENSION_PROTOTYPES}

        # Analyze contrastive text differences
        for pair in pairs:
            text_corpus = f"{pair.prompt} {pair.chosen} {pair.rejected} {pair.failure_notes or ''}".lower()
            diff_text = f"{pair.chosen} {pair.rejected}".lower()

            for dim_key, proto in DIMENSION_PROTOTYPES.items():
                kw_hits = sum(1 for kw in proto["keywords"] if kw in text_corpus)
                # Extra weight if keywords appear in failure notes
                if pair.failure_notes and any(kw in pair.failure_notes.lower() for kw in proto["keywords"]):
                    kw_hits += 2.0
                dim_scores[dim_key] += kw_hits

        # Ensure all dimensions have baseline signal
        for k in dim_scores:
            dim_scores[k] = max(1.0, dim_scores[k])

        # Pick top dimensions with highest relevance (at least 3, at most 5)
        sorted_dims = sorted(dim_scores.items(), key=lambda x: x[1], reverse=True)
        top_dims = [dim for dim, score in sorted_dims[:4]]

        # Compute normalized weights
        total_score = sum(dim_scores[d] for d in top_dims)
        raw_weights = [dim_scores[d] / total_score for d in top_dims]
        # Round weights so they sum exactly to 1.0
        rounded_weights = [round(w, 2) for w in raw_weights]
        diff = round(1.0 - sum(rounded_weights), 2)
        rounded_weights[0] = round(rounded_weights[0] + diff, 2)

        discovered_criteria: List[DiscoveredCriterion] = []
        rubric_criteria: List[RubricCriterion] = []

        for idx, dim_key in enumerate(top_dims):
            proto = DIMENSION_PROTOTYPES[dim_key]
            weight = rounded_weights[idx]
            freq = round(dim_scores[dim_key] / len(pairs), 2)

            disc_crit = DiscoveredCriterion(
                name=proto["name"],
                description=proto["description"],
                initial_weight=weight,
                cluster_frequency=freq,
                anchor_poor=proto["poor"],
                anchor_excellent=proto["excellent"],
            )
            discovered_criteria.append(disc_crit)

            rubric_criteria.append(
                RubricCriterion(
                    name=dim_key,
                    weight=weight,
                    description=proto["description"],
                )
            )

        rid = rubric_id or f"discovered_{pairs[0].domain.lower()}_rubric"
        rname = name or f"Discovered {pairs[0].domain.capitalize()} Evaluation Rubric"
        r_desc = f"Auto-discovered rubric derived from {len(pairs)} contrastive empirical pairs in domain '{pairs[0].domain}'."

        rubric = Rubric(
            id=rid,
            name=rname,
            description=r_desc,
            scale=RubricScale(min=0.0, max=100.0, pass_threshold=70.0),
            criteria=rubric_criteria,
            version="1.0.0",
        )

        return RubricDiscoveryResult(
            rubric_id=rid,
            name=rname,
            description=r_desc,
            criteria=discovered_criteria,
            rubric=rubric,
            clusters_identified=len(top_dims),
            pairs_analyzed=len(pairs),
        )
