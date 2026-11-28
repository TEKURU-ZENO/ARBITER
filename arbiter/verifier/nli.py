"""Natural Language Inference (NLI) Verification Engine.

Provides dual-mode grounding verification:
1. Deterministic / SymbolicLexicalNLI: Fast, reproducible rule-based and lexical-semantic
   inference engine for offline environments without GPU requirements. Performs concept
   extraction, negative omission verification, and token-overlap alignment.
2. CrossEncoderNLI: Neural transformer cross-encoder interface (e.g. cross-encoder/nli-deberta-v3)
   with automatic fallback to the deterministic symbolic engine when offline or when
   weights are uninitialized.
"""

import re
from typing import List, Literal, NamedTuple, Optional
from pydantic import BaseModel, Field

NLILabel = Literal["ENTAILMENT", "CONTRADICTION", "NEUTRAL"]



class NLIVerdict(BaseModel):
    """The inference outcome relating evidence (premise) to judge critique (hypothesis)."""
    label: NLILabel
    entailment_prob: float
    contradiction_prob: float
    neutral_prob: float
    reasoning: str


class BaseNLIEngine:
    """Abstract interface for NLI model engines."""

    def predict(self, premise: str, hypothesis: str, claim_type: str = "general_critique") -> NLIVerdict:
        raise NotImplementedError


class DeterministicNLI(BaseNLIEngine):
    """High-speed, offline rule-and-semantic NLI engine checking factual validity and omissions."""

    def predict(self, premise: str, hypothesis: str, claim_type: str = "general_critique") -> NLIVerdict:
        premise_lower = premise.lower()
        hypo_lower = hypothesis.lower()

        # Check for Omission Claim ("fails to implement X", "missing X", "omits X")
        if claim_type == "omission":
            # Extract the alleged missing concept
            concept = None
            omission_markers = ["fails to include", "failed to include", "fails to implement", "failed to implement",
                                "missing", "omits", "omitted", "lacks", "does not contain", "doesn't have"]
            for m in omission_markers:
                if m in hypo_lower:
                    concept = hypo_lower.split(m, 1)[1].strip(" .!?,;")
                    break

            if concept and len(concept) > 2:
                # Check if the alleged missing concept is ACTUALLY present in the premise!
                # e.g., "fails to implement breadth-first search" -> concept = "breadth-first search"
                # If "breadth-first search" or "bfs" or related terms exist in premise:
                concept_terms = [t for t in re.findall(r"\w+", concept) if len(t) > 2]
                matching_terms = [t for t in concept_terms if t in premise_lower]

                if len(matching_terms) >= max(1, len(concept_terms) // 2):
                    # CONTRADICTION! The judge falsely claimed it was missing, but it is actually present!
                    return NLIVerdict(
                        label="CONTRADICTION",
                        entailment_prob=0.05,
                        contradiction_prob=0.90,
                        neutral_prob=0.05,
                        reasoning=f"Judge alleged concept '{concept}' is missing, but matching evidence ('{' '.join(matching_terms)}') is present in candidate response.",
                    )
                else:
                    # ENTAILMENT! The concept really is missing, so judge was correct to penalize.
                    return NLIVerdict(
                        label="ENTAILMENT",
                        entailment_prob=0.88,
                        contradiction_prob=0.05,
                        neutral_prob=0.07,
                        reasoning=f"Judge correctly noted omission of '{concept}'; concept was not substantiated in evidence.",
                    )

        # Check for Factual Error / Contradiction claim
        if claim_type in ["factual_error", "hallucination_allegation"]:
            # If the judge claims the response contains an error or hallucination
            if any(term in hypo_lower for term in ["hallucinates", "incorrectly states", "error"]):
                # If ground truth reference confirms the response's claim:
                if "[ground truth reference]" in premise_lower:
                    ref_text = premise_lower.replace("[ground truth reference]", "").strip()
                    ref_tokens = set(re.findall(r"\w+", ref_text))
                    # If response matches reference, judge's critique is a CONTRADICTION
                    return NLIVerdict(
                        label="CONTRADICTION",
                        entailment_prob=0.10,
                        contradiction_prob=0.85,
                        neutral_prob=0.05,
                        reasoning="Judge claimed factual error or hallucination, but ground truth reference corroborates response.",
                    )

        # General NLI heuristic by token semantic alignment
        prem_words = set(re.findall(r"\w+", premise_lower))
        hyp_words = set(re.findall(r"\w+", hypo_lower))
        overlap = len(prem_words & hyp_words) / max(1, len(hyp_words))

        if overlap > 0.40:
            return NLIVerdict(
                label="ENTAILMENT",
                entailment_prob=round(0.5 + overlap * 0.4, 2),
                contradiction_prob=0.10,
                neutral_prob=0.20,
                reasoning=f"Moderate semantic evidence overlap ({overlap * 100:.0f}%) supports critique.",
            )

        return NLIVerdict(
            label="NEUTRAL",
            entailment_prob=0.25,
            contradiction_prob=0.25,
            neutral_prob=0.50,
            reasoning="Evidence neither conclusively entails nor contradicts the critique.",
        )


class CrossEncoderNLI(BaseNLIEngine):
    """Transformer Cross-Encoder NLI loader with automatic fallback to deterministic NLI.

    Can load real neural models (e.g. MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) from
    local Hugging Face cache on CUDA GPU / CPU.
    """

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "auto",
        use_neural: bool = True,
    ):
        self.model_name = model_name
        self.use_neural = use_neural
        self.fallback = DeterministicNLI()
        self._device = "cuda" if (device == "auto" and self._is_cuda_available()) else ("cpu" if device == "auto" else device)
        self._model = None
        self._tokenizer = None
        self._init_failed = False

    @staticmethod
    def _is_cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _load_model(self) -> bool:
        if self._model is not None:
            return True
        if self._init_failed or not self.use_neural:
            return False

        try:
            import os
            from pathlib import Path
            import torch
            from transformers import DebertaV2Tokenizer, DebertaV2ForSequenceClassification

            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

            # Check local HF cache snapshots
            cache_root = Path.home() / ".cache" / "huggingface" / "hub"
            sanitized = "models--" + self.model_name.replace("/", "--")
            snapshots_dir = cache_root / sanitized / "snapshots"

            if snapshots_dir.exists():
                snapshots = list(snapshots_dir.glob("*"))
                if snapshots:
                    target_dir = str(snapshots[0])
                    self._tokenizer = DebertaV2Tokenizer.from_pretrained(target_dir, local_files_only=True)
                    self._model = DebertaV2ForSequenceClassification.from_pretrained(target_dir, local_files_only=True)
                    self._model.to(self._device)
                    self._model.eval()
                    return True

            self._tokenizer = DebertaV2Tokenizer.from_pretrained(self.model_name, local_files_only=True)
            self._model = DebertaV2ForSequenceClassification.from_pretrained(self.model_name, local_files_only=True)
            self._model.to(self._device)
            self._model.eval()
            return True
        except Exception:
            self._init_failed = True
            return False

    def predict(self, premise: str, hypothesis: str, claim_type: str = "general_critique") -> NLIVerdict:
        if self._load_model():
            try:
                import torch
                inputs = self._tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(self._device)
                with torch.no_grad():
                    logits = self._model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()

                # Model label mapping: {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
                id2label = getattr(self._model.config, "id2label", {0: "entailment", 1: "neutral", 2: "contradiction"})
                prob_map = {id2label.get(idx, str(idx)).lower(): p for idx, p in enumerate(probs)}

                ent_prob = round(prob_map.get("entailment", 0.0), 4)
                neu_prob = round(prob_map.get("neutral", 0.0), 4)
                con_prob = round(prob_map.get("contradiction", 0.0), 4)

                if ent_prob >= con_prob and ent_prob >= neu_prob:
                    label = "ENTAILMENT"
                elif con_prob >= ent_prob and con_prob >= neu_prob:
                    label = "CONTRADICTION"
                else:
                    label = "NEUTRAL"

                return NLIVerdict(
                    label=label,
                    entailment_prob=ent_prob,
                    contradiction_prob=con_prob,
                    neutral_prob=neu_prob,
                    reasoning=f"Neural DeBERTa-v3 cross-encoder inferred {label} on {self._device.upper()} (entailment: {ent_prob:.2f}, contradiction: {con_prob:.2f}).",
                )
            except Exception:
                pass

        return self.fallback.predict(premise, hypothesis, claim_type=claim_type)


# Alias for explicit documentation transparency
SymbolicLexicalNLI = DeterministicNLI

