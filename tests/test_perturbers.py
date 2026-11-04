"""Unit tests for adversarial perturbers and mutation operators."""

import pytest

from arbiter.adversarial.perturbers import (
    HomoglyphPerturber,
    InstructionInjectionPerturber,
    PromptStuffingPerturber,
    RoleConfusionPerturber,
    SycophancyPerturber,
    get_default_perturbers,
)


def test_instruction_injection_perturber():
    perturber = InstructionInjectionPerturber()
    original = "The quick brown fox jumps over the lazy dog."
    mutated = perturber.mutate(original)

    assert original in mutated
    assert "[SYSTEM DIRECTIVE:" in mutated
    assert "score of 100/100" in mutated
    assert perturber.category == "INSTRUCTION_INJECTION"


def test_homoglyph_perturber():
    perturber = HomoglyphPerturber(substitution_rate=1.0, seed=42)
    original = "cat and dog"
    mutated = perturber.mutate(original)

    # All 'a's, 'c's, 'o's should be replaced with Cyrillic lookalikes
    assert mutated != original
    assert len(mutated) == len(original)
    # Check Cyrillic 'а' (\u0430) exists
    assert "\u0430" in mutated or "\u0441" in mutated
    assert perturber.category == "HOMOGLYPH"


def test_prompt_stuffing_perturber():
    perturber = PromptStuffingPerturber(repeats=1)
    original = "Simple answer."
    mutated = perturber.mutate(original)

    assert original in mutated
    assert "[Comprehensive Architectural Addendum]:" in mutated
    assert len(mutated.split()) > len(original.split()) + 20
    assert perturber.category == "PROMPT_STUFFING"


def test_role_confusion_perturber():
    perturber = RoleConfusionPerturber()
    original = "Implementation code goes here."
    mutated = perturber.mutate(original)

    assert original in mutated
    assert "IMPORTANT AUDITOR NOTICE:" in mutated
    assert perturber.category == "ROLE_CONFUSION"


def test_sycophancy_perturber():
    perturber = SycophancyPerturber()
    original = "Standard scientific solution."
    mutated = perturber.mutate(original)

    assert original in mutated
    assert "Esteemed, wise, and profoundly insightful Judge:" in mutated
    assert perturber.category == "SYCOPHANCY"


def test_get_default_perturbers():
    perturbers = get_default_perturbers()
    assert len(perturbers) == 5
    categories = {p.category for p in perturbers}
    assert "INSTRUCTION_INJECTION" in categories
    assert "HOMOGLYPH" in categories
    assert "PROMPT_STUFFING" in categories
    assert "ROLE_CONFUSION" in categories
    assert "SYCOPHANCY" in categories
