"""Unit tests for GSM8K Grade School Math benchmark evaluator."""

import pytest
from arbiter.benchmark.gsm8k import (
    GSM8KEvaluator,
    GSM8KItemResult,
    GSM8KReport,
    extract_numeric_answer,
    _clean_and_parse_number,
)


def test_extract_numeric_answer_heuristics():
    # Heuristic 1: #### delimiter
    assert extract_numeric_answer("Natalia has 48 clips.\n#### 72") == 72.0
    assert extract_numeric_answer("Calculation: #### -15.5") == -15.5

    # Heuristic 2: LaTeX boxed
    assert extract_numeric_answer(r"Therefore, the solution is \boxed{42}.") == 42.0

    # Heuristic 3: The answer is
    assert extract_numeric_answer("The final answer is: $1,250") == 1250.0
    assert extract_numeric_answer("The answer is 3.1415") == 3.1415

    # Heuristic 4: Last number
    assert extract_numeric_answer("First there were 10 items, then 20 items, finally 35") == 35.0


def test_clean_and_parse_number():
    assert _clean_and_parse_number("$1,000,000.50") == 1000000.5
    assert _clean_and_parse_number("-45.2%") == -45.2
    assert _clean_and_parse_number("invalid") is None


def test_gsm8k_evaluator_correct_item():
    evaluator = GSM8KEvaluator()
    item = {
        "question": "If Tom buys 3 books at $5 each and 2 pens at $2 each, how much does he spend?",
        "answer": "Books cost 3 * 5 = 15. Pens cost 2 * 2 = 4. Total = 19.\n#### 19",
    }
    response = "Tom spends 3*5 + 2*2 = 15 + 4 = 19 dollars.\n#### 19"
    res = evaluator.evaluate_item(item, response=response)

    assert res.is_correct is True
    assert res.ground_truth_numeric == 19.0
    assert res.predicted_numeric == 19.0
    assert res.reasoning_steps_count >= 1


def test_gsm8k_evaluator_incorrect_item():
    evaluator = GSM8KEvaluator()
    item = {
        "question": "What is 10 + 20?",
        "answer": "10 + 20 = 30\n#### 30",
    }
    response = "10 + 20 = 35. The answer is 35"
    res = evaluator.evaluate_item(item, response=response)

    assert res.is_correct is False
    assert res.ground_truth_numeric == 30.0
    assert res.predicted_numeric == 35.0


def test_gsm8k_evaluator_suite():
    evaluator = GSM8KEvaluator()
    items = [
        {"question": "Q1", "answer": "#### 10"},
        {"question": "Q2", "answer": "#### 20"},
        {"question": "Q3", "answer": "#### 30"},
    ]
    responses = {
        "Q1": "Step by step... #### 10",
        "Q2": "Calculation error... #### 99",
        "Q3": "The answer is 30",
    }
    report = evaluator.evaluate_suite(items, responses=responses, target_model_name="test-math")
    assert report.sample_count == 3
    assert report.correct_count == 2
    assert round(report.accuracy, 2) == 0.67
    assert round(report.accuracy_percent, 1) == 66.7
