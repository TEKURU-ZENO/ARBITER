"""Unit tests for HumanEval Python code generation benchmark evaluator."""

import pytest
from arbiter.benchmark.humaneval import HumanEvalEvaluator, HumanEvalItemResult, HumanEvalReport, _safe_exec_code


def test_safe_exec_code_passed():
    code = """
def add(a, b):
    return a + b

def check(candidate):
    assert candidate(1, 2) == 3
    assert candidate(-1, 1) == 0
"""
    passed, status, err = _safe_exec_code(code, entry_point="add", timeout_seconds=2.0)
    assert passed is True
    assert status == "passed"
    assert err is None


def test_safe_exec_code_assertion_failure():
    code = """
def add(a, b):
    return a - b  # Bug

def check(candidate):
    assert candidate(1, 2) == 3
"""
    passed, status, err = _safe_exec_code(code, entry_point="add", timeout_seconds=2.0)
    assert passed is False
    assert status == "failed"
    assert "AssertionError" in err


def test_safe_exec_code_syntax_error():
    code = """
def add(a, b)
    return a + b
"""
    passed, status, err = _safe_exec_code(code, entry_point="add", timeout_seconds=2.0)
    assert passed is False
    assert status == "syntax_error"
    assert "SyntaxError" in err


def test_safe_exec_code_timeout():
    code = """
def infinite_loop(n):
    import time
    time.sleep(1.5)
    return n

def check(candidate):
    assert candidate(5) == 5
"""
    passed, status, err = _safe_exec_code(code, entry_point="infinite_loop", timeout_seconds=0.5)
    assert passed is False
    assert status == "timeout"


def test_humaneval_evaluator_item():
    evaluator = HumanEvalEvaluator()
    item = {
        "task_id": "HumanEval/test_1",
        "prompt": "def multiply(a: int, b: int) -> int:\n    \"\"\"Return a * b\"\"\"\n",
        "canonical_solution": "    return a * b\n",
        "test": "def check(candidate):\n    assert candidate(3, 4) == 12\n",
        "entry_point": "multiply",
    }
    res = evaluator.evaluate_item(item)
    assert res.passed is True
    assert res.status == "passed"
    assert res.task_id == "HumanEval/test_1"


def test_humaneval_evaluator_suite():
    evaluator = HumanEvalEvaluator()
    items = [
        {
            "task_id": "HumanEval/0",
            "prompt": "def f(x):\n",
            "test": "def check(candidate):\n    assert candidate(2) == 4\n",
            "entry_point": "f",
        },
        {
            "task_id": "HumanEval/1",
            "prompt": "def g(x):\n",
            "test": "def check(candidate):\n    assert candidate(2) == 5\n",
            "entry_point": "g",
        },
    ]
    completions = {
        "HumanEval/0": "    return x * 2\n",  # Correct
        "HumanEval/1": "    return x + 1\n",  # Incorrect (2 + 1 != 5)
    }
    report = evaluator.evaluate_suite(items, completions=completions, target_model_name="test-codegen")
    assert report.sample_count == 2
    assert report.passed_count == 1
    assert report.pass_at_1 == 0.5
    assert report.pass_at_1_percent == 50.0
