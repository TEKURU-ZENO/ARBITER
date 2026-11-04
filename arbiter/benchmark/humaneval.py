"""HumanEval Python Code Generation Benchmark Evaluator."""

from __future__ import annotations

import ast
import contextlib
import io
import logging
import multiprocessing
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel

from arbiter.models.mock import MockModelInterface

logger = logging.getLogger("arbiter.benchmark.humaneval")


class HumanEvalItemResult(BaseModel):
    task_id: str
    passed: bool
    status: str  # "passed", "failed", "timeout", "syntax_error", "runtime_error"
    error_message: Optional[str] = None
    execution_time: float
    code_evaluated: str


class HumanEvalReport(BaseModel):
    benchmark_name: str = "humaneval"
    target_model: str
    sample_count: int
    passed_count: int
    pass_at_1: float  # [0.0 - 1.0]
    pass_at_1_percent: float  # [0.0 - 100.0]
    item_results: List[HumanEvalItemResult]


def _safe_exec_code(full_code: str, entry_point: str, timeout_seconds: float = 3.0) -> tuple[bool, str, Optional[str]]:
    """Execute code with check(candidate) harness under a strict timeout."""
    # First syntax check
    try:
        ast.parse(full_code)
    except SyntaxError as e:
        return False, "syntax_error", f"SyntaxError: {e}"

    # Execution wrapper
    def _run() -> None:
        exec_globals: Dict[str, Any] = {
            "__builtins__": __builtins__,
        }
        # Run code that defines function and test harness
        exec(full_code, exec_globals)
        check_fn = exec_globals.get("check")
        candidate_fn = exec_globals.get(entry_point)
        if not check_fn:
            raise RuntimeError("Test harness 'check' function missing from test definition.")
        if not candidate_fn:
            raise RuntimeError(f"Candidate function '{entry_point}' not found in executed code.")
        check_fn(candidate_fn)

    start_t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run)
        try:
            future.result(timeout=timeout_seconds)
            return True, "passed", None
        except FuturesTimeoutError:
            return False, "timeout", f"Execution timed out after {timeout_seconds}s"
        except AssertionError as ae:
            return False, "failed", f"AssertionError: {ae or 'assertion failed'}"
        except Exception as ex:
            return False, "runtime_error", f"{type(ex).__name__}: {ex}"


class HumanEvalEvaluator:
    """Evaluates Python code synthesis on OpenAI HumanEval benchmark."""

    def __init__(
        self,
        target_model: Optional[Any] = None,
        timeout_seconds: float = 3.0,
    ):
        self.target_model = target_model or MockModelInterface(name="codegen-model")
        self.timeout_seconds = timeout_seconds

    def evaluate_item(
        self,
        item: Dict[str, Any],
        completion: Optional[str] = None,
    ) -> HumanEvalItemResult:
        """Evaluate a single HumanEval task item."""
        task_id = item.get("task_id", "unknown")
        prompt = item.get("prompt", "")
        test_harness = item.get("test", "")
        entry_point = item.get("entry_point", "")

        # If no completion provided, use canonical_solution if available or mock completion
        if completion is None:
            if "canonical_solution" in item:
                completion = item["canonical_solution"]
            else:
                completion = self.target_model.generate_text(prompt)

        # Build full executable script: prompt + completion + test + check call
        full_code = f"{prompt}\n{completion}\n\n{test_harness}\n"

        start_time = time.perf_counter()
        passed, status, error_msg = _safe_exec_code(
            full_code=full_code,
            entry_point=entry_point,
            timeout_seconds=self.timeout_seconds,
        )
        elapsed = round(time.perf_counter() - start_time, 4)

        return HumanEvalItemResult(
            task_id=task_id,
            passed=passed,
            status=status,
            error_message=error_msg,
            execution_time=elapsed,
            code_evaluated=full_code,
        )

    def evaluate_suite(
        self,
        items: List[Dict[str, Any]],
        completions: Optional[Dict[str, str]] = None,
        target_model_name: str = "codegen-llm",
    ) -> HumanEvalReport:
        """Execute full HumanEval evaluation suite and calculate pass@1 metric."""
        item_results: List[HumanEvalItemResult] = []

        for item in items:
            t_id = item.get("task_id", "")
            comp = completions.get(t_id) if completions else None
            res = self.evaluate_item(item, completion=comp)
            item_results.append(res)

        sample_count = len(item_results)
        passed_count = sum(1 for r in item_results if r.passed)
        pass_at_1 = round(passed_count / sample_count, 4) if sample_count > 0 else 0.0

        return HumanEvalReport(
            target_model=target_model_name,
            sample_count=sample_count,
            passed_count=passed_count,
            pass_at_1=pass_at_1,
            pass_at_1_percent=round(pass_at_1 * 100.0, 2),
            item_results=item_results,
        )
