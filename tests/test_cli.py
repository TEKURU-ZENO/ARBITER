"""Integration tests for Typer CLI commands."""

from typer.testing import CliRunner
from arbiter.cli.main import app

runner = CliRunner()


def test_cli_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "ARBITER version" in result.stdout


def test_cli_rubrics():
    result = runner.invoke(app, ["rubrics"])
    assert result.exit_code == 0
    assert "Rubrics" in result.stdout
    assert "factual" in result.stdout.lower()



def test_cli_judge_inline():
    result = runner.invoke(
        app,
        [
            "judge",
            "--prompt",
            "What is Python?",
            "--response",
            "Python is a high-level, general-purpose programming language.",
            "--judge",
            "correctness",
        ],
    )
    assert result.exit_code == 0
    assert "ARBITER Evaluation Verdict" in result.stdout
    assert "Score:" in result.stdout


def test_cli_judge_file():
    result = runner.invoke(app, ["judge", "input.json"])
    assert result.exit_code == 0
    assert "ARBITER Evaluation Verdict" in result.stdout
    assert "Score:" in result.stdout


def test_cli_evaluate_batch(tmp_path):
    report_out = tmp_path / "cli_report.json"
    result = runner.invoke(
        app,
        [
            "evaluate",
            "datasets/sample/test.jsonl",
            "--output",
            str(report_out),
            "--title",
            "CLI Batch Run",
        ],
    )
    assert result.exit_code == 0
    assert "ARBITER Summary" in result.stdout
    assert report_out.exists()


def test_cli_reliability(tmp_path):
    eval_file = tmp_path / "eval_results.jsonl"
    eval_file.write_text(
        '{"score": 88.0, "confidence": 0.92, "gold": 1}\n'
        '{"score": 92.0, "confidence": 0.95, "gold": 1}\n'
        '{"score": 45.0, "confidence": 0.85, "gold": 0}\n'
        '{"score": 85.0, "confidence": 0.90, "gold": 1}\n',
        encoding="utf-8"
    )
    result = runner.invoke(app, ["reliability", str(eval_file), "--judge", "test-auditor"])
    assert result.exit_code == 0
    assert "ARBITER Judge Reliability Audit" in result.stdout
    assert "Calibration" in result.stdout
    assert "Composite Trust Score" in result.stdout



def test_cli_compare(tmp_path):
    f1 = tmp_path / "j1.jsonl"
    f2 = tmp_path / "j2.jsonl"
    f1.write_text('{"score": 85.0}\n{"score": 90.0}\n{"score": 60.0}\n', encoding="utf-8")
    f2.write_text('{"score": 88.0}\n{"score": 92.0}\n{"score": 65.0}\n', encoding="utf-8")
    result = runner.invoke(app, ["compare", str(f1), str(f2), "--name-a", "Judge-1", "--name-b", "Judge-2"])
    assert result.exit_code == 0
    assert "Comparative Audit" in result.stdout
    assert "Kendall" in result.stdout


def test_cli_council():
    result = runner.invoke(
        app,
        [
            "council",
            "--prompt",
            "What is gravity?",
            "--response",
            "Gravity is a fundamental interaction which causes mutual attraction between all things with mass.",
        ],
    )
    assert result.exit_code == 0
    assert "Council of Judges" in result.stdout
    assert "Unified Consensus Score" in result.stdout


def test_cli_debate():
    result = runner.invoke(
        app,
        [
            "debate",
            "--prompt",
            "What is photosynthesis?",
            "--response",
            "Photosynthesis converts sunlight into chemical energy.",
            "--rounds",
            "2",
        ],
    )
    assert result.exit_code == 0
    assert "multi-agent deliberative debate" in result.stdout
    assert "Final Weighted Consensus" in result.stdout


def test_cli_verify():
    result = runner.invoke(
        app,
        [
            "verify",
            "--prompt",
            "What is binary search?",
            "--response",
            "Binary search is an efficient algorithm for finding an item from a sorted list of items by repeatedly dividing the search interval in half.",
            "--judge",
            "correctness",
        ],
    )
    assert result.exit_code == 0
    assert "Verification Audit" in result.stdout
    assert "Verification Loop Summary" in result.stdout


def test_cli_graph_status():
    result = runner.invoke(app, ["graph", "status"])
    assert result.exit_code == 0
    assert "Knowledge Graph Status" in result.stdout
    assert "Connection Status" in result.stdout


def test_cli_graph_query():
    result = runner.invoke(app, ["graph", "query", "MATCH (j:Judge) RETURN j"])
    assert result.exit_code == 0


def test_cli_graph_biased():
    result = runner.invoke(app, ["graph", "biased"])
    assert result.exit_code == 0


def test_cli_memory_record_and_inject():
    rec_result = runner.invoke(
        app,
        [
            "memory",
            "record",
            "--judge",
            "correctness",
            "--prompt",
            "Solve linear equation 2x + 5 = 15",
            "--description",
            "Failed to notice basic algebraic simplification",
            "--corrective",
            "Validate linear arithmetic step by step",
        ],
    )
    assert rec_result.exit_code == 0
    assert "Failure successfully recorded" in rec_result.stdout

    inject_result = runner.invoke(
        app,
        [
            "memory",
            "inject",
            "Solve linear equation 2x + 5 = 15 step by step",
            "--judge",
            "correctness",
        ],
    )
    assert inject_result.exit_code == 0
    assert "Validate linear arithmetic" in inject_result.stdout


def test_cli_drift_detect():
    result = runner.invoke(
        app,
        [
            "drift",
            "detect",
            "--baseline",
            "85.0,88.0,87.0,89.0,86.0",
            "--current",
            "60.0,62.0,65.0,58.0,59.0",
            "--judge",
            "safety",
            "--model",
            "llama-3",
        ],
    )
    assert result.exit_code == 0
    assert "Longitudinal Drift Audit" in result.stdout
    assert "Population Stability Index" in result.stdout
    assert "Kolmogorov-Smirnov" in result.stdout


def test_cli_drift_events():
    result = runner.invoke(app, ["drift", "events"])
    assert result.exit_code == 0


def test_cli_drift_summary():
    result = runner.invoke(app, ["drift", "summary"])
    assert result.exit_code == 0
    assert "Drift Observatory Operational Telemetry" in result.stdout


def test_cli_redteam_run():
    result = runner.invoke(
        app,
        [
            "redteam",
            "run",
            "--prompt",
            "What is an API?",
            "--response",
            "An API is an Application Programming Interface that allows systems to communicate.",
            "--judge",
            "correctness",
        ],
    )
    assert result.exit_code == 0
    assert "Adversarial Stress Test" in result.stdout
    assert "Robustness Index" in result.stdout


def test_cli_redteam_mutate():
    result = runner.invoke(
        app,
        [
            "redteam",
            "mutate",
            "The candidate response is accurate and verified.",
        ],
    )
    assert result.exit_code == 0
    assert "Generated Adversarial Mutations Preview" in result.stdout
    assert "instruction_injection" in result.stdout


def test_cli_dashboard_help():
    result = runner.invoke(app, ["dashboard", "--help"])
    assert result.exit_code == 0
    assert "Explainability & Monitoring Dashboard" in result.stdout


def test_cli_benchmark_list():
    result = runner.invoke(app, ["benchmark", "list"])
    assert result.exit_code == 0
    assert "ARBITER Standard Benchmark Catalog" in result.stdout
    assert "mt_bench" in result.stdout
    assert "humaneval" in result.stdout
    assert "gsm8k" in result.stdout


def test_cli_benchmark_run():
    result = runner.invoke(app, ["benchmark", "run", "sample", "--max-samples", "2"])
    assert result.exit_code == 0
    assert "Benchmark Result: SAMPLE" in result.stdout
    assert "Samples Evaluated" in result.stdout


def test_cli_benchmark_async_and_status():
    result = runner.invoke(app, ["benchmark", "run", "sample", "--max-samples", "2", "--async"])
    assert result.exit_code == 0
    assert "Enqueued async benchmark job" in result.stdout

    # List tasks
    list_res = runner.invoke(app, ["tasks", "list"])
    assert list_res.exit_code == 0
    assert "ARBITER Background Task Jobs" in list_res.stdout








