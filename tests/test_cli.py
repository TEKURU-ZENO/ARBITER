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
