"""ARBITER Command-Line Interface (CLI)."""

import json
from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from arbiter import __version__
from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.evaluation.rubric import RubricLoader
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.judges.rubric_judge import RubricJudge

app = typer.Typer(
    name="arbiter",
    help="ARBITER: Next-Generation Trust Infrastructure for LLM Evaluation.",
    add_completion=False,
)
console = Console()


def _resolve_judge(judge_name: str, rubric_id: Optional[str] = None):
    normalized = judge_name.lower()
    if normalized == "reasoning":
        return ReasoningJudge(rubric=rubric_id or "chain_of_thought")
    elif normalized == "correctness":
        return CorrectnessJudge(rubric=rubric_id or "factual_correctness")
    else:
        return RubricJudge(name=judge_name, rubric=rubric_id or "factual_correctness")


@app.command("version")
def version_cmd():
    """Print ARBITER version."""
    console.print(f"[bold cyan]ARBITER[/bold cyan] version [bold green]{__version__}[/bold green]")


@app.command("rubrics")
def list_rubrics_cmd(
    config: str = typer.Option("configs/rubrics.yaml", "--config", "-c", help="Path to rubrics YAML file.")
):
    """List all available evaluation rubrics and criteria."""
    try:
        rubrics = RubricLoader.load_from_file(config)
        table = Table(title="ARBITER Registered Rubrics", border_style="cyan")
        table.add_column("Rubric ID", style="bold yellow")
        table.add_column("Name", style="bold white")
        table.add_column("Criteria Count", justify="center")
        table.add_column("Pass Threshold", justify="center", style="green")
        table.add_column("Description")

        for r_id, r in rubrics.items():
            table.add_row(
                r_id,
                r.name,
                str(len(r.criteria)),
                f"{r.scale.pass_threshold:.0f}/100",
                r.description,
            )
        console.print(table)
    except Exception as e:
        console.print(f"[bold red]Error loading rubrics:[/bold red] {e}")
        raise typer.Exit(code=1)


@app.command("judge")
def judge_cmd(
    target: Optional[str] = typer.Argument(None, help="Path to input JSON file or prompt string."),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Target prompt if not using file."),
    response: Optional[str] = typer.Option(None, "--response", "-r", help="Candidate response if not using file."),
    reference: Optional[str] = typer.Option(None, "--reference", help="Ground truth reference answer."),
    judge_name: str = typer.Option("correctness", "--judge", "-j", help="Judge persona (correctness, reasoning)."),
    rubric_id: Optional[str] = typer.Option(None, "--rubric", help="Rubric ID."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Path to save output JSON or HTML report."),
):
    """Evaluate a single target input or prompt using specified judge."""
    eval_prompt = prompt
    eval_response = response
    eval_reference = reference
    eval_context = None

    if target:
        target_path = Path(target)
        if target_path.exists() and target_path.is_file():
            # Load from JSON file
            try:
                with open(target_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                eval_prompt = data.get("prompt", eval_prompt)
                eval_response = data.get("response", eval_response)
                eval_reference = data.get("reference", eval_reference)
                eval_context = data.get("context", eval_context)
                if "judge" in data and not judge_name:
                    judge_name = data["judge"]
                if "rubric" in data and not rubric_id:
                    rubric_id = data["rubric"]
            except Exception as e:
                console.print(f"[bold red]Failed to read JSON input file:[/bold red] {e}")
                raise typer.Exit(code=1)
        else:
            if not eval_prompt:
                eval_prompt = target

    if not eval_prompt or not eval_response:
        console.print("[bold red]Error:[/bold red] Both prompt and response are required for evaluation.")
        console.print("Provide an input.json file or use --prompt and --response options.")
        raise typer.Exit(code=1)

    judge = _resolve_judge(judge_name, rubric_id)
    pipeline = EvaluationPipeline(judge=judge)

    with console.status("[bold cyan]Evaluating with ARBITER Judge...[/bold cyan]"):
        verdict = pipeline.evaluate(
            prompt=eval_prompt,
            response=eval_response,
            reference=eval_reference,
            context=eval_context,
        )

    # Display Rich scorecard
    color = "green" if verdict.passed else "red"
    panel_content = [
        f"[bold]Judge:[/bold] {verdict.judge_name} ({verdict.judge_type})",
        f"[bold]Score:[/bold] [{color}]{verdict.score:.1f} / 100[/{color}] (Passed: {verdict.passed})",
        f"[bold]Confidence:[/bold] {verdict.confidence * 100:.0f}%",
        f"[bold]Latency:[/bold] {verdict.latency_ms:.1f} ms",
        "",
        f"[bold]Explanation:[/bold]\n{verdict.explanation}",
    ]

    if verdict.criteria_breakdown:
        panel_content.append("\n[bold]Criteria Breakdown:[/bold]")
        for c_name, c_score in verdict.criteria_breakdown.items():
            panel_content.append(f"  * {c_name}: [cyan]{c_score:.1f}[/cyan]")


    if verdict.strengths:
        panel_content.append("\n[bold green]Strengths:[/bold green]")
        for s in verdict.strengths:
            panel_content.append(f"  [+] {s}")

    if verdict.weaknesses:
        panel_content.append("\n[bold red]Weaknesses:[/bold red]")
        for w in verdict.weaknesses:
            panel_content.append(f"  [-] {w}")


    console.print(
        Panel(
            "\n".join(panel_content),
            title="[bold yellow]ARBITER Evaluation Verdict[/bold yellow]",
            border_style=color,
        )
    )

    if output:
        out_path = Path(output)
        if out_path.suffix.lower() == ".html":
            report = pipeline._compile_report([verdict], title="ARBITER Single Verdict")
            report.save_html(out_path)
            console.print(f"[bold green]HTML report saved to:[/bold green] {out_path}")
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(verdict.model_dump_json(indent=2))
            console.print(f"[bold green]JSON verdict saved to:[/bold green] {out_path}")


@app.command("evaluate")
def evaluate_cmd(
    input_file: str = typer.Argument(..., help="Path to input JSON or JSONL file with batch samples."),
    judge_name: str = typer.Option("correctness", "--judge", "-j", help="Judge persona to evaluate."),
    rubric_id: Optional[str] = typer.Option(None, "--rubric", "-r", help="Rubric ID to apply."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="File path to save JSON or HTML report."),
    title: str = typer.Option("Batch Evaluation Report", "--title", "-t", help="Report title."),
):
    """Run batch evaluation over a dataset of prompt/response instances."""
    in_path = Path(input_file)
    if not in_path.exists():
        console.print(f"[bold red]File not found:[/bold red] {input_file}")
        raise typer.Exit(code=1)

    items = []
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            if in_path.suffix.lower() == ".jsonl":
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
            else:
                data = json.load(f)
                items = data if isinstance(data, list) else [data]
    except Exception as e:
        console.print(f"[bold red]Failed to parse input dataset:[/bold red] {e}")
        raise typer.Exit(code=1)

    console.print(f"Loaded [bold cyan]{len(items)}[/bold cyan] evaluation instances.")
    judge = _resolve_judge(judge_name, rubric_id)
    pipeline = EvaluationPipeline(judge=judge)

    with console.status("[bold cyan]Evaluating dataset...[/bold cyan]"):
        report = pipeline.evaluate_batch(items, title=title)

    table = Table(title=f"ARBITER Summary: {title}", border_style="green")
    table.add_column("Total Evaluated", justify="center")
    table.add_column("Mean Score", justify="center", style="bold cyan")
    table.add_column("Pass Rate", justify="center", style="bold green")
    table.add_column("Mean Confidence", justify="center")

    table.add_row(
        str(report.total_evaluations),
        f"{report.mean_score:.1f} / 100",
        f"{report.pass_rate * 100:.1f}%",
        f"{report.mean_confidence * 100:.1f}%",
    )
    console.print(table)

    if output:
        out_p = Path(output)
        if out_p.suffix.lower() == ".html":
            report.save_html(out_p)
            console.print(f"[bold green]HTML report generated:[/bold green] {out_p}")
        else:
            report.save_json(out_p)
            console.print(f"[bold green]JSON report saved:[/bold green] {out_p}")


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Bind socket host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind socket port."),
    reload: bool = typer.Option(False, "--reload", help="Enable live auto-reload."),
):
    """Launch the ARBITER FastAPI gateway server."""
    import uvicorn

    console.print(f"[bold green]Starting ARBITER API Gateway on http://{host}:{port}[/bold green]")
    uvicorn.run("arbiter.api.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
