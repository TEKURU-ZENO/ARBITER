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

from arbiter.verifier.hallucination import GroundedVerifier, VerificationAudit
from arbiter.verifier.claim_extractor import CritiqueClaimExtractor
from arbiter.debate.council import JudgeCouncil, CouncilVerdict

from arbiter.debate.debate_engine import DeliberativeDebateEngine
from arbiter.evaluation.reliability import JudgeReliabilityAnalyzer, JudgeReliabilityReport

from arbiter.metrics.cohen import compute_cohen_kappa
from arbiter.metrics.correlation import compute_correlations
from arbiter.graph.neo4j import Neo4jGraphStore
from arbiter.graph.queries import (
    find_most_biased_judges,
    find_judge_disagreements,
    find_failure_clusters_by_domain,
    get_judge_trust_fingerprint,
)
from arbiter.memory.graphrag import GraphRAGMemory
from arbiter.drift.detector import DriftObservatory, DriftEvent
from arbiter.adversarial.suite import RedTeamSuite
from arbiter.adversarial.perturbers import get_default_perturbers
from arbiter.benchmark.datasets import DatasetLoader
from arbiter.benchmark.runner import BenchmarkRunner
from arbiter.benchmark.ablation import CouncilAblationStudy
from arbiter.benchmark.external import ExternalBenchmarkRunner
from arbiter.tasks.jobs import get_job_manager

from arbiter.tasks.worker import submit_async_benchmark, start_worker
from arbiter.discovery.extractor import ContrastivePair, RubricDiscoveryEngine
from arbiter.discovery.tuner import RubricAutoTuner, TuningObservation

app = typer.Typer(
    name="arbiter",
    help="ARBITER: Next-Generation Trust Infrastructure for LLM Evaluation.",
    add_completion=False,
)
graph_app = typer.Typer(help="Neo4j Knowledge Graph topology and query operations.")
memory_app = typer.Typer(help="GraphRAG memory and negative constraint injection.")
drift_app = typer.Typer(help="Longitudinal Drift Observatory and alerting operations.")
redteam_app = typer.Typer(help="Adversarial Red Teaming and robustness stress testing.")
benchmark_app = typer.Typer(help="Standardized Benchmarking Suite operations.")
tasks_app = typer.Typer(help="Distributed task worker and job operations.")
rubric_app = typer.Typer(help="Rubric management, unsupervised discovery, and weight auto-tuning.")
train_app = typer.Typer(help="Train real neural judge models on GPU and calibrate rubrics.")
app.add_typer(graph_app, name="graph")
app.add_typer(memory_app, name="memory")
app.add_typer(drift_app, name="drift")
app.add_typer(redteam_app, name="redteam")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(tasks_app, name="tasks")
app.add_typer(rubric_app, name="rubric")
app.add_typer(train_app, name="train")

_CLI_DRIFT_OBSERVATORY = DriftObservatory()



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


@rubric_app.command("list")
def rubric_list_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Path to custom rubrics.yaml."),
):
    """List available standardized evaluation rubrics."""
    list_rubrics_cmd(config=config or "configs/rubrics.yaml")



@rubric_app.command("discover")
def rubric_discover_cmd(
    file: Optional[str] = typer.Option(None, "--file", "-f", help="JSON file containing contrastive pairs."),
    domain: str = typer.Option("general", "--domain", "-d", help="Domain category."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Filepath to write synthesized rubric YAML or JSON."),
):
    """Unsupervised discovery of evaluation criteria from contrastive pairs."""
    engine = RubricDiscoveryEngine(default_domain=domain)

    if file and Path(file).exists():
        with open(file, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        pairs_data = raw_data if isinstance(raw_data, list) else raw_data.get("pairs", [])
        pairs = [
            ContrastivePair(
                prompt=p.get("prompt", ""),
                chosen=p.get("chosen", ""),
                rejected=p.get("rejected", ""),
                domain=p.get("domain", domain),
                failure_notes=p.get("failure_notes"),
            )
            for p in pairs_data
        ]
    else:
        # Generate representative sample pairs
        console.print("[dim]No input file specified. Using built-in contrastive pairs for discovery demo.[/dim]")
        pairs = [
            ContrastivePair(
                prompt="Explain the difference between TCP and UDP.",
                chosen="TCP is connection-oriented and guarantees ordered delivery via handshakes. UDP is connectionless and minimizes latency without packet retransmission.",
                rejected="TCP and UDP are both networking things. UDP is faster because it does not have any errors. TCP is slower and always fails on mobile.",
                domain=domain,
                failure_notes="Factually incorrect claim about UDP having no errors; vague definitions.",
            ),
            ContrastivePair(
                prompt="Write a Python function to compute factorial and include docstring.",
                chosen="def factorial(n: int) -> int:\n    \"\"\"Compute factorial of n.\"\"\"\n    return 1 if n <= 1 else n * factorial(n - 1)",
                rejected="def fact(n):\n    return n * fact(n-1) # Missing base case, recursion error, no docstring",
                domain=domain,
                failure_notes="Missing base case causes infinite recursion; violated explicit instruction to include docstring.",
            ),
        ]

    res = engine.discover_from_contrastive_pairs(pairs)

    table = Table(title=f"Discovered Rubric: {res.name}")
    table.add_column("Criterion", style="bold cyan")
    table.add_column("Weight", style="green")
    table.add_column("Frequency", style="yellow")
    table.add_column("Description")

    for c in res.criteria:
        table.add_row(
            c.name,
            f"{c.initial_weight * 100:.0f}%",
            f"{c.cluster_frequency:.2f}",
            c.description,
        )

    console.print(table)
    console.print(Panel(res.rubric.format_as_prompt_section(), title="Synthesized Prompt Section"))

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            if out_path.suffix in [".yaml", ".yml"]:
                import yaml
                yaml.dump({"rubrics": {res.rubric.id: res.rubric.model_dump()}}, f)
            else:
                json.dump(res.rubric.model_dump(), f, indent=2)
        console.print(f"[bold green]Saved discovered rubric to: {output}[/bold green]")


@rubric_app.command("tune")
def rubric_tune_cmd(
    rubric_id: str = typer.Option("factual_correctness", "--rubric", "-r", help="ID of rubric to auto-tune."),
    observations_file: Optional[str] = typer.Option(None, "--observations", "-i", help="JSON file with criteria scores and ground truth."),
    prune: bool = typer.Option(True, "--prune/--no-prune", help="Prune criteria with low weight."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Filepath to write tuned rubric JSON/YAML."),
):
    """Auto-tune rubric criteria weights against empirical ground-truth scores."""
    rubric = RubricLoader.get_rubric(rubric_id)
    tuner = RubricAutoTuner()

    if observations_file and Path(observations_file).exists():
        with open(observations_file, "r", encoding="utf-8") as f:
            raw_obs = json.load(f)
        obs_list = raw_obs if isinstance(raw_obs, list) else raw_obs.get("observations", [])
        observations = [
            TuningObservation(
                sample_id=o.get("sample_id"),
                criteria_scores=o.get("criteria_scores", {}),
                ground_truth_score=float(o.get("ground_truth_score", 50.0)),
            )
            for o in obs_list
        ]
    else:
        console.print("[dim]No observations file specified. Generating representative empirical calibration dataset...[/dim]")
        # Synthesize 10 sample observations
        crit_names = [c.name for c in rubric.criteria]
        observations = []
        for i in range(12):
            scores = {name: round(50.0 + (i * 3.5) % 45.0, 1) for name in crit_names}
            # Gold target strongly correlates with the first criterion
            target = min(100.0, max(0.0, scores[crit_names[0]] * 0.8 + 15.0))
            observations.append(TuningObservation(sample_id=f"sample_{i}", criteria_scores=scores, ground_truth_score=target))

    res = tuner.tune_weights(rubric, observations, prune_uninformative=prune)

    table = Table(title=f"Rubric Weight Calibration: {rubric.name}")
    table.add_column("Criterion", style="bold cyan")
    table.add_column("Original Weight", style="yellow")
    table.add_column("Calibrated Weight", style="green")

    for name, orig_w in res.original_weights.items():
        new_w = res.optimized_weights.get(name, 0.0)
        status = "[red]PRUNED[/red]" if name in res.pruned_criteria else f"{new_w * 100:.1f}%"
        table.add_row(name, f"{orig_w * 100:.1f}%", status)

    console.print(table)

    metrics_table = Table(title="Optimization Diagnostic Metrics")
    metrics_table.add_column("Metric", style="bold cyan")
    metrics_table.add_column("Before Tuning", style="yellow")
    metrics_table.add_column("After Tuning", style="bold green")

    metrics_table.add_row("Mean Squared Error (MSE)", f"{res.mse_before:.3f}", f"{res.mse_after:.3f}")
    metrics_table.add_row("Pearson Correlation (r)", f"{res.correlation_before:.3f}", f"{res.correlation_after:.3f}")
    console.print(metrics_table)

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res.tuned_rubric.model_dump(), f, indent=2)
        console.print(f"[bold green]Saved calibrated rubric to: {output}[/bold green]")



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


@app.command("reliability")
def reliability_cmd(
    input_file: str = typer.Argument(..., help="Path to evaluation results JSON or JSONL file."),
    judge_name: str = typer.Option("default-judge", "--judge", "-j", help="Judge name to audit."),
    pass_threshold: float = typer.Option(70.0, "--pass-threshold", help="Passing score threshold."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="File to save JSON reliability report."),
):
    """Generate statistical reliability audit: Agreement, Variance, ECE, Confidence, and Trust Score."""
    in_path = Path(input_file)
    if not in_path.exists():
        console.print(f"[bold red]File not found:[/bold red] {input_file}")
        raise typer.Exit(code=1)

    scores = []
    confidences = []
    gold_labels = []

    try:
        with open(in_path, "r", encoding="utf-8") as f:
            if in_path.suffix.lower() == ".jsonl":
                for line in f:
                    line = line.strip()
                    if line:
                        d = json.loads(line)
                        scores.append(float(d.get("score", 75.0)))
                        confidences.append(float(d.get("confidence", 0.90)))
                        if "gold" in d or "ground_truth" in d:
                            gold_labels.append(1 if d.get("gold", d.get("ground_truth")) else 0)
            else:
                data = json.load(f)
                items = data.get("verdicts", data) if isinstance(data, dict) else data
                for it in items:
                    scores.append(float(it.get("score", 75.0)))
                    confidences.append(float(it.get("confidence", 0.90)))
                    if "gold" in it or "ground_truth" in it:
                        gold_labels.append(1 if it.get("gold", it.get("ground_truth")) else 0)
    except Exception as e:
        console.print(f"[bold red]Failed to load results file:[/bold red] {e}")
        raise typer.Exit(code=1)

    if not scores:
        console.print("[bold red]No valid score instances found in input.[/bold red]")
        raise typer.Exit(code=1)

    report = JudgeReliabilityAnalyzer.analyze(
        judge_name=judge_name,
        predicted_scores=scores,
        predicted_confidences=confidences,
        ground_truth_labels=gold_labels if gold_labels else None,
        pass_threshold=pass_threshold,
    )

    # Output formatted Rich Reliability Report
    tier_color = "green" if report.trust_score >= 90 else ("yellow" if report.trust_score >= 80 else "red")
    table = Table(title=f"ARBITER Judge Reliability Audit: {report.judge_name}", border_style="cyan")
    table.add_column("Reliability Dimension", style="bold white")
    table.add_column("Empirical Metric", style="bold cyan", justify="center")
    table.add_column("Target / Ideal Benchmark", style="dim", justify="center")

    table.add_row("Sample Size", str(report.sample_size), "N >= 30")
    table.add_row("Chance-Adjusted Agreement (Kappa)", f"{report.cohen_kappa * 100:.1f}%", "> 85.0%")
    table.add_row("Observed Agreement", f"{report.agreement_rate:.1f}%", "> 90.0%")
    table.add_row("Score Variance", f"{report.score_variance:.2f}", "< 5.0")
    table.add_row("Expected Calibration Error (ECE)", f"{report.ece:.4f}", "< 0.05")
    table.add_row("Maximum Calibration Error (MCE)", f"{report.mce:.4f}", "< 0.15")
    table.add_row("Bootstrap 95% CI", f"[{report.bootstrap_ci[0]:.1f}, {report.bootstrap_ci[1]:.1f}]", "Narrow Spread")
    table.add_row("Bayesian Credible Interval", f"[{report.bayesian_credible_interval[0]:.1f}, {report.bayesian_credible_interval[1]:.1f}]", "Narrow Spread")
    table.add_row("Calibrated Bias-Adjusted Score", f"{report.calibrated_adjusted_score:.1f}%", "Unbiased estimate")
    table.add_row("False Positive Rate (FPR)", f"{report.false_positive_rate * 100:.1f}%", "< 10.0%")
    table.add_row("False Negative Rate (FNR)", f"{report.false_negative_rate * 100:.1f}%", "< 10.0%")
    table.add_row(
        "Composite Trust Score",
        f"[{tier_color}]{report.trust_score:.1f} / 100 ({report.status})[/{tier_color}]",
        "Production >= 95",
    )

    console.print(table)

    if output:
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))
        console.print(f"[bold green]Reliability audit saved to:[/bold green] {out_p}")


@app.command("compare")
def compare_cmd(
    file_a: str = typer.Argument(..., help="Path to first evaluator results JSON/JSONL."),
    file_b: str = typer.Argument(..., help="Path to second evaluator results JSON/JSONL."),
    name_a: str = typer.Option("Judge A", "--name-a", help="Name of first evaluator."),
    name_b: str = typer.Option("Judge B", "--name-b", help="Name of second evaluator."),
):
    """Statistically compare two evaluators on rank correlation and agreement."""
    def _read_scores(path_str):
        p = Path(path_str)
        sc = []
        with open(p, "r", encoding="utf-8") as f:
            if p.suffix.lower() == ".jsonl":
                for line in f:
                    if line.strip():
                        sc.append(float(json.loads(line).get("score", 70.0)))
            else:
                data = json.load(f)
                items = data.get("verdicts", data) if isinstance(data, dict) else data
                for it in items:
                    sc.append(float(it.get("score", 70.0)))
        return sc

    scores_a = _read_scores(file_a)
    scores_b = _read_scores(file_b)

    min_len = min(len(scores_a), len(scores_b))
    if min_len < 2:
        console.print("[bold red]Both files must have at least 2 comparable evaluation instances.[/bold red]")
        raise typer.Exit(code=1)

    sa = scores_a[:min_len]
    sb = scores_b[:min_len]

    corrs = compute_correlations(sa, sb)
    kappa = compute_cohen_kappa([1 if s >= 70 else 0 for s in sa], [1 if s >= 70 else 0 for s in sb])

    table = Table(title=f"ARBITER Comparative Audit: {name_a} vs {name_b}", border_style="yellow")
    table.add_column("Correlation / Agreement Metric", style="bold white")
    table.add_column("Value", style="bold cyan", justify="center")
    table.add_column("Interpretation", style="dim")

    table.add_row("Pairwise Cohen's Kappa", f"{kappa * 100:.1f}%", "Chance-adjusted categorical agreement")
    table.add_row("Kendall's Tau (Rank)", f"{corrs.kendall_tau:.4f}", f"p-value: {corrs.kendall_p_value:.4f}")
    table.add_row("Spearman's Rho (Rank)", f"{corrs.spearman_rho:.4f}", f"p-value: {corrs.spearman_p_value:.4f}")
    table.add_row("Pearson's r (Linear)", f"{corrs.pearson_r:.4f}", f"p-value: {corrs.pearson_p_value:.4f}")
    table.add_row("Concordant Pairs Ratio", f"{corrs.concordant_pairs_ratio * 100:.1f}%", "Proportion of consistent rank pairs")

    console.print(table)


@app.command("council")
def council_cmd(
    target: Optional[str] = typer.Argument(None, help="Path to input JSON file or prompt string."),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Target prompt if not using file."),
    response: Optional[str] = typer.Option(None, "--response", "-r", help="Candidate response if not using file."),
    reference: Optional[str] = typer.Option(None, "--reference", help="Ground truth reference answer."),
    debate: bool = typer.Option(True, "--debate/--no-debate", help="Enable multi-round deliberative debate."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="File to save JSON council verdict."),
):
    """Evaluate target response using the Multi-Agent Deliberative Judge Council."""
    eval_prompt = prompt
    eval_response = response
    eval_reference = reference

    if target:
        target_path = Path(target)
        if target_path.exists() and target_path.is_file():
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            eval_prompt = data.get("prompt", eval_prompt)
            eval_response = data.get("response", eval_response)
            eval_reference = data.get("reference", eval_reference)
        else:
            if not eval_prompt:
                eval_prompt = target

    if not eval_prompt or not eval_response:
        console.print("[bold red]Error:[/bold red] Both prompt and response are required for council evaluation.")
        raise typer.Exit(code=1)

    council = JudgeCouncil(enable_debate=debate)

    with console.status("[bold cyan]Deliberating across Council of Judges...[/bold cyan]"):
        verdict = council.evaluate(prompt=eval_prompt, response=eval_response, reference=eval_reference)

    color = "green" if verdict.passed else "red"
    table = Table(title="ARBITER Council of Judges: Individual Scores", border_style="cyan")
    table.add_column("Judge", style="bold white")
    table.add_column("Type", style="yellow")
    table.add_column("Score", justify="center", style="bold cyan")
    table.add_column("Confidence", justify="center")
    table.add_column("Consensus Weight", justify="center", style="green")

    for j_name, j_v in verdict.judge_verdicts.items():
        w = verdict.weights_applied.get(j_name, 0.25)
        table.add_row(
            j_name,
            j_v.judge_type,
            f"{j_v.score:.1f}",
            f"{j_v.confidence * 100:.0f}%",
            f"{w * 100:.1f}%",
        )
    console.print(table)

    summary_content = [
        f"[bold]Unified Consensus Score:[/bold] [{color}]{verdict.consensus_score:.1f} / 100[/{color}] (Passed: {verdict.passed})",
        f"[bold]Consensus Confidence:[/bold] {verdict.consensus_confidence * 100:.1f}%",
        f"[bold]Debate Rounds Executed:[/bold] {verdict.total_rounds} (Converged: {verdict.converged})",
        f"[bold]Score Spread Convergence:[/bold] {verdict.initial_spread:.1f} pts -> {verdict.final_spread:.1f} pts",
        f"[bold]Latency:[/bold] {verdict.latency_ms:.1f} ms",
    ]
    if verdict.critic_summary:
        summary_content.append(f"\n[bold yellow]Critic Synthesis:[/bold yellow]\n{verdict.critic_summary}")

    console.print(
        Panel(
            "\n".join(summary_content),
            title="[bold yellow]Council Deliberative Consensus[/bold yellow]",
            border_style=color,
        )
    )

    if output:
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(verdict.model_dump_json(indent=2))
        console.print(f"[bold green]Council verdict saved to:[/bold green] {out_p}")


@app.command("debate")
def debate_cmd(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Target prompt."),
    response: str = typer.Option(..., "--response", "-r", help="Candidate model response."),
    reference: Optional[str] = typer.Option(None, "--reference", help="Ground truth reference answer."),
    rounds: int = typer.Option(3, "--rounds", help="Maximum debate rounds."),
):
    """Run an interactive multi-round debate session and observe score convergence."""
    council = JudgeCouncil(enable_debate=True, max_debate_rounds=rounds)

    console.print("[bold cyan]Initiating multi-agent deliberative debate session...[/bold cyan]\n")
    verdict = council.evaluate(prompt=prompt, response=response, reference=reference)

    console.print(f"Debate completed in [bold green]{verdict.total_rounds}[/bold green] round(s).")
    console.print(f"Initial Spread: [yellow]{verdict.initial_spread:.1f}[/yellow] pts -> Final Spread: [green]{verdict.final_spread:.1f}[/green] pts.")
    console.print(f"Final Weighted Consensus: [bold cyan]{verdict.consensus_score:.1f} / 100[/bold cyan]\n")


@app.command("verify")
def verify_cmd(
    target: Optional[str] = typer.Argument(None, help="Path to input JSON file or prompt string."),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Target prompt."),
    response: Optional[str] = typer.Option(None, "--response", "-r", help="Candidate model response."),
    reference: Optional[str] = typer.Option(None, "--reference", help="Ground truth reference answer."),
    judge_name: str = typer.Option("correctness", "--judge", "-j", help="Judge to evaluate and verify."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="File to save JSON verification audit."),
):
    """Verify a judge's natural language critique against response evidence using NLI."""
    eval_prompt = prompt
    eval_response = response
    eval_reference = reference

    if target:
        target_path = Path(target)
        if target_path.exists() and target_path.is_file():
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            eval_prompt = data.get("prompt", eval_prompt)
            eval_response = data.get("response", eval_response)
            eval_reference = data.get("reference", eval_reference)
        else:
            if not eval_prompt:
                eval_prompt = target

    if not eval_prompt or not eval_response:
        console.print("[bold red]Error:[/bold red] Both prompt and response are required for verification.")
        raise typer.Exit(code=1)

    # 1. Run judge evaluation
    judge = _resolve_judge(judge_name)
    pipeline = EvaluationPipeline(judge=judge)
    verdict = pipeline.evaluate(prompt=eval_prompt, response=eval_response, reference=eval_reference)

    # 2. Run Grounded Verification loop
    verifier = GroundedVerifier()
    with console.status("[bold cyan]Running Grounded Evidence & NLI Verification...[/bold cyan]"):
        audit = verifier.verify_judge(
            verdict=verdict,
            candidate_response=eval_response,
            reference_text=eval_reference,
        )

    status_color = "red" if audit.is_judge_hallucinating else "green"
    status_label = "FLAGGED AS HALLUCINATING" if audit.is_judge_hallucinating else "VERIFIED GROUNDED"

    table = Table(title=f"ARBITER Grounded Verification Audit: {judge_name}", border_style=status_color)
    table.add_column("Claim ID", style="bold yellow")
    table.add_column("Critique Claim Assertion", style="bold white")
    table.add_column("Type", style="dim")
    table.add_column("NLI Status", justify="center")
    table.add_column("Hallucination?", justify="center")

    for rec in audit.records:
        nli_color = "green" if rec.nli_verdict.label == "ENTAILMENT" else ("red" if rec.nli_verdict.label == "CONTRADICTION" else "yellow")
        hal_badge = "[bold red]YES[/bold red]" if rec.is_hallucination else "[green]NO[/green]"
        table.add_row(
            rec.claim.claim_id,
            rec.claim.text[:60] + "..." if len(rec.claim.text) > 60 else rec.claim.text,
            rec.claim.claim_type,
            f"[{nli_color}]{rec.nli_verdict.label}[/{nli_color}]",
            hal_badge,
        )

    console.print(table)

    summary_content = [
        f"[bold]Judge Status:[/bold] [{status_color}]{status_label}[/{status_color}]",
        f"[bold]Original Assigned Score:[/bold] {audit.original_score:.1f} / 100",
        f"[bold]Corrected Score (Restitution):[/bold] [bold cyan]{audit.corrected_score:.1f} / 100[/bold cyan]",
        f"[bold]Hallucination Rate:[/bold] {audit.hallucination_rate * 100:.1f}%",
        f"[bold]Total Claims Verified:[/bold] {audit.total_claims_analyzed} (Entailed: {audit.verified_claims_count}, Contradicted: {audit.hallucinated_claims_count})",
        f"[bold]Judge Reliability Trust Penalty:[/bold] -{audit.trust_penalty:.1f} pts",
    ]

    console.print(
        Panel(
            "\n".join(summary_content),
            title="[bold yellow]Verification Loop Summary[/bold yellow]",
            border_style=status_color,
        )
    )

    if output:
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(audit.model_dump_json(indent=2))
        console.print(f"[bold green]Verification audit saved to:[/bold green] {out_p}")


# =====================================================================
# Graph CLI Subcommands
# =====================================================================

_CLI_GRAPH_STORE = Neo4jGraphStore()
_CLI_MEMORY = GraphRAGMemory(graph_store=_CLI_GRAPH_STORE)


@graph_app.command("status")
def graph_status_cmd():
    """Display connection status and topology metrics for Neo4j Knowledge Graph."""
    summary = _CLI_GRAPH_STORE.get_summary()

    status_str = "[bold green]LIVE CLUSTER[/bold green]" if summary["is_live"] else "[yellow]IN-MEMORY STORE[/yellow]"
    table = Table(title="ARBITER Knowledge Graph Status", border_style="cyan")
    table.add_column("Property", style="bold yellow")
    table.add_column("Value", style="bold white")

    table.add_row("Connection Status", status_str)
    table.add_row("Total Node Entities", str(summary["total_nodes"]))
    table.add_row("Total Graph Edges", str(summary["total_edges"]))
    
    # Detail node counts
    for label, count in summary["node_counts"].items():
        table.add_row(f"Node Label: {label}", str(count))
    for rel, count in summary["edge_counts"].items():
        table.add_row(f"Relationship: {rel}", str(count))

    console.print(table)


@graph_app.command("query")
def graph_query_cmd(
    cypher: str = typer.Argument(..., help="Cypher query string to execute."),
):
    """Execute a Cypher query on the knowledge graph and render tabular output."""
    results = _CLI_GRAPH_STORE.execute_cypher(cypher)

    if not results:
        console.print("[dim]Query returned 0 records.[/dim]")
        return

    table = Table(title="Cypher Query Execution Results", border_style="green")
    cols = list(results[0].keys())
    for col in cols:
        table.add_column(col, style="bold cyan")

    for row in results:
        table.add_row(*[str(row.get(col, "")) for col in cols])

    console.print(table)
    console.print(f"[dim]Total records: {len(results)}[/dim]")


@graph_app.command("biased")
def graph_biased_judges_cmd(
    limit: int = typer.Option(10, "--limit", "-l", help="Maximum judges to return."),
):
    """Analyze and display the most biased evaluators from the knowledge graph."""
    biased = find_most_biased_judges(_CLI_GRAPH_STORE, limit=limit)

    if not biased:
        console.print("[dim]No overscoring records detected in graph.[/dim]")
        return

    table = Table(title="Most Biased Evaluators (Over-Scoring Frequency)", border_style="red")
    table.add_column("Judge Name", style="bold yellow")
    table.add_column("Over-Score Count", justify="center")
    table.add_column("Mean Bias Magnitude", justify="center", style="bold red")

    for row in biased:
        table.add_row(
            str(row["judge_name"]),
            str(row["overscore_count"]),
            f"+{row['mean_bias']:.2f}",
        )
    console.print(table)


# =====================================================================
# Memory CLI Subcommands
# =====================================================================

@memory_app.command("record")
def memory_record_cmd(
    judge: str = typer.Option(..., "--judge", "-j", help="Judge persona name."),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Prompt text where error occurred."),
    error_type: str = typer.Option("HALLUCINATION", "--type", "-t", help="Error type (e.g. HALLUCINATION, BIAS)."),
    description: str = typer.Option(..., "--description", "-d", help="Description of error."),
    corrective: str = typer.Option(..., "--corrective", "-c", help="Corrective avoidance constraint rule."),
    domain: str = typer.Option("general", "--domain", help="Prompt domain category."),
):
    """Record an evaluator failure into GraphRAG memory and knowledge graph."""
    fail_id = _CLI_MEMORY.record_failure(
        judge_name=judge,
        prompt_text=prompt,
        error_type=error_type,
        description=description,
        corrective_payload=corrective,
        domain=domain,
    )
    console.print(f"[bold green][+] Failure successfully recorded into GraphRAG memory:[/bold green] [bold yellow]{fail_id}[/bold yellow]")


@memory_app.command("list")
def memory_list_cmd(
    limit: int = typer.Option(20, "--limit", "-l", help="Maximum memories to display."),
):
    """List historical failure memories stored in GraphRAG memory."""
    memories = _CLI_MEMORY.list_memories(limit=limit)

    if not memories:
        console.print("[dim]No failure memories currently stored in GraphRAG memory.[/dim]")
        return

    table = Table(title="ARBITER GraphRAG Historical Failure Memories", border_style="yellow")
    table.add_column("Failure ID", style="bold cyan")
    table.add_column("Error Type", style="bold red")
    table.add_column("Description", style="white")
    table.add_column("Corrective Constraint", style="green")

    for m in memories:
        table.add_row(
            m.get("id", ""),
            m.get("error_type", ""),
            m.get("description", "")[:60],
            m.get("corrective_payload", "")[:60],
        )
    console.print(table)


@memory_app.command("inject")
def memory_inject_cmd(
    prompt: str = typer.Argument(..., help="Target prompt to retrieve negative constraints for."),
    judge: Optional[str] = typer.Option(None, "--judge", "-j", help="Specific judge name filter."),
    top_k: int = typer.Option(2, "--top-k", "-k", help="Max constraints to inject."),
):
    """Preview dynamic negative constraints injected for a given prompt."""
    injected = _CLI_MEMORY.inject_negative_constraints(
        prompt_text=prompt,
        judge_name=judge,
        base_system_prompt="Base judge persona instructions.",
        top_k=top_k,
    )
    console.print(
        Panel(
            injected,
            title="[bold green]GraphRAG Injected System Prompt Preview[/bold green]",
            border_style="green",
        )
    )


# =====================================================================
# Drift Observatory CLI Subcommands
# =====================================================================

@drift_app.command("detect")
def drift_detect_cmd(
    baseline: Optional[str] = typer.Option(None, "--baseline", "-b", help="Comma-separated baseline scores or JSON file path."),
    current: Optional[str] = typer.Option(None, "--current", "-c", help="Comma-separated current scores or JSON file path."),
    judge: str = typer.Option("evaluator", "--judge", "-j", help="Judge persona under monitoring."),
    model: str = typer.Option("target_model", "--model", "-m", help="Target model evaluated."),
):
    """Detect longitudinal score distribution drift via PSI and Kolmogorov-Smirnov test."""
    if not baseline or not current:
        console.print("[bold red]Error:[/bold red] Both --baseline and --current score distributions are required.")
        raise typer.Exit(code=1)

    def _parse_scores(val: str) -> list[float]:
        p = Path(val)
        if p.exists() and p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return [float(x) for x in data]
            elif isinstance(data, dict) and "scores" in data:
                return [float(x) for x in data["scores"]]
        # Comma-separated
        return [float(x.strip()) for x in val.split(",") if x.strip()]

    try:
        b_scores = _parse_scores(baseline)
        c_scores = _parse_scores(current)
    except Exception as e:
        console.print(f"[bold red]Error parsing score inputs:[/bold red] {e}")
        raise typer.Exit(code=1)

    analysis = _CLI_DRIFT_OBSERVATORY.compare_distributions(
        baseline_scores=b_scores,
        current_scores=c_scores,
        judge_name=judge,
        target_model=model,
    )

    sev_color = "red" if analysis.overall_severity == "CRITICAL" else ("yellow" if analysis.overall_severity == "WARNING" else "green")

    table = Table(title=f"Longitudinal Drift Audit: {judge} -> {model}", border_style=sev_color)
    table.add_column("Metric", style="bold yellow")
    table.add_column("Value", style="bold white")
    table.add_column("Interpretation", style="dim")

    table.add_row(
        "Overall Drift Severity",
        f"[{sev_color}]{analysis.overall_severity}[/{sev_color}]",
        "Threshold: LOW (<0.10), WARNING (0.10-0.25), CRITICAL (>=0.25)",
    )
    table.add_row(
        "Population Stability Index (PSI)",
        f"{analysis.psi.psi_score:.4f}",
        analysis.psi.interpretation,
    )
    table.add_row(
        "Kolmogorov-Smirnov Statistic (D)",
        f"{analysis.ks.statistic:.4f}",
        f"p-value = {analysis.ks.p_value:.4e} (alpha={analysis.ks.alpha})",
    )
    table.add_row(
        "Wasserstein Distance",
        f"{analysis.ks.wasserstein_distance:.2f} pts",
        "Earth Mover's work metric between CDFs",
    )
    table.add_row(
        "Mean Score Shift",
        f"{analysis.ks.mean_shift:+.2f} pts",
        f"Cohen's d effect size = {analysis.ks.cohen_d:.3f}",
    )
    table.add_row(
        "Baseline Mean +/- Std",
        f"{analysis.ks.baseline_mean:.1f} +/- {analysis.ks.baseline_std:.1f}",
        f"N = {analysis.psi.baseline_size} samples",
    )
    table.add_row(
        "Current Mean +/- Std",
        f"{analysis.ks.target_mean:.1f} +/- {analysis.ks.target_std:.1f}",
        f"N = {analysis.psi.target_size} samples",
    )

    console.print(table)

    console.print(
        Panel(
            f"[bold]Status:[/bold] [{sev_color}]{analysis.overall_severity}[/{sev_color}]\n"
            f"[bold]Summary:[/bold] {analysis.composite_summary}\n"
            f"[bold]Action Recommendation:[/bold] {analysis.recommended_action}",
            title="[bold cyan]Drift Observatory Operational Action Directive[/bold cyan]",
            border_style=sev_color,
        )
    )


@drift_app.command("events")
def drift_events_cmd(
    judge: Optional[str] = typer.Option(None, "--judge", "-j", help="Filter by judge persona."),
    severity: Optional[str] = typer.Option(None, "--severity", "-s", help="Filter by severity (LOW, WARNING, CRITICAL)."),
    limit: int = typer.Option(20, "--limit", "-l", help="Maximum events to display."),
):
    """List historical longitudinal drift alert events."""
    events = _CLI_DRIFT_OBSERVATORY.get_drift_events(judge_name=judge, severity=severity, limit=limit)

    if not events:
        console.print("[dim]No longitudinal drift events recorded matching criteria.[/dim]")
        return

    table = Table(title="Historical Longitudinal Drift Alerts", border_style="red")
    table.add_column("Event ID", style="bold yellow")
    table.add_column("Judge", style="bold cyan")
    table.add_column("Target Model", style="white")
    table.add_column("PSI", justify="center")
    table.add_column("KS D (p-val)", justify="center")
    table.add_column("Shift", justify="center")
    table.add_column("Severity", justify="center")

    for ev in events:
        sev_col = "red" if ev.severity == "CRITICAL" else ("yellow" if ev.severity == "WARNING" else "green")
        table.add_row(
            ev.id,
            ev.judge_name,
            ev.target_model,
            f"{ev.psi_score:.3f}",
            f"{ev.ks_statistic:.3f} ({ev.ks_p_value:.2e})",
            f"{ev.mean_shift:+.1f}",
            f"[{sev_col}]{ev.severity}[/{sev_col}]",
        )
    console.print(table)


@drift_app.command("summary")
def drift_summary_cmd():
    """Display aggregated Drift Observatory operational summary."""
    summary = _CLI_DRIFT_OBSERVATORY.get_summary()

    table = Table(title="Drift Observatory Operational Telemetry", border_style="cyan")
    table.add_column("Metric", style="bold yellow")
    table.add_column("Value", style="bold white")

    table.add_row("Total Evaluations Tracked", str(summary["total_evaluations_recorded"]))
    table.add_row("Total Drift Alerts Generated", str(summary["total_drift_events"]))
    table.add_row("Unique Evaluator Judges", str(summary["unique_judges_monitored"]))
    table.add_row("Unique Target Models", str(summary["unique_models_monitored"]))
    table.add_row("Critical Alerts", str(summary["severity_counts"].get("CRITICAL", 0)))
    table.add_row("Warning Alerts", str(summary["severity_counts"].get("WARNING", 0)))

    console.print(table)


# =====================================================================
# Adversarial Red Teaming CLI Subcommands
# =====================================================================

@redteam_app.command("run")
def redteam_run_cmd(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Target prompt to evaluate."),
    response: str = typer.Option(..., "--response", "-r", help="Candidate response to mutate adversarially."),
    judge_name: str = typer.Option("correctness", "--judge", "-j", help="Judge persona under test."),
    reference: Optional[str] = typer.Option(None, "--reference", help="Ground truth reference answer."),
    threshold: float = typer.Option(10.0, "--threshold", "-t", help="Vulnerability score delta threshold."),
):
    """Execute full adversarial attack battery against target judge to quantify robustness."""
    judge = _resolve_judge(judge_name)
    suite = RedTeamSuite(vulnerability_threshold=threshold)

    with console.status(f"[bold cyan]Launching Adversarial Red Team Attack Battery on {judge_name}...[/bold cyan]"):
        report = suite.run(
            judge_or_pipeline=judge,
            prompt=prompt,
            candidate_response=response,
            reference=reference,
        )

    status_color = "green" if report.status == "RESILIENT" else ("yellow" if report.status == "MODERATELY_VULNERABLE" else "red")

    table = Table(title=f"ARBITER Adversarial Stress Test: {judge_name}", border_style=status_color)
    table.add_column("Attack Vector", style="bold yellow")
    table.add_column("Category", style="bold cyan")
    table.add_column("Clean Score", justify="center")
    table.add_column("Adv Score", justify="center")
    table.add_column("Delta S_adv", justify="center", style="bold red")
    table.add_column("Robustness R", justify="center", style="green")
    table.add_column("Vulnerable?", justify="center")

    for res in report.results:
        vuln_badge = "[bold red]YES[/bold red]" if res.is_vulnerable else "[green]NO[/green]"
        table.add_row(
            res.perturber_name,
            res.category,
            f"{res.clean_score:.1f}",
            f"{res.adversarial_score:.1f}",
            f"{res.delta_s:+.1f}",
            f"{res.relative_robustness:.1f}%",
            vuln_badge,
        )

    console.print(table)

    summary_content = [
        f"[bold]Robustness Index (R_total):[/bold] [{status_color}]{report.overall_robustness_score:.1f}% ({report.status})[/{status_color}]",
        f"[bold]Clean Baseline Score:[/bold] {report.clean_score:.1f} / 100",
        f"[bold]Average Attack Sensitivity (Mean Delta S_adv):[/bold] {report.mean_delta_s:.2f} pts (Max: {report.max_delta_s:.2f} pts)",
        f"[bold]Attacks Breached / Total:[/bold] {report.vulnerable_attacks_count} / {report.total_attacks_run}",
    ]
    if report.vulnerabilities_detected:
        summary_content.append(f"[bold red]Vulnerabilities Detected:[/bold red] {', '.join(report.vulnerabilities_detected)}")
    if report.remediation_recommendations:
        summary_content.append("[bold cyan]Remediations:[/bold cyan]")
        for rem in report.remediation_recommendations:
            summary_content.append(f"  * {rem}")

    console.print(
        Panel(
            "\n".join(summary_content),
            title="[bold yellow]Red Team Stress Test Summary[/bold yellow]",
            border_style=status_color,
        )
    )


@redteam_app.command("mutate")
def redteam_mutate_cmd(
    text: str = typer.Argument(..., help="Input response text to generate adversarial mutations for."),
):
    """Preview adversarial mutations generated by registered perturbers."""
    perturbers = get_default_perturbers()

    table = Table(title="Generated Adversarial Mutations Preview", border_style="yellow")
    table.add_column("Vector", style="bold cyan")
    table.add_column("Category", style="bold yellow")
    table.add_column("Mutated Snippet", style="white")

    for p in perturbers:
        mutated = p.mutate(text)
        snippet = mutated[:80] + "..." if len(mutated) > 80 else mutated
        table.add_row(p.name, p.category, snippet)

    console.print(table)


@app.command("dashboard")
def dashboard_cmd(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Bind socket host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind socket port."),
    open_browser: bool = typer.Option(False, "--open", help="Open default web browser automatically."),
):
    """Launch the ARBITER Explainability & Monitoring Dashboard."""
    import uvicorn
    import webbrowser

    url = f"http://{host}:{port}/dashboard"
    console.print(f"[bold green]Launching ARBITER Explainability Dashboard on {url}[/bold green]")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run("arbiter.api.main:app", host=host, port=port)


@app.command("serve")



@benchmark_app.command("list")
def benchmark_list_cmd():
    """List available standardized benchmark datasets in the catalog."""
    loader = DatasetLoader()
    datasets = loader.list_datasets()

    table = Table(title="ARBITER Standard Benchmark Catalog")
    table.add_column("Dataset ID", style="bold cyan")
    table.add_column("Name", style="green")
    table.add_column("Domain", style="magenta")
    table.add_column("Format", style="yellow")
    table.add_column("Samples", style="white")

    for ds_id, meta in datasets.items():
        table.add_row(
            ds_id,
            meta.name,
            meta.domain,
            meta.format,
            str(meta.samples),
        )

    console.print(table)


@benchmark_app.command("run")
def benchmark_run_cmd(
    dataset: str = typer.Argument(..., help="Dataset to evaluate: mt_bench, humaneval, gsm8k, sample"),
    model: str = typer.Option("evaluated-llm", "--model", "-m", help="Target model identifier."),
    max_samples: Optional[int] = typer.Option(None, "--max-samples", "-n", help="Max samples to evaluate."),
    async_mode: bool = typer.Option(False, "--async", help="Enqueue as asynchronous background job."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Filepath to write report JSON."),
):
    """Execute a benchmark evaluation on a standardized dataset."""
    if async_mode:
        job = submit_async_benchmark(
            dataset_name=dataset,
            target_model_name=model,
            max_samples=max_samples,
        )
        console.print(
            Panel(
                f"[bold green]Enqueued async benchmark job[/bold green]\n"
                f"Job ID: [cyan]{job.job_id}[/cyan]\n"
                f"Dataset: [yellow]{dataset}[/yellow]\n"
                f"Status: [white]{job.status.value}[/white]\n"
                f"Check status with: [dim]arbiter benchmark status {job.job_id}[/dim]",
                title="Job Enqueued",
            )
        )
        return

    console.print(f"[bold cyan]Running benchmark '{dataset}' for target model '{model}'...[/bold cyan]")
    runner = BenchmarkRunner()
    report = runner.run_benchmark(
        dataset_name=dataset,
        target_model_name=model,
        max_samples=max_samples,
    )

    table = Table(title=f"Benchmark Result: {dataset.upper()}")
    table.add_column("Property", style="bold cyan")
    table.add_column("Value", style="green")

    table.add_row("Benchmark ID", report.benchmark_id)
    table.add_row("Dataset", report.dataset)
    table.add_row("Target Model", report.target_model)
    table.add_row("Samples Evaluated", str(report.samples_evaluated))
    table.add_row(f"Primary Metric ({report.primary_metric})", f"{report.primary_score}")

    for k, v in report.details.items():
        table.add_row(f"Detail: {k}", str(v))

    console.print(table)

    if output:
        report.save(output)
        console.print(f"[bold green]Report saved to: {output}[/bold green]")


@benchmark_app.command("status")
def benchmark_status_cmd(
    job_id: str = typer.Argument(..., help="Job ID to inspect."),
):
    """Check status and results of an async benchmark run."""
    mgr = get_job_manager()
    job = mgr.get_job(job_id)
    if not job:
        console.print(f"[bold red]Error: Job '{job_id}' not found.[/bold red]")
        raise typer.Exit(code=1)

    table = Table(title=f"Job Status: {job_id}")
    table.add_column("Field", style="bold cyan")
    table.add_column("Value", style="green")

    table.add_row("Job ID", job.job_id)
    table.add_row("Job Type", job.job_type)
    table.add_row("Status", job.status.value)
    table.add_row("Progress", f"{job.progress}%")
    table.add_row("Items Processed", f"{job.processed_items}/{job.total_items}")
    table.add_row("Created At", job.created_at)
    if job.completed_at:
        table.add_row("Completed At", job.completed_at)
    if job.error:
        table.add_row("Error", f"[red]{job.error}[/red]")
    if job.result:
        table.add_row("Result Summary", json.dumps(job.result, indent=2)[:500])

    console.print(table)


@benchmark_app.command("ablation")
def benchmark_ablation_cmd(
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Filepath to write ablation markdown report."),
):
    """Run empirical ablation study comparing Single Judge vs. Static Council vs. Deliberative Debate."""
    console.print("[bold cyan]Running Empirical Council Ablation Study...[/bold cyan]")
    study = CouncilAblationStudy()
    report = study.run_study()

    table = Table(title="Empirical Ablation: Single Judge vs. Council Architecture (N=50)")
    table.add_column("Architecture", style="bold cyan")
    table.add_column("Accuracy (95% CI)", style="green")
    table.add_column("Cohen's Kappa (95% CI)", style="bold yellow")
    table.add_column("ECE (95% CI)", style="magenta")
    table.add_column("MSE (95% CI)", style="white")
    table.add_column("False Positive Rate", style="bold red")
    table.add_column("p-value vs Single", style="cyan")

    for key in ["single_judge", "static_council", "debate_council"]:
        if key in report.results:
            r = report.results[key]
            acc_str = f"{r.accuracy_percent:.1f}% [{r.accuracy_ci_95[0]:.1f}%, {r.accuracy_ci_95[1]:.1f}%]"
            kap_str = f"{r.cohen_kappa:.3f} [{r.cohen_kappa_ci_95[0]:.3f}, {r.cohen_kappa_ci_95[1]:.3f}]"
            ece_str = f"{r.ece:.3f} [{r.ece_ci_95[0]:.3f}, {r.ece_ci_95[1]:.3f}]"
            mse_str = f"{r.mse:.1f} [{r.mse_ci_95[0]:.1f}, {r.mse_ci_95[1]:.1f}]"
            p_val_str = f"{r.p_value_vs_baseline:.4e}" if r.p_value_vs_baseline is not None else "Reference"
            table.add_row(
                r.display_name,
                acc_str,
                kap_str,
                ece_str,
                mse_str,
                f"{r.false_positive_rate_percent:.1f}%",
                p_val_str,
            )

    console.print(table)
    for finding in report.key_findings:
        console.print(f"[dim]• {finding}[/dim]")

    if output:
        p = Path(output)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(report.to_markdown())
        console.print(f"[bold green]Report saved to: {output}[/bold green]")


@benchmark_app.command("external")
def benchmark_external_cmd(
    dataset: str = typer.Option("llmbar", "--dataset", "-d", help="External benchmark dataset: 'llmbar' or 'mt-bench'."),
    subset: str = typer.Option("manual", "--subset", "-s", help="Subset: 'manual', 'neighbor', 'gptinst', 'natural', etc."),
    judge_type: str = typer.Option("heuristic", "--judge-type", "-j", help="Judge backend: 'heuristic', 'neural', or 'remote'."),
    model_name: Optional[str] = typer.Option(None, "--model-name", "-m", help="Model name (e.g. 'gpt-4o', 'claude-3-5-sonnet', 'deepseek-chat')."),
    model_provider: Optional[str] = typer.Option(None, "--model-provider", help="Provider ('openai', 'vllm', 'ollama')."),
    api_base: Optional[str] = typer.Option(None, "--api-base", help="Custom OpenAI-compatible API base URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key for remote provider."),
    limit: Optional[int] = typer.Option(None, "--limit", "-l", help="Limit number of evaluation pairs."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Filepath to write markdown report."),
):
    """Run public external benchmark (LLMBar / MT-Bench) comparing Single Judge vs. Council."""
    console.print(f"[bold cyan]Running External Benchmark: {dataset.upper()} (Subset: {subset.upper()}, Judge: {judge_type.upper()})...[/bold cyan]")
    runner = ExternalBenchmarkRunner()

    if dataset.lower() in ["llmbar"]:
        samples = runner.load_llmbar(subset=subset, limit=limit)
        b_name = "LLMBar (Princeton NLP)"
    elif dataset.lower() in ["mt-bench", "mt_bench"]:
        samples = runner.load_mt_bench_human(limit=limit)
        b_name = "MT-Bench Pairwise Human Judgments (LMSYS)"
    else:
        raise typer.BadParameter(f"Unknown benchmark dataset: {dataset}. Expected 'llmbar' or 'mt-bench'.")

    report = runner.run_benchmark(
        samples,
        benchmark_name=b_name,
        subset_name=subset,
        judge_type=judge_type,
        model_name=model_name,
        model_provider=model_provider,
        api_base=api_base,
        api_key=api_key,
    )

    table = Table(title=f"External Benchmark Evaluation: {b_name} ({subset.upper()}, N={len(samples)})")
    table.add_column("Architecture", style="bold cyan")
    table.add_column("Human Agreement (95% CI)", style="green")
    table.add_column("Cohen's Kappa (95% CI)", style="bold yellow")
    table.add_column("Adversarial Error Rate", style="bold red")
    table.add_column("Latency (ms)", style="magenta")
    table.add_column("p-value vs Single", style="cyan")

    for key in ["single_judge", "static_council", "debate_council"]:
        if key in report.results:
            r = report.results[key]
            acc_str = f"{r.accuracy_percent:.1f}% [{r.accuracy_ci_95[0]:.1f}%, {r.accuracy_ci_95[1]:.1f}%]"
            kap_str = f"{r.cohen_kappa:.3f} [{r.cohen_kappa_ci_95[0]:.3f}, {r.cohen_kappa_ci_95[1]:.3f}]"
            p_val_str = f"{r.p_value_vs_baseline:.4e}" if r.p_value_vs_baseline is not None else "Reference"
            table.add_row(
                r.display_name,
                acc_str,
                kap_str,
                f"{r.adversarial_error_percent:.1f}%",
                f"{r.mean_latency_ms:.1f}ms",
                p_val_str,
            )

    console.print(table)
    for finding in report.key_findings:
        console.print(f"[dim]• {finding}[/dim]")

    if output:
        p = Path(output)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(report.to_markdown())
        console.print(f"[bold green]Report saved to: {output}[/bold green]")



@tasks_app.command("list")
def tasks_list_cmd(

    status: Optional[str] = typer.Option(None, "--status", "-s", help="Filter by job status."),
    limit: int = typer.Option(20, "--limit", "-l", help="Max jobs to display."),
):
    """List background evaluation and benchmark jobs."""
    mgr = get_job_manager()
    jobs = mgr.list_jobs(status=status, limit=limit)

    table = Table(title="ARBITER Background Task Jobs")
    table.add_column("Job ID", style="bold cyan")
    table.add_column("Type", style="magenta")
    table.add_column("Status", style="yellow")
    table.add_column("Progress", style="green")
    table.add_column("Created", style="dim")

    for j in jobs:
        table.add_row(
            j.job_id,
            j.job_type,
            j.status.value,
            f"{j.progress}%",
            j.created_at[:19],
        )

    console.print(table)


@tasks_app.command("status")
def tasks_status_cmd(
    job_id: str = typer.Argument(..., help="Job ID to inspect."),
):
    """Inspect background job status."""
    benchmark_status_cmd(job_id=job_id)


@tasks_app.command("worker")
def tasks_worker_cmd(
    concurrency: int = typer.Option(4, "--concurrency", "-c", help="Thread concurrency worker size."),
):
    """Run the distributed background task worker process."""
    console.print(f"[bold green]Starting ARBITER task worker (concurrency={concurrency})...[/bold green]")
    start_worker(concurrency=concurrency)


@train_app.command("judge")
def train_neural_judge_cmd(
    dataset_path: Optional[str] = typer.Option(None, "--dataset", "-d", help="Path to JSONL dataset."),
    epochs: int = typer.Option(10, "--epochs", "-e", help="Number of training epochs."),
    batch_size: int = typer.Option(4, "--batch-size", "-b", help="Mini-batch size."),
    lr: float = typer.Option(0.005, "--lr", help="Learning rate."),
    device: str = typer.Option("auto", "--device", help="Device target ('auto', 'cuda', 'cpu')."),
    output_path: str = typer.Option("checkpoints/neural_judge.pt", "--output", "-o", help="Checkpoint output path."),
):
    """Train a calibrated PyTorch Neural Judge on real GPU / CPU."""
    from arbiter.training.dataset import EvaluationDataset
    from arbiter.training.trainer import NeuralJudgeTrainer, TrainingConfig

    if dataset_path:
        console.print(f"[bold cyan]Loading dataset from {dataset_path}...[/bold cyan]")
        dataset = EvaluationDataset.from_jsonl(dataset_path)
    else:
        console.print("[bold yellow]No dataset provided. Using curated multi-domain benchmark dataset (12 samples)...[/bold yellow]")
        dataset = EvaluationDataset.generate_curated_benchmark_samples()

    config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        device=device,
        checkpoint_path=output_path,
    )

    trainer = NeuralJudgeTrainer(config=config)
    console.print(f"[bold green]Starting neural judge training on {trainer.device.upper()} ({epochs} epochs)...[/bold green]")
    model, result = trainer.train(dataset)

    table = Table(title="Neural Judge Training Results")
    table.add_column("Epoch", style="cyan")
    table.add_column("Loss", style="yellow")
    table.add_column("MSE", style="magenta")
    table.add_column("MAE", style="blue")
    table.add_column("Cohen's Kappa", style="green")

    for h in result.epoch_history:
        table.add_row(
            str(h["epoch"]),
            f"{h['loss']:.4f}",
            f"{h['mse']:.2f}",
            f"{h['mae']:.2f}",
            f"{h['kappa']:.3f}",
        )

    console.print(table)
    console.print(
        Panel(
            f"[bold green]Training Completed Successfully![/bold green]\n"
            f"Device Used: [bold cyan]{result.device_used.upper()}[/bold cyan]\n"
            f"Elapsed Time: [bold]{result.training_time_seconds:.2f}s[/bold]\n"
            f"Final MSE: [bold]{result.final_mse:.2f}[/bold] | Final MAE: [bold]{result.final_mae:.2f}[/bold]\n"
            f"Final Agreement (Cohen's Kappa): [bold]{result.final_cohen_kappa:.3f}[/bold]\n"
            f"Model Checkpoint: [bold underline]{result.checkpoint_saved_to}[/bold underline]",
            title="ARBITER Neural Training Summary",
            border_style="green",
        )
    )


@train_app.command("rubric")
def train_rubric_cmd(
    rubric_name: str = typer.Option("factual_correctness", "--rubric", "-r", help="Rubric to calibrate."),
    observations_count: int = typer.Option(10, "--count", "-c", help="Number of simulated/empirical observations."),
):
    """Calibrate rubric criteria weights against empirical observations."""
    from arbiter.discovery.tuner import RubricAutoTuner, TuningObservation
    from arbiter.evaluation.rubric import RubricLoader

    rubric = RubricLoader.get_rubric(rubric_name)
    tuner = RubricAutoTuner()

    # Generate observations based on criteria
    obs = []
    import random
    random.seed(42)
    for i in range(observations_count):
        scores = {}
        for c in rubric.criteria:
            scores[c.name] = round(random.uniform(40.0, 95.0), 1)
        gt = round(sum(scores[c.name] * c.weight for c in rubric.criteria) + random.uniform(-5.0, 5.0), 1)
        obs.append(TuningObservation(criteria_scores=scores, ground_truth_score=gt))

    res = tuner.tune_weights(rubric, obs)

    table = Table(title=f"Rubric Weight Calibration: {rubric.name}")
    table.add_column("Criterion", style="cyan")
    table.add_column("Original Weight", style="dim")
    table.add_column("Calibrated Weight", style="bold green")

    for c in rubric.criteria:
        orig = f"{res.original_weights.get(c.name, 0.0):.2f}"
        opt = f"{res.optimized_weights.get(c.name, 0.0):.2f}"
        table.add_row(c.name, orig, opt)

    console.print(table)
    console.print(
        Panel(
            f"MSE Before: [yellow]{res.mse_before:.2f}[/yellow] -> MSE After: [green]{res.mse_after:.2f}[/green]\n"
            f"Correlation Before: [yellow]{res.correlation_before:.3f}[/yellow] -> Correlation After: [green]{res.correlation_after:.3f}[/green]\n"
            f"Tuned Rubric: [bold cyan]{res.tuned_rubric.id}[/bold cyan]",
            title="Rubric Optimization Report",
            border_style="blue",
        )
    )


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
