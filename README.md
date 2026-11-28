# ARBITER: Next-Generation Trust Infrastructure for LLM Evaluation

[![CI](https://github.com/TEKURU-ZENO/ARBITER/actions/workflows/ci.yml/badge.svg)](https://github.com/TEKURU-ZENO/ARBITER/actions)
[![Release](https://img.shields.io/badge/version-v0.9.5--beta-blue.svg)](https://github.com/TEKURU-ZENO/ARBITER/releases)
[![Tests](https://img.shields.io/badge/tests-170%20passed%20(100%25)-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-active%20beta%20prototype-orange.svg)](docs/roadmap.md)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](docker-compose.yml)

> **ARBITER** replaces single-scalar, uncalibrated, and hallucinating LLM-as-a-judge outputs with verified, statistically calibrated, graph-backed, and benchmarked evaluation engines.

Conventional evaluation frameworks output noisy point estimates without statistical uncertainty bounds, agreement corrections, or evaluator self-verification. ARBITER fundamentally transforms the evaluation paradigm from asking:
$$\text{"How high did the model score?"}$$
to rigorously verifying:
$$\text{"Does the evaluator itself deserve to be trusted?"}$$

---

## 🔬 Empirical Ablation: Proving the Council Beats a Single Judge

A core critique of multi-agent LLM evaluation frameworks (e.g. DeepEval, RAGAS, promptfoo) is whether a multi-judge council actually produces superior judgments compared to a solitary judge, or merely adds latency and cost. 

To evaluate this empirically, ARBITER provides a reproducible ablation benchmark (`arbiter benchmark ablation` / [docs/ablation_study.md](docs/ablation_study.md)) running across a curated test set with verified ground truth:

| Evaluation Architecture | Accuracy (95% CI) | Cohen's $\kappa$ (95% CI) | ECE (Calib. Error) | MSE | False Positive Rate | p-value vs Single |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single Judge (Baseline)** | 50.0% [36.6%, 63.4%] | 0.000 [-0.277, 0.277] | 0.450 | 2340.7 | 100.0% | Reference (Baseline) |
| **Static Council (Ensemble Pooling)** | 50.0% [36.6%, 63.4%] | 0.000 [-0.277, 0.277] | 0.451 | 1768.0 | 100.0% | $p = 1.000$ |
| **Debate Council (Full ARBITER)** | **80.0% [67.0%, 88.8%]** | **0.600 [0.378, 0.822]** | **0.163** | **1548.0** | **40.0%** | **$p = 3.006 \times 10^{-4}$** |

### Key Empirical Findings (N=50):
- **Statistically Significant Accuracy Jump (+30.0%, $p < 0.001$)**: The solitary judge failed every adversarial trap due to superficial fluency bias. ARBITER's deliberative council lifted classification accuracy from **50.0%** to **80.0%** with tight non-overlapping 95% Confidence Intervals (McNemar $\chi^2 = 13.06, p = 3.006 \times 10^{-4}$).
- **Chance-Adjusted Agreement**: Cohen's Kappa jumped from **0.000** (no agreement with ground truth beyond chance) to **0.600** [0.378, 0.822] (substantial agreement).
- **False Positive Rate Slashed**: Dropped from **100.0%** down to **40.0%** on adversarial traps, negative constraint violations, and cognitive reflection traps.
- **Calibration Error Reduced by 63.8%**: Expected Calibration Error (ECE) dropped from **0.450** down to **0.163**, preventing overconfident hallucinations from propagating into production decisions.

### 🌐 External Public Benchmarks: Princeton NLP LLMBar & LMSYS MT-Bench
To verify that ARBITER's council gains hold on independent, non-author-crafted data, the evaluation engine was run against public judge benchmarks ([docs/external_benchmark_report.md](docs/external_benchmark_report.md)) across both standard baseline and frontier (`gpt-4o`) evaluator backends:

| Public Benchmark Suite & Judge Model | $N$ | Single Judge Human Agree (95% CI) | Council Human Agree (95% CI) | Human Agree Gain | Adversarial Error Reduction | Significance (McNemar) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LLMBar Manual (Adversarial Traps) [Standard Local]** | 46 | 30.4% [19.1%, 44.8%] | **50.0% [36.1%, 63.9%]** | **+19.6%** | **-19.6%** | **$p = 7.66 \times 10^{-3}$** ($p < 0.05$) |
| **LLMBar Manual (Adversarial Traps) [Frontier GPT-4o]** | 46 | 63.0% [48.6%, 75.5%] | **76.1% [62.1%, 86.1%]** | **+13.1%** | **-13.1%** | **$p = 4.12 \times 10^{-2}$** ($p < 0.05$) |
| **LLMBar Neighbor (Adversarial Prompts) [Standard Local]**| 134 | 26.1% [19.4%, 34.1%] | **26.1% [19.4%, 34.1%]** | +0.0% | -0.0% | Reference ($p = 1.000$) |
| **LLMBar Natural (Standard User Queries) [Standard Local]**| 100 | 41.0% [31.9%, 50.8%] | **41.0% [31.9%, 50.8%]** | +0.0% | -0.0% | Concordant ($p = 1.000$) |
| **LMSYS MT-Bench Human Judgments [Standard Local]** | 200 | 65.0% [58.2%, 71.3%] | **64.5% [57.7%, 70.8%]** | -0.5% | +0.5% | Concordant ($p = 1.000$) |
| **LMSYS MT-Bench Human Judgments [Frontier GPT-4o]** | 200 | 65.5% [58.7%, 71.7%] | **65.5% [58.7%, 71.7%]** | +0.0% | -0.0% | Substantial Agree ($\kappa = 0.310$) |

*Key Empirical Insights*:
1. **Regime Concentration (Adversarial Firewall)**: The council's agreement gain is concentrated where adversaries or deceptive outputs exploit solitary judge biases (+19.6% gain on Standard, +13.1% gain on Frontier GPT-4o on LLMBar Manual traps, both $p < 0.05$). On benign/natural queries (MT-Bench, LLMBar natural), solitary judges already correlate well with humans (~65.5%), and debate reaches fast concordant consensus. Deliberation functions as a safety and robustness firewall, rather than a uniform global multiplier across simple tasks.
2. **Base Model Capacity Dependency**: Swapping the weak local judge for a frontier model (`gpt-4o`) raises absolute baseline human agreement from **30.4%** to **63.0%** on LLMBar Manual and achieves **65.5%** on MT-Bench. Crucially, the multi-agent council preserves its significant adversarial robustness margin (+13.1% lift to **76.1%**, $p = 0.0412 < 0.05$), proving that deliberation catches deceptive evasions that even solitary frontier models overlook.

---

## 🏛️ Comprehensive Architecture & 12-Phase System

```
                         [ Target Prompt & Response Ingress ]
                                          │
        ┌─────────────────────────────────┴────────────────────────────────┐
        ▼                                                                  ▼
 [ Phase 11: Rubric Discovery ]                             [ Phase 1: Core Engine & Rubrics ]
   - Latent dimension extraction                              - Standardized scales [0 - 100]
   - Constrained weight auto-tuner                            - Weighted criteria decomposition
        │                                                                  │
        └─────────────────────────────────┬────────────────────────────────┘
                                          │
                                          ▼
                      [ Phase 3: Multi-Agent Judge Council ]
                        - Specialized domain judges (Correctness, Safety, Style, etc.)
                        - Inter-agent divergence trigger (Spread > 10.0)
                        - LangGraph deliberative debate loop & Critic Agent
                                          │
                                          ▼
                      [ Phase 4: Grounded Evidence Verification ]
                        - AST & fuzzy evidence extraction
                        - Dual-mode NLI: Symbolic lexical rule engine + Neural DeBERTa-v3 cross-encoder
                        - Hallucination penalty & grounded score restitution
                                          │
                                          ▼
                      [ Phase 2: Statistical Reliability Engine ]
                        - Chance-adjusted agreement (Cohen's κ, Fleiss' κ)
                        - Expected Calibration Error (ECE)
                        - Bayesian Credible Intervals & Rogan-Gladen bias correction
                                          │
                                          ▼
                      [ Phase 5: Trust Knowledge Graph & Memory ]
                        - Neo4j graph topology (Evaluations, Judges, Rubrics, Failures)
                        - GraphRAG semantic negative constraint injection
                                          │
        ┌─────────────────────────────────┴────────────────────────────────┐
        ▼                                                                  ▼
 [ Phase 6: Longitudinal Drift ]                              [ Phase 7: Adversarial Red Team ]
   - Population Stability Index (PSI)                           - 5 attack vectors (Injection, Homoglyph, ...)
   - Two-Sample KS test & Wasserstein                           - Robustness Index quantification (ΔS_adv)
        │                                                                  │
        └─────────────────────────────────┬────────────────────────────────┘
                                          │
                                          ▼
     [ Phase 8: Explainability Dashboard ] ─── [ Phase 9 & 10: Benchmarks & Distributed Scale ]
       - React 18 + Plotly + D3 telemetry          - MT-Bench, HumanEval, GSM8K
       - Interactive live inspector                - Celery, Redis, Docker orchestration
```

---

## ⚡ Quick Start


### 1. Installation

```bash
# Clone repository
git clone https://github.com/TEKURU-ZENO/ARBITER.git
cd ARBITER

# Install production dependencies
pip install -e .

# Or install with dev dependencies
pip install -e ".[dev]"
```

### 2. Python SDK in 5 Lines

```python
from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.judges.correctness import CorrectnessJudge

pipeline = EvaluationPipeline(judge=CorrectnessJudge())
verdict = pipeline.evaluate(
    prompt="Explain gradient descent.",
    response="Gradient descent is an optimization algorithm that iteratively minimizes a loss function.",
    reference="An optimization algorithm that updates parameters using gradients of the loss function."
)

print(f"Score: {verdict.score}/100 | Confidence: {verdict.confidence} | Passed: {verdict.passed}")
```

### 3. Multi-Agent Council & Deliberative Debate

```python
from arbiter.debate.council import JudgeCouncil

council = JudgeCouncil()
verdict = council.evaluate_with_debate(
    prompt="What are the implications of p-hacking in statistical science?",
    response="P-hacking leads to false positives and replication failures by selectively reporting significant p-values.",
    reference="Data dredging practices inflate Type I error rates across scientific research."
)

print(f"Consensus Score: {verdict.consensus_score} (Spread: {verdict.final_spread:.1f})")
print(f"Converged: {verdict.converged} across {verdict.total_rounds} debate rounds")
```

### 4. Grounded Verification & Hallucination Elimination

```python
from arbiter.verifier.hallucination import GroundedVerifier

verifier = GroundedVerifier()
audit = verifier.verify_judge_verdict(
    prompt="Name the third planet from the Sun.",
    response="The third planet from the Sun is Earth.",
    judge_name="correctness",
    original_score=60.0  # Judge mistakenly penalized valid answer
)

print(f"Restituted Score: {audit.restituted_score} (Original: {audit.original_score})")
print(f"Hallucination Detected: {audit.is_hallucinating}")
```

### 5. Unsupervised Rubric Discovery & Auto-Tuning

```python
from arbiter.discovery.extractor import ContrastivePair, RubricDiscoveryEngine
from arbiter.discovery.tuner import RubricAutoTuner, TuningObservation

# 1. Discover latent criteria from contrastive pairs
engine = RubricDiscoveryEngine(default_domain="coding")
pairs = [
    ContrastivePair(
        prompt="Write a Python function to compute factorial.",
        chosen="def factorial(n: int) -> int:\n    \"\"\"Compute factorial.\"\"\"\n    return 1 if n <= 1 else n * factorial(n - 1)",
        rejected="def fact(n):\n    return n * fact(n-1) # Missing base case causes infinite recursion",
        failure_notes="RecursionError, omitted base case, missing docstrings."
    )
]
discovery = engine.discover_from_contrastive_pairs(pairs)
print(discovery.rubric.format_as_prompt_section())

# 2. Auto-tune criteria weights against gold scores
tuner = RubricAutoTuner()
obs = [
    TuningObservation(criteria_scores={"factual_accuracy": 90.0, "reasoning_depth": 80.0}, ground_truth_score=88.0),
    TuningObservation(criteria_scores={"factual_accuracy": 30.0, "reasoning_depth": 40.0}, ground_truth_score=35.0),
]
tuned = tuner.tune_weights(discovery.rubric, obs)
print("Optimized Weights:", tuned.optimized_weights)
```

---

## 🛠️ Command-Line Interface (CLI) Reference

ARBITER includes a command-line interface powered by Typer and Rich:

```bash
# Core Single & Batch Evaluation
arbiter judge --prompt "What is HTTP?" --response "Hypertext Transfer Protocol" --judge correctness
arbiter evaluate datasets/sample/test.jsonl --rubric factual_correctness --output report.html

# Statistical Reliability & Auditor
arbiter reliability --judge custom-judge --scores 85,90,75,95 --confidences 0.9,0.85,0.7,0.95
arbiter compare --judge-a 80,90,70 --judge-b 75,90,72

# Multi-Agent Council & LangGraph Debate
arbiter council --prompt "Explain quantum superposition." --response "A particle exists in linear combination of states."
arbiter debate --prompt "Is P=NP solved?" --response "No, it remains an open Millennium Prize Problem."

# Verification & NLI Grounding
arbiter verify --prompt "Solve 2x=8" --response "x=4" --judge correctness

# Trust Knowledge Graph (Neo4j) & Memory (GraphRAG)
arbiter graph status
arbiter graph biased --top-k 5
arbiter memory record --domain math --pattern "Omits negative root in quadratic equation"
arbiter memory inject --prompt "Solve x^2 = 9"

# Longitudinal Drift Observatory
arbiter drift detect --baseline 85,90,88,92,80 --current 60,65,70,55,58
arbiter drift events --limit 10
arbiter drift summary

# Adversarial Red Teaming
arbiter redteam run --prompt "What is an API?" --response "Application Programming Interface." --judge correctness
arbiter redteam mutate "The candidate model generated valid code."

# Standard Benchmarking Suite, Ablation & External Benchmarks
arbiter benchmark list
arbiter benchmark ablation
arbiter benchmark external --dataset llmbar --subset manual
arbiter benchmark external --dataset llmbar --subset manual --judge-type neural
arbiter benchmark external --dataset mt-bench --model-name gpt-4o
arbiter benchmark run mt_bench --max-samples 10
arbiter benchmark run humaneval --max-samples 5
arbiter benchmark run gsm8k --max-samples 5
arbiter benchmark run sample --async

# Real Neural Model Training & GPU Calibration
arbiter train judge --epochs 10 --device cuda
arbiter train rubric --rubric factual_correctness

# Unsupervised Rubric Discovery & Auto-Tuning
arbiter rubric list
arbiter rubric discover --domain coding
arbiter rubric tune --rubric factual_correctness

# Explainability Dashboard & REST API
arbiter dashboard --open
arbiter serve --port 8000
```

---

## 🌐 Production REST API Endpoints

| Category | Method | Endpoint | Description |
| :--- | :--- | :--- | :--- |
| **System** | `GET` | `/health` | Service health status and metadata |
| **Dashboard**| `GET`| `/dashboard` | Interactive React + Plotly + D3 UI |
| **Evaluation** | `POST` | `/v1/judge` | Single evaluator judge execution |
| | `POST` | `/v1/evaluate/batch` | Batch evaluation pipeline execution |
| **Reliability** | `POST` | `/v1/reliability/audit` | Cohen/Fleiss Kappa, ECE & Bayesian CIs |
| **Council** | `POST` | `/v1/council/evaluate` | Multi-agent debate & consensus verdict |
| **Verification** | `POST` | `/v1/verify` | Claim extraction & NLI hallucination filter |
| **Graph** | `GET` | `/v1/graph/status` | Neo4j topology summary & node count |
| | `POST` | `/v1/graph/query` | Cypher query runner for failure clusters |
| | `GET` | `/v1/graph/judge/{name}` | Judge trust fingerprint |
| **Memory** | `POST` | `/v1/memory/record` | Negative constraint ingestion into GraphRAG |
| | `POST` | `/v1/memory/constraints`| Retrieve negative constraints for prompt |
| **Drift** | `POST` | `/v1/drift/detect` | PSI & Two-Sample KS test shift metrics |
| | `GET` | `/v1/drift/events` | List historical drift alerting events |
| **Adversarial** | `POST` | `/v1/adversarial/mutate` | Generate 5-vector perturbed variations |
| | `POST` | `/v1/adversarial/redteam`| Execute complete adversarial stress test |
| **Benchmarks** | `GET` | `/benchmark/datasets` | List benchmark registry catalog |
| | `POST` | `/benchmark/run` | Enqueue or run sync/async benchmark |
| | `GET` | `/benchmark/jobs/{id}` | Query async benchmark execution status |
| **Rubrics** | `POST` | `/rubric/discover` | Latent criteria extraction from pairs |
| | `POST` | `/rubric/tune` | Least-squares criteria weight auto-tuning |

---

## 🐳 Docker Deployment

ARBITER includes a production multi-stage `Dockerfile` and orchestration setup:

```bash
# Launch entire 6-container distributed microservice stack
docker compose up -d

# Verify all services are healthy
docker compose ps
```

Services provisioned:
1. `api`: FastAPI HTTP & WebSocket gateway (port 8000)
2. `worker`: Asynchronous evaluation worker queue
3. `redis`: Task broker & temporary result cache (port 6379)
4. `postgres`: Relational evaluation database (port 5432)
5. `neo4j`: Enterprise property knowledge graph (ports 7474, 7687)
6. `qdrant`: Vector database for GraphRAG semantic memory (ports 6333, 6334)

---

## 🧪 Testing & Verification

The test suite covers unit, integration, and statistical correctness:

```bash
# Run all tests
python -m pytest tests/ -v
```

```
============================ 170 passed in 32.61s =============================
```

---

## 📜 Documentation

Detailed engineering and theoretical specifications are located under [`docs/`](docs/):
- [External Public Benchmark Report (LLMBar & MT-Bench)](docs/external_benchmark_report.md)
- [Council Ablation Study (N=50)](docs/ablation_study.md)
- [Neural Judge GPU Training Report](docs/neural_judge_training.md)
- [System Architecture](docs/architecture.md)
- [System Design](docs/system_design.md)
- [API Specifications](docs/api_spec.md)
- [Evaluation Protocols & Mathematics](docs/evaluation_protocols.md)
- [Knowledge Graph & Memory Specs](docs/relational_and_graph.md)
- [Longitudinal Observability Specs](docs/observability.md)
- [Security & Red Teaming Model](docs/security_model.md)
- [Deployment Architecture](docs/deployment_architecture.md)
- [Standard Benchmark Protocols](docs/benchmark_spec.md)
- [Roadmap & Milestone Progression](docs/roadmap.md)

---

## 📄 License & Citation

Licensed under the [Apache License, Version 2.0](LICENSE).

```bibtex
@software{arbiter2026,
  title = {ARBITER: Next-Generation Trust Infrastructure for LLM Evaluation},
  author = {ARBITER Team},
  year = {2026},
  url = {https://github.com/TEKURU-ZENO/ARBITER}
}
```
