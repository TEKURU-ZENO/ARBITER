# ARBITER: System Architecture

## High-Level Architecture Overview

```
                        React Dashboard
                              │
                              │
                       FastAPI Gateway
                              │
          ┌───────────────────┼───────────────────┐
          │                   │                   │
    Judge Council      Benchmark Engine     CLI / SDK
          │                   │
          ├─────────────┬─────┘
          │             │
     Debate Engine  Evaluation Engine
          │             │
          ├─────┬───────┤
          │     │       │
      Metrics Verifier Mutation
          │
      Bayesian Engine
          │
 ┌────────┴────────┐
 │                 │
Neo4j        PostgreSQL
 │                 │
GraphRAG      Evaluation Logs
 │
Qdrant
```

## Component Responsibilities & Interface Specifications

### 1. FastAPI Gateway
- **Purpose**: Unified HTTP API ingress for evaluation workloads, benchmark initiation, and dashboard analytics telemetry.
- **Inputs**: HTTP REST payload (JSON / Form Data), Auth JWT headers.
- **Outputs**: Async task job tokens, evaluation results, streaming telemetry logs.
- **Dependencies**: Celery, Redis, PostgreSQL, Security Middleware.
- **Failure Modes**: Rate limit exhaustion (429), gateway timeout on sync calls (504), auth token validation failure (401).

### 2. Judge Council
- **Purpose**: Multi-agent deliberative ensemble coordinating specialized LLM judge personas (Correctness, Reasoning, Instruction, Hallucination, Safety, Style, Efficiency).
- **Inputs**: Target LLM prompt, candidate answer, gold reference, rubric constraints.
- **Outputs**: Per-judge score matrix, structured arguments, initial variance metric.
- **Dependencies**: LangGraph, LLM Inference Backends (vLLM / Ollama / OpenAI API).
- **Failure Modes**: LLM provider timeout, context window overflow, unparseable output format.

### 3. Debate & Consensus Engine
- **Purpose**: Orchestrates multi-round debate between dissenting judges and applies Critic refinement to derive weighted consensus.
- **Inputs**: Per-judge score matrix, rationales, divergence threshold policy.
- **Outputs**: Unified consensus score, debate transcript, convergence delta.
- **Dependencies**: LangGraph StateGraph, Critic Agent persona.
- **Failure Modes**: Infinite debate loops (capped at max rounds=3), lack of score convergence.

### 4. Bayesian Trust Engine
- **Purpose**: Computes chance-corrected agreement, sensitivity/specificity plug-in bias correction, ECE, and Bayesian confidence intervals.
- **Inputs**: Raw judge consensus scores, human calibration datasets, historical judge fingerprints.
- **Outputs**: Calibrated score ($\hat{p}_{adj}$), 95% Bayesian Confidence Interval, ECE metric.
- **Dependencies**: SciPy, NumPy, scikit-learn.
- **Failure Modes**: Insufficient calibration dataset size (fallback to unadjusted point estimate with warning).

### 5. Evidence Verifier (NLI)
- **Purpose**: Validates judge critiques against retrieved source snippets using NLI cross-encoders to eliminate hallucinated judge penalties.
- **Inputs**: Atomic critique assertions, retrieved context/code ASTs.
- **Outputs**: Assertion verification status (`Entailed`, `Contradicted`, `Neutral`), Hallucination Flag.
- **Dependencies**: SentenceTransformers, DeBERTa-v3, spaCy, Tree-sitter.
- **Failure Modes**: Vector retrieval miss, NLI model load timeout.

### 6. Adversarial Mutation Engine
- **Purpose**: Applies perturbations (instruction injection, homoglyphs, prompt stuffing, role confusion) to test evaluator robustness.
- **Inputs**: Raw evaluation prompt payload.
- **Outputs**: Mutated prompt payload, score sensitivity delta ($\Delta S_{adv}$).
- **Dependencies**: Mutation rule engines, Unicode transformers.
- **Failure Modes**: Malformed payload generation.

### 7. GraphRAG Memory & Neo4j Store
- **Purpose**: Property graph modeling evaluator topology and retrieving past failure contexts for dynamic few-shot prompt injection.
- **Inputs**: Contradicted judgments, human override feedback.
- **Outputs**: Graph memory context, few-shot negative constraints.
- **Dependencies**: Neo4j Enterprise, Qdrant Vector Store.
- **Failure Modes**: Graph database connection failure, vector index synchronization drift.

### 8. Benchmark Engine & CLI / SDK
- **Purpose**: Execution harness for standardized LLM research benchmarks (MT-Bench, HumanEval, GSM8K, TruthfulQA).
- **Inputs**: Dataset identifiers, target model API endpoints, benchmark configuration YAML.
- **Outputs**: Benchmark execution report, PDF, CSV, MLflow run artifacts.
- **Dependencies**: Datasets package, Typer CLI, ReportLab.
- **Failure Modes**: API rate limiting, dataset download connection drop.
