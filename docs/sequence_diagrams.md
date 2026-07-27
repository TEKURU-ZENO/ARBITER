# ARBITER: System Sequence Diagrams

## 1. Single Prompt Evaluation Lifecycle Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Gateway as FastAPI Gateway
    participant Council as Judge Council
    participant Debate as Debate Engine
    participant Verifier as Evidence Verifier
    participant Bayes as Bayesian Engine
    participant DB as PostgreSQL & Neo4j

    User->>Gateway: POST /evaluate (prompt, response, rubric)
    Gateway->>Council: Invoke Specialized Judges (A, B, C, D)
    par Judge A Execution
        Council->>Council: Judge A (Correctness)
    and Judge B Execution
        Council->>Council: Judge B (Reasoning)
    and Judge C Execution
        Council->>Council: Judge C (Instruction)
    and Judge D Execution
        Council->>Council: Judge D (Hallucination)
    end
    Council-->>Gateway: Initial Verdicts & Score Spread
    alt Score Spread > Threshold (Divergence Detected)
        Gateway->>Debate: Trigger Multi-Agent Debate
        Debate->>Debate: Critic Evaluation & Consensus Round
        Debate-->>Gateway: Refined Consensus Verdict
    end
    Gateway->>Verifier: Extract Critique Claims & Validate Context
    Verifier->>Verifier: Run NLI Cross-Encoder Verification
    Verifier-->>Gateway: Verification Status (Entailed / Contradicted)
    Gateway->>Bayes: Compute Calibrated Score, ECE & Confidence Interval
    Bayes-->>Gateway: Final Calibrated Score Payload
    par Persist Event Log
        Gateway->>DB: Write Transaction to PostgreSQL
    and Persist Topology Graph
        Gateway->>DB: Write Nodes & Edges to Neo4j
    end
    Gateway-->>User: Return Calibrated Evaluation Response JSON
```

---

## 2. Benchmark Suite Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    actor CLI as CLI / User
    participant Runner as Benchmark Runner
    participant Queue as Celery Workers
    participant Council as Judge Council
    participant Metrics as Reliability Engine
    participant Dash as Dashboard / MLflow

    CLI->>Runner: arbiter benchmark run --dataset gsm8k --model qwen-2.5
    Runner->>Runner: Load Dataset & Partition Tasks
    Runner->>Queue: Dispatch Batch Workload Jobs
    loop Task Processing in Parallel
        Queue->>Council: Evaluate Instance (Prompt, Model Output)
        Council-->>Queue: Raw Judge Scores & Rationales
    end
    Queue-->>Runner: Batch Completion Event
    Runner->>Metrics: Calculate Aggregate Cohen/Fleiss Kappa, ECE, PSI
    Metrics-->>Runner: Statistical Benchmark Metrics Summary
    par Report Generation
        Runner->>Dash: Stream Telemetry & Upload MLflow Artifacts
        Runner-->>CLI: Export Local HTML/PDF Benchmark Report
    end
```

---

## 3. Nightly Longitudinal Drift Detection Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Cron as Nightly Cron Scheduler
    participant Obs as Drift Observatory
    participant DB as PostgreSQL Historical Store
    participant Stats as Statistical Engine
    participant Alert as Notification Service (Slack/Grafana)

    Cron->>Obs: Trigger Nightly Drift Check Task
    Obs->>DB: Query Historical Scores (Current Window vs Baseline Window)
    DB-->>Obs: Raw Score Time Series & Fingerprint Distributions
    Obs->>Stats: Compute Population Stability Index (PSI) & Kolmogorov-Smirnov Test
    Stats-->>Obs: PSI Value & KS p-value Matrix
    alt PSI > 0.25 (Significant Shift Detected)
        Obs->>Alert: Dispatch Drift Warning Notification
        Obs->>DB: Record Drift Event in `drift_events` Table
    end
    Obs-->>Cron: Task Complete
```

---

## 4. Evidence Verification & Hallucination Mitigation Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Judge as LLM Judge Model
    participant Extractor as Claim Extractor
    participant Retriever as Evidence Retriever
    participant NLI as NLI Model (DeBERTa-v3)
    participant Trust as Trust Score Manager

    Judge->>Extractor: Natural Language Critique Payload
    Extractor->>Extractor: Parse Critique into Atomic Claims
    Extractor->>Retriever: Retrieve Source Text Spans & Code ASTs
    Retriever-->>Extractor: Matching Context Snippets
    loop For Each Atomic Claim
        Extractor->>NLI: Evaluate (Premise: Context, Hypothesis: Critique Claim)
        NLI-->>Extractor: Label (Entailment / Contradiction / Neutral)
    end
    alt Any Claim Contradicted by Evidence
        Extractor->>Trust: Flag Judge Execution as Hallucination
        Trust->>Trust: Apply Trust Score Penalty to Judge Fingerprint
    end
```
