# ARBITER: End-to-End Data Flow Architecture

## Pipeline Stage Breakdown

```
 [1. Raw Input]
       │
       ▼
 [2. Preprocessing & Context Enrichment]
       │
       ▼
 [3. Multi-Agent Judge Council]
       │
       ▼
 [4. Debate & Consensus Mechanics]
       │
       ▼
 [5. NLI Evidence Verification]
       │
       ▼
 [6. Reliability & Bayesian Calibration]
       │
       ▼
 [7. Trust Score Formulation & Gating]
       │
       ▼
 [8. Dual Persistence (PostgreSQL & Neo4j Graph)]
       │
       ▼
 [9. Real-Time Observability Dashboard]
```

---

## Data Transformation Specifications per Stage

### Stage 1: Raw Input Ingestion
- **Format**: JSON Payload (`prompt`, `response`, `rubric_id` or explicit `rubric`, optional `gold_reference`).
- **Validation**: Schema validation via Pydantic v2. Invalid payloads rejected with HTTP 422.

### Stage 2: Preprocessing & Context Enrichment
- **Operation**: Injection of dynamic few-shot negative constraints queried from GraphRAG memory (Neo4j / Qdrant) based on past judge failure modes on similar prompt structures.
- **Enriched Object**: Unified Evaluation Context object containing prompt, response, rubric, gold reference, and active negative constraints.

### Stage 3: Multi-Agent Judge Council
- **Operation**: Parallel routing to specialized judge agents (`Correctness`, `Reasoning`, `Instruction`, `Hallucination`).
- **Output**: Array of raw `JudgeVerdict` objects, each containing: `judge_id`, `score` (0–100), `confidence` (0.0–1.0), and natural language `rationale`.

### Stage 4: Debate & Consensus Mechanics
- **Operation**: Inter-judge variance check. If score standard deviation $\sigma > \tau_{variance}$ (e.g., 10 points), trigger Critic agent and up to 3 debate rounds.
- **Output**: Unified consensus score $\bar{S}_{consensus}$, consensus rationale, and inter-judge variance delta.

### Stage 5: NLI Evidence Verification
- **Operation**: Extraction of atomic critique assertions from rationales. Cross-encoder NLI evaluation against context/AST snippets.
- **Output**: Assertion map with `verified_claims`, `hallucinated_claims`, and binary `is_judge_hallucinating` flag.

### Stage 6: Reliability & Bayesian Calibration
- **Operation**: Apply sensitivity ($Se$) and specificity ($Sp$) plugin estimator bias adjustment:
  $$\hat{p}_{adj} = \frac{\hat{p} + Sp - 1}{Se + Sp - 1}$$
- **Output**: Calibrated Score $\hat{p}_{adj}$, 95% Bayesian Confidence Interval $[\mu_{lower}, \mu_{upper}]$, and Expected Calibration Error (ECE).

### Stage 7: Trust Score Formulation & Gating
- **Operation**: Evaluation of composite Trust Score $\mathcal{T}$ for the evaluator instance:
  $$\mathcal{T} = w_1(1-\text{ECE}) + w_2\kappa_{adjusted} + w_3(1-\beta_{pos}) + w_4(1-\eta_{hallucination})$$
- **Output**: Evaluator Operational Status (`Production`, `Stable`, `Review`, `Quarantine`).

### Stage 8: Dual Persistence Layer
- **Relational (PostgreSQL)**: Transactional logs written to `evaluation_runs`, `telemetry`, and `trust_scores` tables.
- **Graph (Neo4j)**: Nodes (`Judge`, `Prompt`, `Answer`, `Rubric`, `FailureMode`) and directed typed edges (`SCORED`, `AGREED_WITH`, `CONTRADICTED`, `HALLUCINATED_ON`) committed atomically.

### Stage 9: Dashboard & Observability Ingress
- **Operation**: WebSocket and SSE events broadcasted to React frontend dashboard for live heatmap updates, agreement matrix rendering, and drift alerting.
