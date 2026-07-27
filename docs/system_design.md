# ARBITER: System Design & Lifecycle Specification

## Service Boundaries & Module Ownership

| Service / Module | Package Path | Primary Owner | Technology Stack |
| :--- | :--- | :--- | :--- |
| **API Gateway** | `arbiter.api` | Backend Team | FastAPI, Pydantic v2 |
| **CLI / SDK Interface** | `arbiter.cli` | DevTools Team | Typer, Rich |
| **Judge Ensemble** | `arbiter.judges` | Core AI Team | LangGraph, Instructor |
| **Debate & Consensus** | `arbiter.debate` | Core AI Team | LangGraph StateGraph |
| **Reliability Metrics** | `arbiter.metrics` | Stats Team | SciPy, scikit-learn |
| **Evidence Verifier** | `arbiter.verifier` | NLP Team | DeBERTa-v3, Tree-sitter |
| **Adversarial Engine** | `arbiter.adversarial` | Red Team | Custom Perturbers |
| **Graph & Memory Store**| `arbiter.graph` / `arbiter.memory` | Graph Team | Neo4j Cypher, Qdrant |
| **Benchmark Runner** | `arbiter.benchmark` | Benchmarks Team | Asyncio, Hugging Face |
| **Observability/Logs** | `arbiter.evaluation` | Platform Team | Celery, Redis, Postgres |

---

## Evaluation Request Lifecycle (Synchronous vs Asynchronous)

```
[Client] ──> POST /evaluate ──> [FastAPI Gateway]
                                       │
                        ┌──────────────┴──────────────┐
                   (Sync Request)               (Async Task)
                        │                             │
               [Inline Execution Pool]     [Enqueue to Celery / Redis]
                        │                             │
           ┌────────────┴────────────┐                └──> [Worker Node Pool]
           │                         │
  [Judge Council]            [Adversarial Mutation]
           │                         │
           └────────────┬────────────┘
                        │
             [Debate Engine (if spread > threshold)]
                        │
             [NLI Evidence Verification]
                        │
             [Bayesian Trust Calculation]
                        │
       ┌────────────────┴────────────────┐
       │                                 │
[PostgreSQL Log]                   [Neo4j Commit]
       │                                 │
       └────────────────┬────────────────┘
                        │
              [Response / Webhook]
```

---

## Asynchronous Workflow & Queue Topology

1. **Ingress**: Async jobs submitted to `POST /benchmark/run` or long evaluation batches return `job_id` with HTTP 202 Accepted.
2. **Broker**: Redis key-value store routing queues:
   - `queue_eval_high`: Interactive single-prompt judge requests.
   - `queue_eval_batch`: Benchmark runs (MT-Bench, GSM8K).
   - `queue_nli_verifier`: Heavy CPU/GPU NLI inference tasks.
   - `queue_graph_sync`: Neo4j & Qdrant background memory commits.
3. **Execution Workers**: Celery distributed workers scale horizontally across available CPU/GPU nodes.

---

## Retry Policies & Resilience Controls

- **LLM API Calls**: Exponential backoff with jitter (`initial_delay=1.0s`, `backoff_factor=2.0`, `max_retries=4`). Handled via `tenacity`.
- **Database Operations**: Circuit breaker pattern on Neo4j and PostgreSQL pooled connections (trip threshold = 5 consecutive connection failures, reset timeout = 30s).
- **Graceful Degradation**:
  - If Neo4j GraphRAG memory search fails/times out, evaluation proceeds without injected negative constraints.
  - If NLI Verifier times out, critique is marked `Unverified` rather than throwing a system 500 error.

---

## Caching Strategy

- **Prompt / Response Hash Cache**: Redis key `cache:eval:{sha256(prompt+response+rubric_id)}`. TTL = 24 hours.
- **Judge Persona Prompt Cache**: System prompts pre-loaded into memory at application worker startup.
- **Embedding Cache**: Qdrant vector index maintains persistent HNSW graph for fast cosine similarity lookups.
