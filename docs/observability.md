# ARBITER: Observability & Telemetry Specifications

## Prometheus Metrics Inventory

| Metric Name | Type | Labels | Description |
| :--- | :--- | :--- | :--- |
| `arbiter_eval_requests_total` | Counter | `endpoint`, `status` | Total incoming HTTP evaluation requests |
| `arbiter_eval_latency_seconds` | Histogram | `judge_name`, `stage` | Latency distribution of evaluation steps |
| `arbiter_judge_score_value` | Gauge | `judge_name`, `target_model` | Latest score emitted by specific judge |
| `arbiter_inter_judge_kappa` | Gauge | `dataset`, `ensemble` | Rolling Cohen/Fleiss Kappa agreement score |
| `arbiter_judge_ece` | Gauge | `judge_name` | Expected Calibration Error metric |
| `arbiter_drift_psi` | Gauge | `target_model` | Population Stability Index drift value |
| `arbiter_token_consumption_total`| Counter | `model`, `token_type` | Total prompt/completion tokens consumed |
| `arbiter_celery_queue_depth` | Gauge | `queue_name` | Number of queued background jobs |
| `arbiter_neo4j_query_latency_ms` | Histogram | `query_type` | Latency of Cypher query executions |

---

## Grafana Dashboard Panels & Control Topology

```
+-----------------------------------------------------------------------------------+
|                        ARBITER OBSERVABILITY CONTROL CENTER                       |
+-----------------------------------------+-----------------------------------------+
| Panel 1: Real-Time Throughput & Latency | Panel 2: Inter-Judge Agreement Heatmap  |
| [Line Chart: req/s, p50/p95/p99 ms]     | [Matrix: Pairwise Cohen's Kappa]        |
+-----------------------------------------+-----------------------------------------+
| Panel 3: ECE & Calibration Curves       | Panel 4: Longitudinal Drift Timelines   |
| [Scatter Plot: Stated vs Empirical Acc] | [Time Series: PSI Drift Score Trends]   |
+-----------------------------------------+-----------------------------------------+
| Panel 5: Judge Health Matrix            | Panel 6: Red Team Robustness Score      |
| [Table: Trust Score, Status, Errors]    | [Gauge: Robustness % vs Mutations]      |
+-----------------------------------------+-----------------------------------------+
```

---

## Logging & Tracing Specifications

- **Structured Logging**: Standardized JSON format emitted to `stdout`/`stderr` and processed via FluentBit / Loki.
- **Trace Context Propagation**: OpenTelemetry distributed tracing injected across FastAPI gateway, Celery task workers, and database query drivers using standard `traceparent` headers.
