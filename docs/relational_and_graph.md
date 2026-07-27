# ARBITER: Relational & Graph Database Schemas

## 1. PostgreSQL Relational Schema

### 1.1 `evaluation_runs` Table
Stores granular execution records for individual evaluation events.

```sql
CREATE TABLE IF NOT EXISTS evaluation_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_hash VARCHAR(64) UNIQUE NOT NULL,
    dataset_name VARCHAR(128) NOT NULL,
    target_model VARCHAR(128) NOT NULL,
    judge_ensemble VARCHAR(256) NOT NULL,
    raw_score NUMERIC(5, 2) NOT NULL,
    calibrated_score NUMERIC(5, 2) NOT NULL,
    ci_lower NUMERIC(5, 2) NOT NULL,
    ci_upper NUMERIC(5, 2) NOT NULL,
    variance NUMERIC(6, 3) NOT NULL,
    ece_metric NUMERIC(5, 4) NOT NULL,
    latency_ms INTEGER NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'COMPLETED',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_eval_runs_dataset ON evaluation_runs(dataset_name);
CREATE INDEX idx_eval_runs_model ON evaluation_runs(target_model);
CREATE INDEX idx_eval_runs_created ON evaluation_runs(created_at DESC);
```

### 1.2 `telemetry` Table
Captures execution performance and API resource consumption metrics.

```sql
CREATE TABLE IF NOT EXISTS telemetry (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    gpu_mem_used_mb INTEGER,
    api_provider VARCHAR(64) NOT NULL,
    status_code INTEGER NOT NULL DEFAULT 200,
    recorded_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_telemetry_run_id ON telemetry(run_id);
```

### 1.3 `benchmark_runs` Table
Tracks macro benchmark evaluation suite executions.

```sql
CREATE TABLE IF NOT EXISTS benchmark_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    benchmark_name VARCHAR(64) NOT NULL,
    model_under_test VARCHAR(128) NOT NULL,
    sample_count INTEGER NOT NULL,
    cohen_kappa NUMERIC(4, 3),
    fleiss_kappa NUMERIC(4, 3),
    mean_accuracy NUMERIC(5, 2),
    psi_drift_score NUMERIC(5, 4),
    completed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

### 1.4 `drift_events` Table
Records automated longitudinal drift alerts triggered by Kolmogorov-Smirnov / PSI metrics.

```sql
CREATE TABLE IF NOT EXISTS drift_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    judge_name VARCHAR(128) NOT NULL,
    target_model VARCHAR(128) NOT NULL,
    psi_score NUMERIC(5, 4) NOT NULL,
    ks_p_value NUMERIC(6, 5) NOT NULL,
    severity VARCHAR(16) NOT NULL CHECK (severity IN ('LOW', 'WARNING', 'CRITICAL')),
    detected_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

### 1.5 `trust_scores` Table
Stores rolling historical trust scores computed for LLM judge instances.

```sql
CREATE TABLE IF NOT EXISTS trust_scores (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    judge_name VARCHAR(128) NOT NULL,
    domain VARCHAR(64) NOT NULL DEFAULT 'general',
    trust_score NUMERIC(5, 2) NOT NULL,
    ece NUMERIC(5, 4) NOT NULL,
    kappa NUMERIC(4, 3) NOT NULL,
    position_bias NUMERIC(4, 3) NOT NULL,
    hallucination_rate NUMERIC(4, 3) NOT NULL,
    status VARCHAR(32) NOT NULL CHECK (status IN ('Production', 'Stable', 'Review', 'Quarantine')),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

---

## 2. Neo4j Property Knowledge Graph Schema

### 2.1 Node Labels & Properties
- `:Judge` `{id: STRING, name: STRING, backbone: STRING, trust_score: FLOAT}`
- `:Prompt` `{id: STRING, text_hash: STRING, domain: STRING}`
- `:Rubric` `{id: STRING, version: STRING, criteria: STRING}`
- `:Answer` `{id: STRING, model: STRING, content_hash: STRING}`
- `:Dataset` `{name: STRING, version: STRING}`
- `:Benchmark` `{name: STRING, split: STRING}`
- `:Failure` `{id: STRING, error_type: STRING, description: STRING}`
- `:Model` `{name: STRING, provider: STRING}`
- `:Run` `{id: STRING, timestamp: DATETIME}`

### 2.2 Relationship Types
- `(:Judge)-[:SCORED {score: FLOAT, timestamp: DATETIME}]->(:Answer)`
- `(:Judge)-[:AGREED_WITH {delta: FLOAT}]->(:Judge)`
- `(:Judge)-[:CONTRADICTED {delta: FLOAT}]->(:Judge)`
- `(:Judge)-[:HALLUCINATED_ON]->(:Failure)`
- `(:Judge)-[:OVER_SCORED {bias_magnitude: FLOAT}]->(:Prompt)`
- `(:Judge)-[:UNDER_SCORED {bias_magnitude: FLOAT}]->(:Prompt)`
- `(:Answer)-[:GENERATED_FROM]->(:Prompt)`
- `(:Prompt)-[:BELONGS_TO]->(:Dataset)`
- `(:Judge)-[:FAILED]->(:Failure)`

### 2.3 Schema Constraints & Indexes

```cypher
// Node Uniqueness Constraints
CREATE CONSTRAINT judge_id_unique IF NOT EXISTS FOR (j:Judge) REQUIRE j.id IS UNIQUE;
CREATE CONSTRAINT prompt_hash_unique IF NOT EXISTS FOR (p:Prompt) REQUIRE p.text_hash IS UNIQUE;
CREATE CONSTRAINT answer_hash_unique IF NOT EXISTS FOR (a:Answer) REQUIRE a.content_hash IS UNIQUE;
CREATE CONSTRAINT failure_id_unique IF NOT EXISTS FOR (f:Failure) REQUIRE f.id IS UNIQUE;

// Indexes for High-Frequency Graph Traversal
CREATE INDEX judge_name_idx IF NOT EXISTS FOR (j:Judge) ON (j.name);
CREATE INDEX prompt_domain_idx IF NOT EXISTS FOR (p:Prompt) ON (p.domain);
CREATE INDEX scored_timestamp_idx IF NOT EXISTS FOR ()-[r:SCORED]-() ON (r.timestamp);
```

### 2.4 Production Cypher Operational Queries

#### Query 1: Identify Most Biased Judges (Over-scoring Frequency)
```cypher
MATCH (j:Judge)-[o:OVER_SCORED]->(p:Prompt)
RETURN j.name AS judge_name, count(o) AS overscore_count, avg(o.bias_magnitude) AS mean_bias
ORDER BY overscore_count DESC
LIMIT 10;
```

#### Query 2: Judge Pairwise Disagreement Analysis
```cypher
MATCH (j1:Judge)-[c:CONTRADICTED]->(j2:Judge)
RETURN j1.name AS judge_1, j2.name AS judge_2, count(c) AS contradiction_count, avg(c.delta) AS mean_delta
ORDER BY contradiction_count DESC;
```

#### Query 3: Detect Failure Clusters by Prompt Domain
```cypher
MATCH (p:Prompt)<-[:GENERATED_FROM]-(a:Answer)<-[:SCORED]-(j:Judge)-[:FAILED]->(f:Failure)
RETURN p.domain AS domain, f.error_type AS failure_type, count(f) AS failure_count
ORDER BY failure_count DESC;
```

#### Query 4: Rubric Instability & Score Variance Traversal
```cypher
MATCH (r:Rubric)<-[:EVALUATED_WITH]-(run:Run)-[:HAS_ANSWER]->(a:Answer)<-[s:SCORED]-(j:Judge)
WITH r, a, stDev(s.score) AS score_variance
WHERE score_variance > 15.0
RETURN r.id AS rubric_id, r.version AS version, count(a) AS unstable_instances, avg(score_variance) AS mean_variance
ORDER BY mean_variance DESC;
```
