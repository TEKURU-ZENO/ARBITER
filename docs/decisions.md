# ARBITER: Architecture Decision Records (ADRs)

## ADR 001: Selection of Neo4j for Judge Reliability Topology
- **Status**: Approved
- **Context**: Evaluator failure modes, prompt patterns, and agreement topographies require rich relational traversals across multi-entity networks (Judges, Rubrics, Prompts, Answers, Failures).
- **Decision**: Use Neo4j Enterprise as the property graph database engine.
- **Rationale**: Relational SQL queries for 4+ hop graph traversals exhibit excessive join latency. Cypher enables pattern matching (e.g., `MATCH (j)-[:OVER_SCORED]->(p)`).

---

## ADR 002: Selection of LangGraph for Deliberative Debate Orchestration
- **Status**: Approved
- **Context**: Multi-agent consensus requires stateful, cyclic iteration between specialized judge agents, critic agents, and dynamic termination conditions.
- **Decision**: Use LangGraph as the multi-agent framework.
- **Rationale**: Standard DAG orchestrators (like LangChain chains) do not natively support cyclic state updates and multi-round debate loops with conditional edge branching.

---

## ADR 003: Adoption of Bayesian Confidence Intervals & Bias Plug-in Estimators
- **Status**: Approved
- **Context**: LLM evaluation judgments exhibit stochastic variance and systematic leniency/strictness bias.
- **Decision**: Implement Bayesian uncertainty quantification and Sensitivity/Specificity plug-in bias estimation.
- **Rationale**: Single scalar point estimates disguise stochastic variability. Calibrated Bayesian confidence bounds ensure statistically valid evaluations across shifting prompt distributions.

---

## ADR 004: Selection of Qdrant for GraphRAG Memory Retrieval
- **Status**: Approved
- **Context**: Historical judge failure contexts must be matched semantically against incoming prompt structures for few-shot negative constraint injection.
- **Decision**: Use Qdrant as the vector database store.
- **Rationale**: High throughput, native HNSW indexing, and payload filtering capabilities integrate cleanly with Python API workers.

---

## ADR 005: Selection of FastAPI for API Gateway Ingress
- **Status**: Approved
- **Context**: High-concurrency async REST gateway required for handling evaluation workloads and WebSocket dashboard updates.
- **Decision**: Use FastAPI with Pydantic v2.
- **Rationale**: Native async/await support, OpenAPI 3.1 schema generation, and fast serialization speeds via Rust-backed Pydantic v2.

---

## ADR 006: Selection of React + Plotly + D3 for Explainability Dashboard
- **Status**: Approved
- **Context**: Complex interactive visualizations required for agreement heatmaps, calibration curves, drift timelines, and graph networks.
- **Decision**: Build React frontend using Plotly and D3.js.
- **Rationale**: Plotly provides out-of-the-box statistical charts, while D3.js enables custom force-directed graph layouts for Neo4j provenance mapping.

---

## ADR 007: Adoption of OpenAPI 3.1 Specification Standard
- **Status**: Approved
- **Context**: Modern API contract standard required to generate SDKs and interactive API docs.
- **Decision**: Standardize on OpenAPI 3.1.
- **Rationale**: Full alignment with JSON Schema draft 2020-12 and seamless integration with FastAPI.
