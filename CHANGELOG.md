# Changelog

All notable changes to ARBITER will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Phase 1 Core MVP

### Added
- Core evaluation engine and pipeline (`arbiter.evaluation.pipeline`).
- Base judge abstraction with structured outputs (`arbiter.judges.base`).
- Specialized judges: `CorrectnessJudge`, `ReasoningJudge`, `RubricJudge`.
- Flexible rubric loader supporting YAML & JSON with granular criteria and weighted scoring (`arbiter.evaluation.rubric`).
- CLI commands: `arbiter judge`, `arbiter evaluate`, and `arbiter serve`.
- FastAPI gateway with `/v1/judge`, `/v1/evaluate`, and `/health` endpoints.
- HTML and JSON evaluation report generators.
- Model backend interface supporting local deterministic mock provider, OpenAI, and custom API backends.
- Pre-configured YAML templates under `configs/` (`rubrics.yaml`, `judges.yaml`, `models.yaml`, `datasets.yaml`, `benchmark.yaml`).

## [0.0.1] - Phase 0 Research & System Design

### Added
- Full architectural and technical specifications under `docs/`.
- OpenAPI 3.1 REST API specification (`docs/api_spec.md`).
- Relational (PostgreSQL) and Property Graph (Neo4j) database schemas (`docs/relational_and_graph.md`).
- Mathematical specifications for Chance-adjusted Kappa, ECE, and Bayesian bias corrections (`docs/evaluation_protocols.md`).
- Benchmark specifications and deployment topology (`docs/benchmark_spec.md`, `docs/deployment_architecture.md`).
