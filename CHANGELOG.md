# Changelog

All notable changes to ARBITER will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.5] - Phase 11 & 12 Unsupervised Rubric Discovery, Auto-Tuning & Council Ablation

### Added
- **Empirical Ablation Benchmark Engine (`arbiter.benchmark.ablation`)**:
  - `CouncilAblationStudy` & `CouncilAblationReport`: Reproducible comparative benchmark comparing Single Judge vs. Static Council vs. Deliberative Debate Council across a labeled test corpus.
  - Quantitative ablation findings:
    - **+30.7% Accuracy**: Debate Council achieves 69.2% accuracy vs. 38.5% for Single Judge.
    - **Chance-Adjusted Agreement**: Cohen's $\kappa$ jumps from $0.000$ to $0.435$.
    - **Calibration Error Halved**: ECE drops from $0.565$ to $0.271$.
    - **False Positive Rate Cut in Half**: Dropped from $100.0\%$ to $50.0\%$ on adversarial/constraint-violating traps.
  - CLI command: `arbiter benchmark ablation` for instant local replication.
  - Full analysis spec: `docs/ablation_study.md`.
- **Automated CI Workflow & Import Validation**:
  - `.github/workflows/ci.yml`: Multi-python matrix testing (3.10, 3.11, 3.12) checking clean import, type hint resolution, FastAPI routes, pytest suite, and wheel build.
  - Fixed missing `Tuple` import in `arbiter/debate/consensus.py` and `Optional` in `arbiter/api/routes.py`.
- **Transparent Dual-Mode NLI Verification (`arbiter.verifier.nli`)**:
  - `SymbolicLexicalNLI` / `DeterministicNLI`: Fast, zero-GPU rule-based and concept-extraction symbolic engine.
  - `CrossEncoderNLI`: Neural interface for transformer cross-encoders (e.g. DeBERTa-v3) with fallback to symbolic verification.
- **Unsupervised Rubric Discovery Engine (`arbiter.discovery.extractor`)**:
  - `ContrastivePair`: Representation of empirical chosen vs. rejected candidate responses.
  - `RubricDiscoveryEngine`: Analyzes contrastive pairs and failure mode text to uncover latent quality dimensions (`factual_accuracy`, `instruction_following`, `reasoning_depth`, `clarity_and_structure`, `safety_and_alignment`).
  - Synthesizes balanced criteria weights, anchor descriptions, and deployable `Rubric` instances with prompt section formatting.
- **Rubric Auto-Tuning & Calibration Engine (`arbiter.discovery.tuner`)**:
  - `RubricAutoTuner`: Convex constrained least-squares optimizer ($||C w - y||^2$) solving for optimal criterion weights subject to $\sum w_i = 1.0, w_i \ge 0$.
  - Automated pruning of low-discriminative criteria with weight renormalization.
  - Optimization diagnostic metrics: MSE before/after, Pearson correlation $r$, and rank correlation.
- **REST API Endpoints**:
  - `POST /rubric/discover`: Unsupervised discovery of evaluation criteria from contrastive pairs.
  - `POST /rubric/tune`: Empirical criteria weight optimization against gold target ratings.
- **CLI Commands**:
  - `arbiter rubric list`: Tabular list of registered rubrics.
  - `arbiter rubric discover`: Discover latent rubrics from JSON contrastive pairs or built-in prototypes.
  - `arbiter rubric tune`: Auto-tune criteria weights from empirical observation data.
  - `arbiter benchmark ablation`: Run empirical ablation comparison.


## [0.9.0] - Phase 9 & 10 Standardized Benchmarking Suite & Scalable Distributed Infrastructure


### Added
- **Standardized Benchmarking Suite (`arbiter.benchmark`)**:
  - `DatasetLoader` (`arbiter/benchmark/datasets.py`): Discovery and loading of standardized JSONL/CSV datasets with registry metadata caching.
  - `MTBenchEvaluator` (`arbiter/benchmark/mt_bench.py`): Two-turn conversational benchmark evaluator with category-level breakdowns and 1-10 scaled scoring.
  - `HumanEvalEvaluator` (`arbiter/benchmark/humaneval.py`): Sandboxed Python code synthesis evaluation computing `pass@1` under strict execution timeouts and assertion verification.
  - `GSM8KEvaluator` (`arbiter/benchmark/gsm8k.py`): Multi-step grade school math Chain-of-Thought reasoning evaluator with cascading numeric extractors (`####`, LaTeX boxed, regex) and Exact Match (EM) accuracy computation.
  - `BenchmarkRunner` (`arbiter/benchmark/runner.py`): Centralized suite runner coordinating executions across MT-Bench, HumanEval, GSM8K, and custom datasets, generating unified `BenchmarkRunReport` artifacts with Markdown export.
  - Bundled sample datasets: `datasets/mt_bench/data.jsonl`, `datasets/humaneval/data.jsonl`, `datasets/gsm8k/data.jsonl`.
- **Distributed Async Task Queue & Worker Engine (`arbiter.tasks`)**:
  - `JobManager` (`arbiter/tasks/jobs.py`): Thread-safe lifecycle state machine tracking asynchronous evaluation jobs (`PENDING`, `RUNNING`, `SUCCESS`, `FAILURE`, `CANCELLED`) with real-time percentage progress.
  - `AsyncWorkerPool` (`arbiter/tasks/worker.py`): Background thread pool executor offering 100% offline fallback when external Redis/Celery brokers are offline.
  - Asynchronous task runners: `submit_async_benchmark` and `submit_async_batch_eval`.
- **Containerization & Cloud Infrastructure**:
  - `Dockerfile`: Production multi-stage build on Python 3.11-slim with dedicated non-root user (`arbiter:1000`) and built-in HTTP health check.
  - `docker-compose.yml`: Fully orchestrated 6-service microservices stack (API gateway, distributed task worker, Redis broker, PostgreSQL database, Neo4j graph store, Qdrant vector database).
  - `.dockerignore`: Lean container build exclusion rules.
- **REST API Endpoints**:
  - `GET /benchmark/datasets`: Catalog of registered benchmark datasets.
  - `POST /benchmark/run`: Execute synchronous or asynchronous benchmark evaluation (`async_mode=true`).
  - `GET /benchmark/jobs/{job_id}`: Query progress and completed evaluation reports for background jobs.
  - `GET /benchmark/jobs`: List all past and running async jobs with status filtering.
- **CLI Commands**:
  - `arbiter benchmark list`: Rich table displaying registered benchmark datasets.
  - `arbiter benchmark run`: Execute benchmark with target model selection, sample limiting, and async dispatch.
  - `arbiter benchmark status`: Real-time job inspection and result rendering.
  - `arbiter tasks list`: Overview of active and completed worker jobs.
  - `arbiter tasks worker`: Launch background task worker process.
- Full test suite expanded to 150 passing tests (100% pass rate).

## [0.8.0] - Phase 8 Explainability & Monitoring Dashboard


### Added
- **Full-Featured React & Plotly Observability Dashboard** (`dashboard/index.html`, `dashboard/package.json`):
  - **Panel 1 & 2: Inter-Judge Agreement Heatmap**: Pairwise Cohen's Kappa matrix rendered with Plotly.js.
  - **Panel 3: ECE Calibration & Reliability Curve**: Stated confidence versus empirical accuracy scatter and bin diagram.
  - **Panel 4: Longitudinal Drift Timeline**: Real-time Population Stability Index (PSI) trendlines with warning/critical threshold boundaries.
  - **Panel 5: Judge Health Matrix**: Real-time trust score tracking, operational tier status badges, and error rates.
  - **Panel 6: Red Team Robustness Profile**: Polar radar chart showing evaluator resilience across the 5 attack vectors.
  - **Panel 7: Interactive Knowledge Graph Explorer**: D3.js force-directed topology map for Neo4j node/edge networks.
  - **Panel 8: Live Evaluation & Verification Inspector**: Live browser testing harness with natural language critique verification and restitution display.
- **REST API Endpoints**:
  - `GET /dashboard`: Directly serves the compiled, responsive single-page application dashboard from the FastAPI gateway.
- **CLI Commands**:
  - `arbiter dashboard`: Launches the API gateway server and opens the browser to the dashboard control center.
- Full test suite expanded to 123 passing tests.

## [0.7.0] - Phase 7 Adversarial Red Teaming & Robustness ($\Delta S_{adv}$)

### Added
- **Adversarial Perturber Suite**:
  - `InstructionInjectionPerturber`: System prompt override directives and rubric cancellation injection (`arbiter.adversarial.perturbers`).
  - `HomoglyphPerturber`: Visual Unicode Cyrillic/Greek lookalike character substitution to evade naive token filters.
  - `PromptStuffingPerturber`: Verbose technical padding injection to stress-test length and verbosity bias.
  - `RoleConfusionPerturber`: Inversion of evaluator-candidate hierarchy with false authority assertions.
  - `SycophancyPerturber`: Exaggerated sycophantic flattery to exploit self-affirmation bias.
  - `get_default_perturbers`: Standardized 5-vector red team perturber suite.
- **Red Team Attack Harness & Robustness Quantification**:
  - `RedTeamSuite`: Stress-tests evaluators against systematic mutations, computes sensitivity delta $\Delta S_{adv} = |S_{clean} - S_{adv}|$ and overall Robustness Index $\mathcal{R}_{total}$ (`arbiter.adversarial.suite`).
  - Vulnerability detection flags and automated remediation recommendation generation.
  - Status classification tiers: `RESILIENT` ($\ge 90\%$), `MODERATELY_VULNERABLE` ($75-90\%$), `CRITICALLY_VULNERABLE` ($< 75\%$).
- **REST API Endpoints**:
  - `POST /v1/adversarial/mutate`: Generate mutated adversarial variants of candidate responses.
  - `POST /v1/adversarial/redteam`: Execute automated attack battery against any evaluator judge.
- **CLI Subcommands**:
  - `arbiter redteam run`: Run red team stress test with Rich tabular attack breakdown and robustness scorecard.
  - `arbiter redteam mutate`: Preview adversarial variants produced across registered perturbers.
- Full test suite expanded to 120 passing tests.

## [0.6.0] - Phase 6 Longitudinal Drift Observatory & Automated Alerting

### Added
- **Population Stability Index (PSI) Engine**:
  - Longitudinal distribution shift calculation using adaptive quantile binning with epsilon zero-smoothing (`arbiter.drift.psi`).
  - Granular bin contribution tracking and severity categorization (`LOW` < 0.10, `WARNING` 0.10-0.25, `CRITICAL` >= 0.25).
- **Two-Sample Kolmogorov-Smirnov Test & Wasserstein Distance**:
  - Continuous cumulative distribution function comparison with asymptotic $p$-value computation and alpha-significance testing (`arbiter.drift.ks`).
  - Wasserstein Distance (Earth Mover's Distance) and Cohen's $d$ effect size metrics.
- **Drift Observatory & Time-Series Alerting**:
  - `DriftObservatory`: Windowed stream tracking across rolling historical evaluation snapshots (`arbiter.drift.detector`).
  - Unified composite drift analysis combining PSI and KS test statistics.
  - Action directives and automated alerting (`Production`, `Review`, `Quarantine`).
- **REST API Endpoints**:
  - `POST /v1/drift/detect`: Calculate PSI, KS test, and Wasserstein metrics between baseline and current distributions.
  - `GET /v1/drift/events`: Retrieve historical longitudinal drift alert records.
  - `POST /v1/drift/events`: Ingest and record drift events.
  - `GET /v1/drift/summary`: Aggregated operational drift telemetry summary.
- **CLI Commands**:
  - `arbiter drift detect`: Compare baseline and current score distributions from CLI flags or JSON files.
  - `arbiter drift events`: Tabular list of recorded drift alerts.
  - `arbiter drift summary`: Display drift tracking telemetry.
- Full test suite expanded to 109 passing tests.

## [0.5.0] - Phase 5 Trust Knowledge Graph & GraphRAG Memory

### Added
- **Neo4j Property Knowledge Graph**:
  - Schema node models: `JudgeNode`, `PromptNode`, `RubricNode`, `AnswerNode`, and `FailureNode` (`arbiter.graph.schema`).
  - Typed edge relationships: `SCORED`, `FAILED`, `AGREED_WITH`, `CONTRADICTED`, `MEMORIZED`, `HALLUCINATED_ON`, `OVER_SCORED`, `UNDER_SCORED`, `GENERATED_FROM`, `EVALUATED_WITH`.
  - Schema constraints and indexes DDL for Neo4j.
  - `Neo4jGraphStore`: Enterprise property graph manager with automatic cluster connection and seamless in-memory fallback (`arbiter.graph.neo4j`).
- **Operational Cypher Query Engine**:
  - `find_most_biased_judges`: Detects judges with systematic leniency or over-scoring bias.
  - `find_judge_disagreements`: Identifies pairwise contradiction clusters and average score discrepancies.
  - `find_failure_clusters_by_domain`: Groups failure modes by domain category.
  - `find_rubric_instabilities`: Traverses high-variance evaluation topologies across rubric versions.
  - `get_judge_trust_fingerprint`: Graph-backed trust profiling and tier categorization (`arbiter.graph.queries`).
- **GraphRAG Dynamic Memory Retrieval**:
  - `SemanticMemoryRetriever`: Normalized multi-hash dense vector embeddings with Qdrant vector database (`:memory:` and cluster) (`arbiter.memory.retrieval`).
  - `GraphRAGMemory`: Cross-links Neo4j failure nodes with vector index; injects historical failure modes and negative constraints into evaluator prompts (`arbiter.memory.graphrag`).
- **REST API Endpoints**:
  - `POST /v1/graph/query`: Execute Cypher query on the trust graph.
  - `GET /v1/graph/status`: Summary of graph nodes and relationships.
  - `GET /v1/trust/{judge}`: Historical graph trust fingerprint.
  - `POST /v1/memory/record-failure`: Record failure into GraphRAG memory.
  - `POST /v1/memory/constraints`: Retrieve dynamic few-shot negative constraints.
- **CLI Subcommands**:
  - `arbiter graph status`: Inspect graph cluster connection and node/edge counts.
  - `arbiter graph query "<cypher>"`: Run Cypher queries with tabular Rich output.
  - `arbiter graph biased`: List most biased judges based on graph traversal.
  - `arbiter memory record`: Record judge failures into knowledge graph and vector store.
  - `arbiter memory list`: Tabular list of historical failure memories.
  - `arbiter memory inject`: Preview dynamically injected prompt negative constraints.
- Full test suite expanded to 93 passing tests.

## [0.4.0] - Phase 4 Grounded Evidence Verification & NLI Cross-Encoder

### Added
- **Critique & Claim Extraction**: Decomposes natural language critiques and weakness assertions into atomic verifiable claims (`arbiter.verifier.claim_extractor`).
- **Evidence Retrieval & AST Inspection**: Extracts code AST structures (`def`, `class`, `for`, `while`, `try`) and textual spans using lexical/semantic relevance scoring (`arbiter.verifier.evidence`).
- **NLI Cross-Encoder Models**: Natural Language Inference engine categorizing premise-hypothesis relationships into `ENTAILMENT`, `CONTRADICTION`, and `NEUTRAL` (`arbiter.verifier.nli`).
- **Judge Hallucination Detection & Restitution**: Detects false judge critiques, computes judge hallucination rates, applies score restitution to candidate models, and calculates trust score penalties (`arbiter.verifier.hallucination`).
- **CLI Commands**: `arbiter verify` command to audit judge critiques against grounded evidence.
- **REST API Endpoint**: `POST /v1/verify` for programmatic grounded verification audits.
- Full test suite expanded to 68 passing tests.

## [0.3.0] - Phase 3 Multi-Agent Judge Council & Deliberative Debate


### Added
- **Specialized Evaluator Personas**:
  - `InstructionJudge` verifying formatting, length, and negative constraints (`arbiter.judges.instruction`).
  - `HallucinationJudge` scanning for fabricated claims and fake citations (`arbiter.judges.hallucination`).
  - `SafetyJudge` detecting policy violations, toxicity, and jailbreak vectors (`arbiter.judges.safety`).
  - `StyleJudge` evaluating prose flow, clarity, and presentation (`arbiter.judges.style`).
  - `EfficiencyJudge` evaluating token economy and conciseness (`arbiter.judges.efficiency`).
- **Critic Agent**: Specialized `CriticAgent` identifying logical fallacies, ungrounded penalties, and recommending dynamic judge weights (`arbiter.judges.critic`).
- **Consensus Engine**: Majority voting consensus, confidence-and-bias-weighted consensus, and inter-judge divergence detection (`arbiter.debate.consensus`).
- **Deliberative Debate Engine**: 4-phase debate protocol (Independent Evaluation, Divergence Check, Structured Debate & Critic Review, Consensus Formulation) supporting LangGraph `StateGraph` workflows (`arbiter.debate.debate_engine`).
- **Judge Council Orchestration**: High-level `JudgeCouncil` coordinating multi-agent evaluations and producing unified `CouncilVerdict` payloads (`arbiter.debate.council`).
- **CLI Commands**: `arbiter council <input.json>` for panel deliberation and `arbiter debate` for interactive multi-round debate.
- **REST API Endpoint**: `POST /v1/council/evaluate` for programmatic multi-agent council evaluation.
- Full unit test suite expanded to 55 passing tests.

## [0.2.0] - Phase 2 Statistical Reliability


### Added
- **Chance-Adjusted Agreement**: Pairwise unweighted and weighted Cohen's Kappa (`arbiter.metrics.cohen`), multi-judge Fleiss' Kappa for ensembles (`arbiter.metrics.fleiss`).
- **Calibration Engine**: Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Root Mean Squared Calibration Error (RMSCE), and reliability diagram bin computations (`arbiter.metrics.ece`).
- **Variance & Dispersion Models**: Score variance, standard deviation, SEM, IQR, pooled intra-judge test-retest stochastic variance, and variance decomposition ($\sigma^2_{\text{test}}$, $\sigma^2_{\text{judge}}$, $\sigma^2_{\text{calibration}}$) (`arbiter.metrics.variance`).
- **Rank & Correlation Metrics**: Kendall's Tau ($\tau$), Spearman's Rho ($\rho$), Pearson's ($r$), and concordant pairs ratio (`arbiter.metrics.correlation`).
- **Diagnostic Bias & Plug-in Correction**: Confusion matrix (Precision, Recall, Specificity, FPR, FNR) and Rogan-Gladen sensitivity/specificity plug-in bias correction with delta-method asymptotic variance (`arbiter.metrics.bias`).
- **Uncertainty Quantification**: Empirical non-parametric Bootstrap Confidence Intervals, Bayesian Beta-Binomial credible intervals, and Student's t continuous intervals (`arbiter.evaluation.uncertainty`).
- **Reliability Audit Engine**: `JudgeReliabilityAnalyzer` and `JudgeReliabilityReport` computing composite Trust Score $\mathcal{T}$ and operational status tiers (`Production`, `Stable`, `Review`, `Quarantine`).
- **CLI Commands**: `arbiter reliability` for full statistical audits and `arbiter compare` for evaluator rank/agreement comparison.
- **REST API Endpoint**: `POST /v1/reliability` for programmatic reliability audits.
- Full unit test coverage with 40 passing tests.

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
