# ARBITER: Trust Infrastructure for LLM Evaluation

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-Phase%201%20MVP-green.svg)](docs/roadmap.md)

ARBITER is next-generation trust infrastructure for LLM evaluation. Conventional evaluation frameworks output deterministic point estimates without statistical uncertainty or evaluator calibration. ARBITER shifts the paradigm from asking *"How good is the target model?"* to verifying *"Does the evaluator itself deserve to be trusted?"*

---

## 🏛️ Key Capabilities

- **Single & Council Judges**: Dynamic rubrics, multi-agent deliberative debate, and specialized evaluator personas.
- **Statistical Reliability**: Chance-corrected agreement (Cohen's & Fleiss' $\kappa$), Expected Calibration Error (ECE), and Bayesian confidence intervals.
- **Verification Loop**: NLI cross-encoder verification against ground truth to eliminate judge hallucinations.
- **Evaluator Memory**: Neo4j GraphRAG memory preventing recurring evaluation pitfalls.
- **Longitudinal Drift**: Automated KS-test & PSI monitoring to catch judge drift across model revisions.
- **Adversarial Hardening**: Automated perturbation suite testing evaluator resilience against prompt injections, typos, and formatting noise.

---

## 🚀 Quick Start (Phase 1 MVP)

### Installation

```bash
# Clone the repository
git clone https://github.com/TEKURU-ZENO/ARBITER.git
cd ARBITER

# Install dependencies in editable mode
pip install -e .
```

### CLI Usage

```bash
# Evaluate an input JSON file
arbiter judge input.json

# Evaluate with custom rubric and generate HTML report
arbiter evaluate input.json --rubric configs/rubrics.yaml --output report.html

# Run FastAPI server
arbiter serve --port 8000
```

### Python API

```python
from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.judges.correctness import CorrectnessJudge

pipeline = EvaluationPipeline(judge=CorrectnessJudge())
result = pipeline.evaluate(
    prompt="Explain gradient descent.",
    response="Gradient descent is an optimization algorithm that iteratively steps in the direction of steepest descent...",
    reference="An optimization algorithm that updates parameters using gradients of the loss function."
)

print(f"Score: {result.score} / 100")
print(f"Confidence: {result.confidence}")
print(f"Explanation: {result.explanation}")
```

### REST API

Start the gateway:
```bash
uvicorn arbiter.api.main:app --host 0.0.0.0 --port 8000
```

Evaluate via HTTP:
```bash
curl -X POST http://localhost:8000/v1/judge \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the capital of France?",
    "response": "The capital of France is Paris.",
    "judge_name": "correctness"
  }'
```

---

## 📁 Repository Structure

```
ARBITER/
├── configs/               # Evaluator, model, dataset & rubric configs
├── arbiter/
│   ├── api/               # FastAPI gateway & OpenAPI 3.1 endpoints
│   ├── cli/               # Typer CLI (arbiter judge, arbiter evaluate)
│   ├── judges/            # Evaluator abstractions & specialized judges
│   ├── debate/            # Deliberative debate & consensus engine
│   ├── evaluation/        # Core pipeline, rubrics & report generation
│   ├── metrics/           # Statistical reliability (Kappa, ECE, PSI)
│   ├── verifier/          # Grounded evidence & NLI verification
│   ├── adversarial/       # Prompt mutation & robustness engine
│   ├── graph/             # Neo4j property graph schema & queries
│   ├── memory/            # GraphRAG memory & context retrieval
│   ├── benchmark/         # Automated standard benchmark runner
│   ├── dashboard/         # Observability & telemetry visualizer
│   ├── models/            # Model interfaces & provider adapters
│   └── utils/             # Logging, IO & configuration helpers
├── docs/                  # Architecture & engineering specifications
└── tests/                 # Unit & integration test suites
```

---

## 📜 Documentation

Complete system design and architecture documentation is available in the [`docs/`](docs/) directory:
- [System Architecture](docs/architecture.md)
- [System Design](docs/system_design.md)
- [API Specification](docs/api_spec.md)
- [Evaluation Protocols & Mathematics](docs/evaluation_protocols.md)
- [Roadmap & Release Strategy](docs/roadmap.md)

---

## 📄 License

Apache License 2.0. See [LICENSE](LICENSE) for details.
