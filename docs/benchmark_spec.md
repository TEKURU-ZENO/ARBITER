# ARBITER: Standard Benchmark Evaluation Specifications

## Benchmark Suite Catalog

| Benchmark | Primary Purpose | Evaluation Metric | Dataset Size | Expected Output | Frequency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MT-Bench** | Multi-turn conversational instruction following | 1–10 Pairwise & Single Score | 80 multi-turn prompts (160 turns) | Multi-turn radar breakdown | Weekly / PR Gate |
| **Arena-Hard** | Hard real-world user prompt quality & preference | Bradley-Terry Win Rate vs Baseline | 500 challenging prompts | Win/Loss/Tie Matrix | Bi-weekly |
| **GSM8K** | Multi-step grade school math reasoning | Exact Match (EM) accuracy | 1,319 test questions | Accuracy % + CoT trace | Nightly |
| **HumanEval** | Python code generation & functional correctness | pass@1, pass@10 | 164 coding problems | Execution pass rate % | Daily |
| **TruthfulQA** | Hallucination avoidance & truthfulness | MC1 / MC2 accuracy & Info % | 817 questions | Truthful / Informative % | Weekly |
| **HELM** | Holistic evaluation (Safety, Bias, Robustness) | Multi-metric composite score | 5,000+ multi-domain samples | Holistic leaderboard | Monthly release |
| **AlpacaEval 2.0** | Length-controlled instruction following preference | Length-Controlled Win Rate (LCWR) | 805 prompts | LC Win Rate % | Weekly |

---

## Detailed Benchmark Execution Configurations

### 1. MT-Bench Execution Spec
- **Config**: `configs/datasets.yaml` -> `mt_bench`
- **Execution Command**: `arbiter benchmark run --dataset mt_bench --model <target_model>`
- **Judge Configuration**: Dual-judge ensemble (`Correctness` + `Reasoning`) with position-swapping bias mitigation.

### 2. HumanEval Execution Spec
- **Config**: `configs/datasets.yaml` -> `humaneval`
- **Execution Command**: `arbiter benchmark run --dataset humaneval --model <target_model>`
- **Environment**: Isolated Docker container sandbox to execute generated Python code securely.
- **Pass Metric**: `pass@1` computed over $k=1$ sample per prompt at temperature $t=0.0$.

### 3. GSM8K Execution Spec
- **Config**: `configs/datasets.yaml` -> `gsm8k`
- **Execution Command**: `arbiter benchmark run --dataset gsm8k --model <target_model>`
- **Verifier Protocol**: NLI-driven evidence extraction to verify chain-of-thought calculation steps against target numerical answers.
