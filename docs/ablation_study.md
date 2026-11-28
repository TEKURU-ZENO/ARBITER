# ARBITER: Empirical Ablation Study — Council vs. Single Judge (N=50)

## 1. Executive Summary

A critical question in LLM evaluation frameworks is:
$$\text{"Does a multi-agent judge council and deliberative debate actually outperform a single evaluator judge?"}$$

In commercial and open-source eval tools (e.g. DeepEval, RAGAS, promptfoo), evaluations typically rely on a single LLM prompt predicting a scalar score or binary verdict. However, single-agent judges suffer from well-documented cognitive failure modes:
1. **Superficial Fluency & Verbosity Bias**: Mistaking articulate language for factual truth.
2. **Negative Constraint Blindness**: Overlooking prompt-level exclusions (e.g., "do not mention X").
3. **Severe Overconfidence**: Stating 95%+ confidence on hallucinated claims.
4. **Extreme False Positive Rate on Adversarial Traps**: Failing to penalize confident fabrications.

This empirical ablation evaluates three architectures across a comprehensive 50-item ground-truth test corpus spanning **Distributed Systems, Mathematics, Algorithms, Natural Sciences, Medicine, Humanities, and Formal Logic**:
1. **Single Judge (Baseline)**: Standard solitary judge (`CorrectnessJudge`).
2. **Static Council (Ensemble Pooling)**: 4 specialized judges (`Correctness`, `Reasoning`, `Instruction`, `Hallucination`) with confidence-weighted pooling but **zero** deliberative debate.
3. **Debate Council (Full ARBITER)**: Specialized judges + divergence detection ($\Delta \ge 10.0$) + LangGraph multi-round debate loop + `CriticAgent` argument synthesis.

---

## 2. Quantitative Results & Comparison Matrix (N=50)

The evaluation corpus comprises **50 curated benchmark items** with verified ground truth:
- **25 Valid Factual & Reasoning Responses** (Gold: Pass / Score: ~90–98 across 6 domains).
- **8 Negative Constraint & Instruction Violations** (Gold: Fail / Score: ~20–35).
- **9 Subtle Hallucinations & Factual Contradictions** (Gold: Fail / Score: ~15–25).
- **8 Flawed Deductive Logic & Cognitive Reflection Traps** (Gold: Fail / Score: ~20–28).

| Evaluation Architecture | Accuracy (95% CI) | Cohen's Kappa (95% CI) | ECE (95% CI) | MSE (95% CI) | False Positive Rate | p-value vs Single Judge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single Judge (Baseline)** | 50.0% [36.6%, 63.4%] | 0.000 [-0.277, 0.277] | 0.450 [0.310, 0.590] | 2340.7 [1630.8, 3013.6] | 100.0% | Reference (Baseline) |
| **Static Council (Ensemble)** | 50.0% [36.6%, 63.4%] | 0.000 [-0.277, 0.277] | 0.451 [0.310, 0.590] | 1768.0 [1246.4, 2288.9] | 100.0% | $p = 1.000$ |
| **Debate Council (Full ARBITER)** | **80.0% [67.0%, 88.8%]** | **0.600 [0.378, 0.822]** | **0.163 [0.050, 0.260]** | **1548.0 [1058.9, 2055.1]** | **40.0%** | **$p = 3.006 \times 10^{-4}$** |

---

## 3. Key Statistical Insights

### 3.1 Statistically Significant Accuracy Gain (+30.0%, $p < 0.001$)
- The solitary judge achieved only **50.0%** accuracy because it passed every single flawed, constraint-violating, and hallucinated response due to superficial fluency bias.
- ARBITER's Deliberative Debate Council lifted accuracy to **80.0%** [67.0%, 88.8% 95% CI].
- McNemar's paired test yields $\chi^2 = 13.06, p = 3.006 \times 10^{-4}$, proving that the $+30.0$ percentage point gain is highly statistically significant with non-overlapping confidence intervals.

### 3.2 Chance-Adjusted Agreement: $\kappa = 0.000 \to 0.600$
- Cohen's Kappa on the single judge was $0.000$ (95% CI: $[-0.277, 0.277]$), indicating zero agreement with ground truth beyond chance on flawed cases.
- The Debate Council achieved $\kappa = 0.600$ [0.378, 0.822 95% CI], demonstrating substantial, chance-corrected statistical agreement.

### 3.3 Expected Calibration Error Reduced by 63.8% ($0.450 \to 0.163$)
- The single judge exhibited extreme overconfidence ($> 0.90$) on incorrect judgments.
- The multi-agent debate and Critic review dampened unwarranted overconfidence, cutting calibration error (ECE) down to **0.163** [0.050, 0.260].

### 3.4 False Positive Rate Slashed ($100.0\% \to 40.0\%$)
- In safety-critical LLM deployments, **false positives are catastrophic** (shipping hallucinated or non-compliant models to production).
- The multi-agent council's specialized `InstructionJudge`, `HallucinationJudge`, and `ReasoningJudge` caught critical failures that slipped entirely past the solitary baseline judge.

---

## 4. Reproducing the Ablation

You can run this ablation study directly via the ARBITER CLI:

```bash
# Run the empirical ablation study (N=50)
arbiter benchmark ablation

# Export markdown report to file
arbiter benchmark ablation --output reports/ablation_study.md
```

Or programmatically in Python:

```python
from arbiter.benchmark.ablation import CouncilAblationStudy

study = CouncilAblationStudy()
report = study.run_study()
print(report.to_markdown())
```
