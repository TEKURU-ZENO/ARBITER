# ARBITER: Evaluation Protocols & Mathematical Specifications

## 1. Evaluation Lifecycle & Operational Protocol

```
[Target Prompt + Response Ingress]
              │
              ▼
[Rubric & Version Resolution]
              │
              ▼
[Ground-Truth Alignment Check]
              │
              ▼
[Multi-Agent Council Evaluation]
              │
              ▼
[Inter-Agent Variance Assessment] ──> (Variance > 10) ──> [LangGraph Debate & Critic Loop]
              │
              ▼
[NLI Evidence Verification & Hallucination Filter]
              │
              ▼
[Bayesian Sensitivity/Specificity Plug-in Bias Correction]
              │
              ▼
[Statistical Confidence Interval & ECE Computation]
              │
              ▼
[Trust Score Update & Action Gating]
```

---

## 2. Mathematical Formulations

### 2.1 Chance-Adjusted Inter-Judge Agreement

#### Cohen's Kappa ($\kappa$) — Pairwise Agreement
To correct for chance agreement between two evaluator agents:
$$\kappa = \frac{p_o - p_e}{1 - p_e}$$
- $p_o$: Empirically observed proportion of agreement.
- $p_e$: Expected agreement under independent marginal distributions.

#### Fleiss' Kappa ($\kappa_{\text{Fleiss}}$) — Multi-Judge Ensemble
Extending agreement across $N$ specialized judges evaluating $I$ instances across $K$ rating categories:
$$\kappa_{\text{Fleiss}} = \frac{\bar{P} - \bar{P}_e}{1 - \bar{P}_e}$$
- $\bar{P}$: Mean proportion of agreed pairs per sample instance.
- $\bar{P}_e$: Sum of squared mean category probabilities across the ensemble.

---

### 2.2 Sensitivity & Specificity Plug-in Bias Estimator

When evaluating against an imperfect LLM judge with sensitivity ($Se = P(\hat{Y}=1 \mid Y=1)$) and specificity ($Sp = P(\hat{Y}=0 \mid Y=0)$) calibrated against a gold-standard dataset:
$$\hat{p}_{\text{adj}} = \frac{\hat{p} + Sp - 1}{Se + Sp - 1}$$

#### Asymptotic Variance (Delta Method Formulation)
$$\operatorname{Var}(\hat{p}_{\text{adj}}) = \frac{\hat{p}(1 - \hat{p})}{N_{\text{eval}}(Se + Sp - 1)^2} + \frac{(1 - \hat{p}_{\text{adj}})^2 \operatorname{Var}(Se) + \hat{p}_{\text{adj}}^2 \operatorname{Var}(Sp)}{(Se + Sp - 1)^2}$$

---

### 2.3 Expected Calibration Error (ECE)

Binning continuous judge score predictions into $M$ equally-spaced interval bins $B_m$:
$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

---

### 2.4 Longitudinal Drift Metrics

#### Population Stability Index (PSI)
$$\text{PSI} = \sum_{k=1}^{K} \left( P_k - Q_k \right) \times \ln\left(\frac{P_k}{Q_k}\right)$$
- $P_k$: Proportion of scores in bin $k$ during target baseline window.
- $Q_k$: Proportion of scores in bin $k$ during current evaluation window.

---

## 3. Trust Score Formulation & Action Thresholds

Composite Trust Score $\mathcal{T}$ for an evaluator instance:
$$\mathcal{T} = 100 \times \left[ w_1(1 - \text{ECE}) + w_2 \kappa_{\text{adjusted}} + w_3(1 - \beta_{\text{pos}}) + w_4(1 - \eta_{\text{hallucination}}) \right]$$
*Weights default*: $w_1=0.30, w_2=0.30, w_3=0.20, w_4=0.20$ ($\sum w_i = 1.0$).

### Action Gating Thresholds

| Trust Score Range | Status | Operational Action |
| :--- | :--- | :--- |
| **$\mathcal{T} \ge 95$** | `Production` | Fully trusted; direct score emission allowed without human review. |
| **$90 \le \mathcal{T} < 95$** | `Stable` | Minor variance; continuous telemetry monitoring enabled. |
| **$80 \le \mathcal{T} < 90$** | `Review` | Moderate drift/bias; non-blocking flag raised for human audit. |
| **$\mathcal{T} < 80$** | `Quarantine` | Evaluator quarantined; automatic removal from active evaluation router. |
