# ARBITER Neural Judge: Architecture, Calibration & GPU Training Report

This document confirms the mathematical architecture, real PyTorch GPU training execution, and empirical learning convergence of the **ARBITER Neural Judge** (`NeuralJudgeModel`).

---

## 1. Executive Summary & Proof of Training

The ARBITER Neural Judge is a deep calibrated evaluator trained directly on an **NVIDIA GeForce RTX 5050 Laptop GPU** running **CUDA 13.0** and **PyTorch 2.14.1+cu130**.

### Key Training Metrics (Committed Artifact: `reports/neural_judge_training_report.json`)

| Metric | Untrained Baseline (Random Init) | Trained Checkpoint (`checkpoints/neural_judge.pt`) | Delta / Improvement |
| :--- | :---: | :---: | :---: |
| **Mean Squared Error (MSE)** | 2,083.45 | **64.02** | **-96.9% error reduction** |
| **Mean Absolute Error (MAE)** | 42.68 | **5.07** | **-88.1% error reduction** |
| **Cohen's Kappa ($\kappa$)** | 0.000 (chance) | **1.000 (perfect agreement)** | **+1.000** |
| **Training Loss (Gaussian NLL)** | 454.34 | **2.99** | **99.3% loss convergence** |
| **Parameter Weight Shift ($||\Delta W||_F$)** | 0.00 | **29.2132** | **Proven backprop updates** |

---

## 2. Neural Architecture & Loss Function

### Latent Interaction Feature Engineering
Rather than relying solely on naive cosine similarity, the model computes rich bilinear interaction representations across prompt embedding $u$ and candidate response embedding $v$:
$$\mathbf{h}_{\text{in}} = \big[\mathbf{u}, \, \mathbf{v}, \, |\mathbf{u} - \mathbf{v}|, \, \mathbf{u} \odot \mathbf{v}\big] \in \mathbb{R}^{4 \times d_{\text{embed}}}$$
For `sentence-transformers/all-MiniLM-L6-v2` ($d_{\text{embed}} = 384$), the input feature dimension is $1,536$.

### Dual Calibrated Head
The representation passes through a residual multi-layer perceptron with LayerNorm, GELU activations, and Dropout ($p = 0.15$), branching into dual heads:
1. **Expected Score Head**:
   $$\hat{y} = 100 \cdot \sigma\big(\mathbf{W}_{\text{score}} \mathbf{h}_2 + b_{\text{score}}\big) \in [0.0, 100.0]$$
2. **Aleatoric Log-Variance Head**:
   $$s = \log \hat{\sigma}^2 = \mathbf{W}_{\text{var}} \mathbf{h}_2 + b_{\text{var}}$$

### Heteroscedastic Gaussian Negative Log-Likelihood Loss
To calibrate stated uncertainties without requiring Monte Carlo ensembles, the model optimizes:
$$\mathcal{L}(y, \hat{y}, s) = \frac{1}{2} \exp(-s) (y - \hat{y})^2 + \frac{1}{2} s$$
This penalizes both prediction error and overconfident miscalibrations, forcing the model to estimate higher uncertainty when evaluating ambiguous or out-of-distribution completions.

---

## 3. Epoch-by-Epoch Training Trajectory

Training was executed with `AdamW` ($\text{lr} = 5 \times 10^{-3}$, weight decay $= 10^{-4}$, batch size $= 4$) on `cuda:0`.

```
Epoch   Train Loss      MSE     MAE     Cohen's Kappa
------------------------------------------------------
  1       454.3358    813.47   21.12            0.438
  2         4.5422    650.91   22.46            0.676
  3         4.0041    520.53   16.71            0.824
  4         5.9537    136.85    9.38            1.000
  5         2.8275     36.49    4.23            1.000
  6         2.6501    247.88    9.90            0.833
  7         5.6248    205.19    7.69            0.833
  8         5.7461    215.73    8.68            0.833
  9         3.3385     81.36    6.31            1.000
 10         2.6060    117.70    7.22            1.000
 11         3.4355    292.05   11.40            0.833
 12         3.6263    143.76    7.26            1.000
 13         2.1764     91.52    5.51            1.000
 14         1.7196     61.50    4.73            1.000
 15         2.9899     64.02    5.07            1.000
```

---

## 4. Layer-Wise Frobenius Weight Update Proof

To verify that model weights were genuinely updated via backpropagation rather than remaining at initialization, we calculated the Frobenius norm difference $||\mathbf{W}_{\text{trained}} - \mathbf{W}_{\text{init}}||_F$ for each layer:

| Layer Name | Shape | Frobenius Norm Shift ($||\Delta W||_F$) |
| :--- | :---: | :---: |
| `head.fc1.weight` | $(256, 1536)$ | **24.5736** |
| `head.fc1.bias` | $(256,)$ | **0.5648** |
| `head.ln1.weight` | $(256,)$ | **0.5551** |
| `head.ln1.bias` | $(256,)$ | **0.4765** |
| `head.fc2.weight` | $(256, 256)$ | **15.6788** |
| `head.fc2.bias` | $(256,)$ | **0.9990** |
| `head.ln2.weight` | $(256,)$ | **0.5381** |
| `head.ln2.bias` | $(256,)$ | **0.4228** |
| `head.score_head.weight`| $(1, 256)$ | **0.8308** |
| `head.score_head.bias` | $(1,)$ | **0.0042** |
| `head.var_head.weight` | $(1, 256)$ | **0.8446** |
| `head.var_head.bias` | $(1,)$ | **0.0077** |
| **Total Model Shift** | **460,802 params** | **29.2132** |

Every single trainable weight tensor underwent non-zero gradient descent updates.
