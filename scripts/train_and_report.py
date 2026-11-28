"""Train Neural Judge on CUDA GPU and generate committed verification report."""

import json
import time
from pathlib import Path
import numpy as np
import torch

from arbiter.training.dataset import EvaluationDataset
from arbiter.training.trainer import NeuralJudgeTrainer, TrainingConfig
from arbiter.training.neural_judge import NeuralJudgeModel
from arbiter.judges.neural import NeuralJudge


def main():
    dataset = EvaluationDataset.generate_curated_benchmark_samples()
    print(f"Training Neural Judge on {len(dataset)} curated samples on CUDA...")

    config = TrainingConfig(
        epochs=15,
        batch_size=4,
        learning_rate=0.005,
        device="cuda",
        checkpoint_path="checkpoints/neural_judge.pt"
    )

    # 1. Capture initial untrained model performance
    prompt_emb, resp_emb, targets = NeuralJudgeTrainer(config).prepare_tensors(dataset)
    untrained_model = NeuralJudgeModel(embedding_dim=prompt_emb.shape[-1]).to("cuda")
    with torch.no_grad():
        untrained_preds, _ = untrained_model(prompt_emb, resp_emb)
        untrained_mse = float(np.mean((untrained_preds.cpu().numpy() - targets.cpu().numpy()) ** 2))
        untrained_mae = float(np.mean(np.abs(untrained_preds.cpu().numpy() - targets.cpu().numpy())))

    # Initial parameter state
    initial_params = {k: v.clone() for k, v in untrained_model.state_dict().items()}

    # 2. Train model
    trainer = NeuralJudgeTrainer(config=config)
    trained_model, result = trainer.train(dataset)

    # 3. Compute parameter weight update delta norm
    weight_deltas = {}
    total_param_norm = 0.0
    for k, v in trained_model.state_dict().items():
        if k in initial_params:
            diff = torch.norm(v.cpu().float() - initial_params[k].cpu().float()).item()
            weight_deltas[k] = round(diff, 4)
            total_param_norm += diff ** 2
    weight_update_norm = round(total_param_norm ** 0.5, 4)

    mse_reduction = round((1.0 - result.final_mse / untrained_mse) * 100.0, 1)

    report_data = {
        "hardware": {
            "device": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "pytorch_version": torch.__version__,
        },
        "architecture": {
            "backbone": config.backbone_name,
            "embedding_dim": prompt_emb.shape[-1],
            "total_parameters": sum(p.numel() for p in trained_model.parameters()),
            "loss_function": "Heteroscedastic Gaussian Negative Log-Likelihood",
        },
        "untrained_baseline": {
            "mse": round(untrained_mse, 2),
            "mae": round(untrained_mae, 2),
        },
        "trained_metrics": {
            "final_loss": round(result.final_train_loss, 4),
            "final_mse": round(result.final_mse, 2),
            "final_mae": round(result.final_mae, 2),
            "final_cohen_kappa": round(result.final_cohen_kappa, 3),
            "training_time_seconds": result.training_time_seconds,
            "epochs": result.epochs_trained,
            "mse_reduction_percent": mse_reduction,
        },
        "weight_learning_proof": {
            "total_frobenius_weight_delta": weight_update_norm,
            "weights_updated": bool(weight_update_norm > 0.0),
            "layer_deltas": weight_deltas,
        },
        "epoch_history": result.epoch_history,
    }

    report_path = Path("reports/neural_judge_training_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"Successfully generated training report at {report_path}")
    print(f"Weight Frobenius Delta Norm: {weight_update_norm}")
    print(f"MSE: {untrained_mse:.2f} (untrained) -> {result.final_mse:.2f} (trained) [Reduction: {mse_reduction}%]")
    print(f"Cohen Kappa: {result.final_cohen_kappa:.3f}")


if __name__ == "__main__":
    main()
