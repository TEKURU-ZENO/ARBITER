"""Unit and integration tests for Neural Judge training and real model execution."""

import os
from pathlib import Path
import pytest
import torch

from arbiter.training.dataset import EvaluationDataset, EvaluationSample
from arbiter.training.neural_judge import NeuralJudgeModel
from arbiter.training.trainer import NeuralJudgeTrainer, TrainingConfig
from arbiter.judges.neural import NeuralJudge
from arbiter.verifier.nli import CrossEncoderNLI


def test_evaluation_dataset_operations(tmp_path: Path):
    """Verify dataset manipulation and serialization."""
    dataset = EvaluationDataset.generate_curated_benchmark_samples()
    assert len(dataset) >= 10

    jsonl_path = tmp_path / "test_data.jsonl"
    dataset.save_jsonl(jsonl_path)
    assert jsonl_path.exists()

    loaded = EvaluationDataset.from_jsonl(jsonl_path)
    assert len(loaded) == len(dataset)
    assert loaded[0].prompt == dataset[0].prompt


def test_neural_judge_model_architecture():
    """Verify neural model feature vector shape and calibrated head outputs."""
    model = NeuralJudgeModel(embedding_dim=128, hidden_dim=64)
    u = torch.randn(2, 128)
    v = torch.randn(2, 128)

    features = model.get_feature_vector(u, v)
    assert features.shape == (2, 512)  # 4 * 128

    score, log_var = model(u, v)
    assert score.shape == (2,)
    assert log_var.shape == (2,)
    assert torch.all(score >= 0.0) and torch.all(score <= 100.0)


def test_neural_judge_trainer_execution(tmp_path: Path):
    """Test full training loop, checkpoint saving, and NeuralJudge evaluation."""
    dataset = EvaluationDataset.generate_curated_benchmark_samples()
    ckpt_path = tmp_path / "test_judge.pt"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = TrainingConfig(
        epochs=3,
        batch_size=4,
        learning_rate=0.01,
        device=device,
        checkpoint_path=str(ckpt_path),
    )

    trainer = NeuralJudgeTrainer(config=config)
    model, result = trainer.train(dataset)

    assert result.epochs_trained == 3
    assert result.final_mse >= 0.0
    assert ckpt_path.exists()

    # Load into NeuralJudge
    judge = NeuralJudge(checkpoint_path=str(ckpt_path), device=device)
    verdict = judge.evaluate(
        prompt="Solve 2x = 8.",
        response="Dividing both sides by 2 yields x = 4.",
    )

    assert verdict.judge_type == "neural"
    assert 0.0 <= verdict.score <= 100.0
    assert 0.0 <= verdict.confidence <= 1.0
    assert len(verdict.explanation) > 0


def test_cross_encoder_nli_execution():
    """Verify CrossEncoderNLI execution."""
    nli = CrossEncoderNLI(device="auto", use_neural=True)
    verdict = nli.predict(
        premise="The candidate response accurately computed the square root of 64 as 8.",
        hypothesis="The response makes a calculation error in computing the square root.",
    )

    assert verdict.label in ["ENTAILMENT", "CONTRADICTION", "NEUTRAL"]
    assert 0.0 <= verdict.entailment_prob <= 1.0
    assert 0.0 <= verdict.contradiction_prob <= 1.0
