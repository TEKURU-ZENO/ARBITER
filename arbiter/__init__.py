"""ARBITER: Next-Generation Trust Infrastructure for LLM Evaluation.

A unified framework replacing single-scalar, uncalibrated LLM-as-a-judge scores
with verified, calibrated, graph-backed, and benchmarked evaluation engines.
"""

__version__ = "0.9.5"
__author__ = "ARBITER Team"


# Phase 1: Core Engine
from arbiter.evaluation.pipeline import EvaluationPipeline
from arbiter.evaluation.rubric import Rubric, RubricCriterion, RubricLoader
from arbiter.judges.base import BaseJudge, EvaluationVerdict
from arbiter.judges.correctness import CorrectnessJudge
from arbiter.judges.reasoning import ReasoningJudge
from arbiter.judges.rubric_judge import RubricJudge
from arbiter.judges.neural import NeuralJudge

# Phase 2: Statistical Reliability
from arbiter.evaluation.reliability import JudgeReliabilityAnalyzer, JudgeReliabilityReport

# Phase 3: Multi-Agent Judge Council & LangGraph Debate
from arbiter.debate.council import JudgeCouncil, CouncilVerdict
from arbiter.debate.debate_engine import DeliberativeDebateEngine

# Phase 4: Grounded Evidence Verification & NLI
from arbiter.verifier.claim_extractor import CritiqueClaimExtractor
from arbiter.verifier.hallucination import GroundedVerifier, VerificationAudit

# Phase 5: Trust Knowledge Graph & GraphRAG Memory
from arbiter.graph.neo4j import Neo4jGraphStore
from arbiter.memory.graphrag import GraphRAGMemory

# Phase 6: Longitudinal Drift Observatory
from arbiter.drift.detector import DriftEvent, DriftObservatory

# Phase 7: Adversarial Red Teaming & Robustness
from arbiter.adversarial.suite import RedTeamSuite

# Phase 9: Standardized Benchmarking Suite
from arbiter.benchmark.runner import BenchmarkRunner, BenchmarkRunReport
from arbiter.benchmark.ablation import CouncilAblationStudy, CouncilAblationReport
from arbiter.benchmark.external import (
    ExternalBenchmarkRunner,
    ExternalBenchmarkReport,
    ExternalBenchmarkConfigResult,
    ExternalPairSample,
)

# Phase 10: Distributed Tasks & Worker
from arbiter.tasks.jobs import EvaluationJob, JobManager, JobStatus, get_job_manager
from arbiter.tasks.worker import AsyncWorkerPool, get_worker_pool

# Phase 11: Unsupervised Rubric Discovery & Auto-Tuning
from arbiter.discovery.extractor import ContrastivePair, RubricDiscoveryEngine, RubricDiscoveryResult
from arbiter.discovery.tuner import RubricAutoTuner, RubricTuningResult, TuningObservation

__all__ = [
    # Metadata
    "__version__",
    "__author__",
    # Core Engine
    "EvaluationPipeline",
    "BaseJudge",
    "EvaluationVerdict",
    "CorrectnessJudge",
    "ReasoningJudge",
    "RubricJudge",
    "NeuralJudge",
    "Rubric",
    "RubricCriterion",
    "RubricLoader",
    # Reliability
    "JudgeReliabilityAnalyzer",
    "JudgeReliabilityReport",
    # Council & Debate
    "JudgeCouncil",
    "CouncilVerdict",
    "DeliberativeDebateEngine",
    # Verification
    "GroundedVerifier",
    "VerificationAudit",
    "CritiqueClaimExtractor",
    # Knowledge Graph & Memory
    "Neo4jGraphStore",
    "GraphRAGMemory",
    # Drift
    "DriftObservatory",
    "DriftEvent",
    # Adversarial
    "RedTeamSuite",
    # Benchmark
    "BenchmarkRunner",
    "BenchmarkRunReport",
    "CouncilAblationStudy",
    "CouncilAblationReport",
    "ExternalBenchmarkRunner",
    "ExternalBenchmarkReport",
    "ExternalBenchmarkConfigResult",
    "ExternalPairSample",
    # Tasks
    "JobManager",
    "EvaluationJob",
    "JobStatus",
    "get_job_manager",
    "AsyncWorkerPool",
    "get_worker_pool",
    # Discovery & Tuner
    "RubricDiscoveryEngine",
    "RubricDiscoveryResult",
    "ContrastivePair",
    "RubricAutoTuner",
    "RubricTuningResult",
    "TuningObservation",
]
