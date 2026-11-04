"""Unit tests for Neo4j Graph Schemas and Node models."""

import pytest
from pydantic import ValidationError

from arbiter.graph.schema import (
    AnswerNode,
    FailureNode,
    JudgeNode,
    NEO4J_CONSTRAINTS,
    NEO4J_INDEXES,
    PromptNode,
    RelationshipTypes,
    RubricNode,
)


def test_judge_node_model():
    judge = JudgeNode(id="judge_correctness", name="correctness-judge", backbone="gpt-4o", trust_score=95.0)
    assert judge.id == "judge_correctness"
    assert judge.name == "correctness-judge"
    assert judge.backbone == "gpt-4o"
    assert judge.trust_score == 95.0
    assert judge.hallucination_rate == 0.0


def test_prompt_node_model():
    prompt = PromptNode(id="prompt_001", text_hash="abc123hash", domain="coding", length_tokens=42)
    assert prompt.id == "prompt_001"
    assert prompt.text_hash == "abc123hash"
    assert prompt.domain == "coding"
    assert prompt.length_tokens == 42


def test_rubric_node_model():
    rubric = RubricNode(id="factual_correctness", version="1.0.0", criteria_count=3, pass_threshold=70.0)
    assert rubric.id == "factual_correctness"
    assert rubric.pass_threshold == 70.0


def test_answer_node_model():
    answer = AnswerNode(id="ans_001", model="claude-3-5-sonnet", content_hash="def456hash", length_tokens=150)
    assert answer.id == "ans_001"
    assert answer.model == "claude-3-5-sonnet"


def test_failure_node_model():
    failure = FailureNode(
        id="fail_001",
        error_type="HALLUCINATION",
        description="Judge claimed target omitted type signatures when they were present.",
        corrective_payload="Verify AST symbols before penalizing missing types.",
    )
    assert failure.id == "fail_001"
    assert failure.error_type == "HALLUCINATION"
    assert failure.created_at is not None


def test_relationship_types():
    assert RelationshipTypes.SCORED == "SCORED"
    assert RelationshipTypes.CONTRADICTED == "CONTRADICTED"
    assert RelationshipTypes.FAILED == "FAILED"
    assert RelationshipTypes.HALLUCINATED_ON == "HALLUCINATED_ON"
    assert RelationshipTypes.OVER_SCORED == "OVER_SCORED"
    assert RelationshipTypes.UNDER_SCORED == "UNDER_SCORED"


def test_ddl_constraints_and_indexes():
    assert len(NEO4J_CONSTRAINTS) >= 4
    assert any("judge_id_unique" in ddl for ddl in NEO4J_CONSTRAINTS)
    assert any("failure_id_unique" in ddl for ddl in NEO4J_CONSTRAINTS)
    assert len(NEO4J_INDEXES) >= 3
