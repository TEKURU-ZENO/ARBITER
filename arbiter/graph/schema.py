"""Property graph schemas, node definitions, and relationship constants for Neo4j."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# =====================================================================
# Node Entities
# =====================================================================

class JudgeNode(BaseModel):
    id: str
    name: str
    backbone: str = "generic-llm"
    trust_score: float = 100.0
    hallucination_rate: float = 0.0


class PromptNode(BaseModel):
    id: str
    text_hash: str
    domain: str = "general"
    length_tokens: int = 0


class RubricNode(BaseModel):
    id: str
    version: str = "1.0.0"
    criteria_count: int = 1
    pass_threshold: float = 70.0


class AnswerNode(BaseModel):
    id: str
    model: str
    content_hash: str
    length_tokens: int = 0


class FailureNode(BaseModel):
    id: str
    error_type: str  # e.g. 'HALLUCINATION', 'FALSE_PENALTY', 'INCONSISTENCY', 'BIAS'
    description: str
    hallucinated_claim: Optional[str] = None
    corrective_payload: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# =====================================================================
# Relationship Types & Edge Metadata
# =====================================================================

class RelationshipTypes:
    SCORED = "SCORED"
    FAILED = "FAILED"
    AGREED_WITH = "AGREED_WITH"
    CONTRADICTED = "CONTRADICTED"
    MEMORIZED = "MEMORIZED"
    HALLUCINATED_ON = "HALLUCINATED_ON"
    OVER_SCORED = "OVER_SCORED"
    UNDER_SCORED = "UNDER_SCORED"
    GENERATED_FROM = "GENERATED_FROM"
    BELONGS_TO = "BELONGS_TO"
    EVALUATED_WITH = "EVALUATED_WITH"


# =====================================================================
# Neo4j Constraints and DDL
# =====================================================================

NEO4J_CONSTRAINTS = [
    "CREATE CONSTRAINT judge_id_unique IF NOT EXISTS FOR (j:Judge) REQUIRE j.id IS UNIQUE",
    "CREATE CONSTRAINT prompt_hash_unique IF NOT EXISTS FOR (p:Prompt) REQUIRE p.text_hash IS UNIQUE",
    "CREATE CONSTRAINT answer_hash_unique IF NOT EXISTS FOR (a:Answer) REQUIRE a.content_hash IS UNIQUE",
    "CREATE CONSTRAINT failure_id_unique IF NOT EXISTS FOR (f:Failure) REQUIRE f.id IS UNIQUE",
]

NEO4J_INDEXES = [
    "CREATE INDEX judge_name_idx IF NOT EXISTS FOR (j:Judge) ON (j.name)",
    "CREATE INDEX prompt_domain_idx IF NOT EXISTS FOR (p:Prompt) ON (p.domain)",
    "CREATE INDEX scored_timestamp_idx IF NOT EXISTS FOR ()-[r:SCORED]-() ON (r.timestamp)",
]
