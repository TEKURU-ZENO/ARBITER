"""Rubric data models, scale definitions, and loaders."""

from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator
import yaml

from arbiter.utils.config import get_project_root


class RubricScale(BaseModel):
    """Defines the numerical scale and pass criteria for evaluation."""
    min: float = 0.0
    max: float = 100.0
    pass_threshold: float = 70.0


class RubricCriterion(BaseModel):
    """An individual evaluation dimension with a normalized weight."""
    name: str
    weight: float = Field(..., ge=0.0, le=1.0)
    description: str


class Rubric(BaseModel):
    """Structured evaluation rubric with scale, criteria, and guidance."""
    id: str
    name: str
    description: str
    scale: RubricScale = Field(default_factory=RubricScale)
    criteria: List[RubricCriterion] = Field(default_factory=list)
    version: str = "1.0.0"

    @field_validator("criteria")
    @classmethod
    def validate_weights(cls, v: List[RubricCriterion]) -> List[RubricCriterion]:
        if not v:
            return v
        total_weight = sum(c.weight for c in v)
        if not (0.98 <= total_weight <= 1.02):
            raise ValueError(f"Criteria weights must sum to 1.0 (got {total_weight:.3f})")
        return v

    def format_as_prompt_section(self) -> str:
        """Render the rubric into a clean markdown section for inclusion in prompts."""
        lines = [
            f"### Evaluation Rubric: {self.name}",
            f"{self.description}",
            f"- Score Range: [{self.scale.min:.0f} - {self.scale.max:.0f}]",
            f"- Passing Threshold: {self.scale.pass_threshold:.0f}",
            "",
            "#### Criteria & Weights:"
        ]
        for c in self.criteria:
            lines.append(f"- **{c.name}** (Weight: {c.weight * 100:.0f}%): {c.description}")
        return "\n".join(lines)


class RubricLoader:
    """Loads and caches rubrics from YAML files or dictionaries."""

    _cached_rubrics: Dict[str, Rubric] = {}

    @classmethod
    def load_from_file(cls, path: str | Path) -> Dict[str, Rubric]:
        """Load all rubrics defined in a YAML file."""
        target_path = Path(path)
        if not target_path.is_absolute():
            target_path = get_project_root() / target_path

        with open(target_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        rubrics_data = data.get("rubrics", {})
        result = {}
        for rubric_id, r_spec in rubrics_data.items():
            rubric = Rubric(
                id=rubric_id,
                name=r_spec.get("name", rubric_id),
                description=r_spec.get("description", ""),
                scale=RubricScale(**r_spec.get("scale", {})),
                criteria=[RubricCriterion(**c) for c in r_spec.get("criteria", [])],
                version=data.get("version", "1.0.0"),
            )
            result[rubric_id] = rubric
            cls._cached_rubrics[rubric_id] = rubric

        return result

    @classmethod
    def get_rubric(cls, rubric_id: str, config_path: str = "configs/rubrics.yaml") -> Rubric:
        """Fetch a rubric by ID, loading from config if not already cached."""
        if rubric_id in cls._cached_rubrics:
            return cls._cached_rubrics[rubric_id]

        loaded = cls.load_from_file(config_path)
        if rubric_id in loaded:
            return loaded[rubric_id]

        # Fallback default rubric if requested rubric is not found
        default_rubric = Rubric(
            id=rubric_id,
            name=f"Standard Rubric: {rubric_id}",
            description="General purpose evaluation rubric.",
            scale=RubricScale(min=0.0, max=100.0, pass_threshold=70.0),
            criteria=[
                RubricCriterion(name="correctness", weight=0.6, description="Accuracy of output."),
                RubricCriterion(name="clarity", weight=0.4, description="Clarity of expression.")
            ]
        )
        cls._cached_rubrics[rubric_id] = default_rubric
        return default_rubric
