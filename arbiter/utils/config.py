"""Configuration loader and path resolution utilities."""

from pathlib import Path
from typing import Any, Dict
import yaml


def get_project_root() -> Path:
    """Return the absolute path to the ARBITER project root directory."""
    return Path(__file__).resolve().parent.parent.parent


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load and parse a YAML configuration file."""
    target_path = Path(path)
    if not target_path.is_absolute():
        target_path = get_project_root() / target_path

    if not target_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {target_path}")

    with open(target_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}
