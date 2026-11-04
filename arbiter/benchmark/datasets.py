"""Dataset loader and catalog registry for ARBITER standard benchmarks."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel

logger = logging.getLogger("arbiter.benchmark.datasets")


class DatasetMeta(BaseModel):
    id: str
    name: str
    path: str
    format: str
    domain: str
    samples: int
    categories: Optional[List[str]] = None


class DatasetLoader:
    """Manages discovery and loading of standardized benchmark evaluation datasets."""

    def __init__(self, config_path: str = "configs/datasets.yaml"):
        self.config_path = Path(config_path)
        self.registry: Dict[str, DatasetMeta] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        if not self.config_path.exists():
            logger.warning("Dataset config '%s' not found.", self.config_path)
            return

        with open(self.config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        datasets_raw = raw.get("datasets", {})
        for ds_id, meta in datasets_raw.items():
            self.registry[ds_id] = DatasetMeta(
                id=ds_id,
                name=meta.get("name", ds_id),
                path=meta.get("path", f"datasets/{ds_id}/"),
                format=meta.get("format", "jsonl"),
                domain=meta.get("domain", "general"),
                samples=meta.get("samples", 0),
                categories=meta.get("categories"),
            )

    def list_datasets(self) -> Dict[str, DatasetMeta]:
        """Return catalog of registered benchmark datasets."""
        return self.registry

    def load_dataset(self, dataset_name: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Load benchmark dataset records from disk."""
        if dataset_name not in self.registry:
            # Check if directory directly exists under datasets/
            candidate_dir = Path("datasets") / dataset_name
            if not candidate_dir.exists():
                raise ValueError(
                    f"Unknown dataset '{dataset_name}'. Available: {list(self.registry.keys())}"
                )
            meta = DatasetMeta(
                id=dataset_name,
                name=dataset_name,
                path=str(candidate_dir),
                format="jsonl",
                domain="custom",
                samples=0,
            )
        else:
            meta = self.registry[dataset_name]

        dir_path = Path(meta.path)
        # Search for .jsonl, .json, or .csv files in dataset directory
        target_file = None
        for cand in ["data.jsonl", "test.jsonl", "eval.jsonl", "data.csv", "test.csv"]:
            f = dir_path / cand
            if f.exists():
                target_file = f
                break

        if not target_file:
            # Pick any file in directory
            files = list(dir_path.glob("*.jsonl")) or list(dir_path.glob("*.csv"))
            if files:
                target_file = files[0]

        if not target_file or not target_file.exists():
            raise FileNotFoundError(f"No valid data file found in dataset directory '{dir_path}'.")

        records: List[Dict[str, Any]] = []
        if target_file.suffix == ".jsonl":
            with open(target_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
                        if limit and len(records) >= limit:
                            break
        elif target_file.suffix == ".csv":
            with open(target_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(row)
                    if limit and len(records) >= limit:
                        break

        logger.info("Loaded %d records for dataset '%s' from %s", len(records), dataset_name, target_file)
        return records
