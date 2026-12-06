"""Loads the field schema and per-state validation rules from /config."""
from functools import lru_cache

import yaml

from ..config import settings


@lru_cache
def load_schema() -> list[dict]:
    return yaml.safe_load(settings.schema_path.read_text(encoding="utf-8"))["fields"]


def field_def(key: str) -> dict | None:
    return next((f for f in load_schema() if f["key"] == key), None)


@lru_cache
def load_rules(state: str) -> dict:
    state = (state or settings.default_state).lower().strip().replace(" ", "_")
    path = settings.rules_dir / f"{state}.yaml"
    if not path.exists():
        path = settings.rules_dir / "default.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
