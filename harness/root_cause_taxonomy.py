from __future__ import annotations

import json
import pathlib
import re
from functools import lru_cache

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCENARIOS_DIR = REPO_ROOT / "scenarios"
REGISTRY_PATH = SCENARIOS_DIR / "registry.json"
TAXONOMY_DIR = SCENARIOS_DIR / "taxonomy"


def _norm(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


@lru_cache(maxsize=1)
def _registry_by_scenario() -> dict[str, dict]:
    data = json.loads(REGISTRY_PATH.read_text())
    return {entry["scenario_id"]: entry for entry in data}


def app_for_scenario(scenario_id: str) -> str | None:
    entry = _registry_by_scenario().get(scenario_id)
    if not entry:
        return None
    app = entry.get("app")
    return app if isinstance(app, str) else None


def _component_taxonomy_path(app: str) -> pathlib.Path:
    return TAXONOMY_DIR / f"components_{app}.json"


@lru_cache(maxsize=1)
def _type_alias_to_canonical() -> dict[str, str]:
    data = json.loads((TAXONOMY_DIR / "root_cause_types.json").read_text())
    alias_map: dict[str, str] = {}
    for entry in data["values"]:
        canonical = entry["name"]
        alias_map[_norm(canonical)] = canonical
        for alias in entry.get("maps_from", []):
            alias_map[_norm(alias)] = canonical
    return alias_map


@lru_cache(maxsize=1)
def root_cause_type_values() -> tuple[str, ...]:
    data = json.loads((TAXONOMY_DIR / "root_cause_types.json").read_text())
    return tuple(entry["name"] for entry in data["values"])


@lru_cache(maxsize=None)
def _component_alias_to_canonical(app: str) -> dict[str, str]:
    data = json.loads(_component_taxonomy_path(app).read_text())
    alias_map: dict[str, str] = {}
    for entry in data["values"]:
        canonical = entry["name"]
        alias_map[_norm(canonical)] = canonical
        for alias in entry.get("maps_from", []):
            alias_map[_norm(alias)] = canonical
    return alias_map


@lru_cache(maxsize=None)
def component_values(app: str) -> tuple[str, ...]:
    data = json.loads(_component_taxonomy_path(app).read_text())
    return tuple(entry["name"] for entry in data["values"])


def canonicalize_root_cause_type(value: str | None) -> str | None:
    canonical = _type_alias_to_canonical().get(_norm(value))
    return canonical or None


def canonicalize_component(app: str | None, value: str | None) -> str | None:
    if not app:
        return None
    canonical = _component_alias_to_canonical(app).get(_norm(value))
    return canonical or None


def canonicalize_layer(value: str | None) -> str | None:
    normalized = _norm(value)
    if normalized in {"backend", "frontend", "infrastructure"}:
        return normalized
    return None
