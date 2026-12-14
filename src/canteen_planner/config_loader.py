"""Configuration loading utilities for team variant, items, and overrides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VARIANT_PATH = PROJECT_ROOT / "config" / "team_variant.json"
DEFAULT_OVERRIDES_PATH = PROJECT_ROOT / "config" / "closure_overrides.json"


def load_team_variant(path: Path | str | None = None) -> Dict[str, Any]:
    """Load team variant configuration including item catalog and cost matrix."""
    cfg_path = Path(path) if path else DEFAULT_VARIANT_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def get_item_lookup(variant_cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return a dict mapping item_id to item metadata and cost parameters."""
    return {item["item_id"]: item for item in variant_cfg["items"]}


def load_closure_overrides(path: Path | str | None = None) -> Dict[str, Any]:
    """Load manual unusual closure day overrides and saved manager overrides."""
    ovr_path = Path(path) if path else DEFAULT_OVERRIDES_PATH
    if not ovr_path.exists():
        return {"closure_days": [], "manager_item_overrides": []}
    with ovr_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_closure_overrides(overrides: Dict[str, Any], path: Path | str | None = None) -> Path:
    """Persist manual closure day overrides and manager overrides."""
    ovr_path = Path(path) if path else DEFAULT_OVERRIDES_PATH
    ovr_path.parent.mkdir(parents=True, exist_ok=True)
    with ovr_path.open("w", encoding="utf-8") as f:
        json.dump(overrides, f, indent=2)
    return ovr_path
