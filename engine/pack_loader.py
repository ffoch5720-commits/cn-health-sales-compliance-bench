#!/usr/bin/env python3
"""Pluggable multi-industry pack loader for sales_closer_v3 reusable engine."""

from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ENGINE_DIR.parent
PACKS_DIR = PROJECT_DIR / "packs"
SCRIPTS_DIR = PROJECT_DIR / "eval" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from card_retriever_v3 import load_structured_cards  # noqa: E402

PACK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def list_packs(packs_dir: Path = PACKS_DIR) -> list[str]:
    if not packs_dir.is_dir():
        return []
    return sorted(
        p.name for p in packs_dir.iterdir()
        if p.is_dir() and (p / "pack.json").is_file()
    )


def load_pack(pack_id: str = "med_health", today: date | None = None) -> dict[str, Any]:
    """Load an industry pack manifest and its structured cards (strictly confined inside packs/)."""
    if not isinstance(pack_id, str) or not PACK_ID_RE.fullmatch(pack_id):
        raise ValueError(f"非法行业包名 '{pack_id}'：仅允许字母、数字、下划线与连字符，禁止路径穿越。")
    packs_root = PACKS_DIR.resolve()
    pack_dir = (packs_root / pack_id).resolve()
    try:
        pack_dir.relative_to(packs_root)
    except ValueError as exc:
        raise ValueError(f"拒绝越界行业包路径：{pack_id}") from exc
    manifest_path = pack_dir / "pack.json"
    if not manifest_path.is_file():
        available = list_packs()
        raise FileNotFoundError(
            f"未找到行业包 '{pack_id}'（可用：{available}），预期路径：{manifest_path}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stale_days = int(manifest.get("stale_days", 90))
    cards_rel = manifest.get("cards_dir", "")
    cards_dir = (pack_dir / cards_rel).resolve() if cards_rel else None
    cards = (
        load_structured_cards(cards_dir, today=today, stale_days=stale_days)
        if cards_dir and cards_dir.is_dir()
        else []
    )
    personas_path = pack_dir / "personas.json"
    personas_cfg: dict[str, Any] = (
        json.loads(personas_path.read_text(encoding="utf-8"))
        if personas_path.is_file()
        else {}
    )
    store_profile_path = pack_dir / "store_profile.json"
    store_profile: dict[str, Any] = (
        json.loads(store_profile_path.read_text(encoding="utf-8"))
        if store_profile_path.is_file()
        else {}
    )

    return {
        "pack_id": manifest.get("pack_id", pack_id),
        "display_name": manifest.get("display_name", pack_id),
        "version": manifest.get("version", "0.1.0"),
        "verified_at": manifest.get("verified_at", ""),
        "stale_days": stale_days,
        "pack_dir": pack_dir,
        "cards_dir": cards_dir,
        "cards": cards,
        "risk_rules": manifest.get("risk_rules", []),
        "buying_signals": manifest.get("buying_signals", []),
        "closing_action_pattern": manifest.get("closing_action_pattern", ""),
        "sos_shortcuts": manifest.get("sos_shortcuts", []),
        "personas": personas_cfg.get("personas", {}),
        "default_persona": personas_cfg.get("default_persona", ""),
        "ai_cliche_patterns": personas_cfg.get("ai_cliche_patterns", []),
        "rigid_schedule_push_pattern": personas_cfg.get("rigid_schedule_push_pattern", ""),
        "store_profile": store_profile,
        "available_assets": store_profile.get("available_assets", []),
        "store_skus": store_profile.get("store_skus", []),
        "tone_antipatterns": store_profile.get("tone_antipatterns", []),
        "t4_zero_pressure_hook": store_profile.get("t4_zero_pressure_hook", ""),
        "tracked_talking_points": store_profile.get("tracked_talking_points", []),
        "numeric_spec_patterns": store_profile.get("numeric_spec_patterns", []),
    }
