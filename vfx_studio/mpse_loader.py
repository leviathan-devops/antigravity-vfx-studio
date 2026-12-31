"""Zero-dependency MPSE Axiom Card loader & validator for Antigravity VFX Studio."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CARDS_DIR = Path(__file__).resolve().parents[1] / "cards"


@dataclass(frozen=True)
class MpseCard:
    card_id: str
    json_path: Path
    md_path: Path
    data: dict[str, Any]
    markdown: str


def load_mpse_cards(cards_dir: Path | None = None) -> dict[str, MpseCard]:
    """Load all matched MPSE `.json` + `.md` axiom card pairs from `cards/`."""
    root = Path(cards_dir) if cards_dir is not None else DEFAULT_CARDS_DIR
    if not root.is_dir():
        raise FileNotFoundError(f"MPSE cards directory not found: {root}")
    cards: dict[str, MpseCard] = {}
    for jp in sorted(root.glob("*.json")):
        mp = jp.with_suffix(".md")
        if not mp.is_file():
            raise ValueError(f"MPSE_ORPHAN_JSON: missing paired markdown card for {jp.name}")
        raw = json.loads(jp.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"MPSE_INVALID_SCHEMA: {jp.name} must contain a JSON object")
        cid = str(raw.get("id") or jp.stem)
        md_text = mp.read_text(encoding="utf-8").strip()
        if not md_text:
            raise ValueError(f"MPSE_EMPTY_MARKDOWN: {mp.name} is empty")
        if md_text.startswith("---\n"):
            raise ValueError(f"MPSE_YAML_FORBIDDEN: {mp.name} must be pure Markdown (zero YAML frontmatter)")
        cards[cid] = MpseCard(card_id=cid, json_path=jp, md_path=mp, data=raw, markdown=md_text)
    return cards


def validate_mpse_corpus(cards_dir: Path | None = None) -> dict[str, Any]:
    """Validate every `.json` and `.md` pair in `cards/` and return a machine-readable report."""
    root = Path(cards_dir) if cards_dir is not None else DEFAULT_CARDS_DIR
    vetoes: list[str] = []
    json_stems = {p.stem for p in root.glob("*.json")} if root.is_dir() else set()
    md_stems = {p.stem for p in root.glob("*.md")} if root.is_dir() else set()
    for orphan in sorted(md_stems - json_stems):
        vetoes.append(f"MPSE_ORPHAN_MD:{orphan}.md")
    for orphan in sorted(json_stems - md_stems):
        vetoes.append(f"MPSE_ORPHAN_JSON:{orphan}.json")
    cards: dict[str, MpseCard] = {}
    if not vetoes:
        try:
            cards = load_mpse_cards(root)
        except Exception as exc:
            vetoes.append(str(exc))
    if not cards and not vetoes:
        vetoes.append("MPSE_EMPTY_CORPUS")
    return {
        "gate": "MPSE_CORPUS_VALIDATOR",
        "cards_dir": str(root),
        "card_count": len(cards),
        "card_ids": sorted(cards.keys()),
        "vetoes": vetoes,
        "verdict": "ALLOW" if not vetoes else "REJECT",
    }
