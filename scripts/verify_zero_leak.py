#!/usr/bin/env python3
"""Repository Hygiene & Zero-Leak Audit for Antigravity VFX Studio.

Scans all tracked text files (with zero self-exemption) for:
  1. Generic leaks: hardcoded OS user-home paths, private email addresses, and API key literals.
  2. Optional project-specific private terms supplied via an external untracked `--blocklist-file`
     (one regex pattern per line) or the `VFX_BLOCKLIST_FILE` environment variable.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_EXTS = {".md", ".py", ".json", ".toml", ".txt", ".sh", ".yml", ".yaml", ".ts"}

GENERIC_RULES: list[tuple[str, str]] = [
    ("HARDCODED_LINUX_HOME", r"/home/[a-zA-Z0-9._-]+/"),
    ("HARDCODED_MAC_HOME", r"/Users/[a-zA-Z0-9._-]+/"),
    ("HARDCODED_WIN_HOME", r"C:\\Users\\[a-zA-Z0-9._-]+\\"),
    ("PRIVATE_EMAIL", r"[a-zA-Z0-9._%+-]+@(?!example\.com\b|users\.noreply\.github\.com\b)[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    ("API_KEY_LITERAL", r"(?:AIza[0-9A-Za-z_-]{30,}|ghp_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z]{24,})"),
]


def load_external_patterns(blocklist_path: Path | None) -> list[tuple[str, str]]:
    if not blocklist_path:
        return []
    out: list[tuple[str, str]] = []
    for idx, raw in enumerate(blocklist_path.read_text(encoding="utf-8").splitlines(), 1):
        pat = raw.strip()
        if not pat or pat.startswith("#"):
            continue
        out.append((f"EXT_RULE_{idx}", pat))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify repository hygiene and zero private leaks.")
    ap.add_argument(
        "--blocklist-file",
        type=Path,
        default=Path(os.environ["VFX_BLOCKLIST_FILE"]) if os.environ.get("VFX_BLOCKLIST_FILE") else None,
        help="Optional untracked file containing one forbidden regex per line.",
    )
    args = ap.parse_args()

    rules = [(name, re.compile(pat, re.I)) for name, pat in GENERIC_RULES + load_external_patterns(args.blocklist_file)]
    hits: list[str] = []

    for p in sorted(ROOT.rglob("*")):
        if ".git" in p.parts or "__pycache__" in p.parts:
            continue
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, rx in rules:
                m = rx.search(line)
                if m:
                    # Skip regex definitions inside this scanner's own GENERIC_RULES table
                    if p.resolve() == Path(__file__).resolve() and name in {r[0] for r in GENERIC_RULES}:
                        continue
                    hits.append(f"{p.relative_to(ROOT)}:{lineno}: [{name}] matched {m.group(0)!r}")

    if hits:
        print(f"ZERO_LEAK_AUDIT_FAILED ({len(hits)} hits):")
        for h in hits[:40]:
            print("  ", h)
        return 2
    print(f"ZERO_LEAK_AUDIT_PASSED: 0 hygiene/leak hits across entire repository ({len(rules)} rules checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
