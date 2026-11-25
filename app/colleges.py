"""Loading and validating the college registry (config/colleges.yaml)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.config import get_settings


@dataclass(frozen=True)
class CollegeConfig:
    id: str
    name: str
    base_url: str
    # Extra names students might type. The router already derives the full
    # name, the id, an acronym and each significant word, so list only things
    # it cannot guess (a former name, a local nickname).
    aliases: list[str] = field(default_factory=list)
    allow_domains: list[str] = field(default_factory=list)
    seed_paths: list[str] = field(default_factory=list)
    include_patterns: list[str] = field(default_factory=list)
    exclude_patterns: list[str] = field(default_factory=list)

    def seed_urls(self) -> list[str]:
        """Entry points. Usually just the root: discovery finds the rest."""
        base = self.base_url.rstrip("/")
        urls = [self.base_url]
        urls.extend(f"{base}/{p.lstrip('/')}" for p in self.seed_paths)
        # de-duplicate, preserve order
        seen: set[str] = set()
        out: list[str] = []
        for u in urls:
            if u not in seen:
                seen.add(u)
                out.append(u)
        return out


def load_colleges(path: Path | None = None) -> dict[str, CollegeConfig]:
    cfg_path = path or get_settings().colleges_file
    if not cfg_path.exists():
        raise FileNotFoundError(f"College config not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    entries = raw.get("colleges") or []

    colleges: dict[str, CollegeConfig] = {}
    for entry in entries:
        # Only id, name and base_url are required. Everything else is an
        # optional override: the crawler discovers structure on its own.
        missing = [k for k in ("id", "name", "base_url") if not entry.get(k)]
        if missing:
            raise ValueError(f"College entry missing {missing}: {entry!r}")
        cid = entry["id"]
        if cid in colleges:
            raise ValueError(f"Duplicate college id: {cid}")
        colleges[cid] = CollegeConfig(
            id=cid,
            name=entry["name"],
            base_url=entry["base_url"],
            aliases=entry.get("aliases") or [],
            allow_domains=entry.get("allow_domains") or [],
            seed_paths=entry.get("seed_paths") or [],
            include_patterns=entry.get("include_patterns") or [],
            exclude_patterns=entry.get("exclude_patterns") or [],
        )
    return colleges


def get_college(college_id: str) -> CollegeConfig:
    colleges = load_colleges()
    if college_id not in colleges:
        raise KeyError(
            f"Unknown college '{college_id}'. Known: {', '.join(sorted(colleges)) or '(none)'}"
        )
    return colleges[college_id]
