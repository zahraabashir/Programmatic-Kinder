from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from plastic_kinder.evaluation.metrics import EpisodeResult, EvaluationResult


CACHE_VERSION = 1


def cache_key(settings: dict[str, Any]) -> str:
    """Return a stable cache key for semantically relevant search settings."""
    payload = {"cache_version": CACHE_VERSION, **settings}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"search-{key}.json"


def make_cache(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "cache_version": CACHE_VERSION,
        "settings": settings,
        "results": {},
    }


def load_cache(path: Path, settings: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as f:
        cache = json.load(f)

    if cache.get("cache_version") != CACHE_VERSION:
        return None
    if cache.get("settings") != settings:
        return None
    if not isinstance(cache.get("results"), dict):
        return None

    return cache


def save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp_path.replace(path)


def evaluation_result_to_dict(result: EvaluationResult) -> dict[str, Any]:
    return {
        "mean_reward": result.mean_reward,
        "success_rate": result.success_rate,
        "mean_length": result.mean_length,
        "episodes": [asdict(episode) for episode in result.episodes],
    }


def evaluation_result_from_dict(data: dict[str, Any]) -> EvaluationResult:
    episodes = tuple(EpisodeResult(**episode) for episode in data["episodes"])
    return EvaluationResult(
        mean_reward=float(data["mean_reward"]),
        success_rate=float(data["success_rate"]),
        mean_length=float(data["mean_length"]),
        episodes=episodes,
    )
