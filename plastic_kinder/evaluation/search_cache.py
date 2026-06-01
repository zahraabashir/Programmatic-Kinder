from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

from plastic_kinder.evaluation.metrics import EpisodeResult, EvaluationResult


CACHE_VERSION = 2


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


def episode_result_to_dict(result: EpisodeResult) -> dict[str, Any]:
    return asdict(result)


def episode_result_from_dict(data: dict[str, Any]) -> EpisodeResult:
    return EpisodeResult(**data)


def get_cached_episode_result(
    cache: dict[str, Any],
    program_name: str,
    seed: int,
) -> EpisodeResult | None:
    program_cache = cache["results"].get(program_name, {})
    episode_data = program_cache.get("episodes", {}).get(str(seed))
    if episode_data is None:
        return None
    return episode_result_from_dict(episode_data)


def set_cached_episode_result(
    cache: dict[str, Any],
    program_name: str,
    seed: int,
    result: EpisodeResult,
) -> None:
    program_cache = cache["results"].setdefault(program_name, {"episodes": {}})
    program_cache.setdefault("episodes", {})[str(seed)] = episode_result_to_dict(result)


def evaluation_result_from_episodes(
    episodes: tuple[EpisodeResult, ...],
) -> EvaluationResult:
    if not episodes:
        raise ValueError("Cannot summarize zero episodes.")
    return EvaluationResult(
        mean_reward=mean(ep.total_reward for ep in episodes),
        success_rate=mean(float(ep.success) for ep in episodes),
        mean_length=mean(ep.length for ep in episodes),
        episodes=episodes,
    )
