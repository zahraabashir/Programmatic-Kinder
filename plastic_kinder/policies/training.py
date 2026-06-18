from __future__ import annotations

import re
from pathlib import Path


def model_zip_path(path: Path) -> Path:
    return path if path.suffix == ".zip" else path.with_suffix(".zip")


def latest_checkpoint(
    checkpoint_dir: Path,
    *,
    prefix: str,
) -> tuple[Path, int] | None:
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)_steps\.zip$")
    latest: tuple[Path, int] | None = None
    if not checkpoint_dir.exists():
        return None
    for path in checkpoint_dir.glob(f"{prefix}_*_steps.zip"):
        match = pattern.match(path.name)
        if match is None:
            continue
        steps = int(match.group(1))
        if latest is None or steps > latest[1]:
            latest = (path, steps)
    return latest


def replay_buffer_path_for_checkpoint(
    checkpoint_path: Path,
    *,
    prefix: str,
    steps: int,
) -> Path:
    return checkpoint_path.with_name(
        f"{prefix}_replay_buffer_{steps}_steps.pkl"
    )
