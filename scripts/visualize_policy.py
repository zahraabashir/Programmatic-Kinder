from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.dsl.primitives import BASE_PRIMITIVES
from plastic_kinder.dsl.program import Program
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.evaluation.search_cache import (
    cache_key,
    cache_path,
    evaluation_result_from_episodes,
    get_cached_episode_result,
    load_cache,
)
from plastic_kinder.policies.program_policy import ProgramPolicy


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cache_settings_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "env_id": cfg["env_id"],
        "eval": {
            "max_steps": int(cfg["eval"]["max_steps"]),
            "seed": int(cfg["eval"]["seed"]),
        },
        "search": {
            "steps_per_primitive": int(cfg["search"].get("steps_per_primitive", 20)),
        },
        "primitives": [primitive.name for primitive in BASE_PRIMITIVES],
    }


def primitive_names_from_program_name(program_name: str) -> list[str]:
    return [name.strip() for name in program_name.split(";")]


def make_program(primitive_names: list[str]) -> Program:
    primitive_map = {primitive.name: primitive for primitive in BASE_PRIMITIVES}
    primitives = []
    for name in primitive_names:
        if name not in primitive_map:
            raise ValueError(f"Unknown primitive {name}. Options: {list(primitive_map)}")
        primitives.append(primitive_map[name])
    return Program(tuple(primitives))


def best_program_name_from_cache(
    cache: dict[str, Any],
    max_program_length: int,
    seed: int,
    num_episodes: int,
) -> str:
    results = cache.get("results", {})
    if not results:
        raise ValueError("Cache has no evaluated programs.")

    scored_results = {}
    episode_seeds = tuple(seed + i for i in range(num_episodes))
    for name in results:
        if len(primitive_names_from_program_name(name)) > max_program_length:
            continue
        episodes = tuple(
            get_cached_episode_result(cache, name, episode_seed)
            for episode_seed in episode_seeds
        )
        if any(episode is None for episode in episodes):
            continue
        scored_results[name] = evaluation_result_from_episodes(episodes)

    if not scored_results:
        raise ValueError(
            "Cache has no fully evaluated programs for "
            f"max_program_length={max_program_length}, "
            f"seed={seed}, num_episodes={num_episodes}."
        )

    return max(
        scored_results,
        key=lambda name: (
            scored_results[name].success_rate,
            scored_results[name].mean_reward,
        ),
    )


def frame_to_uint8(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.dtype == np.uint8:
        return frame
    if np.issubdtype(frame.dtype, np.floating):
        frame = np.clip(frame, 0.0, 1.0) * 255.0
    return np.clip(frame, 0, 255).astype(np.uint8)


def save_frames(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".gif":
        imageio.mimsave(output_path, frames, fps=fps)
    else:
        imageio.mimwrite(output_path, frames, fps=fps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d_o1.yaml"),
    )
    parser.add_argument(
        "--program",
        nargs="+",
        help="Primitive names. If omitted, use the best program in the cache.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/search_cache"),
        help="Directory containing search caches.",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        help="Specific cache file to load when selecting the best program.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/videos/policy.gif"),
        help="Output path, e.g. outputs/videos/policy.gif or policy.mp4.",
    )
    parser.add_argument("--render-mode", default="rgb_array")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["eval"]["seed"])
    max_steps = int(
        args.max_steps if args.max_steps is not None else cfg["eval"]["max_steps"]
    )
    steps_per_primitive = int(cfg["search"].get("steps_per_primitive", 20))

    if args.program:
        program = make_program(args.program)
    else:
        settings = cache_settings_from_config(cfg)
        selected_cache_path = args.cache_file
        if selected_cache_path is None:
            selected_cache_path = cache_path(args.cache_dir, cache_key(settings))

        cache = load_cache(selected_cache_path, settings)
        if cache is None:
            raise FileNotFoundError(
                "No matching cache found. Run search_programs.py first, "
                f"or pass --program explicitly. Expected: {selected_cache_path}"
            )

        program_name = best_program_name_from_cache(
            cache,
            max_program_length=int(cfg["search"]["max_program_length"]),
            seed=int(cfg["eval"]["seed"]),
            num_episodes=int(cfg["eval"]["num_episodes"]),
        )
        program = make_program(primitive_names_from_program_name(program_name))
        print(f"Selected best cached program: {program.name}")

    policy = ProgramPolicy(program, steps_per_primitive=steps_per_primitive)
    env = KinderEnv(cfg["env_id"], render_mode=args.render_mode)
    obs, _ = env.reset(seed=seed)
    policy.reset()

    frames = [frame_to_uint8(env.render())]
    total_reward = 0.0
    last_step = 0
    for t in range(max_steps):
        action = policy.act(obs, env)
        step_result = env.step(action)
        obs = step_result.obs
        total_reward += step_result.reward
        frames.append(frame_to_uint8(env.render()))
        last_step = t + 1

        if step_result.terminated or step_result.truncated:
            break

    env.close()

    save_frames(frames, args.output, fps=args.fps)
    print(f"Program: {program.name}")
    print(f"Saved {len(frames)} frames to {args.output}")
    print(f"Steps: {last_step}, total_reward={total_reward:.3f}")


if __name__ == "__main__":
    main()
