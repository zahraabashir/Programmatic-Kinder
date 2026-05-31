from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.dsl.enumerate import enumerate_programs
from plastic_kinder.dsl.primitives import BASE_PRIMITIVES
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.evaluation.search_cache import (
    cache_key,
    cache_path,
    evaluation_result_from_dict,
    evaluation_result_to_dict,
    load_cache,
    make_cache,
    save_cache,
)
from plastic_kinder.evaluation.rollout import evaluate_policy
from plastic_kinder.policies.program_policy import ProgramPolicy


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d_o1.yaml"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/search_cache"),
        help="Directory for resumable search caches.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Evaluate every program without reading or writing a cache.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore an existing cache and rewrite it from scratch.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    steps_per_primitive = int(cfg["search"].get("steps_per_primitive", 20))

    env = KinderEnv(cfg["env_id"])

    programs = enumerate_programs(
        primitives=BASE_PRIMITIVES,
        max_length=int(cfg["search"]["max_program_length"]),
    )

    print(f"Enumerated {len(programs)} programs.")

    cache_settings = {
        "env_id": cfg["env_id"],
        "eval": {
            "num_episodes": int(cfg["eval"]["num_episodes"]),
            "max_steps": int(cfg["eval"]["max_steps"]),
            "seed": int(cfg["eval"]["seed"]),
        },
        "search": {
            "steps_per_primitive": steps_per_primitive,
        },
        "primitives": [primitive.name for primitive in BASE_PRIMITIVES],
    }
    active_cache = None
    active_cache_path = None
    if not args.no_cache:
        key = cache_key(cache_settings)
        active_cache_path = cache_path(args.cache_dir, key)
        if not args.refresh_cache:
            active_cache = load_cache(active_cache_path, cache_settings)
        if active_cache is None:
            active_cache = make_cache(cache_settings)
        cached_count = len(active_cache["results"])
        print(f"Cache: {active_cache_path} ({cached_count} cached results)")

    scored = []
    for program in tqdm(programs):
        if active_cache is not None and program.name in active_cache["results"]:
            result = evaluation_result_from_dict(active_cache["results"][program.name])
        else:
            policy = ProgramPolicy(program, steps_per_primitive=steps_per_primitive)
            result = evaluate_policy(
                env=env,
                policy=policy,
                num_episodes=int(cfg["eval"]["num_episodes"]),
                max_steps=int(cfg["eval"]["max_steps"]),
                seed=int(cfg["eval"]["seed"]),
            )
            if active_cache is not None and active_cache_path is not None:
                active_cache["results"][program.name] = evaluation_result_to_dict(
                    result
                )
                save_cache(active_cache_path, active_cache)
        scored.append((program, result))

    scored.sort(key=lambda x: (x[1].success_rate, x[1].mean_reward), reverse=True)

    print("\nTop programs:")
    for rank, (program, result) in enumerate(scored[:10], start=1):
        print(
            f"{rank:02d}. {program.name} | "
            f"success={result.success_rate:.2f} | "
            f"reward={result.mean_reward:.3f} | "
            f"len={result.mean_length:.1f}"
        )

    env.close()


if __name__ == "__main__":
    main()
