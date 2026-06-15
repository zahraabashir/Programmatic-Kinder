from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.dsl.grammar import make_obstruction2d_grammar
from plastic_kinder.dsl.predicates import target_at_goal
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.utils.config import load_yaml


def make_seeds(
    cfg: dict[str, Any],
    split: str,
    num_episodes: int | None,
) -> list[int]:
    seed_cfg = cfg.get("seeds", {})
    start = int(seed_cfg.get(f"{split}_start", 0))
    default_count = int(seed_cfg.get(f"{split}_count", 10))
    count = num_episodes if num_episodes is not None else default_count
    return list(range(start, start + count))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enumerate the Obstruction2D grammar and search for a program."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d.yaml"),
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
    )
    parser.add_argument("--num-episodes", type=int, default=200)
    parser.add_argument("--max-program-length", type=int, default=None)
    parser.add_argument(
        "--neural-move-policy",
        type=Path,
        help="If provided, add MoveToPushNeural to the language.",
    )
    parser.add_argument(
        "--policy-algorithm",
        choices=["ppo", "sac"],
        default="sac",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/search/obstruction2d_programs.json"),
    )
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    search_cfg = cfg.get("search", {})
    max_program_length = (
        args.max_program_length
        if args.max_program_length is not None
        else int(search_cfg.get("max_program_length", 3))
    )
    seeds = make_seeds(cfg, args.split, args.num_episodes)

    neural_controller = None
    if args.neural_move_policy is not None:
        from plastic_kinder.policies.move_to_target import (
            load_move_to_target_controller,
        )

        neural_controller = load_move_to_target_controller(
            args.neural_move_policy,
            cfg,
            algorithm=args.policy_algorithm,
        )

    grammar = make_obstruction2d_grammar(
        cfg,
        neural_move_controller=neural_controller,
        max_program_length=max_program_length,
    )
    programs = list(grammar.enumerate_programs())

    print("Language primitives:")
    for primitive in grammar.primitives:
        kind = "neural" if primitive.neural else "scripted"
        print(f"  {primitive.name} ({kind})")
    print(
        f"Enumerated {grammar.program_count()} programs "
        f"with maximum length {max_program_length}."
    )

    env = KinderEnv(cfg["env_id"])
    results: list[dict[str, Any]] = []
    try:
        for program in tqdm(programs, desc="Searching"):
            episodes = []
            for seed in seeds:
                obs, _info = env.reset(seed=seed)
                final_obs, trace = program.run(env, obs)
                final_state = env.devectorize(final_obs)
                task_success = target_at_goal(
                    final_state,
                    eps=cfg.get("predicates", {}).get(
                        "target_goal_eps",
                        0.06,
                    ),
                )
                episodes.append(
                    {
                        "seed": seed,
                        "success": task_success,
                        "program_status": trace.status,
                        "total_steps": trace.total_steps,
                    }
                )

            successes = sum(episode["success"] for episode in episodes)
            results.append(
                {
                    "program": program.name,
                    "length": len(program.blocks),
                    "neural_primitive_count": sum(
                        block.name.endswith("Neural")
                        for block in program.blocks
                    ),
                    "successes": successes,
                    "num_episodes": len(episodes),
                    "success_rate": successes / max(len(episodes), 1),
                    "avg_steps": (
                        sum(episode["total_steps"] for episode in episodes)
                        / max(len(episodes), 1)
                    ),
                    "episodes": episodes,
                }
            )
    finally:
        env.close()

    # Task completion is the objective. Length and neural count only break ties.
    results.sort(
        key=lambda result: (
            -result["success_rate"],
            result["length"],
            result["neural_primitive_count"],
            result["program"],
        )
    )

    print("\nTop programs:")
    for rank, result in enumerate(results[: args.top_k], start=1):
        print(
            f"{rank:02d}. {result['program']} | "
            f"success={result['successes']}/{result['num_episodes']} "
            f"({result['success_rate']:.3f}) | "
            f"avg_steps={result['avg_steps']:.1f}"
        )

    output = {
        "config": str(args.config),
        "split": args.split,
        "seeds": seeds,
        "max_program_length": max_program_length,
        "language_primitives": [
            primitive.name for primitive in grammar.primitives
        ],
        "neural_move_policy": (
            str(args.neural_move_policy)
            if args.neural_move_policy is not None
            else None
        ),
        "policy_algorithm": (
            args.policy_algorithm
            if args.neural_move_policy is not None
            else None
        ),
        "objective": "success_rate",
        "winner": results[0]["program"] if results else None,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved search results to {args.output}")


if __name__ == "__main__":
    main()
