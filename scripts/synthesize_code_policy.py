from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.dsl.actions import clip_action
from plastic_kinder.dsl.predicates import target_at_goal
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.synthesis.code_policies import (
    PROMPT_VERSION,
    GeneratedPolicy,
    PolicyValidationError,
    build_prompts,
    cache_key,
    cache_path,
    compile_policy,
    default_task_description,
    load_json,
    low_level_api_description,
    normalize_proposal,
    query_openai,
    save_json,
)
from plastic_kinder.utils.config import load_yaml


def make_seeds(
    cfg: dict[str, Any],
    split: str,
    num_episodes: int,
) -> list[int]:
    seed_cfg = cfg.get("seeds", {})
    start = int(seed_cfg.get(f"{split}_start", 0))
    return list(range(start, start + num_episodes))


def evaluate_candidate(
    *,
    cfg: dict[str, Any],
    policy_fn: Any,
    seeds: list[int],
    max_steps: int,
) -> dict[str, Any]:
    env = KinderEnv(cfg["env_id"])
    policy = GeneratedPolicy(policy_fn)
    episodes = []
    try:
        for seed in seeds:
            obs, _info = env.reset(seed=seed)
            policy.reset()
            status = "timeout"
            success = False
            error = None
            steps = 0
            for steps in range(1, max_steps + 1):
                state = env.devectorize(obs)
                if target_at_goal(
                    state,
                    eps=cfg.get("predicates", {}).get(
                        "target_goal_eps",
                        0.06,
                    ),
                ):
                    status = "success"
                    success = True
                    steps -= 1
                    break
                try:
                    action = clip_action(policy.act(state), env.action_space)
                except Exception as exc:
                    status = "policy_error"
                    error = f"{type(exc).__name__}: {exc}"
                    break
                result = env.step(action)
                obs = result.obs
                if result.terminated or result.truncated:
                    next_state = env.devectorize(obs)
                    success = target_at_goal(
                        next_state,
                        eps=cfg.get("predicates", {}).get(
                            "target_goal_eps",
                            0.06,
                        ),
                    )
                    status = "success" if success else "environment_done"
                    break
            else:
                state = env.devectorize(obs)
                success = target_at_goal(
                    state,
                    eps=cfg.get("predicates", {}).get(
                        "target_goal_eps",
                        0.06,
                    ),
                )
                status = "success" if success else "timeout"
            episodes.append(
                {
                    "seed": seed,
                    "success": success,
                    "status": status,
                    "steps": steps,
                    "error": error,
                }
            )
    finally:
        env.close()

    successes = sum(episode["success"] for episode in episodes)
    return {
        "successes": successes,
        "num_episodes": len(episodes),
        "success_rate": successes / max(len(episodes), 1),
        "avg_steps": (
            sum(episode["steps"] for episode in episodes)
            / max(len(episodes), 1)
        ),
        "episodes": episodes,
    }


def evaluate_candidates(
    *,
    cfg: dict[str, Any],
    proposal: dict[str, Any],
    seeds: list[int],
    max_steps: int,
) -> list[dict[str, Any]]:
    results = []
    seen_sources: set[str] = set()
    for candidate in proposal["candidates"]:
        source_hash = hashlib.sha256(
            candidate["source"].encode("utf-8")
        ).hexdigest()[:16]
        if source_hash in seen_sources:
            continue
        seen_sources.add(source_hash)
        try:
            policy_fn = compile_policy(candidate["source"])
        except PolicyValidationError as exc:
            results.append(
                {
                    **candidate,
                    "source_hash": source_hash,
                    "valid": False,
                    "validation_error": str(exc),
                }
            )
            continue

        evaluation = evaluate_candidate(
            cfg=cfg,
            policy_fn=policy_fn,
            seeds=seeds,
            max_steps=max_steps,
        )
        results.append(
            {
                **candidate,
                "source_hash": source_hash,
                "valid": True,
                **evaluation,
            }
        )

    results.sort(
        key=lambda result: (
            not result["valid"],
            -result.get("success_rate", -1.0),
            result.get("avg_steps", float("inf")),
            result["name"],
        )
    )
    return results


def format_symbolic_policy(result: dict[str, Any]) -> str:
    lines = [
        f"Name: {result['name']}",
        "",
        "Program:",
        result["symbolic_program"],
        "",
        "Symbols:",
    ]
    for symbol in result["symbols"]:
        lines.extend(
            [
                f"- {symbol['name']}",
                f"  Objective: {symbol['objective']}",
                (
                    "  Terminates when: "
                    f"{symbol['termination_condition']}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            f"Executable source hash: {result['source_hash']}",
            (
                "Symbolic description source: "
                f"{result['symbolic_program_source']}"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ask an LLM to generate a symbolic robot policy from a low-level API."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d_o1_general.yaml"),
    )
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument(
        "--split",
        choices=["train", "val"],
        default="train",
        help="Test is intentionally excluded during synthesis.",
    )
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/llm_cache"),
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--response-file", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/synthesis/generated_code_policies.json"),
    )
    parser.add_argument(
        "--symbolic-output",
        type=Path,
        default=Path("outputs/synthesis/generated_symbolic_policy.txt"),
        help="Write the winning readable symbolic program to this file.",
    )
    args = parser.parse_args()

    if args.num_candidates < 1:
        parser.error("--num-candidates must be at least 1")
    if args.num_episodes < 1:
        parser.error("--num-episodes must be at least 1")
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")

    cfg = load_yaml(args.config)
    num_obstructions = int(cfg.get("task", {}).get("num_obstructions", 1))
    task_description = args.task or default_task_description(num_obstructions)
    system_prompt, user_prompt = build_prompts(
        task_description=task_description,
        num_obstructions=num_obstructions,
        num_candidates=args.num_candidates,
    )
    if args.dry_run:
        print("=== SYSTEM ===")
        print(system_prompt)
        print("\n=== USER ===")
        print(user_prompt)
        return

    proposal_source = "response_file"
    proposal_cache_path = None
    response_model = None
    if args.response_file is not None:
        response_data = load_json(args.response_file)
        proposal = normalize_proposal(response_data)
        if isinstance(response_data.get("model"), str):
            response_model = response_data["model"]
    else:
        key = cache_key(
            model=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        proposal_cache_path = cache_path(args.cache_dir, key)
        cached = (
            not args.no_cache
            and not args.refresh_cache
            and proposal_cache_path.exists()
        )
        if cached:
            proposal_source = "cache"
            proposal = normalize_proposal(
                load_json(proposal_cache_path)["proposal"]
            )
        else:
            proposal_source = "openai"
            proposal = normalize_proposal(
                query_openai(
                    model=args.model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            )
            if not args.no_cache:
                save_json(
                    proposal_cache_path,
                    {
                        "cache_version": 1,
                        "prompt_version": PROMPT_VERSION,
                        "model": args.model,
                        "system_prompt": system_prompt,
                        "user_prompt": user_prompt,
                        "proposal": proposal,
                    },
                )

    seeds = make_seeds(cfg, args.split, args.num_episodes)
    results = evaluate_candidates(
        cfg=cfg,
        proposal=proposal,
        seeds=seeds,
        max_steps=args.max_steps,
    )
    valid_results = [result for result in results if result["valid"]]
    winner_result = valid_results[0] if valid_results else None
    winner = winner_result["name"] if winner_result is not None else None
    output = {
        "config": str(args.config),
        "task": task_description,
        "model": args.model if args.response_file is None else response_model,
        "proposal_source": proposal_source,
        "proposal_cache": (
            str(proposal_cache_path)
            if proposal_cache_path is not None
            else None
        ),
        "low_level_api": low_level_api_description(num_obstructions),
        "split": args.split,
        "seeds": seeds,
        "max_steps": args.max_steps,
        "proposal": proposal,
        "winner": winner,
        "winner_symbolic_program": (
            winner_result["symbolic_program"]
            if winner_result is not None
            else None
        ),
        "winner_symbols": (
            winner_result["symbols"]
            if winner_result is not None
            else []
        ),
        "results": results,
    }
    save_json(args.output, output)
    if winner_result is not None:
        args.symbolic_output.parent.mkdir(parents=True, exist_ok=True)
        args.symbolic_output.write_text(
            format_symbolic_policy(winner_result),
            encoding="utf-8",
        )

    print("LLM-generated symbolic code policies:")
    for rank, result in enumerate(results, start=1):
        if result["valid"]:
            print(
                f"{rank:02d}. {result['name']} | "
                f"success={result['successes']}/{result['num_episodes']} "
                f"({result['success_rate']:.3f}) | "
                f"avg_steps={result['avg_steps']:.1f}"
            )
            print(f"    program: {result['symbolic_program']}")
        else:
            print(
                f"{rank:02d}. {result['name']} | INVALID: "
                f"{result['validation_error']}"
            )
            print(f"    program: {result['symbolic_program']}")
    print(f"\nWinner: {winner}")
    if winner_result is not None:
        print(f"Final symbolic policy: {winner_result['symbolic_program']}")
        print(f"Saved symbolic policy to {args.symbolic_output}")
    print(f"Saved synthesis result to {args.output}")


if __name__ == "__main__":
    main()
