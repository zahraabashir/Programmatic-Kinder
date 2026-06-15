from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.dsl.actions import clip_action
from plastic_kinder.dsl.predicates import target_at_goal
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.synthesis.code_policies import (
    GeneratedPolicy,
    PolicyApi,
    compile_candidate,
    load_json,
    normalize_proposal,
)
from plastic_kinder.utils.config import load_yaml


def api_snapshot(api: PolicyApi, num_obstructions: int) -> dict[str, Any]:
    return {
        "robot_xy": api.robot_xy(),
        "vacuum": api.vacuum(),
        "target_center": api.target_center(),
        "target_bounds": api.target_bounds(),
        "target_contact": api.target_contact(),
        "goal_center": api.goal_center(),
        "goal_bounds": api.goal_bounds(),
        "obstructions": [
            {
                "center": api.obstruction_center(index),
                "bounds": api.obstruction_bounds(index),
                "top_y": api.obstruction_top_y(index),
            }
            for index in range(num_obstructions)
        ],
    }


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): json_ready(item)
            for key, item in value.items()
        }
    return value


def frame_to_uint8(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.dtype == np.uint8:
        return frame
    if np.issubdtype(frame.dtype, np.floating):
        frame = np.clip(frame, 0.0, 1.0) * 255.0
    return np.clip(frame, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run a generated policy while tracing its API observations, "
            "sequential skill transitions, private skill memory, and actions."
        )
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("outputs/synthesis/generated_policy.json"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d_o1_general.yaml"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument(
        "--trace-every",
        type=int,
        default=1,
        help="Print every Nth step. Phase changes are always printed.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Render the rollout and save it as an MP4.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("outputs/videos/generated-policy.mp4"),
    )
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.trace_every < 1:
        parser.error("--trace-every must be at least 1")
    if args.fps < 1:
        parser.error("--fps must be at least 1")

    cfg = load_yaml(args.config)
    bundle = normalize_proposal(
        {"candidates": [load_json(args.policy)]}
    )["candidates"][0]
    policy = GeneratedPolicy(
        bundle["program"],
        compile_candidate(bundle),
    )
    num_obstructions = int(cfg.get("task", {}).get("num_obstructions", 1))
    target_goal_eps = float(
        cfg.get("predicates", {}).get("target_goal_eps", 0.06)
    )

    env = KinderEnv(
        cfg["env_id"],
        render_mode="rgb_array" if args.visualize else None,
    )
    frames: list[np.ndarray] = []
    success = False
    status = "timeout"
    steps_taken = 0

    try:
        obs, _info = env.reset(seed=args.seed)
        policy.reset()
        if args.visualize:
            frames.append(frame_to_uint8(env.render()))

        print(f"Policy: {args.policy}")
        print(f"Environment: {cfg['env_id']}")
        print(f"Seed: {args.seed}")
        print(f"Program: {' ; '.join(policy.program)}")
        print(f"Initial skill: {policy.current_skill}")
        print(
            "Initial skill memories:",
            json.dumps(json_ready(policy.skill_memories)),
        )

        for step in range(1, args.max_steps + 1):
            steps_taken = step
            state = env.devectorize(obs)
            api = PolicyApi(state)
            skill_before = policy.current_skill
            before = copy.deepcopy(policy.memory)
            phase_before = before.get("phase", "<unset>")

            if target_at_goal(state, eps=target_goal_eps):
                success = True
                status = "success"
                steps_taken = step - 1
                break

            raw_action = policy.act(state)
            action = clip_action(raw_action, env.action_space)
            executed_skill = policy.last_executed_skill
            skill_after = policy.current_skill
            after = copy.deepcopy(policy.memory)
            phase_after = after.get("phase", "<unset>")
            transition = (
                skill_before != skill_after
                or phase_before != phase_after
            )

            result = env.step(action)
            obs = result.obs
            if args.visualize:
                frames.append(frame_to_uint8(env.render()))

            should_print = step % args.trace_every == 0 or transition
            if should_print:
                print(f"\n--- step {step} ---")
                print(
                    "API:",
                    json.dumps(
                        json_ready(api_snapshot(api, num_obstructions)),
                        indent=2,
                    ),
                )
                print("memory before:", json.dumps(json_ready(before)))
                print("memory after: ", json.dumps(json_ready(after)))
                print(f"executed skill: {executed_skill}")
                print(f"skill: {skill_before!r} -> {skill_after!r}")
                print(
                    f"internal phase: {phase_before!r} -> "
                    f"{phase_after!r}"
                )
                print("raw action:    ", json_ready(raw_action))
                print("clipped action:", json_ready(action))
                print(
                    f"reward={result.reward:.3f} "
                    f"terminated={result.terminated} "
                    f"truncated={result.truncated}"
                )

            if result.terminated or result.truncated:
                final_state = env.devectorize(obs)
                success = target_at_goal(
                    final_state,
                    eps=target_goal_eps,
                )
                status = "success" if success else "environment_done"
                break
        else:
            final_state = env.devectorize(obs)
            success = target_at_goal(final_state, eps=target_goal_eps)
            status = "success" if success else "timeout"
    finally:
        env.close()

    video_path = None
    if args.visualize:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=args.fps)
        video_path = args.video

    print("\n=== Result ===")
    print(f"success: {success}")
    print(f"status: {status}")
    print(f"steps: {steps_taken}")
    print(f"final skill: {policy.current_skill}")
    print(
        "final skill memories: "
        f"{json.dumps(json_ready(policy.skill_memories))}"
    )
    print(f"video: {video_path}")


if __name__ == "__main__":
    main()
