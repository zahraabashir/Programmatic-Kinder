from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.dsl.programs import (
    make_obstruction2d_neural_clear_move_program,
    make_obstruction2d_neural_clear_program,
    make_obstruction2d_neural_move_program,
    make_obstruction2d_scripted_program,
)
from plastic_kinder.dsl.grammar import make_obstruction2d_grammar
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.evaluation.rollout import run_episode
from plastic_kinder.utils.config import load_yaml


class RecordingEnv:
    """Record rendered frames while preserving the KinderEnv interface."""

    def __init__(self, env: KinderEnv) -> None:
        self.env = env
        self.frames: list[np.ndarray] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed)
        self.frames = [self._frame_to_uint8(self.env.render())]
        return obs, info

    def step(self, action: np.ndarray) -> Any:
        result = self.env.step(action)
        self.frames.append(self._frame_to_uint8(self.env.render()))
        return result

    def save(self, path: Path, fps: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=fps)

    @staticmethod
    def _frame_to_uint8(frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame)
        if frame.dtype == np.uint8:
            return frame
        if np.issubdtype(frame.dtype, np.floating):
            frame = np.clip(frame, 0.0, 1.0) * 255.0
        return np.clip(frame, 0, 255).astype(np.uint8)


class RandomXYPolicy:
    """Dummy neural-like policy for smoke testing only.

    Replace this with your trained PyTorch policy later.
    """

    def __init__(self, scale: float = 0.02, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.scale = scale

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        del obs
        return self.rng.uniform(low=-self.scale, high=self.scale, size=(2,)).astype(np.float32)


def make_seeds(cfg: dict[str, Any], split: str, num_episodes: int | None) -> list[int]:
    seed_cfg = cfg.get("seeds", {})
    start = int(seed_cfg.get(f"{split}_start", 0))
    default_count = int(seed_cfg.get(f"{split}_count", 10))
    count = num_episodes if num_episodes is not None else default_count
    return list(range(start, start + count))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/obstruction2d.yaml"))
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--record-steps", action="store_true")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save one MP4 rollout for each episode.",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("outputs/videos/obstruction2d"),
    )
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--program",
        choices=[
            "scripted",
            "neural-clear",
            "neural-move",
            "neural-clear-move",
            "grammar",
        ],
        default="scripted",
    )
    parser.add_argument(
        "--primitive-sequence",
        type=str,
        help=(
            "Comma-separated grammar primitives required by --program grammar."
        ),
    )
    parser.add_argument(
        "--policy",
        type=Path,
        help="Policy .zip file required by a neural program.",
    )
    parser.add_argument(
        "--policy-algorithm",
        choices=["ppo", "sac"],
        default="ppo",
        help="Algorithm used to train --policy.",
    )
    parser.add_argument(
        "--clear-vacuum-control",
        choices=["auto", "hybrid", "neural"],
        default="auto",
        help=(
            "Vacuum mode for --program neural-clear. auto infers it from "
            "the checkpoint action dimension."
        ),
    )
    parser.add_argument(
        "--clear-policy",
        type=Path,
        help="ClearObstruction checkpoint for --program neural-clear-move.",
    )
    parser.add_argument(
        "--move-policy",
        type=Path,
        help="MoveToPush checkpoint for --program neural-clear-move.",
    )
    parser.add_argument(
        "--clear-policy-algorithm",
        choices=["ppo", "sac"],
        default="sac",
    )
    parser.add_argument(
        "--move-policy-algorithm",
        choices=["ppo", "sac"],
        default="sac",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    env_id = cfg.get("env_id", "kinder/Obstruction2D-o1-v0")
    seeds = make_seeds(cfg, args.split, args.num_episodes)

    if args.program == "neural-clear-move":
        if args.clear_policy is None:
            parser.error(
                "--clear-policy is required by --program neural-clear-move"
            )
        if args.move_policy is None:
            parser.error(
                "--move-policy is required by --program neural-clear-move"
            )
        from plastic_kinder.policies.clear_obstruction import (
            load_clear_obstruction_controller,
        )
        from plastic_kinder.policies.move_to_target import (
            load_move_to_target_controller,
        )

        clear_controller = load_clear_obstruction_controller(
            args.clear_policy,
            cfg,
            algorithm=args.clear_policy_algorithm,
            vacuum_control=(
                None
                if args.clear_vacuum_control == "auto"
                else args.clear_vacuum_control
            ),
        )
        move_controller = load_move_to_target_controller(
            args.move_policy,
            cfg,
            algorithm=args.move_policy_algorithm,
        )
        program = make_obstruction2d_neural_clear_move_program(
            cfg,
            clear_controller,
            move_controller,
        )
    elif args.program == "grammar":
        if args.primitive_sequence is None:
            parser.error(
                "--primitive-sequence is required by --program grammar"
            )
        primitive_names = [
            name.strip()
            for name in args.primitive_sequence.split(",")
            if name.strip()
        ]
        grammar = make_obstruction2d_grammar(
            cfg,
            max_program_length=int(
                cfg.get("search", {}).get("max_program_length", 3)
            ),
        )
        try:
            program = grammar.make_program(primitive_names)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.program == "neural-move":
        if args.policy is None:
            parser.error("--policy is required by --program neural-move")
        from plastic_kinder.policies.move_to_target import (
            load_move_to_target_controller,
        )

        controller = load_move_to_target_controller(
            args.policy,
            cfg,
            algorithm=args.policy_algorithm,
        )
        program = make_obstruction2d_neural_move_program(cfg, controller)
    elif args.program == "neural-clear":
        if args.policy is None:
            parser.error("--policy is required by --program neural-clear")
        from plastic_kinder.policies.clear_obstruction import (
            load_clear_obstruction_controller,
        )

        controller = load_clear_obstruction_controller(
            args.policy,
            cfg,
            algorithm=args.policy_algorithm,
            vacuum_control=(
                None
                if args.clear_vacuum_control == "auto"
                else args.clear_vacuum_control
            ),
        )
        program = make_obstruction2d_neural_clear_program(cfg, controller)
    else:
        program = make_obstruction2d_scripted_program(cfg)
    base_env = KinderEnv(env_id, render_mode="rgb_array" if args.visualize else None)
    env: KinderEnv | RecordingEnv
    env = RecordingEnv(base_env) if args.visualize else base_env

    results = []
    try:
        for seed in seeds:
            result = run_episode(env, program, seed=seed, record_steps=args.record_steps)
            results.append(result)
            video_path = None
            if isinstance(env, RecordingEnv):
                video_path = args.video_dir / f"{args.split}-seed-{seed}.mp4"
                env.save(video_path, fps=args.fps)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "success": result.success,
                        "status": result.status,
                        "steps": result.total_steps,
                        "video": str(video_path) if video_path is not None else None,
                        "trace": result.trace.summary(),
                    },
                    indent=2,
                )
            )
    finally:
        base_env.close()

    success_rate = sum(r.success for r in results) / max(len(results), 1)
    avg_steps = sum(r.total_steps for r in results) / max(len(results), 1)
    print("\n=== Summary ===")
    print(f"episodes: {len(results)}")
    print(f"success_rate: {success_rate:.3f}")
    print(f"avg_steps: {avg_steps:.1f}")


if __name__ == "__main__":
    main()
