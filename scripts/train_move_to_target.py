from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.policies.move_to_target import MoveToTargetContactEnv
from plastic_kinder.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the neural MoveToTargetContact DSL leaf with PPO."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d.yaml"),
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/policies/move_to_target_ppo"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        raise SystemExit(
            "Install RL dependencies first:\n"
            "  python -m pip install -e '.[rl]'"
        ) from exc

    cfg = load_yaml(args.config)
    seed_cfg = cfg.get("seeds", {})
    train_cfg = (
        cfg.get("training", {})
        .get("move_to_target_contact", {})
    )
    total_timesteps = (
        args.total_timesteps
        if args.total_timesteps is not None
        else int(train_cfg.get("total_timesteps", 100_000))
    )

    env = Monitor(
        MoveToTargetContactEnv(
            cfg,
            seed_start=int(seed_cfg.get("train_start", 0)),
            seed_count=int(seed_cfg.get("train_count", 1000)),
        )
    )
    try:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
            n_steps=int(train_cfg.get("n_steps", 512)),
            batch_size=int(train_cfg.get("batch_size", 64)),
            gamma=float(train_cfg.get("gamma", 0.99)),
            policy_kwargs={
                "net_arch": list(train_cfg.get("hidden_sizes", [64, 64]))
            },
            verbose=1,
            seed=args.seed,
            device=args.device,
        )
        model.learn(total_timesteps=total_timesteps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.output))
    finally:
        env.close()

    print(f"Saved PPO policy to {args.output.with_suffix('.zip')}")


if __name__ == "__main__":
    main()
