from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.policies.move_to_target import (
    MoveToTargetContactEnv,
    REWARD_MODES,
)
from plastic_kinder.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the neural MoveToTargetContact DSL leaf."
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
    parser.add_argument("--algorithm", choices=["ppo", "sac"], default="ppo")
    parser.add_argument(
        "--observation-encoding",
        choices=["object", "flat"],
        default=None,
    )
    parser.add_argument("--max-obstructions", type=int, default=None)
    parser.add_argument(
        "--reward-mode",
        choices=sorted(REWARD_MODES),
        default=None,
        help=(
            "local rewards target_ready_to_push; suffix_task runs "
            "PushTargetToGoal and rewards final task success"
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO, SAC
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
    algorithm_cfg = train_cfg.get(args.algorithm, {})
    observation_encoding = (
        args.observation_encoding
        or str(train_cfg.get("observation_encoding", "flat"))
    )
    max_obstructions = (
        args.max_obstructions
        if args.max_obstructions is not None
        else int(train_cfg.get("max_obstructions", 4))
    )
    reward_mode = (
        args.reward_mode
        or str(train_cfg.get("reward_mode", "local"))
    )
    output = args.output or Path(
        f"outputs/policies/move_to_target_"
        f"{observation_encoding}_{reward_mode}_{args.algorithm}"
    )

    env = Monitor(
        MoveToTargetContactEnv(
            cfg,
            seed_start=int(seed_cfg.get("train_start", 0)),
            seed_count=int(seed_cfg.get("train_count", 1000)),
            observation_encoding=observation_encoding,
            max_obstructions=max_obstructions,
            reward_mode=reward_mode,
        )
    )
    try:
        policy_kwargs: dict[str, object] = {
            "net_arch": list(train_cfg.get("hidden_sizes", [64, 64]))
        }
        policy_name = "MlpPolicy"
        if observation_encoding == "object":
            from plastic_kinder.policies.obstacle_encoder import (
                PermutationInvariantObstacleExtractor,
            )

            encoder_cfg = train_cfg.get("obstacle_encoder", {})
            policy_name = "MultiInputPolicy"
            policy_kwargs.update(
                {
                    "features_extractor_class": (
                        PermutationInvariantObstacleExtractor
                    ),
                    "features_extractor_kwargs": {
                        "global_embedding_dim": int(
                            encoder_cfg.get("global_embedding_dim", 32)
                        ),
                        "obstacle_embedding_dim": int(
                            encoder_cfg.get("obstacle_embedding_dim", 32)
                        ),
                    },
                }
            )
        common_kwargs = {
            "learning_rate": float(train_cfg.get("learning_rate", 3e-4)),
            "gamma": float(train_cfg.get("gamma", 0.99)),
            "policy_kwargs": policy_kwargs,
            "verbose": 1,
            "seed": args.seed,
            "device": args.device,
        }
        if args.algorithm == "ppo":
            model = PPO(
                policy_name,
                env,
                n_steps=int(algorithm_cfg.get("n_steps", 512)),
                batch_size=int(algorithm_cfg.get("batch_size", 64)),
                **common_kwargs,
            )
        else:
            model = SAC(
                policy_name,
                env,
                buffer_size=int(algorithm_cfg.get("buffer_size", 200_000)),
                learning_starts=int(
                    algorithm_cfg.get("learning_starts", 1_000)
                ),
                batch_size=int(algorithm_cfg.get("batch_size", 256)),
                tau=float(algorithm_cfg.get("tau", 0.005)),
                train_freq=int(algorithm_cfg.get("train_freq", 1)),
                gradient_steps=int(algorithm_cfg.get("gradient_steps", 1)),
                ent_coef=algorithm_cfg.get("ent_coef", "auto"),
                **common_kwargs,
            )
        model.learn(total_timesteps=total_timesteps)
        output.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output))
    finally:
        env.close()

    print(
        f"Saved {args.algorithm.upper()} policy to "
        f"{output.with_suffix('.zip')}"
    )
    print(
        f"Observation encoding: {observation_encoding}; "
        f"max_obstructions: {max_obstructions}"
    )
    print(f"Reward mode: {reward_mode}")


if __name__ == "__main__":
    main()
