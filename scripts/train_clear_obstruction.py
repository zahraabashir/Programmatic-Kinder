from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.policies.clear_obstruction import ClearObstructionFullEnv
from plastic_kinder.policies.rewards import TerminalRewardConfig
from plastic_kinder.policies.training import (
    latest_checkpoint,
    model_zip_path,
    replay_buffer_path_for_checkpoint,
)
from plastic_kinder.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a full neural replacement for ClearObstructionScripted."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d_o1.yaml"),
    )
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--algorithm", choices=["ppo", "sac"], default="sac")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=None,
        help="Save a checkpoint every N env steps. Use 0 to disable.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for periodic checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from the latest checkpoint or final output if present.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO, SAC
        from stable_baselines3.common.callbacks import CheckpointCallback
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
        .get("clear_obstruction_full", {})
    )
    total_timesteps = (
        args.total_timesteps
        if args.total_timesteps is not None
        else int(train_cfg.get("total_timesteps", 500_000))
    )
    algorithm_cfg = train_cfg.get(args.algorithm, {})
    reward_config = TerminalRewardConfig.from_mapping(train_cfg)
    termination_mode = str(
        train_cfg.get("termination_mode", "learned_stop")
    )
    output = args.output or Path(
        "outputs/policies/"
        "clear_obstruction_full_counterfactual_"
        f"{termination_mode}_{reward_config.mode}_{args.algorithm}"
    )
    output_zip = model_zip_path(output)
    checkpoint_freq = (
        args.checkpoint_freq
        if args.checkpoint_freq is not None
        else int(train_cfg.get("checkpoint_freq", 5_000))
    )
    checkpoint_dir = (
        args.checkpoint_dir
        if args.checkpoint_dir is not None
        else Path(
            train_cfg.get(
                "checkpoint_dir",
                f"outputs/policies/checkpoints/{output_zip.stem}",
            )
        )
    )
    checkpoint_prefix = output_zip.stem

    env = Monitor(
        ClearObstructionFullEnv(
            cfg,
            seed_start=int(seed_cfg.get("train_start", 0)),
            seed_count=int(seed_cfg.get("train_count", 1000)),
        )
    )
    try:
        policy_kwargs = {
            "net_arch": list(train_cfg.get("hidden_sizes", [64, 64]))
        }
        common_kwargs = {
            "learning_rate": float(train_cfg.get("learning_rate", 3e-4)),
            "gamma": float(train_cfg.get("gamma", 0.99)),
            "policy_kwargs": policy_kwargs,
            "verbose": 1,
            "seed": args.seed,
            "device": args.device,
        }
        model = None
        resume_path = None
        resume_steps = None
        if args.resume:
            checkpoint = latest_checkpoint(
                checkpoint_dir,
                prefix=checkpoint_prefix,
            )
            if checkpoint is not None:
                resume_path, resume_steps = checkpoint
            elif output_zip.exists():
                resume_path = output_zip

        algorithm_class = PPO if args.algorithm == "ppo" else SAC
        if resume_path is not None:
            model = algorithm_class.load(
                str(resume_path),
                env=env,
                device=args.device,
            )
            print(
                f"Resuming {args.algorithm.upper()} from {resume_path} "
                f"at {model.num_timesteps} steps"
            )
            if (
                args.algorithm == "sac"
                and resume_steps is not None
                and hasattr(model, "load_replay_buffer")
            ):
                replay_path = replay_buffer_path_for_checkpoint(
                    resume_path,
                    prefix=checkpoint_prefix,
                    steps=resume_steps,
                )
                if replay_path.exists():
                    model.load_replay_buffer(str(replay_path))
                    print(f"Loaded replay buffer from {replay_path}")

        if model is None and args.algorithm == "ppo":
            model = PPO(
                "MlpPolicy",
                env,
                n_steps=int(algorithm_cfg.get("n_steps", 512)),
                batch_size=int(algorithm_cfg.get("batch_size", 64)),
                **common_kwargs,
            )
        elif model is None:
            model = SAC(
                "MlpPolicy",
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

        remaining_timesteps = max(total_timesteps - model.num_timesteps, 0)
        if remaining_timesteps <= 0:
            print(
                f"Model already has {model.num_timesteps} steps, which meets "
                f"target total_timesteps={total_timesteps}."
            )
        else:
            callback = None
            if checkpoint_freq > 0:
                callback = CheckpointCallback(
                    save_freq=checkpoint_freq,
                    save_path=str(checkpoint_dir),
                    name_prefix=checkpoint_prefix,
                    save_replay_buffer=args.algorithm == "sac",
                    verbose=2,
                )
                print(
                    f"Saving checkpoints every {checkpoint_freq} steps to "
                    f"{checkpoint_dir}"
                )
            model.learn(
                total_timesteps=remaining_timesteps,
                reset_num_timesteps=False,
                callback=callback,
            )
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output_zip))
    finally:
        env.close()

    print(
        f"Saved {args.algorithm.upper()} policy to "
        f"{output_zip}"
    )
    print(f"Reward mode: {reward_config.mode}")
    print(f"Termination mode: {termination_mode}")


if __name__ == "__main__":
    main()
