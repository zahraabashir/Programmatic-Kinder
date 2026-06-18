from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from plastic_kinder.dsl.actions import make_action
from plastic_kinder.dsl.predicates import target_at_goal, target_ready_to_push
from plastic_kinder.dsl.programs import (
    make_clear_obstruction_blocks,
    make_push_target_to_goal_block,
    obstruction_count_from_config,
)
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.envs.state_utils import (
    obstruction_bounds,
    obstruction_center_xy,
    robot_downward_tool_offset,
    robot_vacuum,
    robot_xy,
    target_block_bounds,
    target_block_center_xy,
    target_surface_bounds,
    target_surface_center_xy,
)
from plastic_kinder.policies.rewards import TerminalRewardConfig


FEATURE_DIM = 24
LEARNED_STOP_ACTION_DIM = 4
PREDICATE_STOP_ACTION_DIM = 3
TERMINATION_MODES = {"learned_stop", "predicate_stop"}


def move_to_push_full_features(state: Any) -> np.ndarray:
    """Flat O1 observation for replacing the whole MoveToPush primitive."""
    robot_x, robot_y = robot_xy(state)
    target_x, target_y = target_block_center_xy(state)
    goal_x, goal_y = target_surface_center_xy(state)
    obs_x, obs_y = obstruction_center_xy(state)
    target_left, target_right, target_bottom, target_top = (
        target_block_bounds(state)
    )
    goal_left, goal_right, goal_bottom, goal_top = target_surface_bounds(state)
    obs_left, obs_right, obs_bottom, obs_top = obstruction_bounds(state)

    return np.asarray(
        [
            robot_x,
            robot_y,
            robot_vacuum(state),
            target_x - robot_x,
            target_y - robot_y,
            target_left - robot_x,
            target_right - robot_x,
            target_bottom - robot_y,
            target_top - robot_y,
            goal_x - robot_x,
            goal_y - robot_y,
            goal_left - robot_x,
            goal_right - robot_x,
            goal_bottom - robot_y,
            goal_top - robot_y,
            obs_x - robot_x,
            obs_y - robot_y,
            obs_left - robot_x,
            obs_right - robot_x,
            obs_bottom - robot_y,
            obs_top - robot_y,
            goal_x - target_x,
            goal_y - target_y,
            robot_downward_tool_offset(state),
        ],
        dtype=np.float32,
    )


def _unit_disk_action(action_xy: np.ndarray) -> np.ndarray:
    action_xy = np.asarray(action_xy, dtype=np.float32).reshape(2)
    norm = float(np.linalg.norm(action_xy))
    if norm > 1.0:
        action_xy = action_xy / norm
    return action_xy


def move_action_to_env_action(
    action: np.ndarray,
    *,
    termination_mode: str,
    speed: float,
    vacuum_threshold: float,
    stop_threshold: float,
    darm: float,
) -> tuple[np.ndarray, bool]:
    if termination_mode not in TERMINATION_MODES:
        raise ValueError(f"Unknown termination mode: {termination_mode}")
    action_dim = (
        LEARNED_STOP_ACTION_DIM
        if termination_mode == "learned_stop"
        else PREDICATE_STOP_ACTION_DIM
    )
    action = np.asarray(action, dtype=np.float32).reshape(action_dim)
    stop = (
        termination_mode == "learned_stop"
        and float(action[3]) >= stop_threshold
    )
    dx, dy = speed * _unit_disk_action(action[:2])
    vacuum = 1.0 if float(action[2]) >= vacuum_threshold else 0.0
    if stop:
        dx = 0.0
        dy = 0.0
    return make_action(float(dx), float(dy), darm=darm, vacuum=vacuum), stop


@dataclass
class MoveToPushFullNeuralController:
    """Replace the whole MoveToPush primitive with one learned policy."""

    model: Any
    speed: float = 0.04
    termination_mode: str = "predicate_stop"
    vacuum_threshold: float = 0.0
    stop_threshold: float = 0.5
    darm: float = 0.0
    deterministic: bool = True
    finished: bool = field(default=False, init=False)

    def reset(self) -> None:
        self.finished = False

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del obs
        action, _model_state = self.model.predict(
            move_to_push_full_features(state),
            deterministic=self.deterministic,
        )
        env_action, stop = move_action_to_env_action(
            action,
            termination_mode=self.termination_mode,
            speed=self.speed,
            vacuum_threshold=self.vacuum_threshold,
            stop_threshold=self.stop_threshold,
            darm=self.darm,
        )
        if stop:
            self.finished = True
        return env_action


def load_move_to_push_full_controller(
    policy_path: str | Path,
    cfg: dict[str, Any],
    algorithm: str = "sac",
) -> MoveToPushFullNeuralController:
    try:
        from stable_baselines3 import PPO, SAC
    except ImportError as exc:
        raise RuntimeError(
            "RL dependencies are missing. Install them with "
            "`python -m pip install -e '.[rl]'`."
        ) from exc

    algorithms = {"ppo": PPO, "sac": SAC}
    try:
        algorithm_class = algorithms[algorithm.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown RL algorithm: {algorithm}") from exc

    model = algorithm_class.load(str(policy_path))
    if model.observation_space.shape != (FEATURE_DIM,):
        raise ValueError(
            "MoveToPushFull policy must use observation shape "
            f"{(FEATURE_DIM,)}, got {model.observation_space.shape}"
        )
    action_shape = model.action_space.shape
    if action_shape == (LEARNED_STOP_ACTION_DIM,):
        termination_mode = "learned_stop"
    elif action_shape == (PREDICATE_STOP_ACTION_DIM,):
        termination_mode = "predicate_stop"
    else:
        raise ValueError(
            "MoveToPushFull policy must use action shape "
            f"{(LEARNED_STOP_ACTION_DIM,)} or "
            f"{(PREDICATE_STOP_ACTION_DIM,)}, got {action_shape}"
        )

    move_cfg = cfg.get("skills", {}).get("move_to_push_pose", {})
    return MoveToPushFullNeuralController(
        model=model,
        speed=float(move_cfg.get("speed", 0.04)),
        termination_mode=termination_mode,
        vacuum_threshold=float(
            move_cfg.get("neural_vacuum_threshold", 0.0)
        ),
        stop_threshold=float(move_cfg.get("neural_stop_threshold", 0.5)),
        darm=float(move_cfg.get("darm", 0.0)),
    )


class MoveToPushFullEnv(gym.Env[np.ndarray, np.ndarray]):
    """Train B independently after a successful scripted A prefix."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        seed_start: int,
        seed_count: int,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if obstruction_count_from_config(cfg) != 1:
            raise ValueError("MoveToPushFullEnv currently supports exactly O1")
        self.cfg = cfg
        self.base_env = KinderEnv(cfg["env_id"], render_mode=render_mode)
        self.seed_start = seed_start
        self.seed_count = seed_count

        move_cfg = cfg.get("skills", {}).get("move_to_push_pose", {})
        train_cfg = cfg.get("training", {}).get("move_to_push_full", {})
        self.speed = float(move_cfg.get("speed", 0.04))
        self.termination_mode = str(
            train_cfg.get("termination_mode", "predicate_stop")
        )
        if self.termination_mode not in TERMINATION_MODES:
            raise ValueError(
                f"Unknown termination mode: {self.termination_mode}"
            )
        self.vacuum_threshold = float(
            move_cfg.get("neural_vacuum_threshold", 0.0)
        )
        self.stop_threshold = float(
            move_cfg.get("neural_stop_threshold", 0.5)
        )
        self.darm = float(move_cfg.get("darm", 0.0))
        self.max_steps = int(move_cfg.get("max_steps", 80))
        self.align_eps = float(move_cfg.get("align_eps", 0.02))
        self.contact_eps = float(move_cfg.get("contact_eps", 0.003))
        self.suction_overlap = float(
            move_cfg.get("suction_overlap", 0.003)
        )
        self.reward_config = TerminalRewardConfig.from_mapping(train_cfg)
        self.require_suffix_failure = bool(
            train_cfg.get("require_suffix_failure", True)
        )
        self.max_reset_attempts = int(
            train_cfg.get("max_reset_attempts", 100)
        )

        self.prefix_blocks = make_clear_obstruction_blocks(cfg)
        self.push_block = make_push_target_to_goal_block(
            cfg,
            obstruction_count=1,
            require_clear_precondition=False,
        )

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(FEATURE_DIM,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(
                LEARNED_STOP_ACTION_DIM
                if self.termination_mode == "learned_stop"
                else PREDICATE_STOP_ACTION_DIM,
            ),
            dtype=np.float32,
        )
        self._obs: np.ndarray | None = None
        self._steps = 0
        self._episode_seed = seed_start
        self._prefix_steps = 0

    def _run_prefix(
        self,
        seed: int,
    ) -> tuple[np.ndarray, bool, int]:
        obs, _info = self.base_env.reset(seed=seed)
        total_steps = 0
        for block in self.prefix_blocks:
            obs, trace = block.run(self.base_env, obs)
            total_steps += trace.steps
            if not trace.success:
                return obs, False, total_steps
        return obs, True, total_steps

    def _local_success(self) -> bool:
        assert self._obs is not None
        state = self.base_env.devectorize(self._obs)
        return target_ready_to_push(
            state,
            align_eps=self.align_eps,
            contact_eps=self.contact_eps,
            suction_overlap=self.suction_overlap,
        )

    def _suffix_succeeds(self, obs: np.ndarray) -> bool:
        suffix_obs, _trace = self.push_block.run(self.base_env, obs)
        state = self.base_env.devectorize(suffix_obs)
        return target_at_goal(
            state,
            eps=self.cfg.get("predicates", {}).get("target_goal_eps", 0.06),
        )

    def _features(self) -> np.ndarray:
        assert self._obs is not None
        return move_to_push_full_features(
            self.base_env.devectorize(self._obs)
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        for _attempt in range(self.max_reset_attempts):
            episode_seed = int(
                self.np_random.integers(
                    self.seed_start,
                    self.seed_start + self.seed_count,
                )
            )
            candidate_obs, prefix_success, prefix_steps = self._run_prefix(
                episode_seed
            )
            if not prefix_success:
                continue
            if self.require_suffix_failure and self._suffix_succeeds(
                candidate_obs
            ):
                continue
            candidate_obs, prefix_success, prefix_steps = self._run_prefix(
                episode_seed
            )
            if prefix_success:
                break
        else:
            raise RuntimeError(
                "Could not sample a state where the scripted prefix succeeds "
                "and the scripted suffix fails without MoveToPush"
            )

        self._obs = candidate_obs
        self._steps = 0
        self._episode_seed = episode_seed
        self._prefix_steps = prefix_steps
        return self._features(), {
            "seed": episode_seed,
            "prefix_success": True,
            "prefix_steps": prefix_steps,
            "require_suffix_failure": self.require_suffix_failure,
        }

    def _finish_episode(
        self,
        *,
        truncated: bool = False,
        stopped: bool = False,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._obs is not None
        local_success = self._local_success()
        self._obs, push_trace = self.push_block.run(
            self.base_env,
            self._obs,
        )
        state = self.base_env.devectorize(self._obs)
        task_success = target_at_goal(
            state,
            eps=self.cfg.get("predicates", {}).get("target_goal_eps", 0.06),
        )
        reward_result = self.reward_config.evaluate(
            local_success=local_success,
            task_success=task_success,
        )
        info = {
            "seed": self._episode_seed,
            "success": task_success,
            "stopped": stopped,
            "move_steps": self._steps,
            "prefix_steps": self._prefix_steps,
            "reward_mode": self.reward_config.mode,
            **reward_result.info(),
            "push_trace": {
                "status": push_trace.status,
                "success": push_trace.success,
                "steps": push_trace.steps,
            },
        }
        terminated = True
        if truncated:
            terminated = bool(task_success)
            truncated = not task_success
        return (
            self._features(),
            reward_result.total,
            terminated,
            truncated,
            info,
        )

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._obs is None:
            raise RuntimeError("reset() must be called before step()")
        env_action, stop = move_action_to_env_action(
            action,
            termination_mode=self.termination_mode,
            speed=self.speed,
            vacuum_threshold=self.vacuum_threshold,
            stop_threshold=self.stop_threshold,
            darm=self.darm,
        )
        result = self.base_env.step(env_action)
        self._obs = result.obs
        self._steps += 1

        if result.terminated or result.truncated:
            return self._features(), 0.0, bool(result.terminated), bool(
                result.truncated,
            ), {
                "seed": self._episode_seed,
                "success": False,
                "stopped": stop,
                "move_steps": self._steps,
                "prefix_steps": self._prefix_steps,
            }
        if stop:
            return self._finish_episode(stopped=True)
        if (
            self.termination_mode == "predicate_stop"
            and self._local_success()
        ):
            return self._finish_episode(stopped=False)
        if self._steps >= self.max_steps:
            return self._finish_episode(truncated=True)

        return self._features(), 0.0, False, False, {
            "seed": self._episode_seed,
            "success": False,
            "stopped": False,
            "move_steps": self._steps,
            "prefix_steps": self._prefix_steps,
        }

    def render(self) -> np.ndarray:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()
