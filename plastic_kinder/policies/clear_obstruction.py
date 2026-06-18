from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from plastic_kinder.dsl.actions import make_action
from plastic_kinder.dsl.predicates import (
    obstruction_clear,
    target_at_goal,
    vacuum_is_off,
)
from plastic_kinder.dsl.programs import (
    make_move_to_push_block,
    make_push_target_to_goal_block,
    obstruction_count_from_config,
)
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.envs.state_utils import (
    obstruction_bounds,
    obstruction_center_xy,
    robot_vacuum,
    robot_xy,
    target_block_bounds,
    target_block_center_xy,
    target_surface_bounds,
    target_surface_center_xy,
)
from plastic_kinder.policies.rewards import TerminalRewardConfig


FEATURE_DIM = 23
LEARNED_STOP_ACTION_DIM = 4
PREDICATE_STOP_ACTION_DIM = 3
TERMINATION_MODES = {"learned_stop", "predicate_stop"}


def clear_obstruction_full_features(state: Any) -> np.ndarray:
    """Flat O1 observation for replacing the entire clear-obstruction skill."""
    robot_x, robot_y = robot_xy(state)
    target_x, target_y = target_block_center_xy(state)
    goal_x, goal_y = target_surface_center_xy(state)
    obs_x, obs_y = obstruction_center_xy(state)
    obs_left, obs_right, obs_bottom, obs_top = obstruction_bounds(state)
    target_left, target_right, _target_bottom, _target_top = (
        target_block_bounds(state)
    )
    goal_left, goal_right, _goal_bottom, _goal_top = target_surface_bounds(
        state,
    )

    return np.asarray(
        [
            robot_x,
            robot_y,
            robot_vacuum(state),
            obs_x - robot_x,
            obs_y - robot_y,
            obs_left - robot_x,
            obs_right - robot_x,
            obs_bottom - robot_y,
            obs_top - robot_y,
            target_x - robot_x,
            target_y - robot_y,
            goal_x - robot_x,
            goal_y - robot_y,
            obs_x - target_x,
            obs_y - target_y,
            obs_x - goal_x,
            obs_y - goal_y,
            goal_x - target_x,
            goal_y - target_y,
            target_left - robot_x,
            target_right - robot_x,
            goal_left - robot_x,
            goal_right - robot_x,
        ],
        dtype=np.float32,
    )


def _unit_disk_action(action_xy: np.ndarray) -> np.ndarray:
    action_xy = np.asarray(action_xy, dtype=np.float32).reshape(2)
    norm = float(np.linalg.norm(action_xy))
    if norm > 1.0:
        action_xy = action_xy / norm
    return action_xy


def clear_action_to_env_action(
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
    if stop:
        return make_action(0.0, 0.0, darm=darm, vacuum=0.0), True

    dx, dy = speed * _unit_disk_action(action[:2])
    vacuum = 1.0 if float(action[2]) >= vacuum_threshold else 0.0
    return make_action(float(dx), float(dy), darm=darm, vacuum=vacuum), False


@dataclass
class ClearObstructionFullNeuralController:
    """Replace the whole clear-obstruction primitive with one learned policy."""

    model: Any
    speed: float = 0.03
    termination_mode: str = "learned_stop"
    vacuum_threshold: float = 0.0
    stop_threshold: float = 0.5
    darm: float = 0.0
    deterministic: bool = True
    finished: bool = field(default=False, init=False)

    def reset(self) -> None:
        self.finished = False

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del obs
        features = clear_obstruction_full_features(state)
        action, _model_state = self.model.predict(
            features,
            deterministic=self.deterministic,
        )
        env_action, stop = clear_action_to_env_action(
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


def load_clear_obstruction_full_controller(
    policy_path: str | Path,
    cfg: dict[str, Any],
    algorithm: str = "sac",
) -> ClearObstructionFullNeuralController:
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
            "ClearObstructionFull policy must use observation shape "
            f"{(FEATURE_DIM,)}, got {model.observation_space.shape}"
        )
    action_shape = model.action_space.shape
    if action_shape == (LEARNED_STOP_ACTION_DIM,):
        termination_mode = "learned_stop"
    elif action_shape == (PREDICATE_STOP_ACTION_DIM,):
        termination_mode = "predicate_stop"
    else:
        raise ValueError(
            "ClearObstructionFull policy must use action shape "
            f"{(LEARNED_STOP_ACTION_DIM,)} or "
            f"{(PREDICATE_STOP_ACTION_DIM,)}, got {action_shape}"
        )

    clear_cfg = cfg.get("skills", {}).get("clear_obstruction", {})
    return ClearObstructionFullNeuralController(
        model=model,
        speed=float(clear_cfg.get("speed", 0.03)),
        termination_mode=termination_mode,
        vacuum_threshold=float(
            clear_cfg.get("neural_vacuum_threshold", 0.0)
        ),
        stop_threshold=float(clear_cfg.get("neural_stop_threshold", 0.5)),
        darm=float(clear_cfg.get("darm", 0.0)),
    )


class ClearObstructionFullEnv(gym.Env[np.ndarray, np.ndarray]):
    """Train a full neural replacement for ClearObstructionScripted."""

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
            raise ValueError(
                "ClearObstructionFullEnv currently supports exactly O1"
            )
        self.cfg = cfg
        self.base_env = KinderEnv(cfg["env_id"], render_mode=render_mode)
        self.seed_start = seed_start
        self.seed_count = seed_count

        clear_cfg = cfg.get("skills", {}).get("clear_obstruction", {})
        train_cfg = (
            cfg.get("training", {})
            .get("clear_obstruction_full", {})
        )
        self.speed = float(clear_cfg.get("speed", 0.03))
        self.termination_mode = str(
            train_cfg.get("termination_mode", "learned_stop")
        )
        if self.termination_mode not in TERMINATION_MODES:
            raise ValueError(
                f"Unknown termination mode: {self.termination_mode}"
            )
        self.vacuum_threshold = float(
            clear_cfg.get("neural_vacuum_threshold", 0.0)
        )
        self.stop_threshold = float(
            clear_cfg.get("neural_stop_threshold", 0.5)
        )
        self.darm = float(clear_cfg.get("darm", 0.0))
        self.max_steps = int(clear_cfg.get("max_steps", 150))
        self.reward_config = TerminalRewardConfig.from_mapping(train_cfg)
        self.require_suffix_failure = bool(
            train_cfg.get("require_suffix_failure", True)
        )
        self.max_reset_attempts = int(
            train_cfg.get("max_reset_attempts", 100)
        )

        self.move_block = make_move_to_push_block(
            cfg,
            obstruction_count=1,
            require_clear_precondition=False,
        )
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

    def _suffix_succeeds(self, obs: np.ndarray) -> bool:
        suffix_obs, move_trace = self.move_block.run(self.base_env, obs)
        if move_trace.success:
            suffix_obs, _push_trace = self.push_block.run(
                self.base_env,
                suffix_obs,
            )
        state = self.base_env.devectorize(suffix_obs)
        return target_at_goal(
            state,
            eps=self.cfg.get("predicates", {}).get("target_goal_eps", 0.06),
        )

    def _features(self) -> np.ndarray:
        assert self._obs is not None
        state = self.base_env.devectorize(self._obs)
        return clear_obstruction_full_features(state)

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
            candidate_obs, _info = self.base_env.reset(seed=episode_seed)
            if not self.require_suffix_failure:
                break
            if not self._suffix_succeeds(candidate_obs):
                candidate_obs, _info = self.base_env.reset(seed=episode_seed)
                break
        else:
            raise RuntimeError(
                "Could not sample an initial state where the scripted suffix "
                "fails without ClearObstruction"
            )

        self._obs = candidate_obs
        self._steps = 0
        self._episode_seed = episode_seed
        return self._features(), {
            "seed": episode_seed,
            "require_suffix_failure": self.require_suffix_failure,
        }

    def _release_once(self) -> bool:
        assert self._obs is not None
        result = self.base_env.step(
            make_action(0.0, 0.0, darm=self.darm, vacuum=0.0)
        )
        self._obs = result.obs
        return bool(result.terminated or result.truncated)

    def _local_success(self) -> bool:
        assert self._obs is not None
        state = self.base_env.devectorize(self._obs)
        return (
            obstruction_clear(
                state,
                margin=self.cfg.get("predicates", {}).get(
                    "corridor_margin",
                    0.10,
                ),
                index=0,
            )
            and vacuum_is_off(state)
        )

    def _finish_episode(
        self,
        *,
        truncated: bool = False,
        stopped: bool = False,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._obs is not None
        env_done = self._release_once()
        local_success = self._local_success()
        move_trace = None
        push_trace = None
        if not env_done:
            self._obs, move_trace = self.move_block.run(
                self.base_env,
                self._obs,
            )
            if move_trace.success:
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
            "clear_steps": self._steps,
            "reward_mode": self.reward_config.mode,
            **reward_result.info(),
            "move_trace": (
                None
                if move_trace is None
                else {
                    "status": move_trace.status,
                    "success": move_trace.success,
                    "steps": move_trace.steps,
                }
            ),
            "push_trace": (
                None
                if push_trace is None
                else {
                    "status": push_trace.status,
                    "success": push_trace.success,
                    "steps": push_trace.steps,
                }
            ),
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
        env_action, stop = clear_action_to_env_action(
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
                "clear_steps": self._steps,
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
            "clear_steps": self._steps,
        }

    def render(self) -> np.ndarray:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()
