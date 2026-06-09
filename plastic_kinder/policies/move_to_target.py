from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from plastic_kinder.dsl.actions import make_action
from plastic_kinder.dsl.predicates import target_ready_to_push
from plastic_kinder.dsl.programs import make_obstruction2d_scripted_program
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.envs.state_utils import (
    obstruction_bounds,
    robot_downward_tool_offset,
    robot_vacuum,
    robot_xy,
    target_block_center_xy,
    target_block_top_y,
    target_surface_center_xy,
)


FEATURE_DIM = 13


def target_contact_xy(state: Any, suction_overlap: float) -> tuple[float, float]:
    target_x, _target_y = target_block_center_xy(state)
    contact_y = (
        target_block_top_y(state)
        + robot_downward_tool_offset(state)
        - suction_overlap
    )
    return target_x, contact_y


def move_to_target_features(
    state: Any,
    *,
    suction_overlap: float,
) -> np.ndarray:
    """Compact object-centric state for target-contact navigation."""
    robot_x, robot_y = robot_xy(state)
    target_x, target_y = target_block_center_xy(state)
    contact_x, contact_y = target_contact_xy(state, suction_overlap)
    obs_left, obs_right, obs_bottom, obs_top = obstruction_bounds(state)
    goal_x, goal_y = target_surface_center_xy(state)

    return np.asarray(
        [
            contact_x - robot_x,
            contact_y - robot_y,
            robot_x,
            robot_y,
            target_x,
            target_y,
            obs_left - robot_x,
            obs_right - robot_x,
            obs_bottom - robot_y,
            obs_top - robot_y,
            goal_x - target_x,
            goal_y - target_y,
            robot_vacuum(state),
        ],
        dtype=np.float32,
    )


def _unit_disk_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(2)
    norm = float(np.linalg.norm(action))
    if norm > 1.0:
        action = action / norm
    return action


def _bounded_delta(delta: np.ndarray, max_distance: float) -> np.ndarray:
    distance = float(np.linalg.norm(delta))
    if distance > max_distance:
        return delta * (max_distance / distance)
    return delta


@dataclass
class MoveToTargetContactNeuralController:
    """Use a learned XY navigator and a deterministic suction contact gate."""

    model: Any
    speed: float = 0.04
    contact_servo_radius: float = 0.08
    align_eps: float = 0.02
    contact_eps: float = 0.003
    suction_overlap: float = 0.003
    darm: float = 0.0
    deterministic: bool = True

    def reset(self) -> None:
        return None

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del obs
        contact_x, contact_y = target_contact_xy(state, self.suction_overlap)
        robot_x, robot_y = robot_xy(state)
        at_contact = (
            abs(robot_x - contact_x) <= self.align_eps
            and abs(robot_y - contact_y) <= self.contact_eps
        )
        if at_contact:
            return make_action(0.0, 0.0, darm=self.darm, vacuum=1.0)

        contact_delta = np.asarray(
            [contact_x - robot_x, contact_y - robot_y],
            dtype=np.float32,
        )
        if float(np.linalg.norm(contact_delta)) <= self.contact_servo_radius:
            dx, dy = _bounded_delta(contact_delta, self.speed)
            return make_action(
                float(dx),
                float(dy),
                darm=self.darm,
                vacuum=0.0,
            )

        features = move_to_target_features(
            state,
            suction_overlap=self.suction_overlap,
        )
        normalized_action, _state = self.model.predict(
            features,
            deterministic=self.deterministic,
        )
        dx, dy = self.speed * _unit_disk_action(normalized_action)
        return make_action(
            float(dx),
            float(dy),
            darm=self.darm,
            vacuum=0.0,
        )


def load_move_to_target_controller(
    policy_path: str | Path,
    cfg: dict[str, Any],
    algorithm: str = "ppo",
) -> MoveToTargetContactNeuralController:
    try:
        from stable_baselines3 import PPO, SAC
    except ImportError as exc:
        raise RuntimeError(
            "RL dependencies are missing. Install them with "
            "`python -m pip install -e '.[rl]'`."
        ) from exc

    algorithms = {
        "ppo": PPO,
        "sac": SAC,
    }
    try:
        algorithm_class = algorithms[algorithm.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown RL algorithm: {algorithm}") from exc

    move_cfg = cfg.get("skills", {}).get("move_to_push_pose", {})
    model = algorithm_class.load(str(policy_path))
    return MoveToTargetContactNeuralController(
        model=model,
        speed=move_cfg.get("speed", 0.04),
        contact_servo_radius=move_cfg.get(
            "neural_contact_servo_radius",
            0.08,
        ),
        align_eps=move_cfg.get("align_eps", 0.02),
        contact_eps=move_cfg.get("contact_eps", 0.003),
        suction_overlap=move_cfg.get("suction_overlap", 0.003),
        darm=move_cfg.get("darm", 0.0),
    )


class MoveToTargetContactEnv(gym.Env[np.ndarray, np.ndarray]):
    """Skill-level RL environment beginning after ClearObstruction."""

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
        self.cfg = cfg
        self.base_env = KinderEnv(cfg["env_id"], render_mode=render_mode)
        self.clear_block = make_obstruction2d_scripted_program(cfg).blocks[0]
        self.seed_start = seed_start
        self.seed_count = seed_count

        move_cfg = cfg.get("skills", {}).get("move_to_push_pose", {})
        train_cfg = (
            cfg.get("training", {})
            .get("move_to_target_contact", {})
        )
        self.speed = float(move_cfg.get("speed", 0.04))
        self.contact_servo_radius = float(
            move_cfg.get("neural_contact_servo_radius", 0.08)
        )
        self.align_eps = float(move_cfg.get("align_eps", 0.02))
        self.contact_eps = float(move_cfg.get("contact_eps", 0.003))
        self.suction_overlap = float(move_cfg.get("suction_overlap", 0.003))
        self.darm = float(move_cfg.get("darm", 0.0))
        self.max_steps = int(move_cfg.get("max_steps", 80))

        self.success_reward = float(train_cfg.get("success_reward", 10.0))
        self.progress_reward_scale = float(
            train_cfg.get("progress_reward_scale", 5.0)
        )
        self.step_penalty = float(train_cfg.get("step_penalty", 0.01))
        self.stuck_penalty = float(train_cfg.get("stuck_penalty", 0.05))

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(FEATURE_DIM,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )
        self._obs: np.ndarray | None = None
        self._previous_distance = 0.0
        self._steps = 0
        self._episode_seed = seed_start

    def _features(self, state: Any) -> np.ndarray:
        return move_to_target_features(
            state,
            suction_overlap=self.suction_overlap,
        )

    def _distance_to_contact(self, state: Any) -> float:
        robot = np.asarray(robot_xy(state), dtype=np.float32)
        contact = np.asarray(
            target_contact_xy(state, self.suction_overlap),
            dtype=np.float32,
        )
        return float(np.linalg.norm(contact - robot))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options

        for _attempt in range(100):
            episode_seed = int(
                self.np_random.integers(
                    self.seed_start,
                    self.seed_start + self.seed_count,
                )
            )
            obs, _info = self.base_env.reset(seed=episode_seed)
            obs, clear_trace = self.clear_block.run(self.base_env, obs)
            if clear_trace.success:
                break
        else:
            raise RuntimeError("Could not sample a successful ClearObstruction state")

        self._obs = obs
        self._steps = 0
        self._episode_seed = episode_seed
        state = self.base_env.devectorize(obs)
        self._previous_distance = self._distance_to_contact(state)
        return self._features(state), {
            "seed": episode_seed,
            "clear_steps": clear_trace.steps,
        }

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._obs is None:
            raise RuntimeError("reset() must be called before step()")

        state = self.base_env.devectorize(self._obs)
        contact_x, contact_y = target_contact_xy(state, self.suction_overlap)
        old_robot = np.asarray(robot_xy(state), dtype=np.float32)
        at_contact = (
            abs(float(old_robot[0]) - contact_x) <= self.align_eps
            and abs(float(old_robot[1]) - contact_y) <= self.contact_eps
        )

        normalized_action = _unit_disk_action(action)
        if at_contact:
            env_action = make_action(
                0.0,
                0.0,
                darm=self.darm,
                vacuum=1.0,
            )
        else:
            contact_delta = np.asarray(
                [contact_x - old_robot[0], contact_y - old_robot[1]],
                dtype=np.float32,
            )
            if float(np.linalg.norm(contact_delta)) <= self.contact_servo_radius:
                dx, dy = _bounded_delta(contact_delta, self.speed)
            else:
                dx, dy = self.speed * normalized_action
            env_action = make_action(
                float(dx),
                float(dy),
                darm=self.darm,
                vacuum=0.0,
            )

        result = self.base_env.step(env_action)
        self._obs = result.obs
        self._steps += 1
        next_state = self.base_env.devectorize(result.obs)
        distance = self._distance_to_contact(next_state)
        progress = self._previous_distance - distance
        self._previous_distance = distance

        success = target_ready_to_push(
            next_state,
            align_eps=self.align_eps,
            contact_eps=self.contact_eps,
            suction_overlap=self.suction_overlap,
        )
        reward = self.progress_reward_scale * progress - self.step_penalty
        new_robot = np.asarray(robot_xy(next_state), dtype=np.float32)
        robot_motion = float(np.linalg.norm(new_robot - old_robot))
        commanded_motion = float(np.linalg.norm(normalized_action))
        if commanded_motion > 0.2 and robot_motion < 1e-3:
            reward -= self.stuck_penalty
        if success:
            reward += self.success_reward

        env_done = result.terminated or result.truncated
        terminated = bool(success or env_done)
        truncated = bool(not terminated and self._steps >= self.max_steps)
        info = {
            "seed": self._episode_seed,
            "success": success,
            "distance_to_contact": distance,
            "progress": progress,
            "robot_motion": robot_motion,
        }
        return self._features(next_state), float(reward), terminated, truncated, info

    def render(self) -> np.ndarray:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()
