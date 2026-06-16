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
    obstruction_top_y,
    robot_downward_tool_offset,
    robot_vacuum,
    robot_xy,
    target_block_center_xy,
    target_surface_center_xy,
)


FEATURE_DIM = 17
VACUUM_CONTROL_MODES = {"hybrid", "neural"}
REWARD_MODES = {"local", "suffix_task"}


def obstruction_contact_xy(
    state: Any,
    *,
    suction_overlap: float,
) -> tuple[float, float]:
    left, right, _bottom, _top = obstruction_bounds(state)
    contact_x = 0.5 * (left + right)
    contact_y = (
        obstruction_top_y(state)
        + robot_downward_tool_offset(state)
        - suction_overlap
    )
    return contact_x, contact_y


def clear_obstruction_features(
    state: Any,
    *,
    phase: str,
    suction_overlap: float,
) -> np.ndarray:
    """O1 state with no encoded parking location or clearance heuristic."""
    robot_x, robot_y = robot_xy(state)
    contact_x, contact_y = obstruction_contact_xy(
        state,
        suction_overlap=suction_overlap,
    )
    obs_left, obs_right, obs_bottom, obs_top = obstruction_bounds(state)
    target_x, target_y = target_block_center_xy(state)
    goal_x, goal_y = target_surface_center_xy(state)
    phase_features = (1.0, 0.0) if phase == "approach" else (0.0, 1.0)

    return np.asarray(
        [
            contact_x - robot_x,
            contact_y - robot_y,
            robot_x,
            robot_y,
            obs_left - robot_x,
            obs_right - robot_x,
            obs_bottom - robot_y,
            obs_top - robot_y,
            target_x - robot_x,
            target_y - robot_y,
            goal_x - robot_x,
            goal_y - robot_y,
            goal_x - target_x,
            goal_y - target_y,
            robot_vacuum(state),
            *phase_features,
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
class ClearObstructionNeuralController:
    """Learn clearing, optionally including vacuum activation and release."""

    model: Any
    vacuum_control: str = "hybrid"
    speed: float = 0.03
    contact_servo_radius: float = 0.08
    align_eps: float = 0.02
    contact_eps: float = 0.003
    suction_overlap: float = 0.003
    attach_steps: int = 5
    release_steps: int = 5
    stop_threshold: float = 0.5
    vacuum_threshold: float = 0.0
    darm: float = 0.0
    deterministic: bool = True
    phase: str = field(default="approach", init=False)
    phase_steps: int = field(default=0, init=False)
    finished: bool = field(default=False, init=False)
    vacuum_ever_on: bool = field(default=False, init=False)

    def reset(self) -> None:
        if self.vacuum_control not in VACUUM_CONTROL_MODES:
            raise ValueError(
                f"Unknown vacuum control mode: {self.vacuum_control}"
            )
        self.phase = "approach"
        self.phase_steps = 0
        self.finished = False
        self.vacuum_ever_on = False

    def _predict(self, state: Any) -> np.ndarray:
        phase = (
            "drag"
            if self.vacuum_control == "neural" and self.vacuum_ever_on
            else self.phase
        )
        features = clear_obstruction_features(
            state,
            phase=phase,
            suction_overlap=self.suction_overlap,
        )
        action, _model_state = self.model.predict(
            features,
            deterministic=self.deterministic,
        )
        action_dim = 4 if self.vacuum_control == "neural" else 3
        return np.asarray(action, dtype=np.float32).reshape(action_dim)

    def _neural_vacuum_action(
        self,
        action: np.ndarray,
        state: Any,
    ) -> np.ndarray:
        vacuum_on = float(action[2]) >= self.vacuum_threshold
        stop_requested = float(action[3]) >= self.stop_threshold
        if vacuum_on:
            self.vacuum_ever_on = True

        if stop_requested and self.vacuum_ever_on and not vacuum_on:
            self.finished = True
            return make_action(0.0, 0.0, darm=self.darm, vacuum=0.0)

        robot = np.asarray(robot_xy(state), dtype=np.float32)
        contact = np.asarray(
            obstruction_contact_xy(
                state,
                suction_overlap=self.suction_overlap,
            ),
            dtype=np.float32,
        )
        delta = contact - robot
        if float(np.linalg.norm(delta)) <= self.contact_servo_radius:
            dx, dy = _bounded_delta(delta, self.speed)
        else:
            dx, dy = self.speed * _unit_disk_action(action[:2])
        return make_action(
            float(dx),
            float(dy),
            darm=self.darm,
            vacuum=float(vacuum_on),
        )

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del obs
        if self.vacuum_control == "neural":
            return self._neural_vacuum_action(self._predict(state), state)

        if self.phase == "release":
            self.phase_steps += 1
            if self.phase_steps >= self.release_steps:
                self.finished = True
            return make_action(0.0, 0.0, darm=self.darm, vacuum=0.0)

        if self.phase == "attach":
            self.phase_steps += 1
            if self.phase_steps >= self.attach_steps:
                self.phase = "drag"
                self.phase_steps = 0
            return make_action(0.0, 0.0, darm=self.darm, vacuum=1.0)

        action = self._predict(state)
        if self.phase == "drag" and float(action[2]) >= self.stop_threshold:
            self.phase = "release"
            self.phase_steps = 1
            if self.release_steps <= 1:
                self.finished = True
            return make_action(0.0, 0.0, darm=self.darm, vacuum=0.0)

        robot = np.asarray(robot_xy(state), dtype=np.float32)
        if self.phase == "approach":
            contact = np.asarray(
                obstruction_contact_xy(
                    state,
                    suction_overlap=self.suction_overlap,
                ),
                dtype=np.float32,
            )
            delta = contact - robot
            at_contact = (
                abs(float(delta[0])) <= self.align_eps
                and abs(float(delta[1])) <= self.contact_eps
            )
            if at_contact:
                self.phase = "attach"
                self.phase_steps = 1
                return make_action(0.0, 0.0, darm=self.darm, vacuum=1.0)
            if float(np.linalg.norm(delta)) <= self.contact_servo_radius:
                dx, dy = _bounded_delta(delta, self.speed)
                return make_action(
                    float(dx),
                    float(dy),
                    darm=self.darm,
                    vacuum=0.0,
                )

        dx, dy = self.speed * _unit_disk_action(action[:2])
        vacuum = 1.0 if self.phase == "drag" else 0.0
        return make_action(
            float(dx),
            float(dy),
            darm=self.darm,
            vacuum=vacuum,
        )


def load_clear_obstruction_controller(
    policy_path: str | Path,
    cfg: dict[str, Any],
    algorithm: str = "sac",
    vacuum_control: str | None = None,
) -> ClearObstructionNeuralController:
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

    clear_cfg = cfg.get("skills", {}).get("clear_obstruction", {})
    model = algorithm_class.load(str(policy_path))
    action_shape = model.action_space.shape
    if action_shape == (3,):
        inferred_vacuum_control = "hybrid"
    elif action_shape == (4,):
        inferred_vacuum_control = "neural"
    else:
        raise ValueError(
            "ClearObstruction policy must have a 3D hybrid action or a "
            f"4D neural-vacuum action, got {action_shape}"
        )
    if (
        vacuum_control is not None
        and vacuum_control != inferred_vacuum_control
    ):
        raise ValueError(
            f"Policy action space implies vacuum_control="
            f"{inferred_vacuum_control!r}, but {vacuum_control!r} was requested"
        )
    return ClearObstructionNeuralController(
        model=model,
        vacuum_control=inferred_vacuum_control,
        speed=float(clear_cfg.get("speed", 0.03)),
        contact_servo_radius=float(
            clear_cfg.get("neural_contact_servo_radius", 0.08)
        ),
        align_eps=float(clear_cfg.get("align_eps", 0.02)),
        contact_eps=float(clear_cfg.get("contact_eps", 0.003)),
        suction_overlap=float(clear_cfg.get("suction_overlap", 0.003)),
        attach_steps=int(clear_cfg.get("attach_steps", 5)),
        release_steps=int(clear_cfg.get("release_steps", 5)),
        stop_threshold=float(clear_cfg.get("neural_stop_threshold", 0.5)),
        vacuum_threshold=float(
            clear_cfg.get("neural_vacuum_threshold", 0.0)
        ),
        darm=float(clear_cfg.get("darm", 0.0)),
    )


class ClearObstructionEnv(gym.Env[np.ndarray, np.ndarray]):
    """Train clearing with either local skill reward or suffix task reward."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        seed_start: int,
        seed_count: int,
        vacuum_control: str = "hybrid",
        reward_mode: str = "suffix_task",
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if obstruction_count_from_config(cfg) != 1:
            raise ValueError(
                "ClearObstructionEnv currently supports exactly one obstruction"
            )
        self.cfg = cfg
        if vacuum_control not in VACUUM_CONTROL_MODES:
            raise ValueError(f"Unknown vacuum control mode: {vacuum_control}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"Unknown reward mode: {reward_mode}")
        self.vacuum_control = vacuum_control
        self.reward_mode = reward_mode
        self.base_env = KinderEnv(cfg["env_id"], render_mode=render_mode)
        self.seed_start = seed_start
        self.seed_count = seed_count

        clear_cfg = cfg.get("skills", {}).get("clear_obstruction", {})
        train_cfg = cfg.get("training", {}).get("clear_obstruction", {})
        self.speed = float(clear_cfg.get("speed", 0.03))
        self.contact_servo_radius = float(
            clear_cfg.get("neural_contact_servo_radius", 0.08)
        )
        self.align_eps = float(clear_cfg.get("align_eps", 0.02))
        self.contact_eps = float(clear_cfg.get("contact_eps", 0.003))
        self.suction_overlap = float(clear_cfg.get("suction_overlap", 0.003))
        self.attach_steps = int(clear_cfg.get("attach_steps", 5))
        self.release_steps = int(clear_cfg.get("release_steps", 5))
        self.stop_threshold = float(
            clear_cfg.get("neural_stop_threshold", 0.5)
        )
        self.vacuum_threshold = float(
            clear_cfg.get("neural_vacuum_threshold", 0.0)
        )
        self.darm = float(clear_cfg.get("darm", 0.0))
        self.max_steps = int(clear_cfg.get("max_steps", 150))
        self.success_reward = float(train_cfg.get("success_reward", 1.0))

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
            shape=(4 if self.vacuum_control == "neural" else 3,),
            dtype=np.float32,
        )
        self._obs: np.ndarray | None = None
        self._phase = "approach"
        self._phase_steps = 0
        self._steps = 0
        self._episode_seed = seed_start
        self._vacuum_ever_on = False

    def _local_success(self, state: Any) -> bool:
        pred_cfg = self.cfg.get("predicates", {})
        return (
            obstruction_clear(
                state,
                margin=pred_cfg.get("corridor_margin", 0.10),
                index=0,
            )
            and vacuum_is_off(state)
        )

    def _features(self, state: Any) -> np.ndarray:
        if self.vacuum_control == "neural":
            phase = "drag" if self._vacuum_ever_on else "approach"
        else:
            phase = "drag" if self._phase == "drag" else "approach"
        return clear_obstruction_features(
            state,
            phase=phase,
            suction_overlap=self.suction_overlap,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        episode_seed = int(
            self.np_random.integers(
                self.seed_start,
                self.seed_start + self.seed_count,
            )
        )
        self._obs, _info = self.base_env.reset(seed=episode_seed)
        self._phase = "approach"
        self._phase_steps = 0
        self._steps = 0
        self._episode_seed = episode_seed
        self._vacuum_ever_on = False
        state = self.base_env.devectorize(self._obs)
        return self._features(state), {
            "seed": episode_seed,
            "vacuum_control": self.vacuum_control,
            "reward_mode": self.reward_mode,
        }

    def _finish_episode(
        self,
        *,
        release_vacuum: bool,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._obs is not None
        env_done = False
        if release_vacuum:
            for _ in range(self.release_steps):
                result = self.base_env.step(
                    make_action(0.0, 0.0, darm=self.darm, vacuum=0.0)
                )
                self._obs = result.obs
                if result.terminated or result.truncated:
                    env_done = True
                    break

        move_trace = None
        push_trace = None
        if self.reward_mode == "suffix_task" and not env_done:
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
        if self.reward_mode == "local":
            success = self._local_success(state)
        else:
            success = target_at_goal(
                state,
                eps=self.cfg.get("predicates", {}).get(
                    "target_goal_eps",
                    0.06,
                ),
            )
        reward = self.success_reward if success else 0.0
        info = {
            "seed": self._episode_seed,
            "success": success,
            "reward_mode": self.reward_mode,
            "clear_decision_steps": self._steps,
            "vacuum_control": self.vacuum_control,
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
        return self._features(state), reward, True, False, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._obs is None:
            raise RuntimeError("reset() must be called before step()")
        action = np.asarray(action, dtype=np.float32).reshape(
            self.action_space.shape
        )
        self._steps += 1

        if self.vacuum_control == "neural":
            vacuum_on = float(action[2]) >= self.vacuum_threshold
            stop_requested = float(action[3]) >= self.stop_threshold
            if vacuum_on:
                self._vacuum_ever_on = True
            if (
                stop_requested
                and self._vacuum_ever_on
                and not vacuum_on
            ):
                result = self.base_env.step(
                    make_action(0.0, 0.0, darm=self.darm, vacuum=0.0)
                )
                self._obs = result.obs
                return self._finish_episode(release_vacuum=False)
        elif self._phase == "drag" and float(action[2]) >= self.stop_threshold:
            return self._finish_episode(release_vacuum=True)

        state = self.base_env.devectorize(self._obs)
        robot = np.asarray(robot_xy(state), dtype=np.float32)
        if self.vacuum_control == "neural":
            contact = np.asarray(
                obstruction_contact_xy(
                    state,
                    suction_overlap=self.suction_overlap,
                ),
                dtype=np.float32,
            )
            delta = contact - robot
            if float(np.linalg.norm(delta)) <= self.contact_servo_radius:
                dx, dy = _bounded_delta(delta, self.speed)
            else:
                dx, dy = self.speed * _unit_disk_action(action[:2])
            env_action = make_action(
                float(dx),
                float(dy),
                darm=self.darm,
                vacuum=float(vacuum_on),
            )
        elif self._phase == "approach":
            contact = np.asarray(
                obstruction_contact_xy(
                    state,
                    suction_overlap=self.suction_overlap,
                ),
                dtype=np.float32,
            )
            delta = contact - robot
            at_contact = (
                abs(float(delta[0])) <= self.align_eps
                and abs(float(delta[1])) <= self.contact_eps
            )
            if at_contact:
                self._phase = "attach"
                self._phase_steps = 1
                env_action = make_action(
                    0.0,
                    0.0,
                    darm=self.darm,
                    vacuum=1.0,
                )
            elif float(np.linalg.norm(delta)) <= self.contact_servo_radius:
                dx, dy = _bounded_delta(delta, self.speed)
                env_action = make_action(
                    float(dx),
                    float(dy),
                    darm=self.darm,
                    vacuum=0.0,
                )
            else:
                dx, dy = self.speed * _unit_disk_action(action[:2])
                env_action = make_action(
                    float(dx),
                    float(dy),
                    darm=self.darm,
                    vacuum=0.0,
                )
        elif self._phase == "attach":
            self._phase_steps += 1
            if self._phase_steps >= self.attach_steps:
                self._phase = "drag"
                self._phase_steps = 0
            env_action = make_action(
                0.0,
                0.0,
                darm=self.darm,
                vacuum=1.0,
            )
        else:
            dx, dy = self.speed * _unit_disk_action(action[:2])
            env_action = make_action(
                float(dx),
                float(dy),
                darm=self.darm,
                vacuum=1.0,
            )

        result = self.base_env.step(env_action)
        self._obs = result.obs
        next_state = self.base_env.devectorize(self._obs)
        if self.reward_mode == "local":
            success = self._local_success(next_state)
        else:
            success = target_at_goal(
                next_state,
                eps=self.cfg.get("predicates", {}).get(
                    "target_goal_eps",
                    0.06,
                ),
            )
        env_terminated = bool(result.terminated)
        env_truncated = bool(result.truncated)
        terminated = bool(success or env_terminated)
        truncated = bool(env_truncated or (not terminated and self._steps >= self.max_steps))
        reward = self.success_reward if success else 0.0
        info = {
            "seed": self._episode_seed,
            "success": success,
            "phase": self._phase,
            "reward_mode": self.reward_mode,
            "vacuum_control": self.vacuum_control,
            "vacuum_ever_on": self._vacuum_ever_on,
        }
        return self._features(next_state), reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()
