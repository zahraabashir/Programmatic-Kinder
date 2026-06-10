from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from plastic_kinder.dsl.actions import directional_action
from plastic_kinder.envs.state_utils import (
    obstruction_center_xy,
    obstruction_top_y,
    obstruction_xy,
    robot_downward_tool_offset,
    robot_xy,
    target_block_center_xy,
    target_block_top_y,
    target_block_xy,
    target_surface_center_xy,
    target_surface_xy,
)


@dataclass
class MoveToPushPoseController:
    """Align over the target, touch it with the suction tool, and attach."""

    speed: float = 0.04
    align_eps: float = 0.02
    contact_eps: float = 0.003
    suction_overlap: float = 0.003
    approach_clearance: float = 0.15
    attach_steps: int = 5
    darm: float = 0.0

    phase: Literal["align", "descend", "attach"] = field(
        default="align",
        init=False,
    )
    phase_steps: int = field(default=0, init=False)

    def reset(self) -> None:
        self.phase = "align"
        self.phase_steps = 0

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del obs
        robot = _as_vec(robot_xy(state))
        target_center = _as_vec(target_block_center_xy(state))
        contact_base_y = (
            target_block_top_y(state)
            + robot_downward_tool_offset(state)
            - self.suction_overlap
        )
        aligned_x = float(target_center[0])
        safe_base_y = contact_base_y + self.approach_clearance

        if self.phase == "align":
            align_pose = np.array(
                [aligned_x, max(float(robot[1]), safe_base_y)],
                dtype=np.float32,
            )
            if abs(float(robot[0] - aligned_x)) > self.align_eps:
                return _make_action(
                    align_pose - robot,
                    self.speed,
                    vacuum=0.0,
                    darm=self.darm,
                )
            self.phase = "descend"
            return _zero_action(vacuum=0.0, darm=self.darm)

        if self.phase == "descend":
            contact_pose = np.array([aligned_x, contact_base_y], dtype=np.float32)
            x_error = abs(float(robot[0] - aligned_x))
            y_error = abs(float(robot[1] - contact_base_y))
            if x_error > self.align_eps or y_error > self.contact_eps:
                return _make_action(
                    contact_pose - robot,
                    self.speed,
                    vacuum=0.0,
                    darm=self.darm,
                )
            self.phase = "attach"
            self.phase_steps = 0
            return _zero_action(vacuum=1.0, darm=self.darm)

        self.phase_steps += 1
        return _zero_action(vacuum=1.0, darm=self.darm)


@dataclass
class PushTargetToGoalController:
    """Move the already attached target horizontally toward the goal."""

    speed: float = 0.035
    vacuum: float = 1.0

    def reset(self) -> None:
        return None

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del obs
        target_x = target_block_center_xy(state)[0]
        goal_x = target_surface_center_xy(state)[0]
        return directional_action(
            np.array([goal_x - target_x, 0.0], dtype=np.float32),
            speed=self.speed,
            vacuum=self.vacuum,
        )



Phase = Literal["align", "descend", "attach", "drag", "release"]


def _as_vec(xy: tuple[float, float]) -> np.ndarray:
    return np.array(xy, dtype=np.float32)


def _norm(vec: np.ndarray) -> float:
    return float(np.linalg.norm(vec))


def _unit(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = _norm(vec)
    if n < eps:
        return np.zeros_like(vec)
    return vec / n


def _make_action(
    dxdy: np.ndarray,
    speed: float,
    vacuum: float,
    darm: float = 0.0,
) -> np.ndarray:
    distance = _norm(dxdy)
    direction = _unit(dxdy)
    step_size = min(speed, distance)

    action = np.zeros(5, dtype=np.float32)
    action[0] = step_size * direction[0]  # dx
    action[1] = step_size * direction[1]  # dy
    action[2] = 0.0                    # dtheta
    action[3] = darm                   # darm
    action[4] = vacuum                 # vacuum
    return action


def _zero_action(vacuum: float, darm: float = 0.0) -> np.ndarray:
    action = np.zeros(5, dtype=np.float32)
    action[3] = darm
    action[4] = vacuum
    return action


@dataclass
class ClearObstructionController:
    """Vacuum/grab version of ClearObstruction.

    Logic:
      1. Move to a grasp pose near/over the obstruction.
      2. Turn vacuum on for a few steps to attach.
      3. Drag the obstruction perpendicular to the target-goal corridor.
      4. Release vacuum.

    This is different from the side-pushing controller.
    """

    speed: float = 0.035
    obstruction_index: int = 0

    # Position tolerances for center alignment and vertical contact.
    align_eps: float = 0.02
    contact_eps: float = 0.015

    # Place the suction zone slightly inside the obstruction's top boundary.
    suction_overlap: float = 0.01

    # Vertical clearance used while aligning horizontally above the obstruction.
    approach_clearance: float = 0.15

    # Explicit safe parking location for the obstruction center.
    parking_x: float = 1.30
    parking_y: float = 0.60

    # Number of timesteps to keep vacuum on before dragging.
    attach_steps: int = 5

    # Number of timesteps to release vacuum at the end.
    release_steps: int = 5

    # Keep 0 while using the current arm extension to calculate contact pose.
    darm: float = 0.0

    phase: Phase = field(default="align", init=False)
    phase_steps: int = field(default=0, init=False)
    clear_dir: np.ndarray | None = field(default=None, init=False)
    clear_point: np.ndarray | None = field(default=None, init=False)

    def reset(self) -> None:
        self.phase = "align"
        self.phase_steps = 0
        self.clear_dir = None
        self.clear_point = None

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del obs

        robot = _as_vec(robot_xy(state))
        obstruction = _as_vec(
            obstruction_xy(state, index=self.obstruction_index)
        )
        obstruction_center = _as_vec(
            obstruction_center_xy(state, index=self.obstruction_index)
        )
        if self.clear_point is None:
            parking_center = np.array(
                [self.parking_x, self.parking_y],
                dtype=np.float32,
            )
            displacement = parking_center - obstruction_center
            self.clear_dir = _unit(displacement)
            self.clear_point = obstruction + displacement

        assert self.clear_dir is not None
        assert self.clear_point is not None

        contact_base_y = (
            obstruction_top_y(state, index=self.obstruction_index)
            + robot_downward_tool_offset(state)
            - self.suction_overlap
        )
        safe_base_y = contact_base_y + self.approach_clearance
        aligned_x = float(obstruction_center[0])

        if self.phase == "align":
            align_pose = np.array(
                [aligned_x, max(float(robot[1]), safe_base_y)],
                dtype=np.float32,
            )
            if abs(float(robot[0] - aligned_x)) > self.align_eps:
                return _make_action(
                    align_pose - robot,
                    self.speed,
                    vacuum=0.0,
                    darm=self.darm,
                )

            self.phase = "descend"
            return _zero_action(vacuum=0.0, darm=self.darm)

        if self.phase == "descend":
            contact_pose = np.array([aligned_x, contact_base_y], dtype=np.float32)
            x_error = abs(float(robot[0] - aligned_x))
            y_error = abs(float(robot[1] - contact_base_y))
            if x_error > self.align_eps or y_error > self.contact_eps:
                return _make_action(
                    contact_pose - robot,
                    self.speed,
                    vacuum=0.0,
                    darm=self.darm,
                )

            self.phase = "attach"
            self.phase_steps = 0
            return _zero_action(vacuum=1.0, darm=self.darm)

        if self.phase == "attach":
            self.phase_steps += 1
            if self.phase_steps < self.attach_steps:
                return _zero_action(vacuum=1.0, darm=self.darm)

            self.phase = "drag"
            self.phase_steps = 0
            return _make_action(
                self.clear_point - obstruction,
                self.speed,
                vacuum=1.0,
                darm=self.darm,
            )

        if self.phase == "drag":
            # Move the attached obstruction toward the clear point.
            # Since the obstruction is attached, command the robot in the
            # direction that moves the obstruction toward clear_point.
            if _norm(obstruction - self.clear_point) > self.contact_eps:
                return _make_action(
                    self.clear_point - obstruction,
                    self.speed,
                    vacuum=1.0,
                    darm=self.darm,
                )

            self.phase = "release"
            self.phase_steps = 0
            return _zero_action(vacuum=0.0, darm=self.darm)

        if self.phase == "release":
            self.phase_steps += 1
            return _zero_action(vacuum=0.0, darm=self.darm)

        raise RuntimeError(f"Unknown phase: {self.phase}")
