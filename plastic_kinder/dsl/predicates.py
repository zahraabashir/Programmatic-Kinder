from __future__ import annotations

from typing import Any

import numpy as np

from plastic_kinder.envs.state_utils import (
    obstruction_bounds,
    obstruction_center_xy,
    obstruction_xy,
    robot_downward_tool_offset,
    robot_vacuum,
    robot_xy,
    target_block_bounds,
    target_block_center_xy,
    target_block_top_y,
    target_block_xy,
    target_surface_bounds,
    target_surface_center_xy,
    target_surface_xy,
)


def euclidean_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def target_at_goal(state: Any, eps: float = 0.06) -> bool:
    block_left, block_right, block_bottom, _block_top = target_block_bounds(state)
    goal_left, goal_right, _goal_bottom, goal_top = target_surface_bounds(state)
    return (
        block_left >= goal_left - eps
        and block_right <= goal_right + eps
        and abs(block_bottom - goal_top) <= eps
    )


def robot_near_target(state: Any, eps: float = 0.08) -> bool:
    return euclidean_distance(robot_xy(state), target_block_xy(state)) <= eps


def push_pose_xy(state: Any, offset: float = 0.10) -> tuple[float, float]:
    """Point behind the target, opposite the target->goal direction."""
    target = np.asarray(target_block_xy(state), dtype=np.float32)
    goal = np.asarray(target_surface_xy(state), dtype=np.float32)
    direction = goal - target
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        return float(target[0]), float(target[1])
    unit = direction / norm
    pose = target - offset * unit
    return float(pose[0]), float(pose[1])


def robot_in_push_pose(state: Any, eps: float = 0.08, offset: float = 0.10) -> bool:
    return euclidean_distance(robot_xy(state), push_pose_xy(state, offset=offset)) <= eps


def target_ready_to_push(
    state: Any,
    align_eps: float = 0.02,
    contact_eps: float = 0.003,
    suction_overlap: float = 0.003,
) -> bool:
    robot_x, robot_y = robot_xy(state)
    target_x, _target_y = target_block_center_xy(state)
    contact_y = (
        target_block_top_y(state)
        + robot_downward_tool_offset(state)
        - suction_overlap
    )
    return (
        abs(robot_x - target_x) <= align_eps
        and abs(robot_y - contact_y) <= contact_eps
        and robot_vacuum(state) > 0.5
    )


def point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    p = np.asarray(point, dtype=np.float32)
    a = np.asarray(start, dtype=np.float32)
    b = np.asarray(end, dtype=np.float32)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    projection = a + t * ab
    return float(np.linalg.norm(p - projection))


def obstruction_between_target_and_goal(
    state: Any,
    margin: float = 0.10,
    index: int = 0,
) -> bool:
    """Check whether the obstruction center lies inside the target-goal corridor."""
    target = target_block_center_xy(state)
    goal = target_surface_center_xy(state)
    obs = obstruction_center_xy(state, index=index)
    return point_segment_distance(obs, target, goal) <= margin


def obstruction_overlaps_goal(state: Any, index: int = 0) -> bool:
    obs_left, obs_right, obs_bottom, obs_top = obstruction_bounds(
        state,
        index=index,
    )
    goal_left, goal_right, goal_bottom, goal_top = target_surface_bounds(state)
    return (
        obs_left < goal_right
        and obs_right > goal_left
        and obs_bottom < goal_top
        and obs_top > goal_bottom
    )


def obstruction_at_parking_point(
    state: Any,
    parking_x: float,
    parking_y: float,
    eps: float = 0.05,
    index: int = 0,
) -> bool:
    return euclidean_distance(
        obstruction_center_xy(state, index=index),
        (parking_x, parking_y),
    ) <= eps


def vacuum_is_off(state: Any) -> bool:
    return robot_vacuum(state) <= 0.5


def obstruction_clear(
    state: Any,
    margin: float = 0.10,
    index: int = 0,
) -> bool:
    return (
        not obstruction_between_target_and_goal(
            state,
            margin=margin,
            index=index,
        )
        and not obstruction_overlaps_goal(state, index=index)
    )


def all_obstructions_clear(
    state: Any,
    count: int,
    margin: float = 0.10,
) -> bool:
    return all(
        obstruction_clear(state, margin=margin, index=index)
        for index in range(count)
    )


def corridor_clear(state: Any, margin: float = 0.10) -> bool:
    """Backward-compatible o1 predicate."""
    return obstruction_clear(state, margin=margin, index=0)
