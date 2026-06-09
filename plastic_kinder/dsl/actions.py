from __future__ import annotations

from typing import Any

import numpy as np


ACTION_DIM = 5


def normalize_xy(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros(2, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def make_action(
    dx: float,
    dy: float,
    dtheta: float = 0.0,
    darm: float = 0.0,
    vacuum: float = 1.0,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Create a KinDER Obstruction2D-style 5D action.

    Expected layout: [dx, dy, dtheta, darm, vacuum].
    """
    return np.asarray([dx, dy, dtheta, darm, vacuum], dtype=dtype)


def move_towards_action(
    current_xy: tuple[float, float],
    target_xy: tuple[float, float],
    speed: float,
    vacuum: float = 1.0,
) -> np.ndarray:
    current = np.asarray(current_xy, dtype=np.float32)
    target = np.asarray(target_xy, dtype=np.float32)
    direction = normalize_xy(target - current)
    return make_action(float(speed * direction[0]), float(speed * direction[1]), vacuum=vacuum)


def directional_action(direction_xy: np.ndarray, speed: float, vacuum: float = 1.0) -> np.ndarray:
    direction = normalize_xy(np.asarray(direction_xy, dtype=np.float32))
    return make_action(float(speed * direction[0]), float(speed * direction[1]), vacuum=vacuum)


def clip_action(action: np.ndarray, action_space: Any) -> np.ndarray:
    """Clip and cast an action to match a Box-like action space."""
    if not hasattr(action_space, "shape"):
        raise TypeError(f"Unsupported action space: {action_space}")

    action = np.asarray(action, dtype=getattr(action_space, "dtype", np.float32))
    if action.shape != action_space.shape:
        raise ValueError(f"Action shape {action.shape} != expected {action_space.shape}")

    if hasattr(action_space, "low") and hasattr(action_space, "high"):
        action = np.clip(action, action_space.low, action_space.high)
    return action.astype(getattr(action_space, "dtype", np.float32), copy=False)
