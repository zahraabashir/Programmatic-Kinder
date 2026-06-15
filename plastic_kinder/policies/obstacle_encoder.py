from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from plastic_kinder.envs.state_utils import (
    get_objects_by_type,
    object_bounds,
    robot_vacuum,
    robot_xy,
    target_block_center_xy,
    target_surface_center_xy,
)


GLOBAL_FEATURE_DIM = 9
OBSTACLE_FEATURE_DIM = 4


def get_obstructions(state: Any) -> list[Any]:
    obstructions = get_objects_by_type(state, "obstruction")
    if not obstructions:
        obstructions = get_objects_by_type(state, "rectangle")
    return obstructions


def variable_obstacle_observation(
    state: Any,
    *,
    contact_xy: tuple[float, float],
    max_obstructions: int,
) -> dict[str, np.ndarray]:
    """Encode global state plus a padded, unordered collection of obstacles."""
    robot_x, robot_y = robot_xy(state)
    target_x, target_y = target_block_center_xy(state)
    goal_x, goal_y = target_surface_center_xy(state)
    contact_x, contact_y = contact_xy

    global_features = np.asarray(
        [
            contact_x - robot_x,
            contact_y - robot_y,
            robot_x,
            robot_y,
            target_x,
            target_y,
            goal_x - target_x,
            goal_y - target_y,
            robot_vacuum(state),
        ],
        dtype=np.float32,
    )

    obstructions = get_obstructions(state)
    if len(obstructions) > max_obstructions:
        raise ValueError(
            f"State has {len(obstructions)} obstructions, but the policy supports "
            f"at most {max_obstructions}"
        )

    obstacle_features = np.zeros(
        (max_obstructions, OBSTACLE_FEATURE_DIM),
        dtype=np.float32,
    )
    obstacle_mask = np.zeros((max_obstructions,), dtype=np.float32)
    for index, obstruction in enumerate(obstructions):
        left, right, bottom, top = object_bounds(state, obstruction)
        obstacle_features[index] = np.asarray(
            [
                left - robot_x,
                right - robot_x,
                bottom - robot_y,
                top - robot_y,
            ],
            dtype=np.float32,
        )
        obstacle_mask[index] = 1.0

    return {
        "global": global_features,
        "obstacles": obstacle_features,
        "obstacle_mask": obstacle_mask,
    }


def variable_obstacle_space(max_obstructions: int) -> gym.spaces.Dict:
    return gym.spaces.Dict(
        {
            "global": gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(GLOBAL_FEATURE_DIM,),
                dtype=np.float32,
            ),
            "obstacles": gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(max_obstructions, OBSTACLE_FEATURE_DIM),
                dtype=np.float32,
            ),
            "obstacle_mask": gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(max_obstructions,),
                dtype=np.float32,
            ),
        }
    )


class PermutationInvariantObstacleExtractor(BaseFeaturesExtractor):
    """Shared obstacle MLP followed by masked max pooling."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        global_embedding_dim: int = 32,
        obstacle_embedding_dim: int = 32,
    ) -> None:
        features_dim = global_embedding_dim + obstacle_embedding_dim
        super().__init__(observation_space, features_dim=features_dim)

        global_dim = int(observation_space["global"].shape[0])
        obstacle_dim = int(observation_space["obstacles"].shape[-1])
        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, global_embedding_dim),
            nn.ReLU(),
        )
        self.obstacle_encoder = nn.Sequential(
            nn.Linear(obstacle_dim, obstacle_embedding_dim),
            nn.ReLU(),
            nn.Linear(obstacle_embedding_dim, obstacle_embedding_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        observations: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        global_embedding = self.global_encoder(observations["global"])
        obstacle_embeddings = self.obstacle_encoder(observations["obstacles"])

        mask = observations["obstacle_mask"].unsqueeze(-1) > 0.5
        masked_embeddings = obstacle_embeddings.masked_fill(~mask, -torch.inf)
        obstacle_summary = masked_embeddings.max(dim=1).values

        no_obstacles = ~mask.any(dim=1).squeeze(-1)
        if no_obstacles.any():
            obstacle_summary = obstacle_summary.clone()
            obstacle_summary[no_obstacles] = 0.0

        return torch.cat([global_embedding, obstacle_summary], dim=1)
