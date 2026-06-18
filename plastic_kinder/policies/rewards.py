from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


REWARD_MODES = {"task_only", "local_only", "local_plus_task"}


@dataclass(frozen=True)
class TerminalRewardResult:
    total: float
    local: float
    task: float
    local_success: bool
    task_success: bool

    def info(self) -> dict[str, Any]:
        return {
            "local_success": self.local_success,
            "task_success": self.task_success,
            "local_reward": self.local,
            "task_reward": self.task,
            "reward": self.total,
        }


@dataclass(frozen=True)
class TerminalRewardConfig:
    """Compose skill-local and downstream task terminal rewards."""

    mode: str = "task_only"
    local_success_reward: float = 0.0
    task_success_reward: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in REWARD_MODES:
            raise ValueError(
                f"Unknown reward mode {self.mode!r}; expected one of "
                f"{sorted(REWARD_MODES)}"
            )
        if self.local_success_reward < 0.0:
            raise ValueError("local_success_reward cannot be negative")
        if self.task_success_reward < 0.0:
            raise ValueError("task_success_reward cannot be negative")

    @classmethod
    def from_mapping(
        cls,
        config: Mapping[str, Any],
    ) -> TerminalRewardConfig:
        return cls(
            mode=str(config.get("reward_mode", "task_only")),
            local_success_reward=float(
                config.get("local_success_reward", 0.0)
            ),
            task_success_reward=float(
                config.get(
                    "task_success_reward",
                    config.get("success_reward", 1.0),
                )
            ),
        )

    def evaluate(
        self,
        *,
        local_success: bool,
        task_success: bool,
    ) -> TerminalRewardResult:
        include_local = self.mode in {"local_only", "local_plus_task"}
        include_task = self.mode in {"task_only", "local_plus_task"}
        local_reward = (
            self.local_success_reward
            if include_local and local_success
            else 0.0
        )
        task_reward = (
            self.task_success_reward
            if include_task and task_success
            else 0.0
        )
        return TerminalRewardResult(
            total=local_reward + task_reward,
            local=local_reward,
            task=task_reward,
            local_success=local_success,
            task_success=task_success,
        )
