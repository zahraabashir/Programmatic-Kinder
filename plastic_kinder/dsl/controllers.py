from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

ActionFn = Callable[[np.ndarray, Any], np.ndarray]


@dataclass
class ScriptedController:
    """Wrap a Python function as a DSL controller."""

    action_fn: ActionFn
    name: str = "scripted_controller"

    def reset(self) -> None:
        return None

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        return self.action_fn(obs, state)
