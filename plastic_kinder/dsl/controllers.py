from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass
class NeuralController:
    """Minimal adapter for a learned policy.

    The policy can be a PyTorch module or any callable. For now, keep it simple:
    it receives obs and returns either a 2D [dx, dy] action or a full 5D action.
    If it returns 2D, this adapter expands it to [dx, dy, 0, 0, vacuum].
    """

    policy: Callable[[np.ndarray], Any]
    name: str = "neural_controller"
    output_mode: str = "xy"  # "xy" or "full5d"
    fixed_dtheta: float = 0.0
    fixed_darm: float = 0.0
    fixed_vacuum: float = 1.0
    _needs_torch_no_grad: bool = field(default=True, repr=False)

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        del state
        out: Any
        try:
            import torch

            if self._needs_torch_no_grad:
                with torch.no_grad():
                    out = self.policy(obs)
            else:
                out = self.policy(obs)
            if isinstance(out, torch.Tensor):
                out = out.detach().cpu().numpy()
        except ImportError:
            out = self.policy(obs)

        arr = np.asarray(out, dtype=np.float32).reshape(-1)

        if self.output_mode == "xy":
            if arr.shape[0] != 2:
                raise ValueError(f"Expected 2D neural action, got shape {arr.shape}")
            return np.asarray(
                [arr[0], arr[1], self.fixed_dtheta, self.fixed_darm, self.fixed_vacuum],
                dtype=np.float32,
            )

        if self.output_mode == "full5d":
            if arr.shape[0] != 5:
                raise ValueError(f"Expected 5D neural action, got shape {arr.shape}")
            return arr.astype(np.float32, copy=False)

        raise ValueError(f"Unknown output_mode: {self.output_mode}")
