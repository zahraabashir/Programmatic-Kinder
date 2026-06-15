from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from plastic_kinder.dsl.actions import clip_action


Predicate = Callable[[Any], bool]


class Controller(Protocol):
    """Something that maps the current observation/state to one env action."""

    def reset(self) -> None:
        ...

    def act(self, obs: np.ndarray, state: Any) -> np.ndarray:
        ...


@dataclass
class StepRecord:
    skill_name: str
    local_step: int
    action: list[float]
    env_reward: float
    success_after_step: bool
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillTrace:
    name: str
    status: str
    steps: int
    total_env_reward: float
    precondition_ok: bool
    success: bool
    records: list[StepRecord] = field(default_factory=list)


@dataclass
class ProgramTrace:
    status: str
    success: bool
    total_steps: int
    total_env_reward: float
    skill_traces: list[SkillTrace] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "success": self.success,
            "total_steps": self.total_steps,
            "total_env_reward": self.total_env_reward,
            "skills": [
                {
                    "name": trace.name,
                    "status": trace.status,
                    "success": trace.success,
                    "steps": trace.steps,
                    "precondition_ok": trace.precondition_ok,
                    "total_env_reward": trace.total_env_reward,
                }
                for trace in self.skill_traces
            ],
        }


@dataclass
class SkillBlock:
    """A temporally extended DSL leaf.

    The leaf can be scripted or neural. The interpreter does not care; it only
    requires a controller, a symbolic success predicate, and a max horizon.
    """

    name: str
    controller: Controller
    success_predicate: Predicate
    max_steps: int
    initial_success_predicate: Predicate | None = None
    precondition: Predicate | None = None
    failure_predicate: Predicate | None = None
    stop_on_env_done: bool = True

    def run(
        self,
        env: Any,
        obs: np.ndarray,
        *,
        record_steps: bool = False,
    ) -> tuple[np.ndarray, SkillTrace]:
        state = env.devectorize(obs)
        precondition_ok = self.precondition(state) if self.precondition is not None else True
        if not precondition_ok:
            return obs, SkillTrace(
                name=self.name,
                status="precondition_failed",
                steps=0,
                total_env_reward=0.0,
                precondition_ok=False,
                success=False,
            )

        initial_success_predicate = (
            self.initial_success_predicate or self.success_predicate
        )
        if initial_success_predicate(state):
            return obs, SkillTrace(
                name=self.name,
                status="success_already_true",
                steps=0,
                total_env_reward=0.0,
                precondition_ok=True,
                success=True,
            )

        self.controller.reset()
        records: list[StepRecord] = []
        total_reward = 0.0

        for local_step in range(1, self.max_steps + 1):
            state = env.devectorize(obs)
            raw_action = self.controller.act(obs, state)
            action = clip_action(raw_action, env.action_space)
            step_result = env.step(action)
            obs = step_result.obs
            total_reward += step_result.reward

            next_state = env.devectorize(obs)
            success = self.success_predicate(next_state)
            failed = self.failure_predicate(next_state) if self.failure_predicate is not None else False

            if record_steps:
                records.append(
                    StepRecord(
                        skill_name=self.name,
                        local_step=local_step,
                        action=action.astype(float).tolist(),
                        env_reward=step_result.reward,
                        success_after_step=success,
                        terminated=step_result.terminated,
                        truncated=step_result.truncated,
                        info=step_result.info,
                    )
                )

            if success:
                return obs, SkillTrace(
                    name=self.name,
                    status="success",
                    steps=local_step,
                    total_env_reward=total_reward,
                    precondition_ok=True,
                    success=True,
                    records=records,
                )

            if failed:
                return obs, SkillTrace(
                    name=self.name,
                    status="failure_predicate_true",
                    steps=local_step,
                    total_env_reward=total_reward,
                    precondition_ok=True,
                    success=False,
                    records=records,
                )

            if self.stop_on_env_done and (step_result.terminated or step_result.truncated):
                return obs, SkillTrace(
                    name=self.name,
                    status="env_done_before_skill_success",
                    steps=local_step,
                    total_env_reward=total_reward,
                    precondition_ok=True,
                    success=False,
                    records=records,
                )

        return obs, SkillTrace(
            name=self.name,
            status="timeout",
            steps=self.max_steps,
            total_env_reward=total_reward,
            precondition_ok=True,
            success=False,
            records=records,
        )


@dataclass
class Seq:
    """Sequential symbolic composition."""

    blocks: list[SkillBlock]
    name: str = "Seq"

    def run(
        self,
        env: Any,
        obs: np.ndarray,
        *,
        record_steps: bool = False,
    ) -> tuple[np.ndarray, ProgramTrace]:
        skill_traces: list[SkillTrace] = []
        total_steps = 0
        total_reward = 0.0

        for block in self.blocks:
            obs, trace = block.run(env, obs, record_steps=record_steps)
            skill_traces.append(trace)
            total_steps += trace.steps
            total_reward += trace.total_env_reward

            if not trace.success:
                return obs, ProgramTrace(
                    status=f"failed_at:{block.name}:{trace.status}",
                    success=False,
                    total_steps=total_steps,
                    total_env_reward=total_reward,
                    skill_traces=skill_traces,
                )

        return obs, ProgramTrace(
            status="success",
            success=True,
            total_steps=total_steps,
            total_env_reward=total_reward,
            skill_traces=skill_traces,
        )
