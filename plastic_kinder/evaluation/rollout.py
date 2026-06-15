from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from plastic_kinder.dsl.core import ProgramTrace, Seq
from plastic_kinder.envs.kinder_env import KinderEnv


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    status: str
    total_steps: int
    total_env_reward: float
    trace: ProgramTrace


def run_episode(
    env: KinderEnv,
    program: Seq,
    *,
    seed: int,
    record_steps: bool = False,
) -> EpisodeResult:
    obs, _info = env.reset(seed=seed)
    _final_obs, trace = program.run(env, obs, record_steps=record_steps)
    return EpisodeResult(
        seed=seed,
        success=trace.success,
        status=trace.status,
        total_steps=trace.total_steps,
        total_env_reward=trace.total_env_reward,
        trace=trace,
    )


def evaluate_program(
    env_id: str,
    program: Seq,
    seeds: list[int],
    *,
    render_mode: str | None = None,
    record_steps: bool = False,
) -> dict[str, Any]:
    env = KinderEnv(env_id, render_mode=render_mode)
    results: list[EpisodeResult] = []
    try:
        for seed in seeds:
            results.append(run_episode(env, program, seed=seed, record_steps=record_steps))
    finally:
        env.close()

    success_rate = sum(r.success for r in results) / max(len(results), 1)
    avg_steps = sum(r.total_steps for r in results) / max(len(results), 1)
    return {
        "env_id": env_id,
        "num_episodes": len(results),
        "success_rate": success_rate,
        "avg_steps": avg_steps,
        "results": [
            {
                "seed": r.seed,
                "success": r.success,
                "status": r.status,
                "total_steps": r.total_steps,
                "total_env_reward": r.total_env_reward,
                "trace": r.trace.summary(),
            }
            for r in results
        ],
    }
