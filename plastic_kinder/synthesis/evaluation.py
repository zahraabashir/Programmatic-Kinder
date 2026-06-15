from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

import numpy as np

from plastic_kinder.dsl.actions import clip_action
from plastic_kinder.dsl.predicates import target_at_goal
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.synthesis.code_policies import (
    GeneratedPolicy,
    PolicyApi,
    PolicyValidationError,
    compile_candidate,
)


def make_seeds(
    cfg: dict[str, Any],
    split: str,
    num_episodes: int,
) -> list[int]:
    seed_cfg = cfg.get("seeds", {})
    start = int(seed_cfg.get(f"{split}_start", 0))
    return list(range(start, start + num_episodes))


def _point(values: tuple[float, float]) -> list[float]:
    return [float(values[0]), float(values[1])]


def state_snapshot(
    api: PolicyApi,
    num_obstructions: int,
) -> dict[str, Any]:
    return {
        "robot_xy": _point(api.robot_xy()),
        "vacuum": float(api.vacuum()),
        "target_center": _point(api.target_center()),
        "goal_center": _point(api.goal_center()),
        "obstruction_centers": [
            _point(api.obstruction_center(index))
            for index in range(num_obstructions)
        ],
    }


def _distance(a: list[float], b: list[float]) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def evaluate_candidate(
    *,
    cfg: dict[str, Any],
    candidate: dict[str, Any],
    skill_fns: dict[str, Any],
    seeds: list[int],
    max_steps: int,
) -> dict[str, Any]:
    env = KinderEnv(cfg["env_id"])
    policy = GeneratedPolicy(candidate["program"], skill_fns)
    num_obstructions = int(cfg.get("task", {}).get("num_obstructions", 1))
    target_goal_eps = float(
        cfg.get("predicates", {}).get("target_goal_eps", 0.06)
    )
    episodes = []
    try:
        for seed in seeds:
            obs, _info = env.reset(seed=seed)
            policy.reset()
            initial_state = env.devectorize(obs)
            initial_api = PolicyApi(initial_state)
            initial_snapshot = state_snapshot(initial_api, num_obstructions)
            initially_solved = target_at_goal(
                initial_state,
                eps=target_goal_eps,
            )

            status = "timeout"
            success = initially_solved
            error = None
            steps = 0
            skill_counts: Counter[str] = Counter()
            skill_transitions: list[dict[str, Any]] = []
            last_skill = "<unset>"
            longest_skill = "<unset>"
            longest_skill_steps = 0
            current_skill_steps = 0
            stalled_command_steps = 0
            max_stalled_command_steps = 0
            current_stalled_steps = 0
            vacuum_on_steps = 0

            if initially_solved:
                status = "success"
            else:
                for steps in range(1, max_steps + 1):
                    state = env.devectorize(obs)
                    before_skill = policy.current_skill
                    before_internal_phase = str(
                        policy.memory.get("phase", "<unset>")
                    )
                    robot_before = PolicyApi(state).robot_xy()
                    try:
                        action = clip_action(
                            policy.act(state),
                            env.action_space,
                        )
                    except Exception as exc:
                        status = "policy_error"
                        error = f"{type(exc).__name__}: {exc}"
                        break

                    executed_skill = policy.last_executed_skill
                    after_skill = policy.current_skill
                    after_internal_phase = str(
                        policy.memory.get("phase", "<unset>")
                    )
                    skill_counts[executed_skill] += 1
                    if executed_skill == last_skill:
                        current_skill_steps += 1
                    else:
                        current_skill_steps = 1
                    if current_skill_steps > longest_skill_steps:
                        longest_skill = executed_skill
                        longest_skill_steps = current_skill_steps
                    if before_skill != after_skill:
                        skill_transitions.append(
                            {
                                "step": steps,
                                "from": before_skill,
                                "to": after_skill,
                                "completed_internal_phase": (
                                    before_internal_phase
                                ),
                                "next_internal_phase": after_internal_phase,
                            }
                        )
                    last_skill = executed_skill
                    if float(action[4]) > 0.5:
                        vacuum_on_steps += 1

                    commanded_xy = float(np.linalg.norm(action[:2]))
                    result = env.step(action)
                    obs = result.obs
                    next_state = env.devectorize(obs)
                    robot_after = PolicyApi(next_state).robot_xy()
                    actual_xy = float(
                        np.linalg.norm(
                            np.asarray(robot_after)
                            - np.asarray(robot_before)
                        )
                    )
                    if commanded_xy > 1e-4 and actual_xy < 1e-4:
                        stalled_command_steps += 1
                        current_stalled_steps += 1
                        max_stalled_command_steps = max(
                            max_stalled_command_steps,
                            current_stalled_steps,
                        )
                    else:
                        current_stalled_steps = 0

                    success = target_at_goal(
                        next_state,
                        eps=target_goal_eps,
                    )
                    if success:
                        status = "success"
                        break
                    if result.terminated or result.truncated:
                        status = "environment_done"
                        break

            final_state = env.devectorize(obs)
            final_snapshot = state_snapshot(
                PolicyApi(final_state),
                num_obstructions,
            )
            target_displacement = _distance(
                initial_snapshot["target_center"],
                final_snapshot["target_center"],
            )
            obstruction_displacements = [
                _distance(initial, final)
                for initial, final in zip(
                    initial_snapshot["obstruction_centers"],
                    final_snapshot["obstruction_centers"],
                )
            ]
            episodes.append(
                {
                    "seed": seed,
                    "initially_solved": initially_solved,
                    "success": success,
                    "solved_from_unsolved": success and not initially_solved,
                    "status": status,
                    "steps": steps,
                    "error": error,
                    "final_skill": policy.current_skill,
                    "final_internal_phase": str(
                        policy.memory.get("phase", "<unset>")
                    ),
                    "skill_counts": dict(skill_counts),
                    "skill_transitions": skill_transitions[:50],
                    "longest_skill": longest_skill,
                    "longest_skill_steps": longest_skill_steps,
                    "stalled_command_steps": stalled_command_steps,
                    "max_consecutive_stalled_command_steps": (
                        max_stalled_command_steps
                    ),
                    "vacuum_on_steps": vacuum_on_steps,
                    "target_displacement": target_displacement,
                    "obstruction_displacements": obstruction_displacements,
                    "initial_state": initial_snapshot,
                    "final_state": final_snapshot,
                }
            )
    finally:
        env.close()

    successes = sum(episode["success"] for episode in episodes)
    initially_unsolved = [
        episode for episode in episodes if not episode["initially_solved"]
    ]
    solved_from_unsolved = sum(
        episode["solved_from_unsolved"] for episode in episodes
    )
    failed = [
        episode
        for episode in initially_unsolved
        if not episode["success"]
    ]
    failure_skills = Counter(
        episode["final_skill"] for episode in failed
    )
    longest_failure_skills = Counter(
        episode["longest_skill"] for episode in failed
    )
    return {
        "successes": successes,
        "num_episodes": len(episodes),
        "success_rate": successes / max(len(episodes), 1),
        "initially_solved": len(episodes) - len(initially_unsolved),
        "initially_unsolved": len(initially_unsolved),
        "solved_from_unsolved": solved_from_unsolved,
        "effective_success_rate": (
            solved_from_unsolved / max(len(initially_unsolved), 1)
        ),
        "avg_steps": (
            sum(episode["steps"] for episode in episodes)
            / max(len(episodes), 1)
        ),
        "failure_skill_counts": dict(failure_skills),
        "longest_failure_skill_counts": dict(longest_failure_skills),
        "episodes_with_stalled_commands": sum(
            episode["stalled_command_steps"] > 0 for episode in failed
        ),
        "episodes": episodes,
    }


def candidate_rank_key(result: dict[str, Any]) -> tuple[Any, ...]:
    return (
        not result["valid"],
        -result.get("effective_success_rate", -1.0),
        -result.get("success_rate", -1.0),
        result.get("avg_steps", float("inf")),
        result["name"],
    )


def evaluate_candidates(
    *,
    cfg: dict[str, Any],
    proposal: dict[str, Any],
    seeds: list[int],
    max_steps: int,
) -> list[dict[str, Any]]:
    results = []
    seen_sources: set[str] = set()
    for candidate in proposal["candidates"]:
        canonical_candidate = json.dumps(
            {
                "program": candidate["program"],
                "skills": [
                    {
                        "name": skill["name"],
                        "source": skill["source"],
                    }
                    for skill in candidate["skills"]
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        source_hash = hashlib.sha256(
            canonical_candidate.encode("utf-8")
        ).hexdigest()[:16]
        if source_hash in seen_sources:
            continue
        seen_sources.add(source_hash)
        try:
            skill_fns = compile_candidate(candidate)
        except PolicyValidationError as exc:
            results.append(
                {
                    **candidate,
                    "source_hash": source_hash,
                    "valid": False,
                    "validation_error": str(exc),
                }
            )
            continue

        evaluation = evaluate_candidate(
            cfg=cfg,
            candidate=candidate,
            skill_fns=skill_fns,
            seeds=seeds,
            max_steps=max_steps,
        )
        results.append(
            {
                **candidate,
                "source_hash": source_hash,
                "valid": True,
                **evaluation,
            }
        )

    results.sort(key=candidate_rank_key)
    return results


def failure_summary(
    result: dict[str, Any],
    *,
    max_examples: int = 3,
) -> dict[str, Any]:
    if not result.get("valid"):
        return {
            "valid": False,
            "validation_error": result.get("validation_error"),
        }
    failed = [
        episode
        for episode in result["episodes"]
        if not episode["success"] and not episode["initially_solved"]
    ]
    failed.sort(
        key=lambda episode: (
            -episode["longest_skill_steps"],
            -episode["stalled_command_steps"],
            episode["seed"],
        )
    )
    examples = []
    for episode in failed[:max_examples]:
        examples.append(
            {
                "seed": episode["seed"],
                "status": episode["status"],
                "steps": episode["steps"],
                "final_skill": episode["final_skill"],
                "final_internal_phase": episode["final_internal_phase"],
                "longest_skill": episode["longest_skill"],
                "longest_skill_steps": episode["longest_skill_steps"],
                "stalled_command_steps": episode["stalled_command_steps"],
                "max_consecutive_stalled_command_steps": (
                    episode["max_consecutive_stalled_command_steps"]
                ),
                "vacuum_on_steps": episode["vacuum_on_steps"],
                "target_displacement": episode["target_displacement"],
                "obstruction_displacements": (
                    episode["obstruction_displacements"]
                ),
                "skill_transitions": episode["skill_transitions"],
                "initial_state": episode["initial_state"],
                "final_state": episode["final_state"],
                "error": episode["error"],
            }
        )
    return {
        "valid": True,
        "success_rate": result["success_rate"],
        "effective_success_rate": result["effective_success_rate"],
        "initially_solved": result["initially_solved"],
        "initially_unsolved": result["initially_unsolved"],
        "solved_from_unsolved": result["solved_from_unsolved"],
        "failure_skill_counts": result["failure_skill_counts"],
        "longest_failure_skill_counts": (
            result["longest_failure_skill_counts"]
        ),
        "episodes_with_stalled_commands": (
            result["episodes_with_stalled_commands"]
        ),
        "representative_failures": examples,
    }
