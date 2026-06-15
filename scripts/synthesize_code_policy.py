from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.synthesis.code_policies import (
    PROMPT_VERSION,
    build_prompts,
    build_repair_prompts,
    cache_key,
    cache_path,
    default_task_description,
    load_json,
    low_level_api_description,
    normalize_proposal,
    query_openai,
    repair_cache_path,
    save_json,
)
from plastic_kinder.synthesis.evaluation import (
    evaluate_candidates,
    failure_summary,
    make_seeds,
)
from plastic_kinder.utils.config import load_yaml


def format_symbolic_policy(result: dict[str, Any]) -> str:
    lines = [
        f"Name: {result['name']}",
        "",
        "Program:",
        result["symbolic_program"],
        "",
        "Symbols:",
    ]
    for symbol in result["symbols"]:
        lines.extend(
            [
                f"- {symbol['name']}",
                f"  Objective: {symbol['objective']}",
                (
                    "  Terminates when: "
                    f"{symbol['termination_condition']}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            f"Executable source hash: {result['source_hash']}",
            (
                "Symbolic description source: "
                f"{result['symbolic_program_source']}"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def performance_key(result: dict[str, Any]) -> tuple[float, float, float]:
    return (
        -float(result.get("effective_success_rate", -1.0)),
        -float(result.get("success_rate", -1.0)),
        float(result.get("avg_steps", float("inf"))),
    )


def print_results(
    title: str,
    results: list[dict[str, Any]],
) -> None:
    print(f"\n{title}")
    for rank, result in enumerate(results, start=1):
        if result["valid"]:
            print(
                f"{rank:02d}. {result['name']} | "
                f"raw_success={result['successes']}/"
                f"{result['num_episodes']} "
                f"({result['success_rate']:.3f}) | "
                f"solved_from_unsolved={result['solved_from_unsolved']}/"
                f"{result['initially_unsolved']} "
                f"({result['effective_success_rate']:.3f}) | "
                f"avg_steps={result['avg_steps']:.1f}"
            )
        else:
            print(
                f"{rank:02d}. {result['name']} | INVALID: "
                f"{result['validation_error']}"
            )
        print(f"    program: {result['symbolic_program']}")


def query_or_load_repair(
    *,
    args: argparse.Namespace,
    iteration: int,
    system_prompt: str,
    user_prompt: str,
) -> tuple[dict[str, Any], str, Path | None]:
    response_index = iteration - 1
    if response_index < len(args.repair_response_file):
        path = args.repair_response_file[response_index]
        print(
            f"[repair {iteration}] Using offline response file: {path}",
            flush=True,
        )
        return normalize_proposal(load_json(path)), "response_file", path

    key = cache_key(
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    path = repair_cache_path(args.cache_dir, key)
    cached = (
        not args.no_cache
        and not args.refresh_cache
        and path.exists()
    )
    if cached:
        print(
            f"[repair {iteration}] CACHE HIT: loading {path}",
            flush=True,
        )
        return (
            normalize_proposal(load_json(path)["proposal"]),
            "cache",
            path,
        )

    cache_status = (
        "cache disabled"
        if args.no_cache
        else "refresh requested"
        if args.refresh_cache
        else f"CACHE MISS: {path}"
    )
    print(
        f"[repair {iteration}] {cache_status}; calling OpenAI model "
        f"{args.model}",
        flush=True,
    )
    proposal = normalize_proposal(
        query_openai(
            model=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
    )
    if not args.no_cache:
        save_json(
            path,
            {
                "cache_version": 1,
                "prompt_version": PROMPT_VERSION,
                "model": args.model,
                "repair_iteration": iteration,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "proposal": proposal,
            },
        )
        print(
            f"[repair {iteration}] Saved OpenAI response to cache: {path}",
            flush=True,
        )
    return proposal, "openai", path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ask an LLM to generate a symbolic robot policy from a low-level API."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/obstruction2d_o1_general.yaml"),
    )
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument(
        "--initial-candidate",
        type=str,
        default=None,
        help=(
            "Select this exact valid candidate name for CaP-0 and repair. "
            "By default, the highest-scoring candidate is selected."
        ),
    )
    parser.add_argument(
        "--split",
        choices=["train", "val"],
        default="train",
        help="Test is intentionally excluded during synthesis.",
    )
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/llm_cache"),
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--response-file", type=Path)
    parser.add_argument(
        "--repair-iterations",
        type=int,
        default=0,
        help="Maximum number of feedback-driven repair iterations.",
    )
    parser.add_argument(
        "--repair-candidates",
        type=int,
        default=None,
        help="Candidates requested per repair; defaults to --num-candidates.",
    )
    parser.add_argument(
        "--repair-response-file",
        type=Path,
        action="append",
        default=[],
        help=(
            "Offline repair response. Repeat once per repair iteration. "
            "Remaining iterations use cache/OpenAI."
        ),
    )
    parser.add_argument(
        "--repair-target-success",
        type=float,
        default=1.0,
        help="Stop when effective success reaches this value.",
    )
    parser.add_argument(
        "--repair-plateau-patience",
        type=int,
        default=2,
        help="Stop after this many consecutive non-improving repairs.",
    )
    parser.add_argument(
        "--repair-history-output",
        type=Path,
        default=Path("outputs/synthesis/code_policy_repair_history.json"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/synthesis/generated_code_policies.json"),
    )
    parser.add_argument(
        "--symbolic-output",
        type=Path,
        default=Path("outputs/synthesis/generated_symbolic_policy.txt"),
        help="Write the winning readable symbolic program to this file.",
    )
    parser.add_argument(
        "--policy-output",
        type=Path,
        default=Path("outputs/synthesis/generated_policy.py"),
        help="Write the best executable policy source to this file.",
    )
    args = parser.parse_args()

    if args.num_candidates < 1:
        parser.error("--num-candidates must be at least 1")
    if args.num_episodes < 1:
        parser.error("--num-episodes must be at least 1")
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.repair_iterations < 0:
        parser.error("--repair-iterations cannot be negative")
    if args.repair_candidates is not None and args.repair_candidates < 1:
        parser.error("--repair-candidates must be at least 1")
    if not 0.0 <= args.repair_target_success <= 1.0:
        parser.error("--repair-target-success must be in [0, 1]")
    if args.repair_plateau_patience < 1:
        parser.error("--repair-plateau-patience must be at least 1")

    cfg = load_yaml(args.config)
    num_obstructions = int(cfg.get("task", {}).get("num_obstructions", 1))
    task_description = args.task or default_task_description(num_obstructions)
    system_prompt, user_prompt = build_prompts(
        task_description=task_description,
        num_obstructions=num_obstructions,
        num_candidates=args.num_candidates,
    )
    if args.dry_run:
        print("=== SYSTEM ===")
        print(system_prompt)
        print("\n=== USER ===")
        print(user_prompt)
        return

    proposal_source = "response_file"
    proposal_cache_path = None
    response_model = None
    if args.response_file is not None:
        print(
            f"[initial] Using offline response file: {args.response_file}",
            flush=True,
        )
        response_data = load_json(args.response_file)
        proposal = normalize_proposal(response_data)
        if isinstance(response_data.get("model"), str):
            response_model = response_data["model"]
    else:
        key = cache_key(
            model=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        proposal_cache_path = cache_path(args.cache_dir, key)
        cached = (
            not args.no_cache
            and not args.refresh_cache
            and proposal_cache_path.exists()
        )
        if cached:
            print(
                f"[initial] CACHE HIT: loading {proposal_cache_path}",
                flush=True,
            )
            proposal_source = "cache"
            proposal = normalize_proposal(
                load_json(proposal_cache_path)["proposal"]
            )
        else:
            cache_status = (
                "cache disabled"
                if args.no_cache
                else "refresh requested"
                if args.refresh_cache
                else f"CACHE MISS: {proposal_cache_path}"
            )
            print(
                f"[initial] {cache_status}; calling OpenAI model "
                f"{args.model}",
                flush=True,
            )
            proposal_source = "openai"
            proposal = normalize_proposal(
                query_openai(
                    model=args.model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            )
            if not args.no_cache:
                save_json(
                    proposal_cache_path,
                    {
                        "cache_version": 1,
                        "prompt_version": PROMPT_VERSION,
                        "model": args.model,
                        "system_prompt": system_prompt,
                        "user_prompt": user_prompt,
                        "proposal": proposal,
                    },
                )
                print(
                    "[initial] Saved OpenAI response to cache: "
                    f"{proposal_cache_path}",
                    flush=True,
                )

    seeds = make_seeds(cfg, args.split, args.num_episodes)
    results = evaluate_candidates(
        cfg=cfg,
        proposal=proposal,
        seeds=seeds,
        max_steps=args.max_steps,
    )
    print_results("Initial CaP candidates (iteration 0):", results)

    valid_results = [result for result in results if result["valid"]]
    initial_selection_method = "score"
    if args.initial_candidate is not None:
        matching_results = [
            result
            for result in results
            if result["name"] == args.initial_candidate
        ]
        if not matching_results:
            available = ", ".join(result["name"] for result in results)
            parser.error(
                f"--initial-candidate {args.initial_candidate!r} was not "
                f"generated. Available candidates: {available}"
            )
        if not matching_results[0]["valid"]:
            parser.error(
                f"--initial-candidate {args.initial_candidate!r} is invalid: "
                f"{matching_results[0].get('validation_error')}"
            )
        selected_initial = matching_results[0]
        initial_selection_method = "explicit"
        print(
            "\n[selection] Explicit CaP-0 candidate: "
            f"{selected_initial['name']}",
            flush=True,
        )
    else:
        selected_initial = valid_results[0] if valid_results else None
        if selected_initial is not None:
            print(
                "\n[selection] Automatic CaP-0 candidate: "
                f"{selected_initial['name']}",
                flush=True,
            )

    winner_result = (
        {**selected_initial, "selected_iteration": 0}
        if selected_initial is not None
        else None
    )
    current_candidate = winner_result or (results[0] if results else None)
    repair_history: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "kind": "initial_synthesis",
            "selection_method": initial_selection_method,
            "requested_initial_candidate": args.initial_candidate,
            "proposal_source": proposal_source,
            "proposal_cache_or_file": (
                str(args.response_file)
                if args.response_file is not None
                else (
                    str(proposal_cache_path)
                    if proposal_cache_path is not None
                    else None
                )
            ),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "proposal": proposal,
            "results": results,
            "selected_candidate": (
                current_candidate["name"]
                if current_candidate is not None
                else None
            ),
            "feedback": (
                failure_summary(current_candidate)
                if current_candidate is not None
                else None
            ),
        }
    ]
    final_results = results
    plateau_count = 0
    stop_reason = "repair_budget_exhausted"
    repair_candidates = args.repair_candidates or args.num_candidates

    for iteration in range(1, args.repair_iterations + 1):
        if current_candidate is None:
            stop_reason = "no_candidate_to_repair"
            break
        if (
            winner_result is not None
            and winner_result["effective_success_rate"]
            >= args.repair_target_success
        ):
            stop_reason = "target_success_reached"
            break

        diagnostics = failure_summary(current_candidate)
        repair_system_prompt, repair_user_prompt = build_repair_prompts(
            task_description=task_description,
            num_obstructions=num_obstructions,
            candidate=current_candidate,
            diagnostics=diagnostics,
            num_candidates=repair_candidates,
            iteration=iteration,
        )
        repaired_proposal, repair_source, repair_path = query_or_load_repair(
            args=args,
            iteration=iteration,
            system_prompt=repair_system_prompt,
            user_prompt=repair_user_prompt,
        )
        repaired_results = evaluate_candidates(
            cfg=cfg,
            proposal=repaired_proposal,
            seeds=seeds,
            max_steps=args.max_steps,
        )
        final_results = repaired_results
        print_results(
            f"Repaired CaP candidates (iteration {iteration}):",
            repaired_results,
        )

        repaired_valid = [
            result for result in repaired_results if result["valid"]
        ]
        iteration_best = (
            repaired_valid[0]
            if repaired_valid
            else (repaired_results[0] if repaired_results else None)
        )
        improved = False
        if iteration_best is not None and iteration_best["valid"]:
            if (
                winner_result is None
                or performance_key(iteration_best)
                < performance_key(winner_result)
            ):
                winner_result = {
                    **iteration_best,
                    "selected_iteration": iteration,
                }
                improved = True

        plateau_count = 0 if improved else plateau_count + 1
        current_candidate = (
            winner_result
            if winner_result is not None
            else iteration_best
        )
        repair_history.append(
            {
                "iteration": iteration,
                "kind": "feedback_repair",
                "repaired_candidate": repair_history[-1][
                    "selected_candidate"
                ],
                "feedback_used_for_repair": diagnostics,
                "proposal_source": repair_source,
                "proposal_cache_or_file": (
                    str(repair_path) if repair_path is not None else None
                ),
                "system_prompt": repair_system_prompt,
                "user_prompt": repair_user_prompt,
                "proposal": repaired_proposal,
                "results": repaired_results,
                "iteration_best": (
                    iteration_best["name"]
                    if iteration_best is not None
                    else None
                ),
                "improved_global_best": improved,
                "selected_candidate": (
                    current_candidate["name"]
                    if current_candidate is not None
                    else None
                ),
            }
        )

        if (
            winner_result is not None
            and winner_result["effective_success_rate"]
            >= args.repair_target_success
        ):
            stop_reason = "target_success_reached"
            break
        if plateau_count >= args.repair_plateau_patience:
            stop_reason = "performance_plateau"
            break
    else:
        if args.repair_iterations == 0:
            stop_reason = "repair_disabled"

    if (
        args.repair_iterations > 0
        and stop_reason == "repair_budget_exhausted"
        and len(repair_history) - 1 < args.repair_iterations
    ):
        stop_reason = "repair_stopped_early"

    winner = winner_result["name"] if winner_result is not None else None
    output = {
        "config": str(args.config),
        "task": task_description,
        "model": args.model if args.response_file is None else response_model,
        "proposal_source": proposal_source,
        "proposal_cache": (
            str(proposal_cache_path)
            if proposal_cache_path is not None
            else None
        ),
        "low_level_api": low_level_api_description(num_obstructions),
        "split": args.split,
        "seeds": seeds,
        "max_steps": args.max_steps,
        "proposal": proposal,
        "initial_results": results,
        "repair_enabled": args.repair_iterations > 0,
        "initial_selection_method": initial_selection_method,
        "requested_initial_candidate": args.initial_candidate,
        "repair_iterations_requested": args.repair_iterations,
        "repair_iterations_completed": len(repair_history) - 1,
        "repair_stop_reason": stop_reason,
        "repair_history_output": str(args.repair_history_output),
        "winner": winner,
        "winner_iteration": (
            winner_result["selected_iteration"]
            if winner_result is not None
            else None
        ),
        "winner_symbolic_program": (
            winner_result["symbolic_program"]
            if winner_result is not None
            else None
        ),
        "winner_symbols": (
            winner_result["symbols"]
            if winner_result is not None
            else []
        ),
        "winner_effective_success_rate": (
            winner_result["effective_success_rate"]
            if winner_result is not None
            else None
        ),
        "winner_result": winner_result,
        "results": final_results,
    }
    save_json(args.output, output)
    save_json(
        args.repair_history_output,
        {
            "config": str(args.config),
            "task": task_description,
            "model": (
                args.model
                if args.response_file is None
                else response_model
            ),
            "fixed_low_level_api": low_level_api_description(
                num_obstructions
            ),
            "split": args.split,
            "seeds": seeds,
            "max_steps": args.max_steps,
            "stop_reason": stop_reason,
            "best_candidate": winner,
            "best_iteration": (
                winner_result["selected_iteration"]
                if winner_result is not None
                else None
            ),
            "history": repair_history,
        },
    )
    if winner_result is not None:
        args.symbolic_output.parent.mkdir(parents=True, exist_ok=True)
        args.symbolic_output.write_text(
            format_symbolic_policy(winner_result),
            encoding="utf-8",
        )
        args.policy_output.parent.mkdir(parents=True, exist_ok=True)
        args.policy_output.write_text(
            winner_result["source"],
            encoding="utf-8",
        )

    print(f"\nBest candidate: {winner}")
    if winner_result is not None:
        print(f"Selected from iteration: {winner_result['selected_iteration']}")
        print(
            "Best effective success: "
            f"{winner_result['solved_from_unsolved']}/"
            f"{winner_result['initially_unsolved']} "
            f"({winner_result['effective_success_rate']:.3f})"
        )
        print(f"Final symbolic policy: {winner_result['symbolic_program']}")
        print(f"Saved executable policy to {args.policy_output}")
        print(f"Saved symbolic policy to {args.symbolic_output}")
    print(f"Repair stop reason: {stop_reason}")
    print(f"Saved repair history to {args.repair_history_output}")
    print(f"Saved synthesis result to {args.output}")


if __name__ == "__main__":
    main()
