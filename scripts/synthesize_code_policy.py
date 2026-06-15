from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plastic_kinder.synthesis.code_policies import (
    CACHE_VERSION,
    PROMPT_VERSION,
    build_prompts,
    build_repair_prompts,
    cache_key,
    cache_path,
    default_task_description,
    load_json,
    low_level_api_description,
    normalize_proposal,
    policy_bundle,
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
        " ; ".join(result["program"]),
        "",
        "Skills:",
    ]
    for skill in result["skills"]:
        lines.extend(
            [
                f"- {skill['name']}",
                f"  Objective: {skill['objective']}",
                (
                    "  Terminates when: "
                    f"{skill['termination_condition']}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            f"Executable source hash: {result['source_hash']}",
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
        print(f"    program: {' ; '.join(result['program'])}")


def query_or_load_repair(
    *,
    args: argparse.Namespace,
    lineage: int,
    lineage_root: str,
    iteration: int,
    system_prompt: str,
    user_prompt: str,
) -> tuple[dict[str, Any], str, Path | None]:
    response_index = (
        (lineage - 1) * args.repair_iterations + iteration - 1
    )
    label = f"lineage {lineage} repair {iteration}"
    if response_index < len(args.repair_response_file):
        path = args.repair_response_file[response_index]
        print(
            f"[{label}] Using offline response file: {path}",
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
            f"[{label}] CACHE HIT: loading {path}",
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
        f"[{label}] {cache_status}; calling OpenAI model "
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
                "cache_version": CACHE_VERSION,
                "prompt_version": PROMPT_VERSION,
                "model": args.model,
                "repair_lineage": lineage,
                "lineage_root": lineage_root,
                "repair_iteration": iteration,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "proposal": proposal,
            },
        )
        print(
            f"[{label}] Saved OpenAI response to cache: {path}",
            flush=True,
        )
    return proposal, "openai", path


def select_lineage_roots(
    *,
    valid_results: list[dict[str, Any]],
    explicit_candidate: dict[str, Any] | None,
    count: int,
) -> list[dict[str, Any]]:
    roots: list[dict[str, Any]] = []
    if explicit_candidate is not None:
        roots.append(explicit_candidate)
    for result in valid_results:
        if any(
            root["source_hash"] == result["source_hash"]
            for root in roots
        ):
            continue
        roots.append(result)
        if len(roots) >= count:
            break
    return roots[:count]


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
            "Use this exact valid candidate as repair lineage 1. With one "
            "lineage it is also the initial winner; with multiple lineages "
            "the final winner is selected from the complete candidate pool."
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
        "--repair-lineages",
        type=int,
        default=1,
        help=(
            "Number of top initial candidates to repair independently. "
            "The default of 1 preserves the single-chain repair behavior."
        ),
    )
    parser.add_argument(
        "--repair-response-file",
        type=Path,
        action="append",
        default=[],
        help=(
            "Offline repair response. Repeat in lineage-major order: all "
            "iterations for lineage 1, then lineage 2, and so on. Remaining "
            "repairs use cache/OpenAI."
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
        default=Path("outputs/synthesis/generated_policy.json"),
        help=(
            "Write the winning sequential program and skill sources as JSON."
        ),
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
    if args.repair_lineages < 1:
        parser.error("--repair-lineages must be at least 1")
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
                        "cache_version": CACHE_VERSION,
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
    explicit_initial = None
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
        explicit_initial = matching_results[0]
        initial_selection_method = "explicit"

    lineage_roots = select_lineage_roots(
        valid_results=valid_results,
        explicit_candidate=explicit_initial,
        count=args.repair_lineages,
    )
    if len(lineage_roots) < args.repair_lineages:
        print(
            "\n[selection] Requested "
            f"{args.repair_lineages} repair lineages, but only "
            f"{len(lineage_roots)} valid distinct candidates are available.",
            flush=True,
        )
    for lineage, root in enumerate(lineage_roots, start=1):
        print(
            f"\n[selection] Repair lineage {lineage}: {root['name']}",
            flush=True,
        )

    selected_initial = (
        explicit_initial
        if explicit_initial is not None
        else (valid_results[0] if valid_results else None)
    )
    if args.repair_lineages > 1 and valid_results:
        selected_initial = valid_results[0]

    root_lineages = {
        root["source_hash"]: lineage
        for lineage, root in enumerate(lineage_roots, start=1)
    }
    winner_result = None
    if selected_initial is not None:
        winner_result = {
            **selected_initial,
            "selected_iteration": 0,
            "selected_lineage": root_lineages.get(
                selected_initial["source_hash"], 0
            ),
        }
    candidate_pool = [
        {
            **result,
            "generated_iteration": 0,
            "generated_lineage": root_lineages.get(
                result["source_hash"], 0
            ),
        }
        for result in results
    ]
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
            "lineage_roots": [root["name"] for root in lineage_roots],
            "selected_candidate": (
                winner_result["name"]
                if winner_result is not None
                else None
            ),
            "feedback": (
                failure_summary(winner_result)
                if winner_result is not None
                else None
            ),
        }
    ]
    repair_candidates = args.repair_candidates or args.num_candidates
    lineage_summaries: list[dict[str, Any]] = []

    for lineage, root in enumerate(lineage_roots, start=1):
        lineage_best = {
            **root,
            "selected_iteration": 0,
            "selected_lineage": lineage,
        }
        current_candidate = lineage_best
        plateau_count = 0
        lineage_stop_reason = "repair_budget_exhausted"
        completed_iterations = 0

        for iteration in range(1, args.repair_iterations + 1):
            if (
                lineage_best["effective_success_rate"]
                >= args.repair_target_success
            ):
                lineage_stop_reason = "target_success_reached"
                break

            diagnostics = failure_summary(current_candidate)
            # print(
            #     f"\nFailure diagnostics for lineage {lineage} "
            #     f"candidate {current_candidate['name']}:"
            # )
            # for key, value in diagnostics.items():
            #     print(f"  {key}: {value}")
            # input()
            repair_system_prompt, repair_user_prompt = build_repair_prompts(
                task_description=task_description,
                num_obstructions=num_obstructions,
                candidate=current_candidate,
                diagnostics=diagnostics,
                num_candidates=repair_candidates,
                iteration=iteration,
            )
            repaired_proposal, repair_source, repair_path = (
                query_or_load_repair(
                    args=args,
                    lineage=lineage,
                    lineage_root=root["name"],
                    iteration=iteration,
                    system_prompt=repair_system_prompt,
                    user_prompt=repair_user_prompt,
                )
            )
            repaired_results = evaluate_candidates(
                cfg=cfg,
                proposal=repaired_proposal,
                seeds=seeds,
                max_steps=args.max_steps,
            )
            completed_iterations += 1
            candidate_pool.extend(
                {
                    **result,
                    "generated_iteration": iteration,
                    "generated_lineage": lineage,
                    "lineage_root": root["name"],
                }
                for result in repaired_results
            )
            print_results(
                (
                    f"Repaired CaP candidates "
                    f"(lineage {lineage}, iteration {iteration}):"
                ),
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
            improved_lineage = False
            improved_global = False
            repaired_candidate_name = current_candidate["name"]
            if iteration_best is not None and iteration_best["valid"]:
                if performance_key(iteration_best) < performance_key(
                    lineage_best
                ):
                    lineage_best = {
                        **iteration_best,
                        "selected_iteration": iteration,
                        "selected_lineage": lineage,
                    }
                    current_candidate = lineage_best
                    improved_lineage = True
                if (
                    winner_result is None
                    or performance_key(iteration_best)
                    < performance_key(winner_result)
                ):
                    winner_result = {
                        **iteration_best,
                        "selected_iteration": iteration,
                        "selected_lineage": lineage,
                    }
                    improved_global = True

            plateau_count = (
                0 if improved_lineage else plateau_count + 1
            )
            repair_history.append(
                {
                    "lineage": lineage,
                    "lineage_root": root["name"],
                    "iteration": iteration,
                    "kind": "feedback_repair",
                    "repaired_candidate": repaired_candidate_name,
                    "feedback_used_for_repair": diagnostics,
                    "proposal_source": repair_source,
                    "proposal_cache_or_file": (
                        str(repair_path)
                        if repair_path is not None
                        else None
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
                    "improved_lineage_best": improved_lineage,
                    "improved_global_best": improved_global,
                    "selected_candidate": current_candidate["name"],
                }
            )

            if (
                lineage_best["effective_success_rate"]
                >= args.repair_target_success
            ):
                lineage_stop_reason = "target_success_reached"
                break
            if plateau_count >= args.repair_plateau_patience:
                lineage_stop_reason = "performance_plateau"
                break
        else:
            if args.repair_iterations == 0:
                lineage_stop_reason = "repair_disabled"

        lineage_summaries.append(
            {
                "lineage": lineage,
                "root_candidate": root["name"],
                "best_candidate": lineage_best["name"],
                "best_iteration": lineage_best["selected_iteration"],
                "best_effective_success_rate": lineage_best[
                    "effective_success_rate"
                ],
                "iterations_completed": completed_iterations,
                "stop_reason": lineage_stop_reason,
            }
        )

    if args.repair_iterations == 0:
        stop_reason = "repair_disabled"
    elif not lineage_roots:
        stop_reason = "no_candidate_to_repair"
    elif len(lineage_summaries) == 1:
        stop_reason = lineage_summaries[0]["stop_reason"]
    else:
        stop_reason = "all_lineages_completed"

    final_results = sorted(
        candidate_pool,
        key=lambda result: (
            not result["valid"],
            performance_key(result),
            result["name"],
        ),
    )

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
        "repair_lineages_requested": args.repair_lineages,
        "repair_lineages_started": len(lineage_roots),
        "repair_lineages": lineage_summaries,
        "repair_iterations_requested": args.repair_iterations,
        "repair_iterations_completed": sum(
            lineage["iterations_completed"]
            for lineage in lineage_summaries
        ),
        "repair_stop_reason": stop_reason,
        "repair_history_output": str(args.repair_history_output),
        "winner": winner,
        "winner_iteration": (
            winner_result["selected_iteration"]
            if winner_result is not None
            else None
        ),
        "winner_lineage": (
            winner_result["selected_lineage"]
            if winner_result is not None
            else None
        ),
        "winner_program": (
            winner_result["program"]
            if winner_result is not None
            else None
        ),
        "winner_skills": (
            winner_result["skills"]
            if winner_result is not None
            else []
        ),
        "winner_effective_success_rate": (
            winner_result["effective_success_rate"]
            if winner_result is not None
            else None
        ),
        "winner_result": winner_result,
        "candidate_pool": final_results,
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
            "repair_lineages_requested": args.repair_lineages,
            "lineages": lineage_summaries,
            "best_candidate": winner,
            "best_iteration": (
                winner_result["selected_iteration"]
                if winner_result is not None
                else None
            ),
            "best_lineage": (
                winner_result["selected_lineage"]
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
        save_json(args.policy_output, policy_bundle(winner_result))

    print(f"\nBest candidate: {winner}")
    if winner_result is not None:
        print(f"Selected from lineage: {winner_result['selected_lineage']}")
        print(f"Selected from iteration: {winner_result['selected_iteration']}")
        print(
            "Best effective success: "
            f"{winner_result['solved_from_unsolved']}/"
            f"{winner_result['initially_unsolved']} "
            f"({winner_result['effective_success_rate']:.3f})"
        )
        print(
            "Final sequential policy: "
            f"{' ; '.join(winner_result['program'])}"
        )
        print(f"Saved executable policy bundle to {args.policy_output}")
        print(f"Saved symbolic policy to {args.symbolic_output}")
    print(f"Repair stop reason: {stop_reason}")
    print(f"Saved repair history to {args.repair_history_output}")
    print(f"Saved synthesis result to {args.output}")


if __name__ == "__main__":
    main()
