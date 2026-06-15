from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from plastic_kinder.dsl.actions import make_action
from plastic_kinder.envs.state_utils import (
    obstruction_bounds,
    obstruction_center_xy,
    obstruction_top_y,
    robot_downward_tool_offset,
    robot_vacuum,
    robot_xy,
    target_block_bounds,
    target_block_center_xy,
    target_block_top_y,
    target_surface_bounds,
    target_surface_center_xy,
)


CACHE_VERSION = 2
PROMPT_VERSION = 5
MAX_SOURCE_CHARS = 20_000
MAX_FUNCTIONS = 20

SAFE_BUILTINS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "bool": bool,
    "float": float,
    "int": int,
    "len": len,
    "max": max,
    "min": min,
    "round": round,
}

API_METHODS = {
    "action",
    "distance",
    "move_towards",
    "obstruction_bounds",
    "obstruction_center",
    "obstruction_top_y",
    "robot_xy",
    "target_bounds",
    "target_center",
    "target_contact",
    "tool_offset",
    "vacuum",
    "goal_bounds",
    "goal_center",
}

MEMORY_METHODS = {
    "clear",
    "copy",
    "get",
    "items",
    "keys",
    "pop",
    "setdefault",
    "update",
    "values",
}

DISALLOWED_NODES = (
    ast.Assert,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.DictComp,
    ast.For,
    ast.GeneratorExp,
    ast.Global,
    ast.Import,
    ast.ImportFrom,
    ast.Lambda,
    ast.ListComp,
    ast.Nonlocal,
    ast.Raise,
    ast.SetComp,
    ast.Try,
    ast.TryStar,
    ast.While,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
)

RESERVED_PROGRAM_WORDS = {"else", "for", "if", "while"}


def default_task_description(num_obstructions: int) -> str:
    obstruction_text = (
        "one movable obstruction"
        if num_obstructions == 1
        else f"{num_obstructions} movable obstructions"
    )
    return (
        "Move the target block onto the goal surface. "
        f"The scene contains {obstruction_text}. The robot moves in the XY "
        "plane and can activate a downward-facing vacuum gripper."
    )


def low_level_api_description(num_obstructions: int) -> str:
    return f"""The generated code receives:

api.robot_xy() -> (x, y)
api.vacuum() -> current vacuum value
api.tool_offset() -> vertical distance from robot base to suction contact
api.target_center() -> (x, y)
api.target_bounds() -> (left, right, bottom, top)
api.target_contact(overlap=0.003) -> robot-base (x, y) for top contact
api.goal_center() -> (x, y)
api.goal_bounds() -> (left, right, bottom, top)
api.obstruction_center(index=0) -> (x, y)
api.obstruction_bounds(index=0) -> (left, right, bottom, top)
api.obstruction_top_y(index=0) -> y
api.distance(a, b) -> Euclidean distance
api.move_towards(destination, speed, vacuum=0.0) -> 5D action
api.action(dx, dy, vacuum=0.0, dtheta=0.0, darm=0.0) -> 5D action

There are {num_obstructions} obstruction objects, indexed from 0.

Coordinate and interaction rules:
- Positive x is right and positive y is up.
- Movement actions are deltas, normally no more than 0.03-0.04 per step.
- Vacuum attaches only when the suction tool overlaps the top of an object.
- Keep vacuum on while carrying or pushing an attached object.
- Turn vacuum off to release an object.
- The target is solved when it rests inside the goal bounds.
"""


def build_prompts(
    *,
    task_description: str,
    num_obstructions: int,
    num_candidates: int,
) -> tuple[str, str]:
    system_prompt = (
        "You write compact sequential symbolic robot programs from a "
        "low-level API. Invent high-level skills, order them in a linear "
        "program, and implement each skill independently. Conditional, "
        "recovery, and phase logic belongs inside a skill; the top-level "
        "program contains only an ordered list of skill names. No task-level "
        "primitives are supplied. The runtime validates and sandboxes each "
        "skill and advances the sequence when the current skill returns done."
    )
    user_prompt = f"""Task:
{task_description}

Low-level API:
{low_level_api_description(num_obstructions)}
Required skill interface:
def skill(api, memory):
    # memory is private to this skill and persists while the program runs.
    # Internal conditionals, recovery logic, and helper functions are allowed.
    # Return exactly: (action, done)
    # action comes from api.action(...) or api.move_towards(...).
    # done is True exactly when this skill's objective is complete.

Restrictions:
- No imports, classes, loops, recursion, exceptions, file/network access, or globals.
- Ordinary Python expressions, conditionals, and local or top-level helper
  functions are allowed.
- Use only memory, safe builtins (abs, min, max, len, float, int, bool, round),
  helper functions, and the documented api methods.
- memory is a normal persistent dictionary; use item reads/writes or its
  standard public dictionary methods.
- Every control-flow path in skill must return exactly (action, done).
- A skill that is unnecessary in the current state should return a safe
  no-op action and done=True immediately.
- Skills cannot invoke, skip, branch to, or repeat other skills. Only the
  trusted sequential executor advances the program.

Return up to {num_candidates} distinct candidate policies, ordered from most
to least likely to solve the task. For each candidate include:
- A short name.
- program: a non-empty ordered list of invented skill names, for example:
  ["ClearObstruction", "AcquireTarget", "MoveTargetToGoal", "ReleaseTarget"]
- skills: exactly one definition for every name in program. Each definition
  contains name, objective, termination_condition, and source.
- Each skill source implements only that skill through skill(api, memory).
- The source field must contain raw Python beginning with def skill(...) or a
  helper definition. Do not wrap it in Markdown ```python fences.
- Do not put If, Else, branching, or control syntax in program. Put all
  state-dependent logic inside the relevant skill implementation.
- A brief rationale.
"""
    return system_prompt, user_prompt


def build_repair_prompts(
    *,
    task_description: str,
    num_obstructions: int,
    candidate: dict[str, Any],
    diagnostics: dict[str, Any],
    num_candidates: int,
    iteration: int,
) -> tuple[str, str]:
    system_prompt = (
        "You repair sequential symbolic robot programs using empirical "
        "rollout feedback. Keep the perception and control API exactly fixed. "
        "The top-level program is only a linear list of skills. Conditional, "
        "phase, and recovery logic must remain inside individual skills. You "
        "may change the sequence and skill implementations, but may not invent "
        "new api methods or capabilities outside the documented interface."
    )
    user_prompt = f"""Task:
{task_description}

This is repair iteration {iteration}.

Fixed low-level API (it cannot be extended during repair):
{low_level_api_description(num_obstructions)}
Previous sequential program:
{json.dumps(candidate["program"], indent=2)}

Previous skill definitions and implementations:
{json.dumps(candidate["skills"], indent=2)}

Evaluation feedback from a fixed synthesis seed set:
{json.dumps(diagnostics, indent=2)}

Repair requirements:
- Diagnose the observed failures before changing the code.
- Use only the fixed documented API. Do not propose or call new API methods,
  learned policies, planners, external libraries, or supplied task primitives.
- Preserve useful skills and their sources verbatim when they are not
  implicated by feedback. Revise the failing skill's internal phases,
  geometry, thresholds, termination condition, or action logic.
- The program must remain a non-empty linear list of skill names. Do not put
  If, Else, predicates, branches, retries, or parentheses in program.
- State-dependent skipping belongs inside a skill: return a safe no-op and
  done=True when that skill is unnecessary.
- A vacuum command is not proof that an object is attached; use observable
  motion and persistent state carefully.
- Robot coordinates describe the robot base. Use api.target_contact() and
  api.tool_offset()/api.obstruction_top_y() when reasoning about top contact.
- Avoid transitions that depend on reaching collision-infeasible points.
- Return up to {num_candidates} repaired alternatives.
- Each alternative must include name, program, skills, and rationale using
  the same response format as initial synthesis.
- Every program name must have exactly one matching skill definition.
- Each skill source must be raw Python defining skill(api, memory).
- Every path through a skill must return (one 5D action, one bool done).
"""
    return system_prompt, user_prompt


def cache_key(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    payload = {
        "cache_version": CACHE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"code-policy-{key}.json"


def repair_cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"code-policy-repair-{key}.json"


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return data


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def normalize_python_source(source: str) -> str:
    """Return raw Python, accepting one optional Markdown code fence."""
    stripped = source.strip()
    if not stripped.startswith("```"):
        return stripped + "\n"

    lines = stripped.splitlines()
    if len(lines) < 3:
        raise ValueError("Fenced source must contain a Python code block")
    opening = lines[0].strip().lower()
    if opening not in {"```", "```python", "```py"}:
        raise ValueError(
            "Source code fence must be ```python, ```py, or ```"
        )
    if lines[-1].strip() != "```":
        raise ValueError("Source code fence is missing its closing ```")
    body = "\n".join(lines[1:-1]).strip()
    if not body:
        raise ValueError("Source code block is empty")
    if "```" in body:
        raise ValueError("Source must contain exactly one code block")
    return body + "\n"


def normalize_proposal(data: dict[str, Any]) -> dict[str, Any]:
    if "candidates" not in data and isinstance(data.get("proposal"), dict):
        data = data["proposal"]
    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("LLM response must contain a candidates list")
    normalized = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ValueError(f"Candidate {index} must be an object")
        name = candidate.get("name")
        rationale = candidate.get("rationale", "")
        program = candidate.get("program")
        skills = candidate.get("skills")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Candidate {index}.name must be a non-empty string")
        if not isinstance(program, list) or not program:
            raise ValueError(
                f"Candidate {index}.program must be a non-empty list"
            )
        if not isinstance(rationale, str):
            raise ValueError(f"Candidate {index}.rationale must be a string")
        normalized_program = []
        for skill_index, skill_name in enumerate(program):
            if not isinstance(skill_name, str) or not skill_name.strip():
                raise ValueError(
                    f"Candidate {index}.program[{skill_index}] must be "
                    "a non-empty string"
                )
            normalized_name = skill_name.strip()
            if (
                not normalized_name.isidentifier()
                or normalized_name.lower() in RESERVED_PROGRAM_WORDS
            ):
                raise ValueError(
                    f"Candidate {index}.program[{skill_index}] must be a "
                    "plain skill identifier, not control syntax"
                )
            normalized_program.append(normalized_name)
        if len(set(normalized_program)) != len(normalized_program):
            raise ValueError(
                f"Candidate {index}.program cannot repeat a skill name"
            )
        if not isinstance(skills, list) or not skills:
            raise ValueError(
                f"Candidate {index}.skills must be a non-empty list"
            )
        normalized_skills = []
        defined_names: set[str] = set()
        for skill_index, skill in enumerate(skills):
            if not isinstance(skill, dict):
                raise ValueError(
                    f"Candidate {index}.skills[{skill_index}] must be an object"
                )
            normalized_skill = {}
            for field_name in (
                "name",
                "objective",
                "termination_condition",
                "source",
            ):
                value = skill.get(field_name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Candidate {index}.skills[{skill_index}]."
                        f"{field_name} must be a non-empty string"
                    )
                normalized_skill[field_name] = value.strip()
            skill_name = normalized_skill["name"]
            if (
                not skill_name.isidentifier()
                or skill_name.lower() in RESERVED_PROGRAM_WORDS
            ):
                raise ValueError(
                    f"Candidate {index}.skills[{skill_index}].name must be "
                    "a plain skill identifier"
                )
            if skill_name in defined_names:
                raise ValueError(
                    f"Candidate {index} defines skill {skill_name!r} twice"
                )
            defined_names.add(skill_name)
            normalized_skill["source"] = normalize_python_source(
                normalized_skill["source"]
            )
            normalized_skills.append(normalized_skill)

        program_names = set(normalized_program)
        missing = program_names - defined_names
        unused = defined_names - program_names
        if missing:
            raise ValueError(
                f"Candidate {index} has no definitions for program skills: "
                f"{sorted(missing)}"
            )
        if unused:
            raise ValueError(
                f"Candidate {index} defines unused skills: {sorted(unused)}"
            )
        normalized.append(
            {
                "name": name.strip(),
                "program": normalized_program,
                "skills": normalized_skills,
                "rationale": rationale,
            }
        )
    return {"candidates": normalized}


def query_openai(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "Set OPENAI_API_KEY before querying OpenAI, or use "
            "--response-file to test without an API call."
        )
    try:
        from openai import OpenAI
        from pydantic import BaseModel
    except ImportError as exc:
        raise RuntimeError(
            "Install LLM dependencies with "
            "`python -m pip install -e '.[llm]'`."
        ) from exc

    class SkillDefinition(BaseModel):
        name: str
        objective: str
        termination_condition: str
        source: str

    class CodePolicyCandidate(BaseModel):
        name: str
        program: list[str]
        skills: list[SkillDefinition]
        rationale: str

    class CodePolicyProposal(BaseModel):
        candidates: list[CodePolicyCandidate]

    CodePolicyCandidate.model_rebuild(
        _types_namespace={"SkillDefinition": SkillDefinition}
    )
    CodePolicyProposal.model_rebuild(
        _types_namespace={
            "CodePolicyCandidate": CodePolicyCandidate,
            "SkillDefinition": SkillDefinition,
        }
    )

    response = OpenAI().responses.parse(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        text_format=CodePolicyProposal,
    )
    proposal = response.output_parsed
    if proposal is None:
        raise RuntimeError("The model returned no parsed policy proposal")
    return proposal.model_dump()


class PolicyValidationError(ValueError):
    pass


class PolicyAstValidator(ast.NodeVisitor):
    def __init__(self, entrypoint: str) -> None:
        self.entrypoint = entrypoint
        self.function_names: set[str] = set()
        self.current_function: str | None = None
        self.call_graph: dict[str, set[str]] = {}

    def validate(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, DISALLOWED_NODES):
                raise PolicyValidationError(
                    f"Unsupported syntax: {type(node).__name__}"
                )
        top_level_functions = [
            node for node in tree.body if isinstance(node, ast.FunctionDef)
        ]
        functions = [
            node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        ]
        if len(functions) > MAX_FUNCTIONS:
            raise PolicyValidationError(
                f"Policy defines {len(functions)} functions; maximum is "
                f"{MAX_FUNCTIONS}"
            )
        if len(top_level_functions) != len(tree.body):
            raise PolicyValidationError(
                "Only function definitions are allowed at module scope"
            )
        self.function_names = {function.name for function in functions}
        if self.entrypoint not in self.function_names:
            raise PolicyValidationError(
                f"Generated source must define {self.entrypoint}(api, memory)"
            )
        self.call_graph = {name: set() for name in self.function_names}
        self.visit(tree)
        self._reject_recursive_functions()

    def _reject_recursive_functions(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(function_name: str) -> None:
            if function_name in visiting:
                raise PolicyValidationError("Recursive calls are not allowed")
            if function_name in visited:
                return
            visiting.add(function_name)
            for called in self.call_graph[function_name]:
                visit(called)
            visiting.remove(function_name)
            visited.add(function_name)

        for function_name in self.function_names:
            visit(function_name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.decorator_list:
            raise PolicyValidationError("Decorators are not allowed")
        if node.name == self.entrypoint:
            positional_args = [
                *node.args.posonlyargs,
                *node.args.args,
            ]
            arg_names = [arg.arg for arg in positional_args]
            if (
                arg_names != ["api", "memory"]
                or node.args.defaults
                or node.args.vararg is not None
                or node.args.kwarg is not None
                or node.args.kwonlyargs
            ):
                raise PolicyValidationError(
                    f"{self.entrypoint} must have exactly the arguments "
                    "(api, memory)"
                )
        previous_function = self.current_function
        self.current_function = node.name
        self.generic_visit(node)
        self.current_function = previous_function

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__"):
            raise PolicyValidationError("Dunder names are not allowed")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise PolicyValidationError("Private attributes are not allowed")
        if isinstance(node.value, ast.Name) and node.value.id == "api":
            if node.attr not in API_METHODS:
                raise PolicyValidationError(
                    f"Unknown api method: {node.attr}"
                )
        elif isinstance(node.value, ast.Name) and node.value.id == "memory":
            if node.attr not in MEMORY_METHODS:
                raise PolicyValidationError(
                    f"Unsupported memory method: {node.attr}"
                )
        else:
            raise PolicyValidationError(
                "Attribute access is limited to documented api methods and "
                "safe memory dictionary methods"
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if (
                node.func.id not in SAFE_BUILTINS
                and node.func.id not in self.function_names
            ):
                raise PolicyValidationError(
                    f"Call to unsupported function: {node.func.id}"
                )
            if (
                self.current_function is not None
                and node.func.id in self.function_names
            ):
                self.call_graph[self.current_function].add(node.func.id)
        elif not isinstance(node.func, ast.Attribute):
            raise PolicyValidationError("Unsupported callable expression")
        self.generic_visit(node)


def compile_skill(source: str) -> Callable[[Any, dict[str, Any]], Any]:
    if len(source) > MAX_SOURCE_CHARS:
        raise PolicyValidationError(
            f"Generated skill source exceeds {MAX_SOURCE_CHARS} characters"
        )
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise PolicyValidationError(f"Syntax error: {exc}") from exc
    PolicyAstValidator(entrypoint="skill").validate(tree)
    namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    exec(compile(tree, "<llm-skill>", "exec"), namespace, namespace)
    skill = namespace.get("skill")
    if not callable(skill):
        raise PolicyValidationError("skill is not callable")
    return skill


@dataclass
class PolicyApi:
    state: Any

    def robot_xy(self) -> tuple[float, float]:
        return robot_xy(self.state)

    def vacuum(self) -> float:
        return robot_vacuum(self.state)

    def tool_offset(self) -> float:
        return robot_downward_tool_offset(self.state)

    def target_center(self) -> tuple[float, float]:
        return target_block_center_xy(self.state)

    def target_bounds(self) -> tuple[float, float, float, float]:
        return target_block_bounds(self.state)

    def target_contact(self, overlap: float = 0.003) -> tuple[float, float]:
        x, _y = target_block_center_xy(self.state)
        return (
            x,
            target_block_top_y(self.state)
            + robot_downward_tool_offset(self.state)
            - overlap,
        )

    def goal_center(self) -> tuple[float, float]:
        return target_surface_center_xy(self.state)

    def goal_bounds(self) -> tuple[float, float, float, float]:
        return target_surface_bounds(self.state)

    def obstruction_center(self, index: int = 0) -> tuple[float, float]:
        return obstruction_center_xy(self.state, index=index)

    def obstruction_bounds(
        self,
        index: int = 0,
    ) -> tuple[float, float, float, float]:
        return obstruction_bounds(self.state, index=index)

    def obstruction_top_y(self, index: int = 0) -> float:
        return obstruction_top_y(self.state, index=index)

    def distance(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        return math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))

    def action(
        self,
        dx: float,
        dy: float,
        vacuum: float = 0.0,
        dtheta: float = 0.0,
        darm: float = 0.0,
    ) -> np.ndarray:
        return make_action(
            float(dx),
            float(dy),
            dtheta=float(dtheta),
            darm=float(darm),
            vacuum=float(vacuum),
        )

    def move_towards(
        self,
        destination: tuple[float, float],
        speed: float,
        vacuum: float = 0.0,
    ) -> np.ndarray:
        current_x, current_y = robot_xy(self.state)
        dx = float(destination[0] - current_x)
        dy = float(destination[1] - current_y)
        distance = math.hypot(dx, dy)
        if distance < 1e-8:
            return self.action(0.0, 0.0, vacuum=vacuum)
        step = min(abs(float(speed)), distance)
        return self.action(
            step * dx / distance,
            step * dy / distance,
            vacuum=vacuum,
        )


def _validated_action(action: Any) -> np.ndarray:
    array = np.asarray(action, dtype=np.float32)
    if array.shape != (5,):
        raise ValueError(
            f"Generated skill returned action shape {array.shape}; expected (5,)"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("Generated skill returned non-finite action values")
    return array


@dataclass
class GeneratedPolicy:
    program: list[str]
    skill_fns: dict[str, Callable[[PolicyApi, dict[str, Any]], Any]]
    skill_memories: dict[str, dict[str, Any]] = field(default_factory=dict)
    program_index: int = 0
    completed: bool = False
    last_executed_skill: str = "<unset>"

    def __post_init__(self) -> None:
        if not self.program:
            raise ValueError("Generated program must contain at least one skill")
        missing = set(self.program) - set(self.skill_fns)
        if missing:
            raise ValueError(f"Missing compiled skills: {sorted(missing)}")
        self.reset()

    @property
    def current_skill(self) -> str:
        if self.completed:
            return "<complete>"
        return self.program[self.program_index]

    @property
    def memory(self) -> dict[str, Any]:
        if self.completed:
            return {}
        return self.skill_memories[self.current_skill]

    def reset(self) -> None:
        self.skill_memories = {name: {} for name in self.program}
        self.program_index = 0
        self.completed = False
        self.last_executed_skill = "<unset>"

    def act(self, state: Any) -> np.ndarray:
        api = PolicyApi(state)
        if self.completed:
            self.last_executed_skill = "<complete>"
            return api.action(0.0, 0.0, vacuum=0.0)

        skill_name = self.current_skill
        self.last_executed_skill = skill_name
        result = self.skill_fns[skill_name](
            api,
            self.skill_memories[skill_name],
        )
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValueError(
                f"Skill {skill_name!r} must return exactly (action, done)"
            )
        action, done = result
        if not isinstance(done, (bool, np.bool_)):
            raise ValueError(
                f"Skill {skill_name!r} returned non-boolean done={done!r}"
            )
        array = _validated_action(action)
        if bool(done):
            self.program_index += 1
            if self.program_index >= len(self.program):
                self.program_index = len(self.program) - 1
                self.completed = True
        return array


def compile_candidate(
    candidate: dict[str, Any],
) -> dict[str, Callable[[PolicyApi, dict[str, Any]], Any]]:
    skill_fns = {}
    for definition in candidate["skills"]:
        try:
            skill_fns[definition["name"]] = compile_skill(
                definition["source"]
            )
        except PolicyValidationError as exc:
            raise PolicyValidationError(
                f"Skill {definition['name']!r}: {exc}"
            ) from exc
    return skill_fns


def policy_bundle(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": candidate["name"],
        "program": candidate["program"],
        "skills": candidate["skills"],
        "rationale": candidate.get("rationale", ""),
    }
