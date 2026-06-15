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


CACHE_VERSION = 1
PROMPT_VERSION = 4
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
        "You write compact symbolic robot policies from a low-level API. "
        "Invent high-level symbolic skills and implement them with useful "
        "helper functions and a persistent phase-based state machine. Return "
        "both a readable symbolic program and executable Python source. No "
        "task-level primitives are supplied. The runtime validates and "
        "sandboxes the code."
    )
    user_prompt = f"""Task:
{task_description}

Low-level API:
{low_level_api_description(num_obstructions)}
Required interface:
def policy(api, memory):
    # memory is a persistent dict, initially empty.
    # Define and call your own helper functions as needed.
    # Return exactly one action from api.action(...) or api.move_towards(...).

Restrictions:
- No imports, classes, loops, recursion, exceptions, file/network access, or globals.
- Ordinary Python expressions, conditionals, and local or top-level helper
  functions are allowed.
- Use only memory, safe builtins (abs, min, max, len, float, int, bool, round),
  helper functions, and the documented api methods.
- memory is a normal persistent dictionary; use item reads/writes or its
  standard public dictionary methods.
- Every control-flow path in policy must return an action.

Return up to {num_candidates} distinct candidate policies, ordered from most
to least likely to solve the task. For each candidate include:
- A short name.
- symbolic_program: a compact program using symbols invented by you, for
  example:
  If(ObstructionBlocksCorridor, ClearObstruction) ;
  AcquireTarget ; MoveTargetToGoal ; ReleaseTarget
- symbols: definitions for every invented callable symbol. Each definition
  has a name, objective, and termination_condition.
- Python source implementing the same symbolic structure through
  policy(api, memory). Phase names should clearly correspond to the symbols.
- The source field must contain raw Python beginning with def policy(...) or a
  helper definition. Do not wrap it in Markdown ```python fences and do not
  include explanatory prose inside the source field.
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
        "You repair symbolic robot policy code using empirical rollout "
        "feedback. Keep the perception and control API exactly fixed. You may "
        "change the symbolic program, phase machine, geometry, thresholds, "
        "and helper functions, but you may not invent new api methods or rely "
        "on capabilities outside the documented interface."
    )
    user_prompt = f"""Task:
{task_description}

This is repair iteration {iteration}.

Fixed low-level API (it cannot be extended during repair):
{low_level_api_description(num_obstructions)}
Previous symbolic program:
{candidate["symbolic_program"]}

Previous symbol definitions:
{json.dumps(candidate["symbols"], indent=2)}

Previous executable policy:
```python
{candidate["source"]}
```

Evaluation feedback from a fixed synthesis seed set:
{json.dumps(diagnostics, indent=2)}

Repair requirements:
- Diagnose the observed failures before changing the code.
- Use only the fixed documented API. Do not propose or call new API methods,
  learned policies, planners, external libraries, or supplied task primitives.
- Preserve useful parts of the previous policy, but revise any symbolic skill,
  transition, geometry, threshold, or action logic implicated by feedback.
- A vacuum command is not proof that an object is attached; use observable
  motion and persistent state carefully.
- Robot coordinates describe the robot base. Use api.target_contact() and
  api.tool_offset()/api.obstruction_top_y() when reasoning about top contact.
- Avoid transitions that depend on reaching collision-infeasible points.
- Return up to {num_candidates} repaired alternatives.
- Each alternative must include name, symbolic_program, symbols, source, and
  rationale, using the same response format as initial synthesis.
- The source field must be raw Python only. Do not wrap it in Markdown
  ```python fences or place commentary outside Python comments.
- The Python source must define policy(api, memory) and return one 5D action
  on every path.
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


def _symbol_name(phase: str) -> str:
    return "".join(part.capitalize() for part in phase.split("_") if part)


def _infer_symbolic_metadata(source: str) -> tuple[str, list[dict[str, str]]]:
    """Provide readable metadata for older cached responses."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return "GeneratedPolicy", [
            {
                "name": "GeneratedPolicy",
                "objective": "Execute the generated controller.",
                "termination_condition": "The controller reports task completion.",
            }
        ]

    phases: list[str] = []
    for node in ast.walk(tree):
        phase = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == "memory"
            and isinstance(node.targets[0].slice, ast.Constant)
            and node.targets[0].slice.value == "phase"
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            phase = node.value.value
        if phase and phase not in {"init", "done"} and phase not in phases:
            phases.append(phase)

    if not phases:
        phases = ["generated_policy"]
    names = [_symbol_name(phase) for phase in phases]
    definitions = [
        {
            "name": name,
            "objective": phase.replace("_", " ").capitalize() + ".",
            "termination_condition": (
                f"The controller transitions out of phase '{phase}'."
            ),
        }
        for phase, name in zip(phases, names)
    ]
    return " ; ".join(names), definitions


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
        source = candidate.get("source")
        rationale = candidate.get("rationale", "")
        symbolic_program = candidate.get("symbolic_program")
        symbols = candidate.get("symbols")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Candidate {index}.name must be a non-empty string")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"Candidate {index}.source must be a non-empty string"
            )
        if not isinstance(rationale, str):
            raise ValueError(f"Candidate {index}.rationale must be a string")
        symbolic_source = "llm"
        if not isinstance(symbolic_program, str) or not symbolic_program.strip():
            symbolic_program, symbols = _infer_symbolic_metadata(source)
            symbolic_source = "inferred_from_legacy_source"
        if not isinstance(symbols, list) or not symbols:
            raise ValueError(f"Candidate {index}.symbols must be a non-empty list")
        normalized_symbols = []
        for symbol_index, symbol in enumerate(symbols):
            if not isinstance(symbol, dict):
                raise ValueError(
                    f"Candidate {index}.symbols[{symbol_index}] must be an object"
                )
            normalized_symbol = {}
            for field_name in (
                "name",
                "objective",
                "termination_condition",
            ):
                value = symbol.get(field_name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Candidate {index}.symbols[{symbol_index}]."
                        f"{field_name} must be a non-empty string"
                    )
                normalized_symbol[field_name] = value.strip()
            normalized_symbols.append(normalized_symbol)
        normalized.append(
            {
                "name": name.strip(),
                "symbolic_program": symbolic_program.strip(),
                "symbols": normalized_symbols,
                "symbolic_program_source": symbolic_source,
                "source": normalize_python_source(source),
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

    class SymbolDefinition(BaseModel):
        name: str
        objective: str
        termination_condition: str

    class CodePolicyCandidate(BaseModel):
        name: str
        symbolic_program: str
        symbols: list[SymbolDefinition]
        source: str
        rationale: str

    class CodePolicyProposal(BaseModel):
        candidates: list[CodePolicyCandidate]

    CodePolicyCandidate.model_rebuild(
        _types_namespace={"SymbolDefinition": SymbolDefinition}
    )
    CodePolicyProposal.model_rebuild(
        _types_namespace={
            "CodePolicyCandidate": CodePolicyCandidate,
            "SymbolDefinition": SymbolDefinition,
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
    def __init__(self) -> None:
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
        if "policy" not in self.function_names:
            raise PolicyValidationError(
                "Generated source must define policy(api, memory)"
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
        if node.name == "policy":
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
                    "policy must have exactly the arguments (api, memory)"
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


def compile_policy(source: str) -> Callable[[Any, dict[str, Any]], Any]:
    if len(source) > MAX_SOURCE_CHARS:
        raise PolicyValidationError(
            f"Generated source exceeds {MAX_SOURCE_CHARS} characters"
        )
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise PolicyValidationError(f"Syntax error: {exc}") from exc
    PolicyAstValidator().validate(tree)
    namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    exec(compile(tree, "<llm-policy>", "exec"), namespace, namespace)
    policy = namespace.get("policy")
    if not callable(policy):
        raise PolicyValidationError("policy is not callable")
    return policy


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


@dataclass
class GeneratedPolicy:
    policy_fn: Callable[[PolicyApi, dict[str, Any]], Any]
    memory: dict[str, Any] = field(default_factory=dict)

    def reset(self) -> None:
        self.memory = {}

    def act(self, state: Any) -> np.ndarray:
        action = self.policy_fn(PolicyApi(state), self.memory)
        array = np.asarray(action, dtype=np.float32)
        if array.shape != (5,):
            raise ValueError(
                f"Generated policy returned shape {array.shape}; expected (5,)"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("Generated policy returned non-finite action values")
        return array
