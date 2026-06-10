from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product
from typing import Any

from plastic_kinder.dsl.core import Seq, SkillBlock
from plastic_kinder.dsl.programs import (
    make_clear_obstruction_block,
    make_move_to_push_block,
    make_push_target_to_goal_block,
    obstruction_count_from_config,
)


BlockFactory = Callable[[], SkillBlock]


@dataclass(frozen=True)
class PrimitiveSymbol:
    """A terminal symbol in the program grammar."""

    name: str
    make_block: BlockFactory
    neural: bool = False


@dataclass(frozen=True)
class ProgramGrammar:
    """Bounded grammar: Program ::= Primitive | Seq(Primitive, Program)."""

    primitives: tuple[PrimitiveSymbol, ...]
    max_program_length: int

    def enumerate_programs(self) -> Iterator[Seq]:
        if self.max_program_length < 1:
            raise ValueError("max_program_length must be at least 1")
        if not self.primitives:
            raise ValueError("The grammar must contain at least one primitive")

        for length in range(1, self.max_program_length + 1):
            for symbols in product(self.primitives, repeat=length):
                names = [symbol.name for symbol in symbols]
                yield Seq(
                    blocks=[symbol.make_block() for symbol in symbols],
                    name=" ; ".join(names),
                )

    def program_count(self) -> int:
        primitive_count = len(self.primitives)
        return sum(
            primitive_count**length
            for length in range(1, self.max_program_length + 1)
        )

    def make_program(self, primitive_names: list[str]) -> Seq:
        """Instantiate one program from a sequence of terminal names."""
        symbols_by_name = {
            primitive.name: primitive for primitive in self.primitives
        }
        unknown = [
            name for name in primitive_names if name not in symbols_by_name
        ]
        if unknown:
            available = ", ".join(symbols_by_name)
            raise ValueError(
                f"Unknown grammar primitives: {unknown}. Available: {available}"
            )
        if not primitive_names:
            raise ValueError("A grammar program must contain at least one primitive")
        if len(primitive_names) > self.max_program_length:
            raise ValueError(
                f"Program length {len(primitive_names)} exceeds grammar maximum "
                f"{self.max_program_length}"
            )
        return Seq(
            blocks=[
                symbols_by_name[name].make_block()
                for name in primitive_names
            ],
            name=" ; ".join(primitive_names),
        )


def make_obstruction2d_grammar(
    cfg: dict[str, Any],
    *,
    neural_move_controller: Any | None = None,
    max_program_length: int = 3,
) -> ProgramGrammar:
    """Build the language; passing a neural controller extends its terminals."""

    obstruction_count = obstruction_count_from_config(cfg)
    clear_cfg = cfg.get("skills", {}).get("clear_obstruction", {})
    configured_parking_points = clear_cfg.get("parking_points", [])
    default_parking_point = (
        float(clear_cfg.get("parking_x", 1.30)),
        float(clear_cfg.get("parking_y", 0.60)),
    )

    parking_points: list[tuple[float, float]] = []
    for index in range(obstruction_count):
        if index < len(configured_parking_points):
            point = configured_parking_points[index]
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError(
                    "Each clear_obstruction.parking_points entry must be [x, y]"
                )
            parking_points.append((float(point[0]), float(point[1])))
        else:
            parking_points.append(default_parking_point)

    primitives = []
    for index, (parking_x, parking_y) in enumerate(parking_points):
        clear_name = (
            "ClearObstructionScripted"
            if obstruction_count == 1
            else f"ClearObstruction{index}Scripted"
        )
        primitives.append(
            PrimitiveSymbol(
                name=clear_name,
                make_block=lambda index=index,
                parking_x=parking_x,
                parking_y=parking_y,
                clear_name=clear_name: make_clear_obstruction_block(
                    cfg,
                    obstruction_index=index,
                    parking_x=parking_x,
                    parking_y=parking_y,
                    name=clear_name,
                ),
            )
        )

    primitives.extend(
        [
            PrimitiveSymbol(
                name="MoveToPushScripted",
                make_block=lambda: make_move_to_push_block(
                    cfg,
                    obstruction_count=obstruction_count,
                ),
            ),
            PrimitiveSymbol(
                name="PushTargetToGoalScripted",
                make_block=lambda: make_push_target_to_goal_block(
                    cfg,
                    obstruction_count=obstruction_count,
                ),
            ),
        ]
    )

    if neural_move_controller is not None:
        primitives.append(
            PrimitiveSymbol(
                name="MoveToPushNeural",
                make_block=lambda: make_move_to_push_block(
                    cfg,
                    controller=neural_move_controller,
                    name="MoveToPushNeural",
                    obstruction_count=obstruction_count,
                ),
                neural=True,
            )
        )

    return ProgramGrammar(
        primitives=tuple(primitives),
        max_program_length=max_program_length,
    )
