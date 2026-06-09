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


def make_obstruction2d_grammar(
    cfg: dict[str, Any],
    *,
    neural_move_controller: Any | None = None,
    max_program_length: int = 3,
) -> ProgramGrammar:
    """Build the language; passing a neural controller extends its terminals."""

    primitives = [
        PrimitiveSymbol(
            name="ClearObstructionScripted",
            make_block=lambda: make_clear_obstruction_block(cfg),
        ),
        PrimitiveSymbol(
            name="MoveToPushScripted",
            make_block=lambda: make_move_to_push_block(cfg),
        ),
        PrimitiveSymbol(
            name="PushTargetToGoalScripted",
            make_block=lambda: make_push_target_to_goal_block(cfg),
        ),
    ]

    if neural_move_controller is not None:
        primitives.append(
            PrimitiveSymbol(
                name="MoveToPushNeural",
                make_block=lambda: make_move_to_push_block(
                    cfg,
                    controller=neural_move_controller,
                    name="MoveToPushNeural",
                ),
                neural=True,
            )
        )

    return ProgramGrammar(
        primitives=tuple(primitives),
        max_program_length=max_program_length,
    )
