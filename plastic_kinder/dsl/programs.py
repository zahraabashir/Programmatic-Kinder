from __future__ import annotations

from collections.abc import Callable
from typing import Any

from plastic_kinder.dsl.controllers import NeuralController
from plastic_kinder.dsl.core import Seq, SkillBlock
from plastic_kinder.dsl.predicates import (
    corridor_clear,
    obstruction_at_parking_point,
    target_at_goal,
    target_ready_to_push,
    vacuum_is_off,
)
from plastic_kinder.dsl.primitives import (
    ClearObstructionController,
    MoveToPushPoseController,
    PushTargetToGoalController,
)


def make_clear_obstruction_block(cfg: dict[str, Any]) -> SkillBlock:
    pred_cfg = cfg.get("predicates", {})
    clear_cfg = cfg.get("skills", {}).get("clear_obstruction", {})
    return SkillBlock(
        name="ClearObstructionScripted",
        controller=ClearObstructionController(
            speed=clear_cfg.get("speed", 0.03),
            align_eps=clear_cfg.get("align_eps", 0.02),
            contact_eps=clear_cfg.get("contact_eps", 0.015),
            suction_overlap=clear_cfg.get("suction_overlap", 0.01),
            approach_clearance=clear_cfg.get("approach_clearance", 0.15),
            parking_x=clear_cfg.get("parking_x", 1.30),
            parking_y=clear_cfg.get("parking_y", 0.60),
            attach_steps=clear_cfg.get("attach_steps", 5),
            release_steps=clear_cfg.get("release_steps", 5),
            darm=clear_cfg.get("darm", 0.0),
        ),
        success_predicate=lambda s: (
            corridor_clear(s, margin=pred_cfg.get("corridor_margin", 0.10))
            and obstruction_at_parking_point(
                s,
                parking_x=clear_cfg.get("parking_x", 1.30),
                parking_y=clear_cfg.get("parking_y", 0.60),
                eps=clear_cfg.get("parking_eps", 0.05),
            )
            and vacuum_is_off(s)
        ),
        max_steps=clear_cfg.get("max_steps", 100),
        initial_success_predicate=lambda s: corridor_clear(
            s, margin=pred_cfg.get("corridor_margin", 0.10)
        ),
    )


def make_move_to_push_block(
    cfg: dict[str, Any],
    *,
    controller: Any | None = None,
    name: str = "MoveToPushScripted",
) -> SkillBlock:
    pred_cfg = cfg.get("predicates", {})
    move_cfg = cfg.get("skills", {}).get("move_to_push_pose", {})
    if controller is None:
        controller = MoveToPushPoseController(
            speed=move_cfg.get("speed", 0.04),
            align_eps=move_cfg.get("align_eps", 0.02),
            contact_eps=move_cfg.get("contact_eps", 0.003),
            suction_overlap=move_cfg.get("suction_overlap", 0.003),
            approach_clearance=move_cfg.get("approach_clearance", 0.15),
            attach_steps=move_cfg.get("attach_steps", 5),
            darm=move_cfg.get("darm", 0.0),
        )
    return SkillBlock(
        name=name,
        controller=controller,
        success_predicate=lambda s: target_ready_to_push(
            s,
            align_eps=move_cfg.get("align_eps", 0.02),
            contact_eps=move_cfg.get("contact_eps", 0.003),
            suction_overlap=move_cfg.get("suction_overlap", 0.003),
        ),
        max_steps=move_cfg.get("max_steps", 80),
        precondition=lambda s: corridor_clear(
            s, margin=pred_cfg.get("corridor_margin", 0.10)
        ),
    )


def make_push_target_to_goal_block(cfg: dict[str, Any]) -> SkillBlock:
    pred_cfg = cfg.get("predicates", {})
    skill_cfg = cfg.get("skills", {})
    move_cfg = skill_cfg.get("move_to_push_pose", {})
    push_cfg = skill_cfg.get("push_target_to_goal", {})
    return SkillBlock(
        name="PushTargetToGoalScripted",
        controller=PushTargetToGoalController(
            speed=push_cfg.get("speed", 0.035),
            vacuum=push_cfg.get("vacuum", 1.0),
        ),
        success_predicate=lambda s: target_at_goal(
            s, eps=pred_cfg.get("target_goal_eps", 0.06)
        ),
        max_steps=push_cfg.get("max_steps", 150),
        precondition=lambda s: corridor_clear(
            s, margin=pred_cfg.get("corridor_margin", 0.10)
        )
        and target_ready_to_push(
            s,
            align_eps=move_cfg.get("align_eps", 0.02),
            contact_eps=move_cfg.get("contact_eps", 0.003),
            suction_overlap=move_cfg.get("suction_overlap", 0.003),
        ),
    )


def make_obstruction2d_scripted_program(cfg: dict[str, Any]) -> Seq:
    """Fully scripted baseline A, assembled from DSL terminals."""
    return Seq(
        blocks=[
            make_clear_obstruction_block(cfg),
            make_move_to_push_block(cfg),
            make_push_target_to_goal_block(cfg),
        ],
        name="Obstruction2D_scripted",
    )


def make_obstruction2d_neural_push_program(
    cfg: dict[str, Any],
    policy: Callable[[Any], Any],
) -> Seq:
    """A' baseline: same symbolic program, neural replacement for push leaf."""
    pred_cfg = cfg.get("predicates", {})
    skill_cfg = cfg.get("skills", {})

    clear_cfg = skill_cfg.get("clear_obstruction", {})
    move_cfg = skill_cfg.get("move_to_push_pose", {})
    push_cfg = skill_cfg.get("push_target_to_goal", {})
    neural_cfg = cfg.get("neural", {})

    return Seq(
        blocks=[
            SkillBlock(
                name="ClearObstruction_scripted",
                controller=ClearObstructionController(
                    speed=clear_cfg.get("speed", 0.03),
                    align_eps=clear_cfg.get("align_eps", 0.02),
                    contact_eps=clear_cfg.get("contact_eps", 0.015),
                    suction_overlap=clear_cfg.get("suction_overlap", 0.01),
                    approach_clearance=clear_cfg.get("approach_clearance", 0.15),
                    parking_x=clear_cfg.get("parking_x", 1.30),
                    parking_y=clear_cfg.get("parking_y", 0.60),
                    attach_steps=clear_cfg.get("attach_steps", 5),
                    release_steps=clear_cfg.get("release_steps", 5),
                    darm=clear_cfg.get("darm", 0.0),
                ),
                success_predicate=lambda s: (
                    corridor_clear(
                        s, margin=pred_cfg.get("corridor_margin", 0.10)
                    )
                    and obstruction_at_parking_point(
                        s,
                        parking_x=clear_cfg.get("parking_x", 1.30),
                        parking_y=clear_cfg.get("parking_y", 0.60),
                        eps=clear_cfg.get("parking_eps", 0.05),
                    )
                    and vacuum_is_off(s)
                ),
                max_steps=clear_cfg.get("max_steps", 100),
                initial_success_predicate=lambda s: corridor_clear(
                    s, margin=pred_cfg.get("corridor_margin", 0.10)
                ),
            ),
            SkillBlock(
                name="MoveToPushPose_scripted",
                controller=MoveToPushPoseController(
                    speed=move_cfg.get("speed", 0.04),
                    align_eps=move_cfg.get("align_eps", 0.02),
                    contact_eps=move_cfg.get("contact_eps", 0.003),
                    suction_overlap=move_cfg.get("suction_overlap", 0.003),
                    approach_clearance=move_cfg.get("approach_clearance", 0.15),
                    attach_steps=move_cfg.get("attach_steps", 5),
                    darm=move_cfg.get("darm", 0.0),
                ),
                success_predicate=lambda s: target_ready_to_push(
                    s,
                    align_eps=move_cfg.get("align_eps", 0.02),
                    contact_eps=move_cfg.get("contact_eps", 0.003),
                    suction_overlap=move_cfg.get("suction_overlap", 0.003),
                ),
                max_steps=move_cfg.get("max_steps", 80),
                precondition=lambda s: corridor_clear(
                    s, margin=pred_cfg.get("corridor_margin", 0.10)
                ),
            ),
            SkillBlock(
                name="PushTargetToGoal_neural",
                controller=NeuralController(
                    policy=policy,
                    output_mode=neural_cfg.get("output_mode", "xy"),
                    fixed_dtheta=neural_cfg.get("fixed_dtheta", 0.0),
                    fixed_darm=neural_cfg.get("fixed_darm", 0.0),
                    fixed_vacuum=neural_cfg.get("fixed_vacuum", 1.0),
                ),
                success_predicate=lambda s: target_at_goal(
                    s, eps=pred_cfg.get("target_goal_eps", 0.06)
                ),
                max_steps=push_cfg.get("max_steps", 150),
                precondition=lambda s: corridor_clear(
                    s, margin=pred_cfg.get("corridor_margin", 0.10)
                )
                and target_ready_to_push(
                    s,
                    align_eps=move_cfg.get("align_eps", 0.02),
                    contact_eps=move_cfg.get("contact_eps", 0.003),
                    suction_overlap=move_cfg.get("suction_overlap", 0.003),
                ),
            ),
        ],
        name="Obstruction2D_neural_push",
    )


def make_obstruction2d_neural_move_program(
    cfg: dict[str, Any],
    controller: Any,
) -> Seq:
    """A' program with only MoveToPushPose replaced by a neural controller."""
    return Seq(
        blocks=[
            make_clear_obstruction_block(cfg),
            make_move_to_push_block(
                cfg,
                controller=controller,
                name="MoveToPushNeural",
            ),
            make_push_target_to_goal_block(cfg),
        ],
        name="Obstruction2D_neural_move",
    )
