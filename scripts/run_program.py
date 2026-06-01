from __future__ import annotations

import argparse

from plastic_kinder.dsl.primitives import BASE_PRIMITIVES
from plastic_kinder.dsl.program import Program
from plastic_kinder.envs.kinder_env import KinderEnv
from plastic_kinder.policies.program_policy import ProgramPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="kinder/Obstruction2D-o1-v0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument(
        "--program",
        nargs="+",
        required=True,
        help="Primitive names, e.g. MoveToTargetBlockVacuum MoveToTargetSurfaceVacuum",
    )
    args = parser.parse_args()

    primitive_map = {p.name: p for p in BASE_PRIMITIVES}
    primitives = []
    for name in args.program:
        if name not in primitive_map:
            raise ValueError(f"Unknown primitive {name}. Options: {list(primitive_map)}")
        primitives.append(primitive_map[name])

    program = Program(tuple(primitives))
    policy = ProgramPolicy(program, steps_per_primitive=20)

    env = KinderEnv(args.env_id)
    obs, _ = env.reset(seed=args.seed)
    policy.reset()

    print("Running program:", program.name)

    total_reward = 0.0
    for t in range(args.max_steps):
        action = policy.act(obs, env)
        step_result = env.step(action)
        obs = step_result.obs
        total_reward += step_result.reward

        if t % 20 == 0:
            state = env.devectorize(obs)
            print(f"\nStep {t}, reward={step_result.reward}, total={total_reward}")
            print(state.pretty_str())

        if step_result.terminated or step_result.truncated:
            print("Done:", step_result)
            break

    env.close()


if __name__ == "__main__":
    main()