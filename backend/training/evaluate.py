"""CLI stub for evaluating trained Chaos Kitchen RL agents."""

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained Chaos Kitchen RL agents.")
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes per agent.",
    )
    parser.add_argument(
        "--condition",
        choices=["Normal", "Rush Hour", "Low Patience"],
        default="Normal",
        help="Evaluation kitchen condition.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="backend/artifacts",
        help="Directory containing trained Q-tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: Load trained agents, run args.episodes evaluation episodes under args.condition,
    # and report average reward, success rate, and average steps.
    print(
        f"[STUB] Would evaluate all agents for {args.episodes} episodes "
        f"({args.condition}) from {args.artifacts_dir}"
    )


if __name__ == "__main__":
    main()
