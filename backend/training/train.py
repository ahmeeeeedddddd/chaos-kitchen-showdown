"""CLI stub for training Chaos Kitchen RL agents."""

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Chaos Kitchen RL agent.")
    parser.add_argument(
        "--agent",
        choices=["q_learning", "sarsa", "monte_carlo", "all"],
        default="q_learning",
        help="Agent algorithm to train.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
        help="Number of training episodes.",
    )
    parser.add_argument(
        "--output-dir",
        default="backend/artifacts",
        help="Directory to save trained Q-tables and training metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: Instantiate ChaosKitchenEnv and selected agent(s), run training loop
    # for args.episodes, log per-episode reward/steps, and save artifacts.
    print(f"[STUB] Would train {args.agent} for {args.episodes} episodes -> {args.output_dir}")


if __name__ == "__main__":
    main()
