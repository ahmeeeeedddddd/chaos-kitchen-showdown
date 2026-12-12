from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s1_environment.kitchen_config import Condition
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, EnsembleAgent, RandomAgent, make_agent
from backend.s3_training.episode_runner import evaluate, summarize

DEFAULT_ARTIFACTS = Path("backend/artifacts")


# Load all trained single-chef agents from disk (or empty defaults if missing).
def load_trained_agents(artifacts_dir: str | Path = DEFAULT_ARTIFACTS) -> dict[str, Any]:
    root = Path(artifacts_dir)
    loaded = {}
    for key in AGENT_CLASSES:
        agent = make_agent(key, seed=0)
        path = root / f"{key}.json"
        if path.exists():
            agent.load(path)
        loaded[DISPLAY_NAMES[key]] = agent
    loaded["Ensemble"] = EnsembleAgent(
        [loaded["Q-Learning"], loaded["SARSA"], loaded["Monte Carlo"]], seed=0
    )
    meta = root / "ensemble.json"
    if meta.exists():
        loaded["Ensemble"].mode = json.loads(meta.read_text(encoding="utf-8")).get("mode", "Majority Voting")
    return loaded


# Estimate convergence episode (first point reaching 85% of best curve reward).
def _convergence_episode(curve: list[dict[str, Any]]) -> int:
    if not curve:
        return 0
    best = max(p["reward"] for p in curve)
    first = curve[0]["reward"]
    threshold = first + 0.85 * (best - first)
    for point in curve:
        if point["reward"] >= threshold:
            return int(point["episode"])
    return int(curve[-1]["episode"])


# Evaluate all agents (and optionally Random) under a kitchen condition.
def evaluate_all(
    episodes: int = 50,
    condition: Condition = "Normal",
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS,
    include_random: bool = False,
    seed: int = 10_000,
) -> list[dict[str, Any]]:
    root = Path(artifacts_dir)
    env = ChaosKitchenEnv(KitchenConfig.for_condition(condition, n_chefs=1), seed=seed)
    agents = load_trained_agents(root)
    if include_random:
        agents = {"Random": RandomAgent(seed=seed), **agents}

    key_for = {v: k for k, v in DISPLAY_NAMES.items()}
    rows: list[dict[str, Any]] = []
    for name, agent in agents.items():
        stats = summarize(evaluate(env, agent, episodes=episodes, seed=seed))
        # Load saved training curve when available; for Ensemble average member curves.
        curve: list[dict[str, Any]] = []
        if name in key_for:
            mpath = root / f"{key_for[name]}_metrics.json"
            if mpath.exists():
                curve = json.loads(mpath.read_text(encoding="utf-8")).get("curve", [])
        elif name == "Ensemble":
            member_curves = []
            for k in AGENT_CLASSES:
                mpath = root / f"{k}_metrics.json"
                if mpath.exists():
                    member_curves.append(json.loads(mpath.read_text(encoding="utf-8")).get("curve", []))
            if member_curves:
                shortest = min(len(c) for c in member_curves)
                curve = [
                    {
                        "episode": member_curves[0][i]["episode"],
                        "reward": round(sum(c[i]["reward"] for c in member_curves) / len(member_curves), 2),
                    }
                    for i in range(shortest)
                ]
        if not curve:
            curve = [{"episode": 1, "reward": round(stats["reward"], 2)}, {"episode": episodes, "reward": round(stats["reward"], 2)}]
        rows.append(
            {
                "agent": name,
                "reward": round(stats["reward"], 2),
                "success": round(stats["success"] * 100.0, 1),
                "steps": round(stats["steps"], 1),
                "satisfaction": round(stats["satisfaction"], 2),
                "served": round(stats["served"], 2),
                "failed": round(stats["failed"], 2),
                "burnt": round(stats["burnt"], 2),
                "convergence": _convergence_episode(curve),
                "curve": curve,
            }
        )
    return rows


# Parse CLI flags for evaluation.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Chaos Kitchen RL agents.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--condition", choices=["Normal", "Rush Hour", "Low Patience"], default="Normal")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    parser.add_argument("--agent", choices=["all", "random"], default="all")
    return parser.parse_args()


# CLI entry point.
def main() -> None:
    args = parse_args()
    if args.agent == "random":
        env = ChaosKitchenEnv(KitchenConfig.for_condition(args.condition, n_chefs=1), seed=10_000)
        stats = summarize(evaluate(env, RandomAgent(seed=0), episodes=args.episodes, seed=10_000))
        print(
            f"Random       | reward={stats['reward']:7.2f} | served={stats['served']:4.2f} | "
            f"success={stats['success']*100:5.1f}% | steps={stats['steps']:5.1f}"
        )
        return

    rows = evaluate_all(
        episodes=args.episodes,
        condition=args.condition,
        artifacts_dir=args.artifacts_dir,
        include_random=True,
    )
    print(f"Evaluation ({args.episodes} episodes, condition={args.condition}):")
    for r in rows:
        print(
            f"{r['agent']:12s} | reward={r['reward']:7.2f} | served={r['served']:4.2f} | "
            f"success={r['success']:5.1f}% | sat={r['satisfaction']:4.2f} | conv={r['convergence']:4d}"
        )


if __name__ == "__main__":
    main()
