from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, EnsembleAgent, make_agent
from backend.s3_training.episode_runner import evaluate, run_episode, summarize

DEFAULT_MULTI_DIR = Path("backend/artifacts/multi_agent")
DEFAULT_EPISODES = {"q_learning": 2500, "sarsa": 2500, "monte_carlo": 4500}


# Train two cooperative independent learners (chef 0 & chef 1) sharing team rewards.
def train_team(
    kind: str = "q_learning",
    episodes: int | None = None,
    config: KitchenConfig | None = None,
    output_dir: str | Path = DEFAULT_MULTI_DIR,
    seed: int = 42,
    eval_every: int = 250,
) -> dict[str, Any]:
    cfg = (config or KitchenConfig()).with_updates(n_chefs=2)
    env = ChaosKitchenEnv(cfg, seed=seed)
    n_episodes = episodes or DEFAULT_EPISODES[kind]
    # Two independent Q-tables, slightly slower decay for the larger 2-chef state space.
    chefs = [
        make_agent(kind, seed=seed + i, epsilon_decay=0.997 if kind != "monte_carlo" else 0.998)
        for i in range(2)
    ]
    use_es = kind == "monte_carlo"

    curve: list[dict[str, float | int]] = []
    for ep in range(1, n_episodes + 1):
        es = use_es and ep <= int(n_episodes * 0.85) and (ep % 2 == 1)
        run_episode(env, chefs, learn=True, exploring_start=es)
        if ep == 1 or ep % eval_every == 0 or ep == n_episodes:
            ev = summarize(evaluate(env, chefs, episodes=10, seed=60_000))
            curve.append({"episode": ep, "reward": round(ev["team_reward"], 2)})

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, ag in enumerate(chefs):
        ag.save(out / f"{kind}_chef{i}.json")
    final_eval = summarize(evaluate(env, chefs, episodes=30, seed=20_000))
    metrics = {
        "agent": DISPLAY_NAMES[kind],
        "key": kind,
        "chefs": 2,
        "episodes": n_episodes,
        "states_visited": [len(c.Q) for c in chefs],
        "curve": curve,
        "final_eval": final_eval,
    }
    (out / f"{kind}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


# Load a trained two-chef team for each algorithm (plus two-chef Ensemble).
def load_trained_teams(artifacts_dir: str | Path = DEFAULT_MULTI_DIR) -> dict[str, list[Any]]:
    root = Path(artifacts_dir)
    teams: dict[str, list[Any]] = {}
    for key in AGENT_CLASSES:
        pair = []
        for i in range(2):
            ag = make_agent(key, seed=i)
            path = root / f"{key}_chef{i}.json"
            if path.exists():
                ag.load(path)
            pair.append(ag)
        teams[DISPLAY_NAMES[key]] = pair
    # Ensemble per chef: chef 0 votes across chef-0 tables, chef 1 across chef-1 tables.
    teams["Ensemble"] = [
        EnsembleAgent([teams["Q-Learning"][i], teams["SARSA"][i], teams["Monte Carlo"][i]], seed=i)
        for i in range(2)
    ]
    return teams


# Parse CLI flags for two-chef cooperative training.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train two cooperative chefs in Chaos Kitchen.")
    parser.add_argument("--agent", choices=[*AGENT_CLASSES, "all"], default="all")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_MULTI_DIR))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# CLI entry point.
def main() -> None:
    args = parse_args()
    kinds = list(AGENT_CLASSES) if args.agent == "all" else [args.agent]
    for kind in kinds:
        m = train_team(kind, episodes=args.episodes, output_dir=args.output_dir, seed=args.seed)
        ev = m["final_eval"]
        print(
            f"2-chef {kind:12s} | ep={m['episodes']:4d} | team_r={ev['team_reward']:6.1f} | "
            f"served={ev['served']:4.2f} | collisions={ev['collisions']:4.2f} | success={ev['success']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
