from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, EnsembleAgent, make_agent
from backend.s3_training.episode_runner import evaluate, run_episode, summarize

DEFAULT_ARTIFACTS = Path("backend/artifacts")
# Monte Carlo uses more episodes by default since it does not bootstrap.
DEFAULT_EPISODES = {"q_learning": 1500, "sarsa": 1500, "monte_carlo": 4000}


# Train a single tabular agent and record its reward learning curve.
def train_single(
    kind: str,
    episodes: int | None = None,
    config: KitchenConfig | None = None,
    output_dir: str | Path = DEFAULT_ARTIFACTS,
    seed: int = 42,
    eval_every: int = 100,
) -> dict[str, Any]:
    cfg = (config or KitchenConfig()).with_updates(n_chefs=1)
    env = ChaosKitchenEnv(cfg, seed=seed)
    n_episodes = episodes or DEFAULT_EPISODES[kind]
    agent = make_agent(kind, seed=seed)
    use_es = kind == "monte_carlo"

    curve: list[dict[str, float | int]] = []
    for ep in range(1, n_episodes + 1):
        # Alternate exploring starts with normal starts for Monte Carlo ES.
        es = use_es and ep <= int(n_episodes * 0.85) and (ep % 2 == 1)
        res = run_episode(env, agent, learn=True, exploring_start=es)
        if ep == 1 or ep % eval_every == 0 or ep == n_episodes:
            eval_summary = summarize(evaluate(env, agent, episodes=10, seed=50_000))
            curve.append({"episode": ep, "reward": round(eval_summary["reward"], 2)})
        elif not es and n_episodes <= 200:
            curve.append({"episode": ep, "reward": round(res.reward, 2)})

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    agent.save(out / f"{kind}.json")
    metrics = {
        "agent": DISPLAY_NAMES[kind],
        "key": kind,
        "episodes": n_episodes,
        "states_visited": len(agent.Q),
        "curve": curve,
        "final_eval": summarize(evaluate(env, agent, episodes=30, seed=10_000)),
    }
    (out / f"{kind}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


# Train all three algorithms and save the combined ensemble metadata.
def train_all(
    episodes: int | None = None,
    config: KitchenConfig | None = None,
    output_dir: str | Path = DEFAULT_ARTIFACTS,
    seed: int = 42,
) -> dict[str, Any]:
    results = {}
    for kind in AGENT_CLASSES:
        results[kind] = train_single(kind, episodes=episodes, config=config, output_dir=output_dir, seed=seed)
    out = Path(output_dir)
    # Persist ensemble config alongside the three trained members.
    members = [make_agent(k) for k in AGENT_CLASSES]
    for k, m in zip(AGENT_CLASSES, members):
        m.load(out / f"{k}.json")
    EnsembleAgent(members).save(out)
    return results


# Parse CLI flags for single-chef agent training.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Chaos Kitchen single-chef RL agents.")
    parser.add_argument("--agent", choices=[*AGENT_CLASSES, "all"], default="all")
    parser.add_argument("--episodes", type=int, default=None, help="Override episode count per agent.")
    parser.add_argument("--output-dir", default=str(DEFAULT_ARTIFACTS))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# CLI entry point.
def main() -> None:
    args = parse_args()
    if args.agent == "all":
        summary = train_all(episodes=args.episodes, output_dir=args.output_dir, seed=args.seed)
        for k, m in summary.items():
            ev = m["final_eval"]
            print(
                f"{k:12s} | ep={m['episodes']:4d} | states={m['states_visited']:4d} | "
                f"reward={ev['reward']:6.1f} | served={ev['served']:4.2f} | success={ev['success']*100:5.1f}%"
            )
    else:
        m = train_single(args.agent, episodes=args.episodes, output_dir=args.output_dir, seed=args.seed)
        ev = m["final_eval"]
        print(
            f"{args.agent:12s} | ep={m['episodes']:4d} | states={m['states_visited']:4d} | "
            f"reward={ev['reward']:6.1f} | served={ev['served']:4.2f} | success={ev['success']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
