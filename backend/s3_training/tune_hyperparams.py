from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES
from backend.s3_training.episode_runner import evaluate, summarize
from backend.s3_training.train_agents import DEFAULT_ARTIFACTS, HYPERPARAMS_FILE, TrainingSchedule, train_agent

# Identical search space and budget for every algorithm (fairness).
ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3)
GAMMAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
VALIDATION_SEED = 30_000  # tuning is scored on shifts disjoint from the final test seeds (10_000)


# Train one (agent, alpha, gamma, seed) configuration briefly and score its greedy policy.
def _trial(args: tuple[str, float, float, int, int, int]) -> dict[str, Any]:
    kind, alpha, gamma, seed, episodes, val_episodes = args
    schedule = TrainingSchedule(episodes=episodes, seed=seed, eval_every=10**9, eval_episodes=1)
    agent, log, _ = train_agent(kind, {"alpha": alpha, "gamma": gamma}, schedule)
    env = ChaosKitchenEnv(KitchenConfig(), seed=VALIDATION_SEED)
    ev = summarize(evaluate(env, agent, episodes=val_episodes, seed=VALIDATION_SEED))
    tail = log[-max(1, episodes // 10) :]
    return {
        "agent": kind,
        "alpha": alpha,
        "gamma": gamma,
        "seed": seed,
        "val_reward": round(ev["reward"], 2),
        "val_success": round(ev["success"], 4),
        "val_served": round(ev["served"], 2),
        "train_tail_reward": round(mean(r["reward"] for r in tail), 2),
    }


# Grid-search alpha x gamma per algorithm; pick the best mean validation reward across seeds.
def tune(
    agents: list[str],
    episodes: int = 1500,
    seeds: tuple[int, ...] = (1, 2),
    val_episodes: int = 20,
    output_dir: str | Path = DEFAULT_ARTIFACTS,
    workers: int | None = None,
) -> dict[str, Any]:
    jobs = [
        (k, a, g, s, episodes, val_episodes) for k in agents for a, g in itertools.product(ALPHAS, GAMMAS) for s in seeds
    ]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        trials = list(pool.map(_trial, jobs, chunksize=1))

    grouped: dict[tuple[str, float, float], list[dict[str, Any]]] = {}
    for t in trials:
        grouped.setdefault((t["agent"], t["alpha"], t["gamma"]), []).append(t)
    table = [
        {
            "agent": k,
            "alpha": a,
            "gamma": g,
            "val_reward_mean": round(mean(r["val_reward"] for r in rs), 2),
            "val_reward_std": round(pstdev([r["val_reward"] for r in rs]), 2),
            "val_success_mean": round(mean(r["val_success"] for r in rs), 4),
            "val_served_mean": round(mean(r["val_served"] for r in rs), 2),
        }
        for (k, a, g), rs in grouped.items()
    ]
    table.sort(key=lambda r: (r["agent"], -r["val_reward_mean"]))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "tuning_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    path = out / HYPERPARAMS_FILE
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    best = dict(previous.get("best", {}))
    for k in agents:
        top = next(r for r in table if r["agent"] == k)
        best[k] = {"alpha": top["alpha"], "gamma": top["gamma"]}
    result = {
        "best": best,
        "search": {
            "alphas": list(ALPHAS),
            "gammas": list(GAMMAS),
            "episodes": episodes,
            "seeds": list(seeds),
            "validation_episodes": val_episodes,
            "validation_seed": VALIDATION_SEED,
            "schedule": "shared TrainingSchedule defaults (epsilon 1.0 -> 0.05, decay 0.998)",
        },
        "top5": {k: [r for r in table if r["agent"] == k][:5] for k in agents},
    }
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# Parse CLI flags.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid-search alpha/gamma for each algorithm under the same budget.")
    parser.add_argument("--agent", choices=[*AGENT_CLASSES, "all"], default="all")
    parser.add_argument("--episodes", type=int, default=1500, help="Training episodes per trial.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--val-episodes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_ARTIFACTS))
    return parser.parse_args()


# CLI entry point.
def main() -> None:
    args = parse_args()
    agents = list(AGENT_CLASSES) if args.agent == "all" else [args.agent]
    n = len(agents) * len(ALPHAS) * len(GAMMAS) * len(args.seeds)
    print(f"Running {n} trials ({args.episodes} episodes each)...", flush=True)
    result = tune(agents, args.episodes, tuple(args.seeds), args.val_episodes, args.output_dir, args.workers)
    for k in agents:
        print(f"\n{DISPLAY_NAMES[k]} - top configurations (validation shifts):")
        for r in result["top5"][k]:
            print(
                f"  alpha={r['alpha']:<5} gamma={r['gamma']:<5} reward={r['val_reward_mean']:7.1f} "
                f"(+/-{r['val_reward_std']:5.1f}) served={r['val_served_mean']:4.2f} success={r['val_success_mean'] * 100:5.1f}%"
            )
    print(f"\nSaved best hyperparameters to {Path(args.output_dir) / HYPERPARAMS_FILE}")


if __name__ == "__main__":
    main()
