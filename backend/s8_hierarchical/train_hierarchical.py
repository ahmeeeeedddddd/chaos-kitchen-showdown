from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, make_agent
from backend.s3_training.episode_runner import evaluate, summarize
from backend.s3_training.train_agents import (
    CURVE_SEED,
    DEFAULT_ARTIFACTS,
    TEST_SEED,
    TrainingSchedule,
    episodes_to_converge,
    moving_average,
    write_log_csv,
)

from .hierarchical_agent import SUBGOALS, HierarchicalAgent, evaluate_hrl, run_hrl_episode

DEFAULT_HRL_DIR = DEFAULT_ARTIFACTS / "hierarchical"
CONDITIONS = ("Normal", "Rush Hour", "Low Patience")


# Train the two-level agent with the same schedule, shifts and checkpoints as the flat agents.
def train_hrl(schedule: TrainingSchedule, out: Path) -> tuple[HierarchicalAgent, dict[str, Any]]:
    cfg = KitchenConfig()
    env = ChaosKitchenEnv(cfg, seed=schedule.seed)
    eval_env = ChaosKitchenEnv(cfg, seed=CURVE_SEED)
    agent = HierarchicalAgent(
        epsilon=schedule.epsilon_start,
        epsilon_min=schedule.epsilon_min,
        epsilon_decay=schedule.epsilon_decay,
        seed=schedule.seed,
    )
    log, curve = [], []
    started_total = {g: 0 for g in SUBGOALS}
    completed_total = {g: 0 for g in SUBGOALS}
    for ep in range(1, schedule.episodes + 1):
        eps = agent.epsilon
        res, usage = run_hrl_episode(env, agent, learn=True, seed=schedule.shift_seed(ep))
        log.append(
            {
                "episode": ep,
                "reward": round(res.reward, 3),
                "success": round(res.success, 4),
                "served": res.served,
                "failed": res.failed,
                "burnt": res.burnt,
                "steps": res.steps,
                "epsilon": round(eps, 5),
                "subgoals_started": sum(usage["started"].values()),
            }
        )
        if ep > schedule.episodes - 100:  # subgoal statistics of the trained policy's late phase
            for g in SUBGOALS:
                started_total[g] += usage["started"][g]
                completed_total[g] += usage["completed"][g]
        if ep == 1 or ep % schedule.eval_every == 0 or ep == schedule.episodes:
            ev = summarize(evaluate_hrl(eval_env, agent, schedule.eval_episodes, CURVE_SEED))
            curve.append({"episode": ep, "reward": round(ev["reward"], 2), "success": round(ev["success"] * 100, 1)})

    out.mkdir(parents=True, exist_ok=True)
    agent.save(out / "hierarchical.json")
    write_log_csv(out / "hierarchical_log.csv", log)
    meta = {
        "agent": "Hierarchical",
        "episodes": schedule.episodes,
        "schedule": asdict(schedule),
        "high_states_visited": len(agent.high),
        "low_states_visited": len(agent.low),
        "convergence_episode": episodes_to_converge(curve),
        "curve": curve,
        "subgoal_usage_last_100": {
            g: {"started": started_total[g], "completed": completed_total[g]} for g in SUBGOALS
        },
    }
    (out / "hierarchical_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return agent, {"log": log, **meta}


# First episode where the moving-average training success reaches the threshold.
def episodes_to_success(log: list[dict[str, Any]], threshold: float = 0.9, window: int = 50) -> int | None:
    ma = moving_average([float(r["success"]) for r in log], window)
    return next((i + 1 for i, v in enumerate(ma) if i + 1 >= window and v >= threshold), None)


# Load a flat agent and its Task 3 training log/metrics.
def load_flat(kind: str, artifacts: Path) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    path = artifacts / f"{kind}.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run: python -m backend.s3_training.train_agents")
    agent = make_agent(kind, seed=0)
    agent.load(path)
    with (artifacts / f"{kind}_log.csv").open(encoding="utf-8") as fh:
        log = list(csv.DictReader(fh))
    metrics = json.loads((artifacts / f"{kind}_metrics.json").read_text(encoding="utf-8"))
    return agent, log, metrics


# Evaluate one agent on identical held-out shifts for each kitchen condition.
def eval_conditions(agent: Any, hrl: bool, episodes: int) -> dict[str, dict[str, float]]:
    out = {}
    for cond in CONDITIONS:
        env = ChaosKitchenEnv(KitchenConfig.for_condition(cond), seed=TEST_SEED)
        res = evaluate_hrl(env, agent, episodes, TEST_SEED) if hrl else evaluate(env, agent, episodes, TEST_SEED)
        out[cond] = {k: round(v, 3) for k, v in summarize(res).items()}
    return out


# Comparison plot: training reward, greedy checkpoints, test reward per condition.
def plot(rows: list[dict[str, Any]], logs: dict[str, list[dict[str, Any]]], path: Path, window: int = 50) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Q-Learning": "#1f77b4", "SARSA": "#ff7f0e", "Monte Carlo": "#2ca02c", "Hierarchical": "#d62728"}
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for r in rows:
        name, log = r["agent"], logs[r["agent"]]
        eps = [int(x["episode"]) for x in log]
        axes[0].plot(eps, moving_average([float(x["reward"]) for x in log], window), label=name, color=colors[name])
        axes[1].plot([p["episode"] for p in r["curve"]], [p["reward"] for p in r["curve"]], marker="o", ms=3, label=name, color=colors[name])
    width = 0.2
    for i, r in enumerate(rows):
        xs = [j + (i - 1.5) * width for j in range(len(CONDITIONS))]
        axes[2].bar(xs, [r["conditions"][c]["reward"] for c in CONDITIONS], width, label=r["agent"], color=colors[r["agent"]])
    axes[2].set_xticks(range(len(CONDITIONS)), CONDITIONS)
    titles = (
        f"Training reward ({window}-ep moving avg, same ε schedule)",
        "Greedy policy reward (checkpoint evals)",
        "Held-out test reward by condition (50 shifts)",
    )
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axes[2].set_ylim(0, 1.18 * max(r["conditions"][c]["reward"] for r in rows for c in CONDITIONS))
    axes[2].legend(fontsize=8, loc="upper center", ncol=4)
    axes[0].set_xlabel("Episode")
    axes[1].set_xlabel("Episode")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# Train HRL, evaluate it against the flat agents, and save the comparison.
def compare(schedule: TrainingSchedule, artifacts: Path, out: Path, test_episodes: int = 50) -> dict[str, Any]:
    hrl, hrl_meta = train_hrl(schedule, out)
    rows: list[dict[str, Any]] = []
    logs: dict[str, list[dict[str, Any]]] = {}
    for kind in AGENT_CLASSES:
        agent, log, metrics = load_flat(kind, artifacts)
        name = DISPLAY_NAMES[kind]
        logs[name] = log
        if metrics.get("episodes") != schedule.episodes:
            print(f"warning: {name} was trained for {metrics.get('episodes')} episodes, HRL for {schedule.episodes}")
        rows.append(
            {
                "agent": name,
                "levels": 1,
                "q_table_states": len(agent.Q),
                "q_table_entries": len(agent.Q) * agent.n_actions,
                "convergence_episode": episodes_to_converge(metrics["curve"]),
                "episodes_to_90pct_success": episodes_to_success(log),
                "curve": metrics["curve"],
                "conditions": eval_conditions(agent, False, test_episodes),
            }
        )
    logs["Hierarchical"] = hrl_meta["log"]
    rows.append(
        {
            "agent": "Hierarchical",
            "levels": 2,
            "q_table_states": len(hrl.high) + len(hrl.low),
            "q_table_entries": len(hrl.high) * len(SUBGOALS) + len(hrl.low) * 5,
            "convergence_episode": hrl_meta["convergence_episode"],
            "episodes_to_90pct_success": episodes_to_success(hrl_meta["log"]),
            "curve": hrl_meta["curve"],
            "conditions": eval_conditions(hrl, True, test_episodes),
        }
    )
    png = out / "hierarchical_vs_flat.png"
    plot(rows, logs, png)
    report = {
        "schedule": asdict(schedule),
        "test_seed": TEST_SEED,
        "test_episodes": test_episodes,
        "subgoal_usage_last_100": hrl_meta["subgoal_usage_last_100"],
        "comparison": [{k: v for k, v in r.items() if k != "curve"} for r in rows],
    }
    (out / "hierarchical_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"rows": rows, "report": report, "plot": png}


# Parse CLI flags.
def parse_args() -> argparse.Namespace:
    d = TrainingSchedule()
    p = argparse.ArgumentParser(description="Train the two-level (hierarchical) agent and compare it with the flat agents.")
    p.add_argument("--episodes", type=int, default=d.episodes, help="Use the same budget as the flat agents.")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--test-episodes", type=int, default=50)
    p.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    p.add_argument("--output-dir", default=str(DEFAULT_HRL_DIR))
    return p.parse_args()


# CLI entry point.
def main() -> None:
    args = parse_args()
    schedule = TrainingSchedule(episodes=args.episodes, seed=args.seed)
    result = compare(schedule, Path(args.artifacts_dir), Path(args.output_dir), args.test_episodes)
    print(f"Held-out test ({args.test_episodes} shifts per condition, seed {TEST_SEED}):")
    print(f"{'agent':<13}{'levels':>7}{'states':>8}{'conv@':>7}{'90%succ@':>10}  " + "  ".join(f"{c + ' reward/success':>27}" for c in CONDITIONS))
    for r in result["rows"]:
        cells = "  ".join(
            f"{r['conditions'][c]['reward']:>17.1f} /{r['conditions'][c]['success'] * 100:>6.1f}%" for c in CONDITIONS
        )
        e90 = r["episodes_to_90pct_success"]
        print(f"{r['agent']:<13}{r['levels']:>7}{r['q_table_states']:>8}{r['convergence_episode']:>7}{(e90 or '-'):>10}  {cells}")
    usage = result["report"]["subgoal_usage_last_100"]
    print("\nSubgoal usage over the last 100 training shifts (started -> completed):")
    print("  " + ", ".join(f"{g}: {u['started']}->{u['completed']}" for g, u in usage.items()))
    print(f"\nSaved {result['plot']}, hierarchical_comparison.json and the trained agent to {args.output_dir}")


if __name__ == "__main__":
    main()
