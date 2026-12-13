from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from backend.s1_environment import DIFFICULTY_PROFILES, ChaosKitchenEnv, DifficultyController, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, EnsembleAgent, RandomAgent, make_agent
from backend.s3_training.episode_runner import evaluate, run_episode, summarize
from backend.s3_training.train_agents import DEFAULT_ARTIFACTS, TEST_SEED


def _load_agents(artifacts_dir: Path) -> dict[str, Any]:
    agents: dict[str, Any] = {}
    for key in AGENT_CLASSES:
        path = artifacts_dir / f"{key}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run train_agents first.")
        ag = make_agent(key, seed=0)
        ag.load(path)
        agents[DISPLAY_NAMES[key]] = ag
    agents["Ensemble"] = EnsembleAgent(
        [agents["Q-Learning"], agents["SARSA"], agents["Monte Carlo"]],
        mode="Majority Voting",
        seed=0,
    )
    return agents


def evaluate_difficulty_levels(
    agents: dict[str, Any],
    episodes: int = 30,
    seed: int = TEST_SEED,
) -> list[dict[str, Any]]:
    """Compare trained agents across all 5 static difficulty levels."""
    rows: list[dict[str, Any]] = []
    ctrl = DifficultyController()
    for level in sorted(DIFFICULTY_PROFILES):
        ctrl.reset(level=level)
        cfg = ctrl.apply_to_config(KitchenConfig(n_chefs=1))
        env = ChaosKitchenEnv(cfg, seed=seed)
        profile = DIFFICULTY_PROFILES[level]
        for name in ("Q-Learning", "SARSA", "Monte Carlo", "Ensemble"):
            s = summarize(evaluate(env, agents[name], episodes=episodes, seed=seed))
            rows.append(
                {
                    "level": level,
                    "label": profile["label"],
                    "arrivalRate": cfg.arrival_rate,
                    "patience": f"{cfg.patience_min}-{cfg.patience_max}",
                    "burnTime": cfg.burn_time,
                    "agent": name,
                    "reward": round(s["reward"], 2),
                    "success": round(s["success"] * 100.0, 1),
                    "served": round(s["served"], 2),
                    "failed": round(s["failed"], 2),
                }
            )
    return rows


def run_adaptive_trajectory(
    ensemble: Any,
    episodes: int = 45,
    seed: int = 20_000,
) -> dict[str, Any]:
    """Run an adaptive shift sequence showing downward and upward difficulty adaptation."""
    ctrl = DifficultyController(initial_level=3, window_size=4, min_episodes=3, cooldown_episodes=3)
    weak_agent = RandomAgent(seed=seed)
    env = ChaosKitchenEnv(ctrl.apply_to_config(), seed=seed)

    history: list[dict[str, Any]] = []
    # Phase 1 (ep 1..12): untrained/weak chef causes difficulty to drop from Normal -> Relaxed.
    # Phase 2 (ep 13..episodes): trained Ensemble excels and pushes difficulty up to Chaos.
    switch_ep = min(12, max(6, episodes // 4))

    for ep in range(1, episodes + 1):
        cfg = ctrl.apply_to_config(KitchenConfig(n_chefs=1))
        env.configure(cfg)
        active_policy = "Random (Struggling)" if ep <= switch_ep else "Ensemble (Trained)"
        agent = weak_agent if ep <= switch_ep else ensemble
        res = run_episode(env, agent, learn=False, greedy=True, seed=seed + ep)

        level_before = ctrl.level
        label_before = ctrl.label
        transition = ctrl.record_episode(res.reward, res.success)
        avg_r, avg_s = ctrl.recent_metrics()

        history.append(
            {
                "episode": ep,
                "policy": active_policy,
                "level": level_before,
                "label": label_before,
                "newLevel": ctrl.level,
                "newLabel": ctrl.label,
                "reward": round(res.reward, 2),
                "success": round(res.success * 100.0, 1),
                "served": res.served,
                "failed": res.failed,
                "arrivalRate": cfg.arrival_rate,
                "patienceMin": cfg.patience_min,
                "patienceMax": cfg.patience_max,
                "burnTime": cfg.burn_time,
                "rollingAvgReward": round(avg_r, 2),
                "rollingSuccessRate": round(avg_s * 100.0, 1),
                "transition": transition.direction if transition else "",
            }
        )

    return {
        "episodes": episodes,
        "switchEpisode": switch_ep,
        "history": history,
        "transitions": [t.to_dict() for t in ctrl.transitions],
        "finalStatus": ctrl.status(enabled=True),
    }


def _plot_adaptive(
    level_rows: list[dict[str, Any]],
    traj: dict[str, Any],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Static performance across difficulty levels 1..5
    levels = sorted({r["level"] for r in level_rows})
    labels = [DIFFICULTY_PROFILES[lv]["label"] for lv in levels]
    colors = {"Q-Learning": "#e07a38", "SARSA": "#3b82b6", "Monte Carlo": "#d9a430", "Ensemble": "#2f8f6b"}
    for ag, col in colors.items():
        ys = [next(r["reward"] for r in level_rows if r["level"] == lv and r["agent"] == ag) for lv in levels]
        axes[0].plot(labels, ys, marker="o", linewidth=2.4 if ag == "Ensemble" else 1.6, label=ag, color=col)
    axes[0].set_title("Agent Reward Across Static Difficulty Levels", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Average Episode Reward")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    # Right: Dynamic adaptation trace (episode reward + active difficulty level)
    hist = traj["history"]
    eps = [h["episode"] for h in hist]
    rewards = [h["reward"] for h in hist]
    lvl_trace = [h["newLevel"] for h in hist]

    ax1 = axes[1]
    ax2 = ax1.twinx()
    ax1.plot(eps, rewards, color="#3b82b6", linewidth=1.6, alpha=0.85, label="Episode Reward")
    ax1.axvline(traj["switchEpisode"] + 0.5, color="#666", linestyle="--", linewidth=1.1, label="Switch to Trained Ensemble")
    ax2.step(eps, lvl_trace, where="post", color="#2f8f6b", linewidth=2.6, label="Difficulty Level (1-5)")

    for tr in traj["transitions"]:
        marker = "^" if tr["direction"] == "up" else "v"
        col = "#16a34a" if tr["direction"] == "up" else "#dc2626"
        ax2.scatter([tr["episode"]], [tr["new_level"]], color=col, marker=marker, s=65, zorder=5)

    ax1.set_title("Dynamic Difficulty Adaptation Trajectory", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Reward", color="#3b82b6")
    ax2.set_ylabel("Difficulty Level (1=Relaxed .. 5=Chaos)", color="#2f8f6b")
    ax2.set_ylim(0.5, 5.5)
    ax2.set_yticks([1, 2, 3, 4, 5])
    ax1.grid(alpha=0.25)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_adaptive_experiments(
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS,
    level_episodes: int = 30,
    traj_episodes: int = 45,
) -> dict[str, Any]:
    root = Path(artifacts_dir)
    agents = _load_agents(root)
    level_rows = evaluate_difficulty_levels(agents, episodes=level_episodes)
    traj = run_adaptive_trajectory(agents["Ensemble"], episodes=traj_episodes)

    plot_path = root / "plots" / "adaptive_difficulty.png"
    _plot_adaptive(level_rows, traj, plot_path)
    docs_fig = Path("docs/figures")
    docs_fig.mkdir(parents=True, exist_ok=True)
    shutil.copy2(plot_path, docs_fig / "adaptive_difficulty.png")

    report = {
        "levelComparison": level_rows,
        "trajectory": traj,
        "plotUrl": "/api/plots/adaptive_difficulty.png",
    }
    (root / "adaptive_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with (root / "adaptive_history.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(traj["history"][0]))
        w.writeheader()
        w.writerows(traj["history"])

    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Task 8 adaptive difficulty comparisons and trajectory.")
    p.add_argument("--level-episodes", type=int, default=30)
    p.add_argument("--traj-episodes", type=int, default=45)
    p.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rep = run_adaptive_experiments(args.artifacts_dir, args.level_episodes, args.traj_episodes)
    print(f"Saved adaptive_report.json, adaptive_history.csv, and adaptive_difficulty.png to {args.artifacts_dir}")
    print(f"Transitions observed ({len(rep['trajectory']['transitions'])}):")
    for t in rep["trajectory"]["transitions"]:
        print(
            f"  ep {t['episode']:2d}: Lv.{t['prev_level']} ({t['prev_label']}) -> "
            f"Lv.{t['new_level']} ({t['new_label']}) [{t['direction']}] | {t['reason']}"
        )


if __name__ == "__main__":
    main()
