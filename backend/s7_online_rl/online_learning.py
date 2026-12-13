from __future__ import annotations

import argparse
import copy
import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, TabularAgent, make_agent
from backend.s3_training.episode_runner import EpisodeResult, evaluate, run_episode, summarize
from backend.s3_training.train_agents import DEFAULT_ARTIFACTS, moving_average

DEFAULT_ONLINE_DIR = DEFAULT_ARTIFACTS / "online"
CHECKPOINT_SEED = 70_000  # fixed greedy-evaluation shifts for each phase

# Environment changes applied partway through the run.
DRIFTS: dict[str, dict[str, Any]] = {
    # New rush pattern: rush lasts the whole shift, 3x arrivals, rush customers 40% less patient.
    "rush": dict(rush=True, rush_start=0.0, rush_end=1.0, intensity=3, rush_patience_factor=0.6),
    # Faster burning on a slower stove.
    "burn": dict(burn_time=3, cook_time=7),
    # Both at once.
    "rush+burn": dict(
        rush=True, rush_start=0.0, rush_end=1.0, intensity=3, rush_patience_factor=0.6, burn_time=3, cook_time=7
    ),
}


# Settings for one online-vs-frozen experiment.
@dataclass
class OnlineSetup:
    agents: list[str] = field(default_factory=lambda: list(AGENT_CLASSES))
    shifts: int = 600
    change_at: int = 200  # first shift played under the drifted environment
    drift: str = "rush"
    repeats: int = 5
    online_alpha: float = 0.05  # small learning rate while playing
    online_epsilon: float = 0.03  # small, constant exploration while playing
    checkpoint_every: int = 25
    checkpoint_episodes: int = 20


# Load a trained agent from the Task 3 artifacts.
def load_trained(kind: str, artifacts_dir: Path = DEFAULT_ARTIFACTS) -> TabularAgent:
    path = artifacts_dir / f"{kind}.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run: python -m backend.s3_training.train_agents")
    agent = make_agent(kind, seed=0)
    agent.load(path)
    return agent


# Turn a frozen copy into an online learner with a small learning rate and constant exploration.
def make_online(agent: TabularAgent, alpha: float, epsilon: float, seed: int) -> TabularAgent:
    online = copy.deepcopy(agent)
    online.alpha = alpha
    online.epsilon = online.epsilon_min = epsilon
    online.epsilon_decay = 1.0
    online.rng.seed(seed)
    return online


# Play one repeat: frozen and online agents on exactly the same sequence of shifts.
def run_repeat(
    base: TabularAgent, setup: OnlineSetup, repeat: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    normal_cfg = KitchenConfig()
    drift_cfg = KitchenConfig(**DRIFTS[setup.drift])
    frozen = copy.deepcopy(base)
    online = make_online(base, setup.online_alpha, setup.online_epsilon, seed=repeat)
    env_f, env_o = ChaosKitchenEnv(normal_cfg, seed=0), ChaosKitchenEnv(normal_cfg, seed=0)
    eval_env = ChaosKitchenEnv(normal_cfg, seed=CHECKPOINT_SEED)

    # The frozen policy never changes, so its greedy level per phase is computed once.
    frozen_greedy = {}
    for phase, cfg in (("before", normal_cfg), ("after", drift_cfg)):
        eval_env.configure(cfg)
        frozen_greedy[phase] = summarize(evaluate(eval_env, frozen, setup.checkpoint_episodes, CHECKPOINT_SEED))
    eval_env.configure(normal_cfg)  # checkpoints start in the original environment

    rows: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    for shift in range(1, setup.shifts + 1):
        if shift == setup.change_at:
            for env in (env_f, env_o, eval_env):
                env.configure(drift_cfg)
        seed = 1_000_000 * (repeat + 1) + shift  # identical shift for both agents
        rf: EpisodeResult = run_episode(env_f, frozen, learn=False, greedy=True, seed=seed)
        ro: EpisodeResult = run_episode(env_o, online, learn=True, greedy=False, seed=seed)
        rows.append(
            {
                "repeat": repeat,
                "shift": shift,
                "phase": "after" if shift >= setup.change_at else "before",
                "frozen_reward": round(rf.reward, 2),
                "online_reward": round(ro.reward, 2),
                "frozen_success": round(rf.success, 4),
                "online_success": round(ro.success, 4),
                "frozen_burnt": rf.burnt,
                "online_burnt": ro.burnt,
            }
        )
        if shift % setup.checkpoint_every == 0 or shift == 1:
            phase = "after" if shift >= setup.change_at else "before"
            g = summarize(evaluate(eval_env, online, setup.checkpoint_episodes, CHECKPOINT_SEED))
            checkpoints.append(
                {
                    "repeat": repeat,
                    "shift": shift,
                    "online_greedy": round(g["reward"], 2),
                    "frozen_greedy": round(frozen_greedy[phase]["reward"], 2),
                }
            )
    return rows, checkpoints


# Average a per-shift column across repeats.
def _mean_by_shift(rows: list[dict[str, Any]], key: str) -> list[float]:
    by: dict[int, list[float]] = {}
    for r in rows:
        by.setdefault(r["shift"], []).append(float(r[key]))
    return [mean(by[s]) for s in sorted(by)]


# Shifts after the change until the online moving average beats the frozen one for good.
def recovery_shift(online: list[float], frozen: list[float], change_at: int, window: int = 25) -> int | None:
    on, fr = moving_average(online, window), moving_average(frozen, window)
    start = change_at - 1 + window  # first window fully inside the new phase
    for i in range(start, len(on)):
        if all(on[j] > fr[j] for j in range(i, len(on))):
            return i + 1 - (change_at - 1)
    return None


# Run the full experiment for every requested agent.
def run_experiment(setup: OnlineSetup, artifacts_dir: Path = DEFAULT_ARTIFACTS) -> dict[str, Any]:
    results: dict[str, Any] = {"setup": asdict(setup), "drift_config": DRIFTS[setup.drift], "agents": {}}
    all_rows: list[dict[str, Any]] = []
    for kind in setup.agents:
        base = load_trained(kind, artifacts_dir)
        rows, cps = [], []
        for rep in range(setup.repeats):
            r, c = run_repeat(base, setup, rep)
            rows += r
            cps += c
        for r in rows:
            r["agent"] = DISPLAY_NAMES[kind]
        all_rows += rows

        def phase_mean(key: str, lo: int, hi: int) -> float:
            return round(mean(float(r[key]) for r in rows if lo <= r["shift"] <= hi), 2)

        c, n = setup.change_at, setup.shifts
        fr_curve, on_curve = _mean_by_shift(rows, "frozen_reward"), _mean_by_shift(rows, "online_reward")
        cp_shifts = sorted({cp["shift"] for cp in cps})
        last_greedy = [cp["online_greedy"] for cp in cps if cp["shift"] == cp_shifts[-1]]
        results["agents"][kind] = {
            "agent": DISPLAY_NAMES[kind],
            "before_change": {"frozen": phase_mean("frozen_reward", 1, c - 1), "online": phase_mean("online_reward", 1, c - 1)},
            "right_after_change_50": {
                "frozen": phase_mean("frozen_reward", c, c + 49),
                "online": phase_mean("online_reward", c, c + 49),
            },
            "end_last_100": {
                "frozen": phase_mean("frozen_reward", n - 99, n),
                "online": phase_mean("online_reward", n - 99, n),
            },
            "greedy_after_change": {
                "frozen": next(cp["frozen_greedy"] for cp in cps if cp["shift"] == cp_shifts[-1]),
                "online_final_mean": round(mean(last_greedy), 2),
                "online_final_std": round(pstdev(last_greedy), 2),
            },
            "recovery_shifts": recovery_shift(on_curve, fr_curve, c),
            "checkpoints": [
                {
                    "shift": s,
                    "online_greedy": round(mean(cp["online_greedy"] for cp in cps if cp["shift"] == s), 2),
                    "frozen_greedy": round(mean(cp["frozen_greedy"] for cp in cps if cp["shift"] == s), 2),
                }
                for s in cp_shifts
            ],
        }
    results["_rows"] = all_rows
    return results


# Two plots per agent: reward earned while playing, and greedy quality of the current policy.
def plot(results: dict[str, Any], path: Path, window: int = 25) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup = results["setup"]
    kinds = list(results["agents"])
    rows = results["_rows"]
    fig, axes = plt.subplots(len(kinds), 2, figsize=(15, 3.9 * len(kinds)), squeeze=False)
    for i, kind in enumerate(kinds):
        name = DISPLAY_NAMES[kind]
        agent_rows = [r for r in rows if r["agent"] == name]
        fr, on = _mean_by_shift(agent_rows, "frozen_reward"), _mean_by_shift(agent_rows, "online_reward")
        x = list(range(1, len(fr) + 1))
        ax = axes[i][0]
        ax.plot(x, moving_average(fr, window), label="Frozen policy", color="#7a7a7a")
        ax.plot(x, moving_average(on, window), label="Online learning", color="#d9480f")
        ax.set_title(f"{name}: reward earned while playing ({window}-shift moving avg, {setup['repeats']} repeats)", fontsize=10)
        ax2 = axes[i][1]
        cps = results["agents"][kind]["checkpoints"]
        ax2.plot([c["shift"] for c in cps], [c["frozen_greedy"] for c in cps], label="Frozen policy", color="#7a7a7a", marker="o", ms=3)
        ax2.plot([c["shift"] for c in cps], [c["online_greedy"] for c in cps], label="Online policy (greedy snapshot)", color="#d9480f", marker="o", ms=3)
        ax2.set_title(f"{name}: greedy evaluation of the current policy", fontsize=10)
        for a in (ax, ax2):
            a.axvline(setup["change_at"], color="#1c7ed6", ls="--", lw=1.2)
            a.text(setup["change_at"] + 4, a.get_ylim()[0] + 0.05 * (a.get_ylim()[1] - a.get_ylim()[0]),
                   f"environment changes ({setup['drift']})", color="#1c7ed6", fontsize=8)
            a.set_xlabel("Shift")
            a.set_ylabel("Reward")
            a.grid(alpha=0.3)
            a.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# Save JSON summary, per-shift CSV and the plot.
def save(results: dict[str, Any], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    rows = results["_rows"]
    with (out / "online_log.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["agent", *[k for k in rows[0] if k != "agent"]])
        writer.writeheader()
        writer.writerows(rows)
    summary = {k: v for k, v in results.items() if k != "_rows"}
    (out / "online_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    png = out / f"online_vs_frozen_{results['setup']['drift'].replace('+', '_')}.png"
    plot(results, png)
    return png


# Parse CLI flags.
def parse_args() -> argparse.Namespace:
    d = OnlineSetup()
    p = argparse.ArgumentParser(description="Online RL: trained agent keeps learning vs frozen copy, with a mid-run change.")
    p.add_argument("--agent", choices=[*AGENT_CLASSES, "all"], default="all")
    p.add_argument("--drift", choices=list(DRIFTS), default=d.drift)
    p.add_argument("--shifts", type=int, default=d.shifts)
    p.add_argument("--change-at", type=int, default=d.change_at)
    p.add_argument("--repeats", type=int, default=d.repeats)
    p.add_argument("--alpha", type=float, default=d.online_alpha)
    p.add_argument("--epsilon", type=float, default=d.online_epsilon)
    p.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    p.add_argument("--output-dir", default=str(DEFAULT_ONLINE_DIR))
    return p.parse_args()


# CLI entry point.
def main() -> None:
    args = parse_args()
    setup = OnlineSetup(
        agents=list(AGENT_CLASSES) if args.agent == "all" else [args.agent],
        shifts=args.shifts,
        change_at=args.change_at,
        drift=args.drift,
        repeats=args.repeats,
        online_alpha=args.alpha,
        online_epsilon=args.epsilon,
    )
    results = run_experiment(setup, Path(args.artifacts_dir))
    png = save(results, Path(args.output_dir))
    print(f"Drift '{setup.drift}' at shift {setup.change_at}: {DRIFTS[setup.drift]}")
    print(f"Online: alpha={setup.online_alpha}, epsilon={setup.online_epsilon} | {setup.repeats} repeats x {setup.shifts} shifts\n")
    print(f"{'agent':<12} {'before (F/O)':>16} {'50 after (F/O)':>16} {'last 100 (F/O)':>16} {'greedy after (F/O)':>20} {'recovery':>9}")
    for r in results["agents"].values():
        b, a, e, g = r["before_change"], r["right_after_change_50"], r["end_last_100"], r["greedy_after_change"]
        rec = r["recovery_shifts"]
        print(
            f"{r['agent']:<12} {b['frozen']:7.1f}/{b['online']:<7.1f} {a['frozen']:7.1f}/{a['online']:<7.1f} "
            f"{e['frozen']:7.1f}/{e['online']:<7.1f} {g['frozen']:9.1f}/{g['online_final_mean']:<9.1f}  "
            f"{(str(rec) + ' sh') if rec else 'never':>9}"
        )
    print(f"\nSaved {png}, online_results.json and online_log.csv to {args.output_dir}")


if __name__ == "__main__":
    main()
