from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, EnsembleAgent, TabularAgent, make_agent
from backend.s3_training.episode_runner import evaluate, run_episode, summarize

DEFAULT_ARTIFACTS = Path("backend/artifacts")
HYPERPARAMS_FILE = "best_hyperparams.json"
TEST_SEED = 10_000  # final held-out evaluation shifts (also used by evaluate_agents / the GUI)
CURVE_SEED = 50_000  # periodic greedy checkpoints during training
# Untuned fallback: the same learning rate / discount for every algorithm.
DEFAULT_HYPERPARAMS = {"alpha": 0.1, "gamma": 0.95}


# Everything that must be identical across algorithms for a fair comparison.
@dataclass
class TrainingSchedule:
    episodes: int = 3000
    seed: int = 42  # agent RNG seed and base of the per-episode shift seeds
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.998  # per episode, multiplicative
    exploring_starts: bool = False  # if on, applied to every agent on the same episodes
    eval_every: int = 100
    eval_episodes: int = 20

    # Seed for training shift `ep`: every agent sees the exact same sequence of shifts.
    def shift_seed(self, ep: int) -> int:
        return self.seed * 1_000_003 + ep


# Load tuned per-algorithm alpha/gamma (from tune_hyperparams), else the shared defaults.
def load_hyperparams(output_dir: str | Path = DEFAULT_ARTIFACTS, use_tuned: bool = True) -> dict[str, dict[str, float]]:
    path = Path(output_dir) / HYPERPARAMS_FILE
    tuned: dict[str, dict[str, float]] = {}
    if use_tuned and path.exists():
        tuned = json.loads(path.read_text(encoding="utf-8")).get("best", {})
    return {k: {**DEFAULT_HYPERPARAMS, **tuned.get(k, {})} for k in AGENT_CLASSES}


# Build an agent with its own alpha/gamma and the shared exploration schedule.
def build_agent(kind: str, hp: dict[str, float], schedule: TrainingSchedule) -> TabularAgent:
    return make_agent(
        kind,
        alpha=hp["alpha"],
        gamma=hp["gamma"],
        epsilon=schedule.epsilon_start,
        epsilon_min=schedule.epsilon_min,
        epsilon_decay=schedule.epsilon_decay,
        seed=schedule.seed,
    )


# Core loop: train one agent, log every episode, checkpoint greedy reward every eval_every.
def train_agent(
    kind: str,
    hp: dict[str, float],
    schedule: TrainingSchedule,
    config: KitchenConfig | None = None,
) -> tuple[TabularAgent, list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = (config or KitchenConfig()).with_updates(n_chefs=1)
    env = ChaosKitchenEnv(cfg, seed=schedule.seed)
    eval_env = ChaosKitchenEnv(cfg, seed=CURVE_SEED)
    agent = build_agent(kind, hp, schedule)

    log: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    for ep in range(1, schedule.episodes + 1):
        eps = agent.epsilon
        es = schedule.exploring_starts and ep % 2 == 1 and ep <= int(schedule.episodes * 0.85)
        res = run_episode(env, agent, learn=True, seed=schedule.shift_seed(ep), exploring_start=es)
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
                "exploring_start": int(es),
            }
        )
        if ep == 1 or ep % schedule.eval_every == 0 or ep == schedule.episodes:
            ev = summarize(evaluate(eval_env, agent, episodes=schedule.eval_episodes, seed=CURVE_SEED))
            curve.append(
                {"episode": ep, "reward": round(ev["reward"], 2), "success": round(ev["success"] * 100, 1)}
            )
    return agent, log, curve


# Episodes until the greedy curve first reaches 90% of its final level (learning speed).
def episodes_to_converge(curve: list[dict[str, Any]], frac: float = 0.9) -> int:
    if not curve:
        return 0
    first, last = curve[0]["reward"], curve[-1]["reward"]
    target = first + frac * (last - first)
    return next((int(p["episode"]) for p in curve if p["reward"] >= target), int(curve[-1]["episode"]))


# Write the per-episode training log as CSV.
def write_log_csv(path: Path, log: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)


# Train one algorithm with the shared schedule and save Q-table, CSV log and metrics.
def train_single(
    kind: str,
    schedule: TrainingSchedule | None = None,
    hyperparams: dict[str, float] | None = None,
    config: KitchenConfig | None = None,
    output_dir: str | Path = DEFAULT_ARTIFACTS,
) -> dict[str, Any]:
    schedule = schedule or TrainingSchedule()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp = hyperparams or load_hyperparams(out)[kind]
    agent, log, curve = train_agent(kind, hp, schedule, config)

    agent.save(out / f"{kind}.json")
    write_log_csv(out / f"{kind}_log.csv", log)
    cfg = (config or KitchenConfig()).with_updates(n_chefs=1)
    test_env = ChaosKitchenEnv(cfg, seed=TEST_SEED)
    final_eval = summarize(evaluate(test_env, agent, episodes=50, seed=TEST_SEED))
    metrics = {
        "agent": DISPLAY_NAMES[kind],
        "key": kind,
        "episodes": schedule.episodes,
        "hyperparams": hp,
        "schedule": asdict(schedule),
        "states_visited": len(agent.Q),
        "convergence_episode": episodes_to_converge(curve),
        "curve": curve,  # greedy checkpoints (read by evaluate_agents / GUI results sheet)
        "final_eval": final_eval,
    }
    (out / f"{kind}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


# Train all three algorithms on identical shifts, then save the ensemble alongside them.
def train_all(
    schedule: TrainingSchedule | None = None,
    config: KitchenConfig | None = None,
    output_dir: str | Path = DEFAULT_ARTIFACTS,
    use_tuned: bool = True,
) -> dict[str, Any]:
    schedule = schedule or TrainingSchedule()
    out = Path(output_dir)
    hps = load_hyperparams(out, use_tuned)
    results = {k: train_single(k, schedule, hps[k], config, out) for k in AGENT_CLASSES}

    members = [make_agent(k) for k in AGENT_CLASSES]
    for k, m in zip(AGENT_CLASSES, members):
        m.load(out / f"{k}.json")
    prev = out / "ensemble.json"
    mode = json.loads(prev.read_text(encoding="utf-8")).get("mode", "Majority Voting") if prev.exists() else "Majority Voting"
    EnsembleAgent(members, mode=mode).save(out)

    summary = {
        "schedule": asdict(schedule),
        "environment": (config or KitchenConfig()).with_updates(n_chefs=1).to_dict(),
        "agents": {
            k: {key: m[key] for key in ("hyperparams", "states_visited", "convergence_episode", "final_eval")}
            for k, m in results.items()
        },
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_learning_curves(out)
    return results


# Moving average used to smooth noisy per-episode curves.
def moving_average(values: list[float], window: int) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= window:
            acc -= values[i - window]
        out.append(acc / min(i + 1, window))
    return out


# Plot training reward/success (moving average) and greedy checkpoints for every saved agent.
def plot_learning_curves(output_dir: str | Path = DEFAULT_ARTIFACTS, window: int = 50) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    drew = False
    for kind in AGENT_CLASSES:
        log_path, met_path = out / f"{kind}_log.csv", out / f"{kind}_metrics.json"
        if not log_path.exists() or not met_path.exists():
            continue
        drew = True
        with log_path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        eps = [int(r["episode"]) for r in rows]
        label = DISPLAY_NAMES[kind]
        axes[0].plot(eps, moving_average([float(r["reward"]) for r in rows], window), label=label)
        axes[1].plot(eps, moving_average([100 * float(r["success"]) for r in rows], window), label=label)
        curve = json.loads(met_path.read_text(encoding="utf-8"))["curve"]
        axes[2].plot([p["episode"] for p in curve], [p["reward"] for p in curve], marker="o", ms=3, label=label)
    if not drew:
        plt.close(fig)
        return None
    titles = (
        f"Training reward ({window}-ep moving avg, ε-greedy)",
        f"Training success % ({window}-ep moving avg)",
        "Greedy policy reward (checkpoint evals)",
    )
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Episode")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path = out / "learning_curves.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# Parse CLI flags for single-chef agent training.
def parse_args() -> argparse.Namespace:
    d = TrainingSchedule()
    parser = argparse.ArgumentParser(description="Train Q-Learning, SARSA and Monte Carlo under one fair schedule.")
    parser.add_argument("--agent", choices=[*AGENT_CLASSES, "all"], default="all")
    parser.add_argument("--episodes", type=int, default=d.episodes, help="Same episode budget for every agent.")
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--epsilon-decay", type=float, default=d.epsilon_decay)
    parser.add_argument("--epsilon-min", type=float, default=d.epsilon_min)
    parser.add_argument("--exploring-starts", action="store_true", help="Exploring starts for ALL agents.")
    parser.add_argument("--no-tuned", action="store_true", help=f"Ignore {HYPERPARAMS_FILE}; use shared defaults.")
    parser.add_argument("--output-dir", default=str(DEFAULT_ARTIFACTS))
    return parser.parse_args()


# Print one result line.
def _report(kind: str, m: dict[str, Any]) -> None:
    ev, hp = m["final_eval"], m["hyperparams"]
    print(
        f"{DISPLAY_NAMES[kind]:12s} | alpha={hp['alpha']:<5} gamma={hp['gamma']:<5} | ep={m['episodes']:5d} | "
        f"states={m['states_visited']:4d} | conv@{m['convergence_episode']:5d} | reward={ev['reward']:7.1f} | "
        f"served={ev['served']:4.2f} | success={ev['success'] * 100:5.1f}%"
    )


# CLI entry point.
def main() -> None:
    args = parse_args()
    schedule = TrainingSchedule(
        episodes=args.episodes,
        seed=args.seed,
        epsilon_decay=args.epsilon_decay,
        epsilon_min=args.epsilon_min,
        exploring_starts=args.exploring_starts,
    )
    if args.agent == "all":
        for k, m in train_all(schedule, output_dir=args.output_dir, use_tuned=not args.no_tuned).items():
            _report(k, m)
        print(f"Saved Q-tables, *_log.csv, *_metrics.json and learning_curves.png to {args.output_dir}")
    else:
        hp = load_hyperparams(args.output_dir, not args.no_tuned)[args.agent]
        m = train_single(args.agent, schedule, hp, output_dir=args.output_dir)
        plot_learning_curves(args.output_dir)
        _report(args.agent, m)


if __name__ == "__main__":
    main()
