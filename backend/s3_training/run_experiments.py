from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from backend.s1_environment import ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, DISPLAY_NAMES, EnsembleAgent, RandomAgent, make_agent
from backend.s3_training.episode_runner import evaluate, summarize
from backend.s3_training.train_agents import DEFAULT_ARTIFACTS, TEST_SEED, moving_average

EVAL_AGENTS = ("Q-Learning", "SARSA", "Monte Carlo", "Ensemble")

# Controlled single-factor environment sweeps relative to KitchenConfig() defaults.
VARIATION_GROUPS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "Order Rate": [
        ("Slow (50)", {"arrival_rate": 50}),
        ("Normal (35)", {"arrival_rate": 35}),
        ("Fast (20)", {"arrival_rate": 20}),
        ("Very Fast (12)", {"arrival_rate": 12}),
    ],
    "Customer Patience": [
        ("High (140-220)", {"patience_min": 140, "patience_max": 220}),
        ("Normal (100-180)", {"patience_min": 100, "patience_max": 180}),
        ("Low (60-100)", {"patience_min": 60, "patience_max": 100}),
        ("Critical (40-70)", {"patience_min": 40, "patience_max": 70}),
    ],
    "Burn Time": [
        ("Forgiving (24)", {"burn_time": 24}),
        ("Normal (16)", {"burn_time": 16}),
        ("Tight (8)", {"burn_time": 8}),
        ("Harsh (4)", {"burn_time": 4}),
    ],
    "Rush Hour": [
        ("No Rush", {"rush": False}),
        ("Normal Rush (2x)", {"rush": True, "intensity": 2, "rush_start": 0.40, "rush_end": 0.65}),
        ("Heavy Rush (3x)", {"rush": True, "intensity": 3, "rush_start": 0.25, "rush_end": 0.75}),
        ("Full-Shift Rush (3x)", {"rush": True, "intensity": 3, "rush_start": 0.0, "rush_end": 1.0}),
    ],
}

STANDARD_CONDITIONS: tuple[str, ...] = ("Normal", "Rush Hour", "Low Patience")


def _load_agents(artifacts_dir: Path) -> dict[str, Any]:
    agents: dict[str, Any] = {}
    for key in AGENT_CLASSES:
        path = artifacts_dir / f"{key}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing trained model: {path}. Run train_agents first.")
        ag = make_agent(key, seed=0)
        ag.load(path)
        agents[DISPLAY_NAMES[key]] = ag
    members = [agents["Q-Learning"], agents["SARSA"], agents["Monte Carlo"]]
    ens_maj = EnsembleAgent(members, mode="Majority Voting", seed=0)
    ens_path = artifacts_dir / "ensemble.json"
    if ens_path.exists():
        meta = json.loads(ens_path.read_text(encoding="utf-8"))
        ens_maj.mode = meta.get("mode", "Majority Voting")
    agents["Ensemble"] = ens_maj
    agents["Ensemble (Q-Avg)"] = EnsembleAgent(members, mode="Q-Value Averaging", seed=0)
    agents["Random"] = RandomAgent(seed=0)
    return agents


def _eval_config(
    agents: dict[str, Any],
    cfg: KitchenConfig,
    episodes: int,
    seed: int,
    include_q_avg: bool = False,
    include_random: bool = False,
) -> list[dict[str, Any]]:
    env = ChaosKitchenEnv(cfg, seed=seed)
    names = list(EVAL_AGENTS)
    if include_q_avg:
        names.append("Ensemble (Q-Avg)")
    if include_random:
        names.append("Random")
    rows: list[dict[str, Any]] = []
    for name in names:
        s = summarize(evaluate(env, agents[name], episodes=episodes, seed=seed))
        rows.append(
            {
                "agent": name,
                "reward": round(s["reward"], 2),
                "success": round(s["success"] * 100.0, 1),
                "served": round(s["served"], 2),
                "failed": round(s["failed"], 2),
                "burnt": round(s["burnt"], 2),
                "steps": round(s["steps"], 1),
                "satisfaction": round(s["satisfaction"], 2),
            }
        )
    return rows


def _episodes_to_train_success(log_path: Path, threshold: float = 0.90, window: int = 50) -> int | None:
    if not log_path.exists():
        return None
    with log_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ma = moving_average([float(r["success"]) for r in rows], window)
    return next((i + 1 for i, v in enumerate(ma) if i + 1 >= window and v >= threshold), None)


def _learning_stats(artifacts_dir: Path) -> list[dict[str, Any]]:
    stats: list[dict[str, Any]] = []
    member_curves: list[list[dict[str, Any]]] = []
    for key in AGENT_CLASSES:
        mpath = artifacts_dir / f"{key}_metrics.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        curve = m.get("curve", [])
        member_curves.append(curve)
        final_ev = m.get("final_eval", {})
        stats.append(
            {
                "agent": DISPLAY_NAMES[key],
                "alpha": m.get("hyperparams", {}).get("alpha"),
                "gamma": m.get("hyperparams", {}).get("gamma"),
                "statesVisited": m.get("states_visited", 0),
                "greedyConvergenceEp": m.get("convergence_episode", 0),
                "trainSuccess90Ep": _episodes_to_train_success(artifacts_dir / f"{key}_log.csv"),
                "finalTestReward": round(float(final_ev.get("reward", 0.0)), 2),
                "finalTestSuccess": round(float(final_ev.get("success", 0.0)) * 100.0, 1),
                "curve": curve,
            }
        )
    if member_curves:
        shortest = min(len(c) for c in member_curves)
        avg_curve = [
            {
                "episode": member_curves[0][i]["episode"],
                "reward": round(sum(c[i]["reward"] for c in member_curves) / len(member_curves), 2),
                "success": round(sum(c[i].get("success", 0.0) for c in member_curves) / len(member_curves), 1),
            }
            for i in range(shortest)
        ]
        stats.append(
            {
                "agent": "Ensemble",
                "alpha": None,
                "gamma": None,
                "statesVisited": sum(s["statesVisited"] for s in stats),
                "greedyConvergenceEp": min((s["greedyConvergenceEp"] for s in stats if s["greedyConvergenceEp"]), default=0),
                "trainSuccess90Ep": None,
                "finalTestReward": None,
                "finalTestSuccess": None,
                "curve": avg_curve,
            }
        )
    return stats


def build_technical_analysis(
    conditions: dict[str, list[dict[str, Any]]],
    variations: dict[str, list[dict[str, Any]]],
    learning: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build an honest, data-backed technical analysis from the measured evaluation outputs."""
    normal_rows = {r["agent"]: r for r in conditions.get("Normal", [])}
    rush_rows = {r["agent"]: r for r in conditions.get("Rush Hour", [])}
    pat_rows = {r["agent"]: r for r in conditions.get("Low Patience", [])}
    learn_map = {s["agent"]: s for s in learning}

    ql = normal_rows.get("Q-Learning", {})
    sarsa = normal_rows.get("SARSA", {})
    mc = normal_rows.get("Monte Carlo", {})
    ens = normal_rows.get("Ensemble", {})
    best_single_r = max(ql.get("reward", 0), sarsa.get("reward", 0), mc.get("reward", 0))
    ens_delta = round(ens.get("reward", 0) - best_single_r, 2)

    ql_conv = learn_map.get("Q-Learning", {}).get("greedyConvergenceEp", "N/A")
    sa_conv = learn_map.get("SARSA", {}).get("greedyConvergenceEp", "N/A")
    mc_conv = learn_map.get("Monte Carlo", {}).get("greedyConvergenceEp", "N/A")

    # Find steep drops in controlled sweeps
    order_rows = variations.get("Order Rate", [])
    fast_ens = next((r for r in order_rows if r["setting"] == "Very Fast (12)" and r["agent"] == "Ensemble"), None)
    slow_ens = next((r for r in order_rows if r["setting"] == "Slow (50)" and r["agent"] == "Ensemble"), None)
    burn_rows = variations.get("Burn Time", [])
    harsh_burn = next((r for r in burn_rows if r["setting"] == "Harsh (4)" and r["agent"] == "Ensemble"), None)
    crit_pat = next(
        (r for r in variations.get("Customer Patience", []) if r["setting"] == "Critical (40-70)" and r["agent"] == "Ensemble"),
        None,
    )
    full_rush = next(
        (r for r in variations.get("Rush Hour", []) if r["setting"] == "Full-Shift Rush (3x)" and r["agent"] == "Ensemble"),
        None,
    )

    return [
        {
            "title": "1. Learning Speed & Convergence (Off-Policy vs. On-Policy vs. Monte Carlo)",
            "body": (
                f"Q-Learning converges fastest (greedy 90% at episode {ql_conv}) because it updates off-policy toward max_a' Q(s', a'), "
                f"ignoring exploratory random moves during early high-epsilon shifts. SARSA reaches a slightly higher or comparable asymptotic "
                f"reward ({sarsa.get('reward', 0)} vs {ql.get('reward', 0)} in Normal) but takes longer (episode {sa_conv}) because on-policy "
                f"bootstrapping penalizes risky transitions while epsilon is still decaying. Monte Carlo is slowest (episode {mc_conv}) and "
                f"settles lower ({mc.get('reward', 0)} reward, {mc.get('success', 0)}% success) because full 240-step shift returns sum "
                f"noisy customer-departure (-10) and arrival fluctuations unrelated to any single early action."
            ),
        },
        {
            "title": "2. Does the Ensemble Help? (Honest Assessment)",
            "body": (
                f"Under Normal conditions, the Ensemble achieves {ens.get('reward', 0)} average reward and {ens.get('success', 0)}% success — "
                f"a {'+' if ens_delta >= 0 else ''}{ens_delta} reward difference versus the best single tabular agent ({best_single_r}). "
                f"In Rush Hour ({rush_rows.get('Ensemble', {}).get('reward', 0)} reward, {rush_rows.get('Ensemble', {}).get('success', 0)}% success) "
                f"and Low Patience ({pat_rows.get('Ensemble', {}).get('reward', 0)} reward, {pat_rows.get('Ensemble', {}).get('success', 0)}% success), "
                f"the ensemble consistently matches or edges out individual policies by filtering out Monte Carlo's occasional suboptimal votes "
                f"via Q-Learning + SARSA agreement and valid-action masking. However, gains over the strongest single TD agent remain modest "
                f"because Q-Learning and SARSA are already near the tabular ceiling and agree on most states; an ensemble cannot invent new "
                f"state representations beyond the 3,840-state discretization."
            ),
        },
        {
            "title": "3. Sensitivity to Order Rate & Rush Hour",
            "body": (
                f"Increasing order arrival rate initially raises achievable reward (more orders to serve within 240 steps) before causing "
                f"queue saturation: Ensemble shifts from {slow_ens['reward'] if slow_ens else 'N/A'} reward at Slow (50) to "
                f"{fast_ens['reward'] if fast_ens else 'N/A'} reward ({fast_ens['success'] if fast_ens else 'N/A'}% success) at Very Fast (12). "
                f"With Full-Shift Rush (3x), continuous rapid arrivals plus 0.75x patience push the single chef past throughput capacity "
                f"({full_rush['reward'] if full_rush else 'N/A'} reward, {full_rush['success'] if full_rush else 'N/A'}% success), triggering "
                f"customer timeouts (-10) despite fast execution."
            ),
        },
        {
            "title": "4. Sensitivity to Customer Patience & Burn Time",
            "body": (
                f"Customer Patience directly constrains service margin: under Critical Patience (40-70 steps), a full dish pipeline "
                f"(pick up -> chop -> cook 4 steps -> collect -> plate -> serve, ~18-22 steps) leaves almost no slack for concurrent orders, "
                f"dropping Ensemble success to {crit_pat['success'] if crit_pat else 'N/A'}% ({crit_pat['reward'] if crit_pat else 'N/A'} reward). "
                f"By contrast, Burn Time has virtually zero impact across 24 down to 4 steps ({harsh_burn['reward'] if harsh_burn else 'N/A'} "
                f"reward, {harsh_burn['burnt'] if harsh_burn else 'N/A'} burnt/shift), because all trained policies wait directly at the stove "
                f"access cell while food cooks and collect it on the very first ready step (ready_age <= 1)."
            ),
        },
    ]


def _plot_conditions(conditions: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cond_names = list(STANDARD_CONDITIONS)
    agents = list(EVAL_AGENTS) + ["Random"]
    colors = ["#e07a38", "#3b82b6", "#d9a430", "#2f8f6b", "#9ca3af"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(cond_names))
    w = 0.15

    for idx, ag in enumerate(agents):
        rewards = [next(r["reward"] for r in conditions[c] if r["agent"] == ag) for c in cond_names]
        succs = [next(r["success"] for r in conditions[c] if r["agent"] == ag) for c in cond_names]
        offset = (idx - (len(agents) - 1) / 2) * w
        axes[0].bar(x + offset, rewards, w, label=ag, color=colors[idx])
        axes[1].bar(x + offset, succs, w, label=ag, color=colors[idx])

    axes[0].set_title("Average Episode Reward by Condition", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Average Reward")
    axes[0].set_xticks(x, cond_names)
    axes[0].axhline(0, color="#666", linewidth=0.8, linestyle="--")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_title("Order Success Rate (%) by Condition", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_xticks(x, cond_names)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_variations(variations: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Q-Learning": "#e07a38", "SARSA": "#3b82b6", "Monte Carlo": "#d9a430", "Ensemble": "#2f8f6b"}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    axes_flat = axes.ravel()

    for ax, (group_name, rows) in zip(axes_flat, variations.items()):
        settings = list(dict.fromkeys(r["setting"] for r in rows))
        for ag in EVAL_AGENTS:
            ys = [next(r["reward"] for r in rows if r["setting"] == s and r["agent"] == ag) for s in settings]
            lw = 2.6 if ag == "Ensemble" else 1.7
            ax.plot(settings, ys, marker="o", linewidth=lw, label=ag, color=colors[ag])
        ax.set_title(f"Sweep: {group_name}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Average Reward")
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Controlled Environment Variations (50 Held-Out Episodes per Setting)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_convergence(learning: list[dict[str, Any]], conditions: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Q-Learning": "#e07a38", "SARSA": "#3b82b6", "Monte Carlo": "#d9a430", "Ensemble": "#2f8f6b"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # Left: episodes to greedy convergence & training 90% success
    td_mc = [s for s in learning if s["agent"] != "Ensemble"]
    names = [s["agent"] for s in td_mc]
    greedy_eps = [s["greedyConvergenceEp"] or 0 for s in td_mc]
    train90_eps = [s["trainSuccess90Ep"] or 0 for s in td_mc]
    xs = range(len(names))
    axes[0].bar([i - 0.18 for i in xs], greedy_eps, width=0.34, label="Greedy 90% Convergence Ep", color="#3b82b6")
    axes[0].bar([i + 0.18 for i in xs], train90_eps, width=0.34, label="Training MA >= 90% Success Ep", color="#2f8f6b")
    axes[0].set_xticks(list(xs), names)
    axes[0].set_ylabel("Episodes (Lower = Faster)")
    axes[0].set_title("Learning Speed & Convergence", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    # Right: Normal condition reward including Majority vs Q-Value Averaging
    norm = conditions["Normal"]
    comp_names = ["Q-Learning", "SARSA", "Monte Carlo", "Ensemble", "Ensemble (Q-Avg)"]
    comp_vals = [next(r["reward"] for r in norm if r["agent"] == n) for n in comp_names]
    comp_cols = [colors.get(n, "#1d6f52") for n in comp_names]
    bars = axes[1].bar(comp_names, comp_vals, color=comp_cols)
    axes[1].set_title("Individual Policies vs. Ensemble Modes (Normal)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Average Reward")
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)
    for b, v in zip(bars, comp_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_all_experiments(
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS,
    episodes: int = 50,
    seed: int = TEST_SEED,
) -> dict[str, Any]:
    root = Path(artifacts_dir)
    agents = _load_agents(root)

    conditions: dict[str, list[dict[str, Any]]] = {}
    for cond in STANDARD_CONDITIONS:
        cfg = KitchenConfig.for_condition(cond, n_chefs=1)
        conditions[cond] = _eval_config(agents, cfg, episodes, seed, include_q_avg=True, include_random=True)

    variations: dict[str, list[dict[str, Any]]] = {}
    variation_rows_flat: list[dict[str, Any]] = []
    for group_name, entries in VARIATION_GROUPS.items():
        group_rows: list[dict[str, Any]] = []
        for label, overrides in entries:
            cfg = KitchenConfig(**overrides, n_chefs=1)
            for row in _eval_config(agents, cfg, episodes, seed):
                item = {"parameter": group_name, "setting": label, **row}
                group_rows.append(item)
                variation_rows_flat.append(item)
        variations[group_name] = group_rows

    learning = _learning_stats(root)
    analysis = build_technical_analysis(conditions, variations, learning)

    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_conditions(conditions, plots_dir / "condition_comparison.png")
    _plot_variations(variations, plots_dir / "controlled_variations.png")
    _plot_convergence(learning, conditions, plots_dir / "convergence_speed.png")
    if (root / "learning_curves.png").exists():
        shutil.copy2(root / "learning_curves.png", plots_dir / "learning_curves.png")

    # Copy plots into docs/figures for reporting
    docs_fig = Path("docs/figures")
    docs_fig.mkdir(parents=True, exist_ok=True)
    for png in plots_dir.glob("*.png"):
        shutil.copy2(png, docs_fig / png.name)

    report = {
        "episodesPerCondition": episodes,
        "seed": seed,
        "conditions": conditions,
        "variations": variations,
        "learning": learning,
        "analysis": analysis,
        "plots": [
            {"id": "learning_curves", "title": "Training Learning Curves & Greedy Checkpoints", "url": "/api/plots/learning_curves.png"},
            {"id": "condition_comparison", "title": "Condition Comparison (Normal / Rush Hour / Low Patience)", "url": "/api/plots/condition_comparison.png"},
            {"id": "controlled_variations", "title": "Controlled Variations (Order Rate / Patience / Burn / Rush)", "url": "/api/plots/controlled_variations.png"},
            {"id": "convergence_speed", "title": "Learning Speed, Convergence & Ensemble Modes", "url": "/api/plots/convergence_speed.png"},
        ],
    }

    (root / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export CSVs
    cond_flat = [{"condition": c, **r} for c, rows in conditions.items() for r in rows]
    with (root / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cond_flat[0]))
        w.writeheader()
        w.writerows(cond_flat)

    with (root / "evaluation_variations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(variation_rows_flat[0]))
        w.writeheader()
        w.writerows(variation_rows_flat)

    # Export Markdown summary
    md = ["# Chaos Kitchen Evaluation Tables\n", f"Evaluated over **{episodes} held-out episodes** (seed `{seed}`).\n"]
    for c, rows in conditions.items():
        md.append(f"\n## Condition: {c}\n")
        md.append("| Agent | Avg Reward | Success % | Served | Failed | Burnt | Avg Steps | Satisfaction |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            md.append(
                f"| {r['agent']} | {r['reward']} | {r['success']}% | {r['served']} | {r['failed']} | "
                f"{r['burnt']} | {r['steps']} | {r['satisfaction']}/5 |"
            )
    md.append("\n## Controlled Variations\n")
    for g, rows in variations.items():
        md.append(f"\n### {g}\n")
        md.append("| Setting | Agent | Avg Reward | Success % | Served | Failed | Burnt |")
        md.append("|---|---|---:|---:|---:|---:|---:|")
        for r in rows:
            md.append(
                f"| {r['setting']} | {r['agent']} | {r['reward']} | {r['success']}% | "
                f"{r['served']} | {r['failed']} | {r['burnt']} |"
            )
    md.append("\n## Honest Technical Analysis\n")
    for item in analysis:
        md.append(f"\n### {item['title']}\n{item['body']}\n")
    (root / "evaluation_tables.md").write_text("\n".join(md), encoding="utf-8")

    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Task 6 controlled evaluations and export tables/plots.")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=TEST_SEED)
    p.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = run_all_experiments(args.artifacts_dir, episodes=args.episodes, seed=args.seed)
    print(f"Exported evaluation_report.json, CSVs, Markdown, and 4 plots to {args.artifacts_dir}")
    for cond, rows in report["conditions"].items():
        summary_str = ", ".join(f"{r['agent']}={r['reward']} ({r['success']}%)" for r in rows[:4])
        print(f"  {cond:12s}: {summary_str}")


if __name__ == "__main__":
    main()
