from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.s1_environment import ACTIONS, ChaosKitchenEnv, KitchenConfig
from backend.s2_agents import AGENT_CLASSES, EnsembleAgent, make_agent
from backend.s2_agents.ensemble_agent import VOTE_MODES
from backend.s3_training.episode_runner import evaluate, summarize
from backend.s3_training.train_agents import DEFAULT_ARTIFACTS, TEST_SEED


# Load the three saved members (fails loudly if training has not been run).
def load_members(artifacts_dir: str | Path = DEFAULT_ARTIFACTS) -> list[Any]:
    root = Path(artifacts_dir)
    members = []
    for key in AGENT_CLASSES:
        path = root / f"{key}.json"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: python -m backend.s3_training.train_agents")
        agent = make_agent(key, seed=0)
        agent.load(path)
        members.append(agent)
    return members


# Play one greedy shift with the ensemble and print every decision with each member's vote.
def trace_shift(ensemble: EnsembleAgent, steps: int, seed: int) -> None:
    env = ChaosKitchenEnv(KitchenConfig(), seed=seed)
    obs = env.reset(seed=seed)
    print(f"\nDecision trace - {ensemble.mode} (first {steps} steps, shift seed {seed})")
    print(f"{'t':>3} {'obs':<18} {'Q-Learning':<16} {'SARSA':<16} {'Monte Carlo':<16} -> final")
    for t in range(steps):
        d = ensemble.decide(obs)
        cells = []
        for v in d.votes:
            tag = f"{ACTIONS[v.action]}" + (f" (!{ACTIONS[v.raw_action]})" if v.overridden else "")
            cells.append(f"{tag:<16}")
        note = f" [tie -> {d.tie_break}]" if d.tied else ""
        print(f"{t + 1:>3} {str(obs):<18} {''.join(cells)} -> {ACTIONS[d.final]}{note}")
        obs, _, done, _ = env.step(d.final)
        if done:
            break
    print("  (!x) = member's raw choice x was invalid here, so it voted for its best valid action instead")


# Tally agreement, ties and invalid-vote overrides of the ensemble over greedy shifts.
def decision_stats(ensemble: EnsembleAgent, episodes: int, seed: int) -> dict[str, float]:
    env = ChaosKitchenEnv(KitchenConfig(), seed=seed)
    n = unanimous = ties = overrides = 0
    for i in range(episodes):
        obs, done = env.reset(seed=seed + i), False
        while not done:
            d = ensemble.decide(obs)
            n += 1
            unanimous += len(d.counts) == 1
            ties += d.tied
            overrides += sum(v.overridden for v in d.votes)
            obs, _, done, _ = env.step(d.final)
    return {
        "decisions": n,
        "unanimous_pct": round(100 * unanimous / n, 1),
        "tie_pct": round(100 * ties / n, 1),
        "invalid_votes_overridden_per_shift": round(overrides / episodes, 2),
    }


# Compare members and ensemble variants on the same held-out test shifts.
def compare(members: list[Any], episodes: int, seed: int) -> list[dict[str, Any]]:
    env = ChaosKitchenEnv(KitchenConfig(), seed=seed)
    variants: list[tuple[str, Any]] = [(m.name, m) for m in members]
    for mode in VOTE_MODES:
        variants.append((f"Ensemble: {mode}", EnsembleAgent(members, mode=mode, seed=0)))
    # Ablations: show what normalization and invalid-action masking each contribute.
    for norm in ("state-minmax", "none"):
        variants.append((f"  ablation: Q-avg, {norm} normalization", EnsembleAgent(members, "Q-Value Averaging", 0, normalization=norm)))
    variants.append(("  ablation: Majority, no invalid masking", EnsembleAgent(members, "Majority Voting", 0, mask_invalid=False)))
    rows = []
    for name, agent in variants:
        s = summarize(evaluate(env, agent, episodes=episodes, seed=seed))
        rows.append({"agent": name, **{k: round(v, 3) for k, v in s.items()}})
    return rows


# Parse CLI flags.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ensemble from the saved agents and report votes.")
    parser.add_argument("--mode", choices=VOTE_MODES, default="Majority Voting")
    parser.add_argument("--trace-steps", type=int, default=25)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    return parser.parse_args()


# CLI entry point.
def main() -> None:
    args = parse_args()
    members = load_members(args.artifacts_dir)
    ensemble = EnsembleAgent(members, mode=args.mode, seed=0)
    trace_shift(ensemble, args.trace_steps, TEST_SEED)

    rows = compare(members, args.episodes, TEST_SEED)
    print(f"\nGreedy evaluation on {args.episodes} identical held-out shifts (seed {TEST_SEED}):")
    print(f"{'agent':<46}{'reward':>8}{'served':>8}{'failed':>8}{'burnt':>7}{'success':>9}")
    for r in rows:
        print(
            f"{r['agent']:<46}{r['reward']:>8.1f}{r['served']:>8.2f}{r['failed']:>8.2f}"
            f"{r['burnt']:>7.2f}{r['success'] * 100:>8.1f}%"
        )

    stats = {mode: decision_stats(EnsembleAgent(members, mode=mode, seed=0), 30, TEST_SEED) for mode in VOTE_MODES}
    print("\nVoting behaviour (30 shifts):")
    for mode, s in stats.items():
        print(f"  {mode:<18} {s}")

    out = Path(args.artifacts_dir) / "ensemble_report.json"
    out.write_text(json.dumps({"comparison": rows, "voting": stats}, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
