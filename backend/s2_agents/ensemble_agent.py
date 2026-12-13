from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from backend.s1_environment.kitchen_env import valid_action_mask

from .tabular_agent import ACTIONS, Agent, State, TabularAgent

VoteMode = Literal["Majority Voting", "Q-Value Averaging"]
VOTE_MODES: tuple[VoteMode, ...] = ("Majority Voting", "Q-Value Averaging")
# agent-zscore (default): (Q - mean_agent) / std_agent over the member's whole Q-table.
# state-minmax: per-state [0, 1] rescale (kept as an ablation; it erases each member's confidence).
# none: raw Q-values (ablation).
Normalization = Literal["agent-zscore", "state-minmax", "none"]
NORMALIZATIONS: tuple[Normalization, ...] = ("agent-zscore", "state-minmax", "none")


# One member's ballot: its raw greedy pick and the valid action it actually votes for.
@dataclass
class Vote:
    agent: str
    action: int  # the action the member votes for (always valid)
    raw_action: int  # the member's unmasked argmax
    overridden: bool  # True when raw_action was invalid and replaced by the best valid one


# Full, GUI-ready account of how the ensemble picked its action.
@dataclass
class EnsembleDecision:
    mode: VoteMode
    final: int
    votes: list[Vote]
    counts: dict[int, int]
    tied: bool
    tie_break: str  # "", "normalized-q", or "random"
    normalized: dict[str, dict[str, float]]  # agent -> action -> normalized score
    average: dict[str, float]  # mean normalized score per valid action (invalid actions omitted)
    valid: list[bool]

    # JSON-friendly view with action names instead of indices.
    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "final": ACTIONS[self.final],
            "votes": [
                {**asdict(v), "action": ACTIONS[v.action], "raw_action": ACTIONS[v.raw_action]} for v in self.votes
            ],
            "counts": {ACTIONS[a]: c for a, c in self.counts.items()},
            "tied": self.tied,
            "tie_break": self.tie_break,
            "average": self.average,
            "valid": [ACTIONS[i] for i, ok in enumerate(self.valid) if ok],
        }


# Min-max scale one member's Q-row to [0, 1] over the valid actions (state-minmax ablation).
# A flat row (e.g. an unvisited state) maps to 0.5 everywhere, so that member has no say.
def normalize_q(row: dict[str, float], valid: list[bool]) -> dict[str, float]:
    vals = [row[a] for i, a in enumerate(ACTIONS) if valid[i]]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    return {
        a: (0.5 if span < 1e-12 else (row[a] - lo) / span) if valid[i] else 0.0 for i, a in enumerate(ACTIONS)
    }


# Combines Q-Learning, SARSA, and Monte Carlo at decision time.
#
# Rules (docs/AGENTS_AND_TRAINING.md §2):
#  * Invalid actions: each member votes for its best *valid* action; Q-averaging only ranks valid actions.
#  * Normalization: before Q-values are averaged or compared, each member's Q-table is z-scored with
#    its own mean/std, so members trained with different gammas (different Q magnitudes) get equal
#    weight, while a member that is confident in a state still shows a larger spread than an unsure one.
#  * Ties (majority): highest mean normalized Q among the tied actions, then a seeded random choice.
#    Q-value averaging ties (rare): seeded random choice among the tied valid actions.
class EnsembleAgent(Agent):
    name = "Ensemble"

    # Store member agents and voting strategy.
    def __init__(
        self,
        agents: list[Agent] | None = None,
        mode: VoteMode = "Majority Voting",
        seed: int | None = None,
        mask_invalid: bool = True,
        normalization: Normalization = "agent-zscore",
    ) -> None:
        self.agents = agents or []
        self.mode: VoteMode = mode
        self.mask_invalid = mask_invalid
        self.normalization: Normalization = normalization
        self.rng = random.Random(seed)
        self._scales: dict[int, tuple[int, float, float]] = {}  # id(agent) -> (table size, mean, std)

    # Mean/std of a member's whole Q-table, cached until the table grows (online learning).
    def _scale(self, agent: Agent) -> tuple[float, float] | None:
        table = getattr(agent, "Q", None)
        if not table:
            return None
        cached = self._scales.get(id(agent))
        if cached and cached[0] == len(table):
            return cached[1], cached[2]
        vals = [v for row in table.values() for v in row]
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        self._scales[id(agent)] = (len(table), mu, sd)
        return mu, sd

    # Valid-action mask for a state (all True when masking is off or the state is not an env obs).
    def valid_actions(self, state: State) -> list[bool]:
        if self.mask_invalid and isinstance(state, tuple) and len(state) >= 5:
            return valid_action_mask(state)
        return [True] * len(ACTIONS)

    # Per-member normalized Q-rows over valid actions.
    def normalized_q(self, state: State, valid: list[bool] | None = None) -> dict[str, dict[str, float]]:
        valid = valid or self.valid_actions(state)
        out: dict[str, dict[str, float]] = {}
        for m in self.agents:
            row = m.q_values(state)
            scale = self._scale(m) if self.normalization == "agent-zscore" else None
            if self.normalization == "none":
                out[m.name] = row
            elif scale is not None:
                mu, sd = scale
                out[m.name] = {a: (v - mu) / sd for a, v in row.items()}
            else:  # state-minmax, or a member without a Q-table
                out[m.name] = normalize_q(row, valid)
        return out

    # Pick the best valid index from a score row, random tie-break.
    def _best_valid(self, scores: dict[str, float], valid: list[bool]) -> int:
        cands = [i for i, ok in enumerate(valid) if ok]
        best = max(scores[ACTIONS[i]] for i in cands)
        return self.rng.choice([i for i in cands if scores[ACTIONS[i]] >= best - 1e-12])

    # Each member's ballot (best valid action by its own Q-values).
    def ballots(self, state: State, valid: list[bool] | None = None) -> list[Vote]:
        valid = valid or self.valid_actions(state)
        out: list[Vote] = []
        for m in self.agents:
            raw = m.select_action(state, greedy=True)
            if valid[raw]:
                out.append(Vote(m.name, raw, raw, False))
            else:
                out.append(Vote(m.name, self._best_valid(m.q_values(state), valid), raw, True))
        return out

    # Collect each member's vote as (agent name, action index) — kept for the API server.
    def votes(self, state: State) -> list[tuple[str, int]]:
        return [(v.agent, v.action) for v in self.ballots(state)]

    # Full decision record for both modes' bookkeeping (votes, counts, ties, scores).
    def decide(self, state: State, mode: VoteMode | None = None) -> EnsembleDecision:
        mode = mode or self.mode
        valid = self.valid_actions(state)
        norm = self.normalized_q(state, valid)
        avg = {
            a: sum(n[a] for n in norm.values()) / max(1, len(norm)) for i, a in enumerate(ACTIONS) if valid[i]
        }
        ballots = self.ballots(state, valid)
        counts = dict(Counter(v.action for v in ballots))
        tied, tie_break = False, ""
        if mode == "Q-Value Averaging":
            best = max(avg.values())
            top = [i for i, a in enumerate(ACTIONS) if a in avg and avg[a] >= best - 1e-12]
            tied = len(top) > 1
            tie_break = "random" if tied else ""
            final = self.rng.choice(top)
        else:
            most = max(counts.values())
            top = [a for a, c in counts.items() if c == most]
            if len(top) == 1:
                final = top[0]
            else:
                tied = True
                best = max(avg[ACTIONS[a]] for a in top)
                leaders = [a for a in top if avg[ACTIONS[a]] >= best - 1e-12]
                tie_break = "normalized-q" if len(leaders) == 1 else "random"
                final = self.rng.choice(sorted(leaders))
        return EnsembleDecision(mode, final, ballots, counts, tied, tie_break, norm, avg, valid)

    # Majority vote → (action, tied) — kept for the API server.
    def majority_vote(self, state: State) -> tuple[int, bool]:
        d = self.decide(state, "Majority Voting")
        return d.final, d.tied

    # Highest mean normalized Q-value among valid actions — kept for the API server.
    def q_value_average(self, state: State) -> int:
        return self.decide(state, "Q-Value Averaging").final

    # Dispatch to majority voting or Q-value averaging.
    def select_action(self, state: State, greedy: bool = False) -> int:
        if not self.agents:
            valid = self.valid_actions(state)
            return self.rng.choice([i for i, ok in enumerate(valid) if ok])
        return self.decide(state).final

    # Members train separately; the ensemble only combines them.
    def update(self, *args: Any, **kwargs: Any) -> None:
        pass

    # Mean normalized Q-value per action (invalid actions reported as 0): what the ensemble ranks by.
    def q_values(self, state: State) -> dict[str, float]:
        if not self.agents:
            return {a: 0.0 for a in ACTIONS}
        valid = self.valid_actions(state)
        norm = self.normalized_q(state, valid)
        return {a: (sum(n[a] for n in norm.values()) / len(norm)) if valid[i] else 0.0 for i, a in enumerate(ACTIONS)}

    # Save each member agent and the ensemble voting mode.
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for agent in self.agents:
            agent.save(path / f"{agent_file_key(agent.name)}.json")
        meta = {
            "mode": self.mode,
            "members": [a.name for a in self.agents],
            "mask_invalid": self.mask_invalid,
            "normalization": self.normalization,
        }
        (path / "ensemble.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Load each member agent and the ensemble voting mode.
    def load(self, path: str | Path) -> None:
        path = Path(path)
        for agent in self.agents:
            if isinstance(agent, TabularAgent):
                agent.load(path / f"{agent_file_key(agent.name)}.json")
        meta = path / "ensemble.json"
        if meta.exists():
            data = json.loads(meta.read_text(encoding="utf-8"))
            self.mode = data.get("mode", self.mode)
            self.mask_invalid = data.get("mask_invalid", self.mask_invalid)
            self.normalization = data.get("normalization", self.normalization)


# "Monte Carlo" -> "monte_carlo", matching the trainer's artifact names.
def agent_file_key(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")
