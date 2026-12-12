from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from .tabular_agent import ACTIONS, Agent, State, TabularAgent

VoteMode = Literal["Majority Voting", "Q-Value Averaging"]


# Combines Q-Learning, SARSA, and Monte Carlo at decision time.
class EnsembleAgent(Agent):
    name = "Ensemble"

    # Store member agents and voting strategy.
    def __init__(
        self,
        agents: list[Agent] | None = None,
        mode: VoteMode = "Majority Voting",
        seed: int | None = None,
    ) -> None:
        self.agents = agents or []
        self.mode: VoteMode = mode
        self.rng = random.Random(seed)

    # Collect each member's greedy action vote.
    def votes(self, state: State) -> list[tuple[str, int]]:
        return [(agent.name, agent.select_action(state, greedy=True)) for agent in self.agents]

    # Pick the most-voted action; break ties using summed Q-values.
    def majority_vote(self, state: State) -> tuple[int, bool]:
        votes = [a for _, a in self.votes(state)]
        counts = Counter(votes)
        top = max(counts.values())
        tied = [a for a, c in counts.items() if c == top]
        if len(tied) == 1:
            return tied[0], False
        totals = {a: sum(m.q_values(state)[ACTIONS[a]] for m in self.agents) for a in tied}
        best = max(totals.values())
        return self.rng.choice([a for a, v in totals.items() if v == best]), True

    # Pick the action with the highest mean Q-value across members.
    def q_value_average(self, state: State) -> int:
        avg = self.q_values(state)
        best = max(avg.values())
        return self.rng.choice([i for i, a in enumerate(ACTIONS) if avg[a] == best])

    # Dispatch to majority voting or Q-value averaging.
    def select_action(self, state: State, greedy: bool = False) -> int:
        if not self.agents:
            return self.rng.randrange(len(ACTIONS))
        if self.mode == "Q-Value Averaging":
            return self.q_value_average(state)
        return self.majority_vote(state)[0]

    # Members train separately; ensemble only combines them.
    def update(self, *args: Any, **kwargs: Any) -> None:
        pass

    # Mean Q-value per action across all members.
    def q_values(self, state: State) -> dict[str, float]:
        if not self.agents:
            return {a: 0.0 for a in ACTIONS}
        tables = [m.q_values(state) for m in self.agents]
        return {a: sum(t[a] for t in tables) / len(tables) for a in ACTIONS}

    # Save each member agent and the ensemble voting mode.
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for agent in self.agents:
            agent.save(path / f"{agent.name.lower().replace(' ', '_').replace('-', '_')}.json")
        (path / "ensemble.json").write_text(json.dumps({"mode": self.mode}), encoding="utf-8")

    # Load each member agent and the ensemble voting mode.
    def load(self, path: str | Path) -> None:
        path = Path(path)
        for agent in self.agents:
            if isinstance(agent, TabularAgent):
                agent.load(path / f"{agent.name.lower().replace(' ', '_').replace('-', '_')}.json")
        meta = path / "ensemble.json"
        if meta.exists():
            self.mode = json.loads(meta.read_text(encoding="utf-8")).get("mode", self.mode)
