from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Hashable, Sequence

from backend.s1_environment.kitchen_env import ACTIONS

State = Hashable


# Shared interface for all RL agents, ensemble, and random baseline.
class Agent(ABC):
    name: str = "Agent"

    # Choose an action index (epsilon-greedy unless greedy=True).
    @abstractmethod
    def select_action(self, state: State, greedy: bool = False) -> int: ...

    # Learn from one transition (s, a, r, s', done[, a']).
    @abstractmethod
    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
        next_action: int | None = None,
    ) -> None: ...

    # Called at episode end (exploration decay or MC episode flush).
    def end_episode(self) -> None:
        pass

    # Return action-name -> Q-value for the given state.
    @abstractmethod
    def q_values(self, state: State) -> dict[str, float]: ...

    # Save learned Q-table and hyperparameters to disk.
    @abstractmethod
    def save(self, path: str | Path) -> None: ...

    # Load learned Q-table and hyperparameters from disk.
    @abstractmethod
    def load(self, path: str | Path) -> None: ...


# Serialize a state tuple as a compact comma-separated string.
def state_to_key(state: State) -> str:
    return ",".join(str(v) for v in state) if isinstance(state, tuple) else str(state)


# Deserialize a state key back into a tuple of ints.
def key_to_state(key: str) -> State:
    try:
        return tuple(int(v) for v in key.split(","))
    except ValueError:
        return key


# Sparse Q-table base class; subclasses only implement update().
class TabularAgent(Agent):
    # Initialize table, learning/exploration rates, and RNG.
    def __init__(
        self,
        n_actions: int = len(ACTIONS),
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.Q: dict[State, list[float]] = {}
        self.episodes_trained = 0

    # Fetch or create the Q-value row for a state.
    def _row(self, state: State) -> list[float]:
        row = self.Q.get(state)
        if row is None:
            row = [0.0] * self.n_actions
            self.Q[state] = row
        return row

    # Best action with random tie-breaking.
    def greedy_action(self, state: State) -> int:
        row = self.Q.get(state)
        if row is None:
            return self.rng.randrange(self.n_actions)
        best = max(row)
        return self.rng.choice([a for a, v in enumerate(row) if v == best])

    # Epsilon-greedy action selection (pure greedy when greedy=True).
    def select_action(self, state: State, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        return self.greedy_action(state)

    # Action-name -> Q-value map for inspection and the GUI Brain drawer.
    def q_values(self, state: State) -> dict[str, float]:
        row = self.Q.get(state, [0.0] * self.n_actions)
        return {ACTIONS[a]: float(v) for a, v in enumerate(row)}

    # Decay exploration after each episode.
    def end_episode(self) -> None:
        self.episodes_trained += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # Hyperparameters serialized alongside the Q-table.
    def hyperparams(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
        }

    # Optional subclass fields to persist.
    def _extra_state(self) -> dict[str, Any]:
        return {}

    # Restore optional subclass fields.
    def _load_extra(self, data: dict[str, Any]) -> None:
        pass

    # Write Q-table and metadata to a JSON file.
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent": self.name,
            "n_actions": self.n_actions,
            "episodes_trained": self.episodes_trained,
            "hyperparams": self.hyperparams(),
            "Q": {state_to_key(s): row for s, row in self.Q.items()},
            **self._extra_state(),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    # Restore Q-table and metadata from a JSON file.
    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.n_actions = data["n_actions"]
        self.episodes_trained = data.get("episodes_trained", 0)
        for k, v in data.get("hyperparams", {}).items():
            setattr(self, k, v)
        self.Q = {key_to_state(k): list(row) for k, row in data["Q"].items()}
        self._load_extra(data)


# Uniform random baseline agent (never learns).
class RandomAgent(Agent):
    name = "Random"

    # Initialize RNG and action count.
    def __init__(self, n_actions: int = len(ACTIONS), seed: int | None = None) -> None:
        self.n_actions = n_actions
        self.rng = random.Random(seed)

    # Pick any action uniformly at random.
    def select_action(self, state: State, greedy: bool = False) -> int:
        return self.rng.randrange(self.n_actions)

    # No-op update for random baseline.
    def update(self, *args: Any, **kwargs: Any) -> None:
        pass

    # Flat zero Q-values.
    def q_values(self, state: State) -> dict[str, float]:
        return {a: 0.0 for a in ACTIONS[: self.n_actions]}

    # No-op persistence.
    def save(self, path: str | Path) -> None:
        pass

    # No-op persistence.
    def load(self, path: str | Path) -> None:
        pass


# Pick an argmax index with random tie-breaking.
def argmax_tiebreak(values: Sequence[float], rng: random.Random) -> int:
    best = max(values)
    return rng.choice([i for i, v in enumerate(values) if v == best])
