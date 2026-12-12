from __future__ import annotations

from typing import Any

from .tabular_agent import State, TabularAgent, key_to_state, state_to_key


# Episode-based Monte Carlo control (no bootstrapping; updates only at episode end).
class MonteCarloAgent(TabularAgent):
    name = "Monte Carlo"

    # Support first-visit or every-visit, with sample-average or constant-alpha updates.
    def __init__(
        self,
        *args: Any,
        constant_alpha: bool = True,
        first_visit: bool = False,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("alpha", 0.1)
        kwargs.setdefault("gamma", 0.88)
        kwargs.setdefault("epsilon", 0.35)
        kwargs.setdefault("epsilon_min", 0.03)
        kwargs.setdefault("epsilon_decay", 0.997)
        super().__init__(*args, **kwargs)
        self.constant_alpha = constant_alpha
        self.first_visit = first_visit
        self.N: dict[State, list[int]] = {}
        self._episode: list[tuple[State, int, float]] = []

    # Buffer transitions during the episode; run return updates when done.
    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
        next_action: int | None = None,
    ) -> None:
        self._episode.append((state, action, reward))
        if done:
            self._learn_from_episode()

    # Walk backwards through the episode to compute returns G_t and update Q(s,a).
    def _learn_from_episode(self) -> None:
        trajectory = self._episode
        self._episode = []
        if not trajectory:
            return
        first: dict[tuple[State, int], int] = {}
        for t, (s, a, _) in enumerate(trajectory):
            first.setdefault((s, a), t)
        G = 0.0
        for t in range(len(trajectory) - 1, -1, -1):
            s, a, r = trajectory[t]
            G = r + self.gamma * G
            if self.first_visit and first[(s, a)] != t:
                continue
            row = self._row(s)
            counts = self.N.setdefault(s, [0] * self.n_actions)
            counts[a] += 1
            step = self.alpha if self.constant_alpha else 1.0 / counts[a]
            row[a] += step * (G - row[a])

    # Flush any unfinished episode buffer and decay epsilon.
    def end_episode(self) -> None:
        if self._episode:
            self._learn_from_episode()
        super().end_episode()

    # Persist visit counts and MC flags.
    def _extra_state(self) -> dict[str, Any]:
        return {
            "N": {state_to_key(s): c for s, c in self.N.items()},
            "constant_alpha": self.constant_alpha,
            "first_visit": self.first_visit,
        }

    # Restore visit counts and MC flags.
    def _load_extra(self, data: dict[str, Any]) -> None:
        self.N = {key_to_state(k): list(v) for k, v in data.get("N", {}).items()}
        self.constant_alpha = data.get("constant_alpha", True)
        self.first_visit = data.get("first_visit", True)
