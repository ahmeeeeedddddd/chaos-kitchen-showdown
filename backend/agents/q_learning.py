"""Q-Learning agent stub."""

from pathlib import Path
from typing import Any

from .base import Agent


class QLearningAgent(Agent):
    """Tabular Q-Learning agent stub.

    TODO: Implement epsilon-greedy action selection, off-policy TD(0) updates,
    and Q-table serialization.
    """

    def select_action(self, state: Any) -> str:
        raise NotImplementedError("QLearningAgent.select_action is not implemented yet.")

    def update(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("QLearningAgent.update is not implemented yet.")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("QLearningAgent.save is not implemented yet.")

    def load(self, path: str | Path) -> None:
        raise NotImplementedError("QLearningAgent.load is not implemented yet.")

    def q_values(self, state: Any) -> dict[str, float]:
        raise NotImplementedError("QLearningAgent.q_values is not implemented yet.")
