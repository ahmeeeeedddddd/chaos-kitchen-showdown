"""SARSA agent stub."""

from pathlib import Path
from typing import Any

from .base import Agent


class SarsaAgent(Agent):
    """Tabular on-policy SARSA agent stub.

    TODO: Implement epsilon-greedy action selection, on-policy TD(0) updates,
    and Q-table serialization.
    """

    def select_action(self, state: Any) -> str:
        raise NotImplementedError("SarsaAgent.select_action is not implemented yet.")

    def update(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("SarsaAgent.update is not implemented yet.")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("SarsaAgent.save is not implemented yet.")

    def load(self, path: str | Path) -> None:
        raise NotImplementedError("SarsaAgent.load is not implemented yet.")

    def q_values(self, state: Any) -> dict[str, float]:
        raise NotImplementedError("SarsaAgent.q_values is not implemented yet.")
