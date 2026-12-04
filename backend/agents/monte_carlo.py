"""Monte Carlo control agent stub."""

from pathlib import Path
from typing import Any

from .base import Agent


class MonteCarloAgent(Agent):
    """First-visit / every-visit Monte Carlo control agent stub.

    TODO: Implement episode trajectory buffering, return calculation,
    policy improvement, and Q-table serialization.
    """

    def select_action(self, state: Any) -> str:
        raise NotImplementedError("MonteCarloAgent.select_action is not implemented yet.")

    def update(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("MonteCarloAgent.update is not implemented yet.")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("MonteCarloAgent.save is not implemented yet.")

    def load(self, path: str | Path) -> None:
        raise NotImplementedError("MonteCarloAgent.load is not implemented yet.")

    def q_values(self, state: Any) -> dict[str, float]:
        raise NotImplementedError("MonteCarloAgent.q_values is not implemented yet.")
