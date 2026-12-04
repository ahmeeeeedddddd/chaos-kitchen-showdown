"""Ensemble agent stub supporting Majority Voting and Q-Value Averaging."""

from pathlib import Path
from typing import Any, Literal

from .base import Agent

VoteMode = Literal["Majority Voting", "Q-Value Averaging"]


class EnsembleAgent(Agent):
    """Combines Q-Learning, SARSA, and Monte Carlo agents.

    Supports two decision strategies:
    - Majority Voting (with Q-value confidence tie-breaking)
    - Q-Value Averaging
    """

    def __init__(
        self,
        agents: list[Agent] | None = None,
        mode: VoteMode = "Majority Voting",
    ) -> None:
        self.agents = agents or []
        self.mode: VoteMode = mode

    def select_action(self, state: Any) -> str:
        """Dispatch to majority_vote or q_value_average based on self.mode."""
        raise NotImplementedError("EnsembleAgent.select_action is not implemented yet.")

    def majority_vote(self, state: Any) -> tuple[str, bool]:
        """Return (chosen_action, tied) using majority voting across member agents.

        TODO: Tally each member's action and break ties using Q-value confidence.
        """
        raise NotImplementedError("EnsembleAgent.majority_vote is not implemented yet.")

    def q_value_average(self, state: Any) -> str:
        """Return the action with the highest mean Q-value across member agents.

        TODO: Average q_values(state) across members and break ties deterministically.
        """
        raise NotImplementedError("EnsembleAgent.q_value_average is not implemented yet.")

    def update(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("EnsembleAgent.update is not implemented yet.")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("EnsembleAgent.save is not implemented yet.")

    def load(self, path: str | Path) -> None:
        raise NotImplementedError("EnsembleAgent.load is not implemented yet.")

    def q_values(self, state: Any) -> dict[str, float]:
        """Return averaged Q-values across member agents."""
        raise NotImplementedError("EnsembleAgent.q_values is not implemented yet.")
