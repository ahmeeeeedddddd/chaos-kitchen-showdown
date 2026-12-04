"""Abstract base class for Chaos Kitchen RL agents."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class Agent(ABC):
    """Base interface shared by all tabular RL agents and the ensemble."""

    @abstractmethod
    def select_action(self, state: Any) -> str:
        """Choose an action for the given environment state."""

    @abstractmethod
    def update(self, *args: Any, **kwargs: Any) -> None:
        """Update the agent's policy or value estimates from experience."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist learned parameters (e.g., Q-table) to disk."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Load learned parameters from disk."""

    @abstractmethod
    def q_values(self, state: Any) -> dict[str, float]:
        """Return a mapping of action -> Q-value for the given state."""
