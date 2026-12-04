"""Chaos Kitchen Reinforcement Learning environment stub."""

from typing import Any

from .config import KitchenConfig


class ChaosKitchenEnv:
    """Stub RL environment for Chaos Kitchen.

    TODO: Implement grid world, order queue, chef state, cooking/burning
    mechanics, rush hour dynamics, and reward shaping.
    """

    def __init__(self, config: KitchenConfig | None = None) -> None:
        self.config = config or KitchenConfig()
        # TODO: Initialize action space, observation/state space, and RNG.

    def reset(self, next_episode: bool = False) -> dict[str, Any]:
        """Reset the environment to an initial state.

        TODO: Reset chef position, order queue, counters, and episode state.
        """
        raise NotImplementedError("ChaosKitchenEnv.reset is not implemented yet.")

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Advance the environment by one step given an action.

        TODO: Apply chef movement or station action, update orders/patience,
        compute step reward, check termination, and return (state, reward, done, info).
        """
        raise NotImplementedError("ChaosKitchenEnv.step is not implemented yet.")
