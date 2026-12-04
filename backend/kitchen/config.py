"""Configuration dataclass for the Chaos Kitchen RL environment."""

from dataclasses import dataclass


@dataclass
class KitchenConfig:
    """Environment settings matching the frontend Settings interface."""

    grid_width: int = 8
    grid_height: int = 6
    arrival_rate: int = 35
    customers: int = 4
    patience_min: int = 100
    patience_max: int = 180
    burn_time: int = 16
    rush: bool = True
    intensity: int = 2
    episode_limit: int = 240
