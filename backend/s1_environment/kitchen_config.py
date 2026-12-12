from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

Condition = Literal["Normal", "Rush Hour", "Low Patience"]
Preset = Literal["easy", "normal", "hard"]


# Reward value for every kitchen event (see docs/FORMULATION.md §5).
@dataclass
class RewardConfig:
    serve: float = 20.0
    serve_patience_bonus: float = 5.0  # scaled by the customer's remaining patience
    chop: float = 1.0
    start_cooking: float = 1.0
    collect_cooked: float = 2.0
    plate: float = 1.0
    burnt: float = -8.0
    customer_left: float = -10.0
    kitchen_closed: float = -20.0
    invalid: float = -1.0
    collision: float = -1.0
    step: float = -0.1


# All tunable environment settings (mirrors the frontend Settings interface).
@dataclass
class KitchenConfig:
    grid_width: int = 8
    grid_height: int = 6
    arrival_rate: int = 35  # mean steps between customer arrivals
    customers: int = 4  # max customers waiting at once
    patience_min: int = 100
    patience_max: int = 180
    burn_time: int = 16  # steps cooked food survives on the stove before burning
    cook_time: int = 4  # steps the stove needs to cook food
    rush: bool = True
    intensity: int = 2  # arrival multiplier during rush hour
    rush_start: float = 0.40  # rush window as fractions of the shift
    rush_end: float = 0.65
    rush_patience_factor: float = 0.75  # rush-hour customers are less patient
    episode_limit: int = 240
    max_failures: int = 6  # angry customers before the kitchen closes early
    initial_orders: int = 1
    n_chefs: int = 1
    rewards: RewardConfig = field(default_factory=RewardConfig)

    # Validate and clamp settings after construction.
    def __post_init__(self) -> None:
        if self.n_chefs not in (1, 2):
            raise ValueError("n_chefs must be 1 or 2")
        if self.patience_max < self.patience_min:
            self.patience_max = self.patience_min
        self.arrival_rate = max(1, int(self.arrival_rate))
        self.customers = max(1, int(self.customers))

    # Difficulty presets: easy / normal / hard.
    @classmethod
    def preset(cls, name: Preset, **overrides: Any) -> "KitchenConfig":
        table: dict[str, dict[str, Any]] = {
            "easy": dict(arrival_rate=45, patience_min=140, patience_max=220, burn_time=24, rush=False),
            "normal": dict(),
            "hard": dict(arrival_rate=25, patience_min=70, patience_max=120, burn_time=10, intensity=3),
        }
        return cls(**{**table[name], **overrides})

    # Evaluation conditions used by the GUI results sheet.
    @classmethod
    def for_condition(cls, condition: Condition, **overrides: Any) -> "KitchenConfig":
        table: dict[str, dict[str, Any]] = {
            "Normal": dict(),
            "Rush Hour": dict(rush=True, intensity=3, rush_start=0.25, rush_end=0.75),
            "Low Patience": dict(patience_min=60, patience_max=100),
        }
        return cls(**{**table[condition], **overrides})

    # Return a validated copy with some fields changed.
    def with_updates(self, **changes: Any) -> "KitchenConfig":
        cfg = replace(self, **changes)
        cfg.__post_init__()
        return cfg

    # Plain-dict view for JSON / API responses.
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
