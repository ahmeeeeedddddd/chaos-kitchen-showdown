from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from .kitchen_config import KitchenConfig

# Ordered difficulty levels from easiest (1) to hardest (5).
DIFFICULTY_PROFILES: dict[int, dict[str, Any]] = {
    1: {
        "label": "Relaxed",
        "arrival_rate": 48,
        "patience_min": 150,
        "patience_max": 230,
        "burn_time": 24,
        "rush": False,
        "intensity": 1,
    },
    2: {
        "label": "Easy",
        "arrival_rate": 40,
        "patience_min": 125,
        "patience_max": 200,
        "burn_time": 20,
        "rush": True,
        "intensity": 1,
    },
    3: {
        "label": "Normal",
        "arrival_rate": 35,
        "patience_min": 100,
        "patience_max": 180,
        "burn_time": 16,
        "rush": True,
        "intensity": 2,
    },
    4: {
        "label": "Challenging",
        "arrival_rate": 26,
        "patience_min": 80,
        "patience_max": 140,
        "burn_time": 12,
        "rush": True,
        "intensity": 3,
    },
    5: {
        "label": "Chaos",
        "arrival_rate": 18,
        "patience_min": 60,
        "patience_max": 105,
        "burn_time": 8,
        "rush": True,
        "intensity": 4,
    },
}

MIN_LEVEL = 1
MAX_LEVEL = 5

# Hard safety bounds for all adapted parameters.
PARAM_BOUNDS = {
    "arrival_rate": (14, 55),
    "patience_min": (45, 180),
    "patience_max": (80, 250),
    "burn_time": (6, 28),
}


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


@dataclass
class DifficultyTransition:
    """Record of one adaptive difficulty level change."""

    episode: int
    prev_level: int
    new_level: int
    prev_label: str
    new_label: str
    direction: str  # "up" | "down"
    reason: str
    avg_reward: float
    avg_success: float
    arrival_rate: int
    patience_min: int
    patience_max: int
    burn_time: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DifficultyController:
    """Dynamically adjusts kitchen difficulty based on rolling reward and success rate.

    Anti-oscillation safeguards:
    - Rolling window smoothing (default 5 episodes)
    - Cooldown period after any level change (default 3 episodes)
    - Hysteresis deadzone between promotion and demotion thresholds
    - Bounded level and parameter clamping
    """

    def __init__(
        self,
        initial_level: int = 3,
        window_size: int = 5,
        min_episodes: int = 3,
        cooldown_episodes: int = 3,
        promote_reward: float = 150.0,
        promote_success: float = 0.88,
        demote_reward: float = 90.0,
        demote_success: float = 0.60,
    ) -> None:
        self.initial_level = _clamp(initial_level, MIN_LEVEL, MAX_LEVEL)
        self.level = self.initial_level
        self.window_size = max(2, int(window_size))
        self.min_episodes = max(2, int(min_episodes))
        self.cooldown_episodes = max(1, int(cooldown_episodes))
        self.promote_reward = float(promote_reward)
        self.promote_success = float(promote_success)
        self.demote_reward = float(demote_reward)
        self.demote_success = float(demote_success)

        self.recent_rewards: deque[float] = deque(maxlen=self.window_size)
        self.recent_successes: deque[float] = deque(maxlen=self.window_size)
        self.episodes_seen = 0
        self.cooldown_remaining = 0
        self.episodes_since_change = 0
        self.transitions: list[DifficultyTransition] = []

    def reset(self, level: int | None = None) -> None:
        """Reset rolling metrics and optionally restore starting difficulty level."""
        self.level = _clamp(level if level is not None else self.initial_level, MIN_LEVEL, MAX_LEVEL)
        self.recent_rewards.clear()
        self.recent_successes.clear()
        self.episodes_seen = 0
        self.cooldown_remaining = 0
        self.episodes_since_change = 0
        self.transitions = []

    @property
    def label(self) -> str:
        return str(DIFFICULTY_PROFILES[self.level]["label"])

    def current_params(self) -> dict[str, Any]:
        """Return bounded active parameters for the current difficulty level."""
        p = DIFFICULTY_PROFILES[self.level]
        arrival = _clamp(p["arrival_rate"], *PARAM_BOUNDS["arrival_rate"])
        p_min = _clamp(p["patience_min"], *PARAM_BOUNDS["patience_min"])
        p_max = max(p_min, _clamp(p["patience_max"], *PARAM_BOUNDS["patience_max"]))
        burn = _clamp(p["burn_time"], *PARAM_BOUNDS["burn_time"])
        return {
            "arrival_rate": arrival,
            "patience_min": p_min,
            "patience_max": p_max,
            "burn_time": burn,
            "rush": bool(p["rush"]),
            "intensity": int(p["intensity"]),
        }

    def apply_to_config(self, base: KitchenConfig | None = None) -> KitchenConfig:
        """Return a KitchenConfig updated with the active difficulty parameters."""
        cfg = base or KitchenConfig()
        params = self.current_params()
        return cfg.with_updates(**params)

    def recent_metrics(self) -> tuple[float, float]:
        """Return (rolling_avg_reward, rolling_avg_success_0_to_1)."""
        if not self.recent_rewards:
            return 0.0, 0.0
        avg_r = sum(self.recent_rewards) / len(self.recent_rewards)
        avg_s = sum(self.recent_successes) / len(self.recent_successes)
        return avg_r, avg_s

    def parameter_deltas(self) -> dict[str, int]:
        """Return active adjustments relative to Level 3 (Normal baseline)."""
        base = DIFFICULTY_PROFILES[3]
        cur = self.current_params()
        return {
            "arrivalRate": cur["arrival_rate"] - base["arrival_rate"],
            "patienceMin": cur["patience_min"] - base["patience_min"],
            "patienceMax": cur["patience_max"] - base["patience_max"],
            "burnTime": cur["burn_time"] - base["burn_time"],
        }

    def record_episode(self, reward: float, success: float) -> DifficultyTransition | None:
        """Record one completed episode and adapt difficulty if thresholds & cooldown allow."""
        self.episodes_seen += 1
        self.episodes_since_change += 1
        self.recent_rewards.append(float(reward))
        self.recent_successes.append(float(success))

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return None

        if len(self.recent_rewards) < self.min_episodes or self.episodes_since_change < self.min_episodes:
            return None

        avg_r, avg_s = self.recent_metrics()
        next_level = self.level
        direction = ""
        reason = ""

        if avg_s >= self.promote_success and avg_r >= self.promote_reward and self.level < MAX_LEVEL:
            next_level = self.level + 1
            direction = "up"
            reason = f"Strong run (avg reward {avg_r:.1f}, success {avg_s * 100:.0f}%)"
        elif (avg_s <= self.demote_success or avg_r <= self.demote_reward) and self.level > MIN_LEVEL:
            next_level = self.level - 1
            direction = "down"
            reason = f"High pressure (avg reward {avg_r:.1f}, success {avg_s * 100:.0f}%)"

        if next_level == self.level:
            return None

        prev_level = self.level
        prev_label = self.label
        self.level = next_level
        self.cooldown_remaining = self.cooldown_episodes
        self.episodes_since_change = 0
        # Clear rolling window after a transition so old-level episodes cannot trigger consecutive jumps.
        self.recent_rewards.clear()
        self.recent_successes.clear()

        params = self.current_params()
        transition = DifficultyTransition(
            episode=self.episodes_seen,
            prev_level=prev_level,
            new_level=self.level,
            prev_label=prev_label,
            new_label=self.label,
            direction=direction,
            reason=reason,
            avg_reward=round(avg_r, 2),
            avg_success=round(avg_s * 100.0, 1),
            arrival_rate=params["arrival_rate"],
            patience_min=params["patience_min"],
            patience_max=params["patience_max"],
            burn_time=params["burn_time"],
        )
        self.transitions.append(transition)
        return transition

    def status(self, enabled: bool = True) -> dict[str, Any]:
        """JSON-friendly snapshot for the FastAPI state and GUI display."""
        avg_r, avg_s = self.recent_metrics()
        params = self.current_params()
        return {
            "enabled": enabled,
            "level": self.level,
            "maxLevel": MAX_LEVEL,
            "label": self.label,
            "arrivalRate": params["arrival_rate"],
            "patienceMin": params["patience_min"],
            "patienceMax": params["patience_max"],
            "burnTime": params["burn_time"],
            "rush": params["rush"],
            "intensity": params["intensity"],
            "deltas": self.parameter_deltas(),
            "recentAvgReward": round(avg_r, 1),
            "recentSuccessRate": round(avg_s * 100.0, 1),
            "windowCount": len(self.recent_rewards),
            "windowSize": self.window_size,
            "cooldownRemaining": self.cooldown_remaining,
            "episodesSeen": self.episodes_seen,
            "lastTransition": self.transitions[-1].to_dict() if self.transitions else None,
        }
