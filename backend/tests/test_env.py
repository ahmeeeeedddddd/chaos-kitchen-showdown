"""Placeholder tests for ChaosKitchenEnv and backend scaffolding."""

from backend.kitchen import ChaosKitchenEnv, KitchenConfig


def test_kitchen_config_defaults() -> None:
    cfg = KitchenConfig()
    assert cfg.grid_width == 8
    assert cfg.grid_height == 6
    assert cfg.episode_limit == 240


def test_env_instantiation() -> None:
    env = ChaosKitchenEnv()
    assert env.config.burn_time == 16
