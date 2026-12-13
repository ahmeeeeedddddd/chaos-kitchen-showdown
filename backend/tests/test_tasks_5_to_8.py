from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.s1_environment import DIFFICULTY_PROFILES, DifficultyController, KitchenConfig
from backend.s5_server.api_server import app, session

ARTIFACTS = Path("backend/artifacts")


def test_difficulty_controller_promotion_demotion_cooldown_and_bounds() -> None:
    ctrl = DifficultyController(initial_level=3, window_size=4, min_episodes=3, cooldown_episodes=3)
    assert ctrl.level == 3
    assert ctrl.label == "Normal"

    # Hysteresis deadzone: intermediate metrics should not change level.
    for _ in range(4):
        assert ctrl.record_episode(reward=120.0, success=0.80) is None
    assert ctrl.level == 3

    # Strong performance triggers promotion after min_episodes.
    ctrl.reset(level=3)
    t1 = None
    for _ in range(3):
        t1 = ctrl.record_episode(reward=190.0, success=0.95)
    assert t1 is not None
    assert t1.direction == "up"
    assert ctrl.level == 4
    assert ctrl.cooldown_remaining == 3

    # Cooldown prevents immediate consecutive changes even under extreme metrics.
    for _ in range(3):
        assert ctrl.record_episode(reward=-150.0, success=0.0) is None
    assert ctrl.level == 4

    # Bounds: cannot exceed MAX_LEVEL (5) or drop below MIN_LEVEL (1).
    ctrl.reset(level=5)
    for _ in range(6):
        assert ctrl.record_episode(reward=220.0, success=1.0) is None
    assert ctrl.level == 5

    ctrl.reset(level=1)
    for _ in range(6):
        assert ctrl.record_episode(reward=-200.0, success=0.0) is None
    assert ctrl.level == 1

    # Config parameters stay within defined bounds.
    for lvl in DIFFICULTY_PROFILES:
        ctrl.reset(level=lvl)
        cfg = ctrl.apply_to_config(KitchenConfig())
        assert 14 <= cfg.arrival_rate <= 55
        assert 45 <= cfg.patience_min <= cfg.patience_max <= 250
        assert 6 <= cfg.burn_time <= 28


def test_fastapi_endpoints_and_real_policy_execution() -> None:
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["singleTrained"] is True

    # Run a complete episode with Ensemble and verify positive reward & served orders.
    res_reset = client.post("/api/reset", json={"nextEpisode": False})
    assert res_reset.status_code == 200
    state = res_reset.json()
    assert state["steps"] == 0

    for _ in range(240):
        step_res = client.post("/api/step", json={"agent": "Ensemble"})
        assert step_res.status_code == 200
        state = step_res.json()
        if state["complete"]:
            break

    assert state["complete"] is True
    assert state["steps"] > 0
    assert state["served"] > 0
    assert state["reward"] > 50.0

    # Verify all individual agents return valid Q-values and ensemble votes work.
    client.post("/api/reset", json={"nextEpisode": False})
    for ag in ("Q-Learning", "SARSA", "Monte Carlo", "Ensemble"):
        qv = client.get(f"/api/q-values?agent={ag}")
        assert qv.status_code == 200
        entries = qv.json()
        assert len(entries) == 10
        assert sum(1 for e in entries if e["chosen"]) == 1

    for mode in ("Majority Voting", "Q-Value Averaging"):
        assert client.post("/api/vote-mode", json={"mode": mode}).status_code == 200
        votes = client.get("/api/votes").json()
        assert votes["mode"] == mode
        assert len(votes["votes"]) == 3


def test_adaptive_mode_live_api_transitions() -> None:
    client = TestClient(app)
    try:
        # Configure short episodes so we can run 4 complete shifts quickly via the API.
        assert client.post("/api/adaptive", json={"enabled": True, "resetController": True, "level": 3}).status_code == 200
        session.difficulty.window_size = 3
        session.difficulty.min_episodes = 2
        session.difficulty.cooldown_episodes = 1
        session.difficulty.promote_reward = 20.0
        session.difficulty.promote_success = 0.5

        cfg = client.get("/api/state").json()
        assert cfg["adaptive"]["enabled"] is True
        assert cfg["adaptive"]["level"] == 3

        # Run 3 short episodes (60 steps each) with Ensemble so difficulty promotes 3 -> 4.
        session.config = session.config.with_updates(episode_limit=60)
        session.env.configure(session.config)
        for ep in range(3):
            client.post("/api/reset", json={"nextEpisode": ep > 0})
            for _ in range(60):
                st = client.post("/api/step", json={"agent": "Ensemble"}).json()
                if st["complete"]:
                    break

        status = client.get("/api/adaptive/status").json()
        assert status["episodesSeen"] == 3
        assert status["level"] >= 4
        assert len(status["transitions"]) >= 1
    finally:
        # Restore session defaults so smoke checks or subsequent tests start clean.
        session.difficulty = DifficultyController(initial_level=3)
        session.set_adaptive(False, reset_controller=True, level=3)
        session.configure(
            # Reset back to standard KitchenConfig defaults
            __import__("backend.s5_server.api_schemas", fromlist=["Settings"]).Settings()
        )
        session.reset(next_episode=False)


def test_task6_and_task7_exports_and_pdf_report() -> None:
    eval_path = ARTIFACTS / "evaluation_report.json"
    assert eval_path.exists()
    rep = json.loads(eval_path.read_text(encoding="utf-8"))
    for key in ("Order Rate", "Customer Patience", "Burn Time", "Rush Hour"):
        assert key in rep["variations"]
        assert len(rep["variations"][key]) == 16  # 4 settings x 4 agents
    assert len(rep["analysis"]) >= 4
    assert (ARTIFACTS / "evaluation_summary.csv").exists()
    assert (ARTIFACTS / "evaluation_variations.csv").exists()
    assert (ARTIFACTS / "evaluation_tables.md").exists()

    adaptive_path = ARTIFACTS / "adaptive_report.json"
    assert adaptive_path.exists()
    ad = json.loads(adaptive_path.read_text(encoding="utf-8"))
    assert len(ad["trajectory"]["transitions"]) >= 2

    pdf_path = Path("docs/Chaos_Kitchen_Final_Report.pdf")
    assert pdf_path.exists()
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 10_000
