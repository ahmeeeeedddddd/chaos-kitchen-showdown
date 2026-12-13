from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.s5_server.api_server import app  # noqa: E402

REQUIRED_ARTIFACTS = [
    "backend/artifacts/best_hyperparams.json",
    "backend/artifacts/q_learning.json",
    "backend/artifacts/sarsa.json",
    "backend/artifacts/monte_carlo.json",
    "backend/artifacts/ensemble.json",
    "backend/artifacts/training_summary.json",
    "backend/artifacts/ensemble_report.json",
    "backend/artifacts/evaluation_report.json",
    "backend/artifacts/evaluation_summary.csv",
    "backend/artifacts/evaluation_variations.csv",
    "backend/artifacts/evaluation_tables.md",
    "backend/artifacts/adaptive_report.json",
    "backend/artifacts/adaptive_history.csv",
    "backend/artifacts/plots/learning_curves.png",
    "backend/artifacts/plots/condition_comparison.png",
    "backend/artifacts/plots/controlled_variations.png",
    "backend/artifacts/plots/convergence_speed.png",
    "backend/artifacts/plots/adaptive_difficulty.png",
    "docs/Chaos_Kitchen_Final_Report.pdf",
]


def main() -> int:
    print("1. Checking required artifacts and Final Report PDF...")
    missing = [p for p in REQUIRED_ARTIFACTS if not (ROOT / p).exists()]
    if missing:
        print("FAIL: Missing required files:")
        for m in missing:
            print(f"  - {m}")
        return 1
    pdf_size = (ROOT / "docs/Chaos_Kitchen_Final_Report.pdf").stat().st_size
    assert pdf_size > 10_000, f"Final Report PDF unexpectedly small: {pdf_size} bytes"
    print(f"   OK: All {len(REQUIRED_ARTIFACTS)} files present (PDF = {pdf_size:,} bytes).")

    print("2. Checking FastAPI backend endpoints via TestClient...")
    client = TestClient(app)

    r = client.get("/health")
    assert r.status_code == 200, r.text
    health = r.json()
    assert health["status"] == "ok" and health["singleTrained"], f"Health check failed: {health}"
    print(f"   OK: /health -> {health}")

    # Test resetting & stepping each individual agent + Ensemble
    for ag in ("Q-Learning", "SARSA", "Monte Carlo", "Ensemble"):
        assert client.post("/api/reset", json={"nextEpisode": False}).status_code == 200
        step_res = client.post("/api/step", json={"agent": ag})
        assert step_res.status_code == 200, step_res.text
        st = step_res.json()
        assert st["steps"] == 1
        qv = client.get(f"/api/q-values?agent={ag}")
        assert qv.status_code == 200 and len(qv.json()) == 10
    print("   OK: /api/reset, /api/step, and /api/q-values verified for all 4 agents.")

    # Test ensemble votes & vote-mode switch
    for mode in ("Majority Voting", "Q-Value Averaging"):
        assert client.post("/api/vote-mode", json={"mode": mode}).status_code == 200
        vt = client.get("/api/votes")
        assert vt.status_code == 200 and vt.json()["mode"] == mode
    print("   OK: /api/votes and /api/vote-mode verified.")

    # Test batch evaluation endpoint
    batch = client.post("/api/run-batch", json={"n": 10, "condition": "Normal"})
    assert batch.status_code == 200 and len(batch.json()) == 4
    print("   OK: /api/run-batch (10 episodes) returned 4 agent results.")

    # Test evaluation report, adaptive report, and plot serving
    ev_rep = client.get("/api/evaluation-report")
    assert ev_rep.status_code == 200 and len(ev_rep.json()["variations"]) == 4
    ad_rep = client.get("/api/adaptive-report")
    assert ad_rep.status_code == 200 and len(ad_rep.json()["trajectory"]["transitions"]) >= 2
    for plot_name in ("learning_curves.png", "controlled_variations.png", "adaptive_difficulty.png"):
        pr = client.get(f"/api/plots/{plot_name}")
        assert pr.status_code == 200 and pr.headers["content-type"] == "image/png"
    print("   OK: /api/evaluation-report, /api/adaptive-report, and /api/plots/* verified.")

    # Test adaptive difficulty toggle & status
    ad_on = client.post("/api/adaptive", json={"enabled": True, "resetController": True, "level": 3})
    assert ad_on.status_code == 200 and ad_on.json()["adaptive"]["enabled"] is True
    ad_off = client.post("/api/adaptive", json={"enabled": False})
    assert ad_off.status_code == 200 and ad_off.json()["adaptive"]["enabled"] is False
    print("   OK: /api/adaptive toggle verified.")

    print("ALL PRE-DEMO SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
