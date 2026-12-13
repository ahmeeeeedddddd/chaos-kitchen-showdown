# Chaos Kitchen Showdown — Live Demo Runbook & Script

This runbook provides a verified pre-demo checklist, startup commands, and a 5-minute live demonstration script covering single-agent policies, Ensemble voting, controlled evaluations, and Adaptive Difficulty mode.

---

## 1. Pre-Demo Health & Smoke Check

Run from the repository root (`chaos-kitchen-showdown/`):

```powershell
python scripts/demo_smoke_check.py
```

This verifies:
- Trained Q-tables (`q_learning.json`, `sarsa.json`, `monte_carlo.json`, `ensemble.json`) and 2-chef models exist in `backend/artifacts/`.
- Task 6 evaluation exports (`evaluation_report.json`, CSVs, Markdown, and 4 PNG plots) exist.
- Task 8 adaptive exports (`adaptive_report.json`, `adaptive_history.csv`, `adaptive_difficulty.png`) exist.
- Task 7 Final Report PDF (`docs/Chaos_Kitchen_Final_Report.pdf`) exists and is non-empty.
- FastAPI endpoints (`/health`, `/api/reset`, `/api/step`, `/api/q-values`, `/api/votes`, `/api/run-batch`, `/api/evaluation-report`, `/api/adaptive`, `/api/adaptive-report`, `/api/plots/...`) respond cleanly with real RL policies.
- Frontend production build (`npm run build`) and Vitest suite (`npm test`) pass.

If any artifacts are missing, regenerate them with:

```powershell
python -m backend.s3_training.train_agents --agent all
python -m backend.s3_training.run_ensemble
python -m backend.s4_multi_agent.train_multi_agent --agent all
python -m backend.s3_training.run_experiments --episodes 50
python -m backend.s3_training.run_adaptive --level-episodes 30 --traj-episodes 45
python -m backend.s3_training.generate_report
```

---

## 2. Launching the Application

Open two terminals in the repository root (or run `powershell -ExecutionPolicy Bypass -File scripts/start_demo.ps1`):

**Terminal 1 — FastAPI Backend (port 8000):**
```powershell
python -m uvicorn backend.s5_server.api_server:app --port 8000
```

**Terminal 2 — Frontend Dev Server (port 8080):**
```powershell
cd interface
npm run dev
```

Open **<http://localhost:8080/>** in the browser. Verify the bottom-right status badge reads **`PYTHON RL BACKEND`**.

---

## 3. Live Demo Walkthrough (~5 Minutes)

1. **Intro & Live Policy Execution (1 min)**
   - Click **Start Cooking**. Note the subtitle confirms `LIVE PYTHON RL BACKEND · TRAINED POLICIES`.
   - Point out **Top HUD**: Total Reward, Steps, and Success Rate update live from real FastAPI `/api/step` execution.
   - Switch the active agent pill between **Q-Learning**, **SARSA**, **Monte Carlo**, and **Ensemble**; watch the chef act on the 8x6 SVG kitchen.

2. **Agent Brain & Ensemble Voting (1 min)**
   - Click **AGENT BRAIN** (right edge or press `B`).
   - **Live tab**: inspect real Q-values for the current discrete state and toggle **Q-value heat map** on the kitchen floor.
   - **Ensemble tab**: show how **Q-Learning**, **SARSA**, and **Monte Carlo** cast votes and switch between **Majority Voting** and **Q-Value Averaging**.
   - **Log tab**: show live kitchen event telemetry.

3. **Controlled Experiments & Evaluation Sheet (1.5 min)**
   - Click **Run 50 Episodes** in the bottom dock (or press `R` to open Results).
   - **Overview tab**: compare **Normal**, **Rush Hour**, and **Low Patience** conditions across all four policies, including reward bars and learning curves.
   - **Variations & Speed tab**: show learning speed/convergence (`conv @ ep 600` for Q-Learning vs `1000` SARSA vs `1100` Monte Carlo) and controlled sweeps across **Order Rate**, **Customer Patience**, **Burn Time**, and **Rush Hour**.
   - **Plots & Analysis tab**: show exported matplotlib plots and the honest technical analysis explaining *why* TD beats Monte Carlo and *why* Ensemble gains are modest near the tabular ceiling.

4. **Adaptive Difficulty Mode (1 min)**
   - Open **SETTINGS** (left edge or press `S`) and toggle **Adaptive difficulty** ON.
   - Point out the HUD badge displaying `Adaptive Lv.3 Normal` and active parameter values (`arr 35 · pat 100-180 · burn 16`).
   - Run through episodes (or inspect the **Adaptive difficulty** table and trajectory plot in Results) to show how rolling reward/success dynamically scales order arrival interval, customer patience, and burn time with cooldown and hysteresis protection.

5. **Two-Chef Cooperative Bonus & Final Report (30 sec)**
   - Toggle **1 Chef / 2 Chefs** in the Top HUD to demonstrate cooperative multi-agent execution.
   - Present `docs/Chaos_Kitchen_Final_Report.pdf` for the complete written report.
