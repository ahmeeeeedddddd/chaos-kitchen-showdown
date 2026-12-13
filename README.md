# Chaos Kitchen Showdown

Reinforcement Learning project comparing **Q-Learning**, **SARSA**, **Monte Carlo**, and an **Ensemble** agent in a simulated kitchen, with **cooperative two-chef multi-agent RL** and a **classical MFCC + GMM-HMM voice system** (no deep learning).

## Project Pipeline Structure

- `docs/FORMULATION.md` — Formal MDP state, action, reward, transition, and termination tables
- `docs/AGENTS_AND_TRAINING.md` — Fair training pipeline, hyperparameter tuning, ensemble rules, online RL and hierarchical RL, with results
- `backend/` — Numbered Python RL pipeline:
  - `s1_environment/` — `kitchen_config.py`, `kitchen_env.py` (`ChaosKitchenEnv`)
  - `s2_agents/` — `tabular_agent.py`, `q_learning_agent.py`, `sarsa_agent.py`, `monte_carlo_agent.py`, `ensemble_agent.py`
  - `s3_training/` — `episode_runner.py`, `train_agents.py`, `tune_hyperparams.py`, `run_ensemble.py`, `evaluate_agents.py`
  - `s4_multi_agent/` — `train_multi_agent.py` (cooperative two-chef training)
  - `s5_server/` — `api_schemas.py`, `api_server.py` (FastAPI live server)
  - `s6_voice/` — `audio_features.py` (MFCC), `hmm_recognizer.py` (GMM-HMM), `train_voice.py`
  - `s7_online_rl/` — `online_learning.py` (trained agent keeps learning vs frozen copy under a mid-run change)
  - `s8_hierarchical/` — `hierarchical_agent.py`, `train_hierarchical.py` (two-level subgoal agent vs flat agents)
- `interface/` — TanStack Start + React + TypeScript + Tailwind SVG kitchen GUI

## Running Locally

### 1. Backend (`backend/`)

From the repository root:

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\pip.exe install -r backend\requirements.txt

# Tune alpha/gamma per algorithm (same grid and budget), then train all three on the same shifts
.\backend\.venv\Scripts\python.exe -m backend.s3_training.tune_hyperparams --seeds 1 2 3
.\backend\.venv\Scripts\python.exe -m backend.s3_training.train_agents --agent all
.\backend\.venv\Scripts\python.exe -m backend.s3_training.run_ensemble

# Bonus experiments: online RL and hierarchical RL
.\backend\.venv\Scripts\python.exe -m backend.s7_online_rl.online_learning
.\backend\.venv\Scripts\python.exe -m backend.s8_hierarchical.train_hierarchical

# Train two-chef agents
.\backend\.venv\Scripts\python.exe -m backend.s4_multi_agent.train_multi_agent --agent all

# Evaluate against random baseline
.\backend\.venv\Scripts\python.exe -m backend.s3_training.evaluate_agents --episodes 40 --condition Normal

# Start the live FastAPI backend
.\backend\.venv\Scripts\uvicorn.exe backend.s5_server.api_server:app --reload --port 8000
```

API docs: <http://127.0.0.1:8000/docs>

### 2. Frontend (`interface/`)

```powershell
cd interface
npm install --legacy-peer-deps
npm run dev
```

Runs at <http://localhost:8080/> (auto-connects to the Python backend at port 8000, or falls back to the offline mock).
