# Chaos Kitchen Showdown

Reinforcement Learning project comparing **Q-Learning**, **SARSA**, **Monte Carlo**, and an **Ensemble** agent in a simulated kitchen, with **cooperative two-chef multi-agent RL** and a **classical MFCC + GMM-HMM voice system** (no deep learning).

## Project Pipeline Structure

- `docs/FORMULATION.md` — Formal MDP state, action, reward, transition, and termination tables
- `backend/` — Numbered Python RL pipeline:
  - `s1_environment/` — `kitchen_config.py`, `kitchen_env.py` (`ChaosKitchenEnv`)
  - `s2_agents/` — `tabular_agent.py`, `q_learning_agent.py`, `sarsa_agent.py`, `monte_carlo_agent.py`, `ensemble_agent.py`
  - `s3_training/` — `episode_runner.py`, `train_agents.py`, `evaluate_agents.py`
  - `s4_multi_agent/` — `train_multi_agent.py` (cooperative two-chef training)
  - `s5_server/` — `api_schemas.py`, `api_server.py` (FastAPI live server)
  - `s6_voice/` — `audio_features.py` (MFCC), `hmm_recognizer.py` (GMM-HMM), `train_voice.py`
- `interface/` — TanStack Start + React + TypeScript + Tailwind SVG kitchen GUI

## Running Locally

### 1. Backend (`backend/`)

From the repository root:

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\pip.exe install -r backend\requirements.txt

# Train single-chef and two-chef agents
.\backend\.venv\Scripts\python.exe -m backend.s3_training.train_agents --agent all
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
