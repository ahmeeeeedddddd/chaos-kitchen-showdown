# Chaos Kitchen Showdown

Reinforcement Learning university project comparing **Q-Learning**, **SARSA**, **Monte Carlo**, and an **Ensemble** agent in a simulated kitchen environment.

## Project Structure

- `interface/` — TanStack Start + React + TypeScript + Tailwind frontend
- `backend/` — Python RL environment (`ChaosKitchenEnv`), tabular agents, training/evaluation scripts, and FastAPI server
- `docs/` — Architecture and API contract documentation ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md))

## Running Locally

### 1. Frontend (`interface/`)

```powershell
cd interface
npm install --legacy-peer-deps
npm run dev
```

Runs at <http://localhost:8080/>.

### 2. Backend (`backend/`)

From the repository root:

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
.\backend\.venv\Scripts\uvicorn.exe backend.server.main:app --reload --port 8000
```

API docs: <http://127.0.0.1:8000/docs>
