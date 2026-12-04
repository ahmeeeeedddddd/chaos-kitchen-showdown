# Chaos Kitchen Python Backend

Python Reinforcement Learning environment, tabular RL agents (`Q-Learning`, `SARSA`, `Monte Carlo`, `Ensemble`), training/evaluation scripts, and FastAPI server for **Chaos Kitchen**.

## 1. Setup Virtual Environment

From the repository root:

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

## 2. Run Tests

```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend\tests
```

## 3. Train & Evaluate (Stubs)

```powershell
.\backend\.venv\Scripts\python.exe -m backend.training.train --agent q_learning --episodes 500
.\backend\.venv\Scripts\python.exe -m backend.training.evaluate --episodes 100 --condition Normal
```

## 4. Run the FastAPI Server

From the repository root:

```powershell
.\backend\.venv\Scripts\uvicorn.exe backend.server.main:app --reload --port 8000
```

Check health: <http://127.0.0.1:8000/health>
API docs: <http://127.0.0.1:8000/docs>
