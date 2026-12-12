# Chaos Kitchen Python Backend

Numbered RL pipeline:

1. `s1_environment/` — `ChaosKitchenEnv` and `KitchenConfig`
2. `s2_agents/` — `QLearningAgent`, `SarsaAgent`, `MonteCarloAgent`, `EnsembleAgent`
3. `s3_training/` — single-chef training & evaluation CLIs
4. `s4_multi_agent/` — cooperative two-chef training CLI
5. `s5_server/` — FastAPI server connecting the GUI to live agents & voice HMMs
6. `s6_voice/` — MFCC feature extraction, GMM-HMM command recognizer, and trainer CLI

## Commands (run from repository root)

```powershell
# Train single-chef agents
.\backend\.venv\Scripts\python.exe -m backend.s3_training.train_agents --agent all

# Train two-chef cooperative teams
.\backend\.venv\Scripts\python.exe -m backend.s4_multi_agent.train_multi_agent --agent all

# Evaluate single-chef agents vs random baseline
.\backend\.venv\Scripts\python.exe -m backend.s3_training.evaluate_agents --episodes 40 --condition Normal

# Train MFCC + GMM-HMM voice recognizer on WAV samples in backend/s6_voice/data/
.\backend\.venv\Scripts\python.exe -m backend.s6_voice.train_voice

# Start FastAPI server
.\backend\.venv\Scripts\uvicorn.exe backend.s5_server.api_server:app --reload --port 8000
```
