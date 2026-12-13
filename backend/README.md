# Chaos Kitchen Python Backend

Numbered RL pipeline:

1. `s1_environment/` — `ChaosKitchenEnv` and `KitchenConfig`
2. `s2_agents/` — `QLearningAgent`, `SarsaAgent`, `MonteCarloAgent`, `EnsembleAgent`
3. `s3_training/` — single-chef training & evaluation CLIs
4. `s4_multi_agent/` — cooperative two-chef training CLI
5. `s5_server/` — FastAPI server connecting the GUI to live agents & voice HMMs
6. `s6_voice/` — MFCC feature extraction, GMM-HMM command recognizer, and trainer CLI
7. `s7_online_rl/` — online learning vs frozen policy under a mid-run environment change
8. `s8_hierarchical/` — two-level (subgoal + navigation) agent and comparison with the flat agents

Results and design notes for steps 2–3, 7 and 8: `docs/AGENTS_AND_TRAINING.md`.

## Commands (run from repository root)

```powershell
# Tune alpha/gamma (same grid for every algorithm), then train single-chef agents on identical shifts
.\backend\.venv\Scripts\python.exe -m backend.s3_training.tune_hyperparams --seeds 1 2 3
.\backend\.venv\Scripts\python.exe -m backend.s3_training.train_agents --agent all

# Ensemble: vote trace, comparison with members, ablations
.\backend\.venv\Scripts\python.exe -m backend.s3_training.run_ensemble

# Online RL (trained agent keeps learning vs frozen copy; kitchen changes at shift 200)
.\backend\.venv\Scripts\python.exe -m backend.s7_online_rl.online_learning --drift rush

# Hierarchical RL (train two-level agent, compare with flat agents)
.\backend\.venv\Scripts\python.exe -m backend.s8_hierarchical.train_hierarchical

# Train two-chef cooperative teams
.\backend\.venv\Scripts\python.exe -m backend.s4_multi_agent.train_multi_agent --agent all

# Evaluate single-chef agents vs random baseline
.\backend\.venv\Scripts\python.exe -m backend.s3_training.evaluate_agents --episodes 40 --condition Normal

# Train MFCC + GMM-HMM voice recognizer on WAV samples in backend/s6_voice/data/
.\backend\.venv\Scripts\python.exe -m backend.s6_voice.train_voice

# Start FastAPI server
.\backend\.venv\Scripts\uvicorn.exe backend.s5_server.api_server:app --reload --port 8000
```
