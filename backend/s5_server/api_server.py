from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.s1_environment import ACTIONS, ChaosKitchenEnv, DifficultyController, KitchenConfig
from backend.s1_environment.kitchen_env import HELD_ICONS
from backend.s2_agents import EnsembleAgent
from backend.s3_training.evaluate_agents import DEFAULT_ARTIFACTS, evaluate_all, load_trained_agents
from backend.s3_training.run_adaptive import run_adaptive_experiments
from backend.s3_training.run_experiments import run_all_experiments
from backend.s4_multi_agent.train_multi_agent import DEFAULT_MULTI_DIR, load_trained_teams

try:
    from backend.s6_voice.audio_features import VOICE_COMMANDS, extract_mfcc, read_wav_bytes
    from backend.s6_voice.hmm_recognizer import VoiceRecognizer
    from backend.s6_voice.train_voice import (
        DEFAULT_DATA_DIR,
        DEFAULT_MODEL_PATH,
        DEFAULT_REPORT_PATH,
        command_slug,
        sample_counts,
        train_voice_models,
    )

    VOICE_DEPS_AVAILABLE = True
except Exception:  # pragma: no cover - optional audio dependencies (librosa/hmmlearn)
    VOICE_DEPS_AVAILABLE = False
    VOICE_COMMANDS = (
        "start",
        "pause",
        "reset",
        "step",
        "status",
        "next agent",
        "q learning",
        "sarsa",
        "monte carlo",
        "ensemble",
    )
    DEFAULT_DATA_DIR = Path("backend/artifacts/voice_data")
    DEFAULT_MODEL_PATH = Path("backend/artifacts/voice_hmm.pkl")
    DEFAULT_REPORT_PATH = Path("backend/artifacts/voice_report.json")

from .api_schemas import (
    ActionCount,
    AdaptiveStatus,
    AdaptiveToggleRequest,
    AgentId,
    ChefState,
    KitchenState,
    LogEntry,
    OrderSchema,
    QValueEntry,
    ResetRequest,
    Result,
    RunBatchRequest,
    SetVoteModeRequest,
    Settings,
    StepRequest,
    VoteEntry,
    VotesResponse,
)


# Live server session holding the active environment, loaded RL agents, adaptive controller, and voice HMMs.
class KitchenSession:
    # Initialize environment, trained single/multi-chef agents, difficulty controller, and voice recognizer.
    def __init__(self) -> None:
        self.config = KitchenConfig()
        self.env = ChaosKitchenEnv(self.config, seed=42)
        self.single_agents = load_trained_agents(DEFAULT_ARTIFACTS)
        self.multi_teams = load_trained_teams(DEFAULT_MULTI_DIR)
        self.difficulty = DifficultyController(initial_level=3)
        self.adaptive_enabled = False
        self.voice = VoiceRecognizer() if VOICE_DEPS_AVAILABLE else None
        if self.voice is not None and DEFAULT_MODEL_PATH.exists():
            try:
                self.voice.load(DEFAULT_MODEL_PATH)
            except Exception:
                pass
        self.logs: list[LogEntry] = []
        self._log_id = 0
        self.last_events: list[dict[str, Any]] = []
        self.last_reward_pulse = 0.0
        self.last_burnt = False
        self.episode_reward = 0.0
        self.reset(next_episode=False)

    # Reload trained single/multi-chef tables from disk (useful if training runs after server boot).
    def reload_agents(self) -> None:
        self.single_agents = load_trained_agents(DEFAULT_ARTIFACTS)
        self.multi_teams = load_trained_teams(DEFAULT_MULTI_DIR)

    # Append a formatted event entry to the live log buffer.
    def _log(self, text: str, kind: str = "info") -> None:
        self._log_id += 1
        self.logs = [LogEntry(id=self._log_id, text=text, kind=kind), *self.logs][:80]

    # Reset the kitchen shift and clear transient event flags.
    def reset(self, next_episode: bool = False) -> KitchenState:
        if self.adaptive_enabled:
            self.config = self.difficulty.apply_to_config(self.config)
            self.env.configure(self.config)
        self.env.reset(next_episode=next_episode)
        self.logs = []
        self.last_events = []
        self.last_reward_pulse = 0.0
        self.last_burnt = False
        self.episode_reward = 0.0
        if self.adaptive_enabled:
            self._log(
                f"Kitchen ready (Adaptive Lv.{self.difficulty.level} {self.difficulty.label})."
            )
        else:
            self._log("Kitchen ready. A fresh shift begins.")
        return self.to_kitchen_state()

    # Toggle adaptive difficulty mode and optionally reset/set difficulty level.
    def set_adaptive(self, enabled: bool, reset_controller: bool = False, level: int | None = None) -> KitchenState:
        self.adaptive_enabled = enabled
        if reset_controller or level is not None:
            self.difficulty.reset(level=level)
        if enabled:
            self.config = self.difficulty.apply_to_config(self.config)
            self.env.configure(self.config)
            self._log(
                f"Adaptive difficulty enabled: Lv.{self.difficulty.level} {self.difficulty.label} "
                f"(arrival {self.config.arrival_rate}, patience {self.config.patience_min}-{self.config.patience_max}, burn {self.config.burn_time})."
            )
        else:
            self._log("Adaptive difficulty paused; manual settings active.")
        return self.to_kitchen_state()

    # Apply new GUI settings (rebuilds env cleanly if chef count changed).
    def configure(self, patch: Settings) -> KitchenState:
        prev_chefs = self.config.n_chefs
        self.adaptive_enabled = bool(patch.adaptive)
        self.config = KitchenConfig(
            arrival_rate=patch.arrivalRate,
            customers=patch.customers,
            patience_min=patch.patienceMin,
            patience_max=patch.patienceMax,
            burn_time=patch.burnTime,
            rush=patch.rush,
            intensity=patch.intensity,
            episode_limit=patch.episodeLimit,
            n_chefs=2 if patch.nChefs >= 2 else 1,
        )
        if self.adaptive_enabled:
            self.config = self.difficulty.apply_to_config(self.config)
        self.env.configure(self.config)
        if self.config.n_chefs != prev_chefs:
            self.reset(next_episode=False)
            self._log(f"Switched to {self.config.n_chefs}-chef mode.")
        return self.to_kitchen_state()

    # Advance one step using the selected single-chef agent or two-chef team.
    def step(self, agent_id: AgentId) -> KitchenState:
        if self.env.done:
            return self.to_kitchen_state()
        if self.env.n_chefs == 1:
            obs = self.env.observe(0)
            ag = self.single_agents[agent_id]
            act = ag.select_action(obs, greedy=True)
            _, reward, _, info = self.env.step(act)
            self.episode_reward += float(reward)
        else:
            team = self.multi_teams[agent_id]
            acts = [team[i].select_action(self.env.observe(i), greedy=True) for i in range(2)]
            _, rewards, _, info = self.env.step(acts)
            self.episode_reward += sum(float(r) for r in rewards)

        self.last_events = info["events"]
        self.last_burnt = any(e["type"] == "burnt" for e in self.last_events)
        served_rewards = [float(e.get("reward", 0.0)) for e in self.last_events if e["type"] == "served"]
        self.last_reward_pulse = round(sum(served_rewards), 1)

        for ev in self.last_events:
            t = ev["type"]
            kind = (
                "good"
                if t in ("served", "collected", "shift_complete")
                else "bad"
                if t in ("burnt", "customer_left", "kitchen_closed", "collision")
                else "info"
            )
            self._log(ev["text"], kind)

        if self.env.done and self.adaptive_enabled:
            total_orders = self.env.stats.served + self.env.stats.failed
            success_frac = (self.env.stats.served / total_orders) if total_orders else 0.0
            transition = self.difficulty.record_episode(self.episode_reward, success_frac)
            if transition is not None:
                self.config = self.difficulty.apply_to_config(self.config)
                self.env.configure(self.config)
                verb = "raised" if transition.direction == "up" else "lowered"
                msg = (
                    f"Difficulty {verb} to Lv.{transition.new_level} {transition.new_label}: "
                    f"arrival {transition.arrival_rate}, patience {transition.patience_min}-{transition.patience_max}, "
                    f"burn {transition.burn_time}."
                )
                self._log(msg, "good" if transition.direction == "down" else "info")
                self.last_events.append({"type": "difficulty_changed", "text": msg, **transition.to_dict()})

        return self.to_kitchen_state()

    # Return Q-value breakdown for chef 0 under the requested agent.
    def q_values(self, agent_id: AgentId) -> list[QValueEntry]:
        obs = self.env.observe(0)
        ag = self.single_agents[agent_id] if self.env.n_chefs == 1 else self.multi_teams[agent_id][0]
        qv = ag.q_values(obs)
        greedy_act = ACTIONS[ag.select_action(obs, greedy=True)]
        return [QValueEntry(action=a, value=round(qv[a], 2), chosen=(a == greedy_act)) for a in ACTIONS]  # type: ignore[arg-type]

    # Return ensemble member votes and decision for chef 0.
    def votes(self) -> VotesResponse:
        obs = self.env.observe(0)
        ens: EnsembleAgent = self.single_agents["Ensemble"] if self.env.n_chefs == 1 else self.multi_teams["Ensemble"][0]
        raw_votes = ens.votes(obs)
        vote_entries = [VoteEntry(agent=name, action=ACTIONS[idx]) for name, idx in raw_votes]  # type: ignore[arg-type]
        counts = [
            ActionCount(action=a, count=sum(1 for _, idx in raw_votes if ACTIONS[idx] == a))  # type: ignore[arg-type]
            for a in ACTIONS
        ]
        maj_idx, tied = ens.majority_vote(obs)
        final_idx = ens.q_value_average(obs) if ens.mode == "Q-Value Averaging" else maj_idx
        return VotesResponse(
            votes=vote_entries,
            counts=counts,
            final=ACTIONS[final_idx],  # type: ignore[arg-type]
            tied=tied,
            mode=ens.mode,
        )

    # Update ensemble voting mode across single and multi-chef ensembles.
    def set_vote_mode(self, mode: str) -> None:
        self.single_agents["Ensemble"].mode = mode
        for member in self.multi_teams["Ensemble"]:
            member.mode = mode

    # Map ChaosKitchenEnv internal state to the GUI's KitchenState schema.
    def to_kitchen_state(self) -> KitchenState:
        e = self.env
        chefs = [
            ChefState(x=c.x, y=c.y, held=HELD_ICONS[c.held], action=c.last_action)  # type: ignore[arg-type]
            for c in e.chefs
        ]
        stove = e.stove
        if stove.status == "cooking":
            progress = min(100.0, 100.0 * stove.timer / max(1, e.config.cook_time))
            phase = 2
        elif stove.status == "ready":
            progress = 100.0
            phase = 3
        else:
            progress = 0.0
            phase = e.chefs[0].held
        return KitchenState(
            chef=chefs[0],
            chefs=chefs,
            nChefs=e.n_chefs,
            steps=e.t,
            reward=round(self.episode_reward, 1),
            served=e.stats.served,
            failed=e.stats.failed,
            orders=[
                OrderSchema(id=o.id, name=o.dish, icon=o.icon, patience=o.patience, maxPatience=o.max_patience)
                for o in e.orders
            ],
            logs=self.logs,
            progress=round(progress, 1),
            phase=phase,
            stoveStatus=stove.status,  # type: ignore[arg-type]
            action=e.chefs[0].last_action,  # type: ignore[arg-type]
            rush=e.rush_active,
            burnt=self.last_burnt,
            complete=e.done,
            episode=e.episode,
            rewardPulse=self.last_reward_pulse,
            cookAge=stove.ready_age,
            events=self.last_events,
            adaptive=AdaptiveStatus(**self.difficulty.status(self.adaptive_enabled)),
        )


app = FastAPI(title="Chaos Kitchen RL API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
session = KitchenSession()


# Health check including model readiness flags.
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "singleTrained": (DEFAULT_ARTIFACTS / "q_learning.json").exists(),
        "multiTrained": (DEFAULT_MULTI_DIR / "q_learning_chef0.json").exists(),
        "voiceTrained": bool(session.voice and session.voice.is_trained),
        "voiceDepsAvailable": VOICE_DEPS_AVAILABLE,
        "evaluationReady": (DEFAULT_ARTIFACTS / "evaluation_report.json").exists(),
        "adaptiveReady": (DEFAULT_ARTIFACTS / "adaptive_report.json").exists(),
    }


# Reset the kitchen simulation.
@app.post("/api/reset", response_model=KitchenState)
def reset(payload: ResetRequest | None = None) -> KitchenState:
    return session.reset(next_episode=bool(payload and payload.nextEpisode))


# Advance one step under the requested agent.
@app.post("/api/step", response_model=KitchenState)
def step(payload: StepRequest) -> KitchenState:
    return session.step(payload.agent)


# Return current simulation state.
@app.get("/api/state", response_model=KitchenState)
def get_state() -> KitchenState:
    return session.to_kitchen_state()


# Return Q-values for the current state and agent.
@app.get("/api/q-values", response_model=list[QValueEntry])
def get_q_values(agent: AgentId = Query(default="Ensemble")) -> list[QValueEntry]:
    return session.q_values(agent)


# Return ensemble member votes for the current state.
@app.get("/api/votes", response_model=VotesResponse)
def get_votes() -> VotesResponse:
    return session.votes()


# Update kitchen settings (including 1-chef / 2-chef mode and adaptive toggle).
@app.post("/api/configure", response_model=KitchenState)
def configure(patch: Settings) -> KitchenState:
    return session.configure(patch)


# Toggle or reset adaptive difficulty controller.
@app.post("/api/adaptive", response_model=KitchenState)
def set_adaptive(payload: AdaptiveToggleRequest) -> KitchenState:
    return session.set_adaptive(
        enabled=payload.enabled,
        reset_controller=payload.resetController,
        level=payload.level,
    )


# Inspect current adaptive difficulty status and history.
@app.get("/api/adaptive/status")
def get_adaptive_status() -> dict[str, Any]:
    return {
        **session.difficulty.status(session.adaptive_enabled),
        "transitions": [t.to_dict() for t in session.difficulty.transitions],
    }


# Switch ensemble voting strategy.
@app.post("/api/vote-mode")
def set_vote_mode(payload: SetVoteModeRequest) -> dict[str, str]:
    session.set_vote_mode(payload.mode)
    return {"mode": payload.mode}


# Run greedy batch evaluation across all trained agents.
@app.post("/api/run-batch", response_model=list[Result])
def run_batch(payload: RunBatchRequest) -> list[Result]:
    episodes = max(5, min(payload.n, 100))
    rows = evaluate_all(episodes=episodes, condition=payload.condition, artifacts_dir=DEFAULT_ARTIFACTS)
    return [
        Result(
            agent=r["agent"],
            reward=r["reward"],
            success=r["success"],
            steps=r["steps"],
            satisfaction=r["satisfaction"],
            curve=r["curve"],
            convergence=r["convergence"],
        )
        for r in rows
    ]


# Return Task 6 full evaluation report (tables, variations, learning speed, analysis, plot links).
@app.get("/api/evaluation-report")
def get_evaluation_report() -> dict[str, Any]:
    path = DEFAULT_ARTIFACTS / "evaluation_report.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if not (DEFAULT_ARTIFACTS / "q_learning.json").exists():
        raise HTTPException(status_code=404, detail="Trained models not found; run training first.")
    return run_all_experiments(DEFAULT_ARTIFACTS, episodes=50)


# Return Task 8 adaptive difficulty report (static level comparison + dynamic trajectory).
@app.get("/api/adaptive-report")
def get_adaptive_report() -> dict[str, Any]:
    path = DEFAULT_ARTIFACTS / "adaptive_report.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if not (DEFAULT_ARTIFACTS / "q_learning.json").exists():
        raise HTTPException(status_code=404, detail="Trained models not found; run training first.")
    return run_adaptive_experiments(DEFAULT_ARTIFACTS)


# Serve generated PNG plots from backend/artifacts/plots or docs/figures.
@app.get("/api/plots/{plot_name}")
def get_plot(plot_name: str) -> FileResponse:
    safe_name = Path(plot_name).name
    if not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG plots are served.")
    for base in (DEFAULT_ARTIFACTS / "plots", DEFAULT_ARTIFACTS, Path("docs/figures")):
        candidate = base / safe_name
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate, media_type="image/png")
    raise HTTPException(status_code=404, detail=f"Plot not found: {safe_name}")


# ----------------------------------------------------------- voice endpoints
# Return available voice commands, recorded sample counts, and training report.
@app.get("/api/voice/status")
def voice_status() -> dict[str, Any]:
    report = None
    if DEFAULT_REPORT_PATH.exists():
        try:
            report = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report = None
    counts = sample_counts(DEFAULT_DATA_DIR) if VOICE_DEPS_AVAILABLE else {c: 0 for c in VOICE_COMMANDS}
    return {
        "commands": list(VOICE_COMMANDS),
        "counts": counts,
        "trained": bool(session.voice and session.voice.is_trained),
        "available": VOICE_DEPS_AVAILABLE,
        "report": report,
    }


def _require_voice_deps() -> None:
    if not VOICE_DEPS_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="Voice dependencies (librosa, hmmlearn, soundfile) are not installed in this Python environment.",
        )


# Save one recorded WAV training sample for a command.
@app.post("/api/voice/sample")
async def upload_voice_sample(command: str = Form(...), file: UploadFile = File(...)) -> dict[str, Any]:
    _require_voice_deps()
    cmd = command.strip().lower()
    if cmd not in VOICE_COMMANDS:
        raise HTTPException(status_code=400, detail=f"Unknown command: {command}")
    raw = await file.read()
    if len(raw) < 256:
        raise HTTPException(status_code=400, detail="Audio recording is empty.")
    folder = DEFAULT_DATA_DIR / command_slug(cmd)
    folder.mkdir(parents=True, exist_ok=True)
    clip_path = folder / f"{int(time.time() * 1000)}.wav"
    clip_path.write_bytes(raw)
    return {"saved": str(clip_path), "counts": sample_counts(DEFAULT_DATA_DIR)}


# Clear all recorded WAV samples for one command.
@app.delete("/api/voice/samples")
def clear_voice_samples(command: str = Query(...)) -> dict[str, Any]:
    _require_voice_deps()
    cmd = command.strip().lower()
    if cmd not in VOICE_COMMANDS:
        raise HTTPException(status_code=400, detail=f"Unknown command: {command}")
    folder = DEFAULT_DATA_DIR / command_slug(cmd)
    if folder.exists():
        for wav in folder.glob("*.wav"):
            wav.unlink()
    return {"counts": sample_counts(DEFAULT_DATA_DIR)}


# Fit MFCC + GMM-HMM models on all recorded samples and reload live recognizer.
@app.post("/api/voice/train")
def train_voice() -> dict[str, Any]:
    _require_voice_deps()
    try:
        report = train_voice_models(DEFAULT_DATA_DIR, DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if session.voice is not None:
        session.voice.load(DEFAULT_MODEL_PATH)
    return {"trained": True, "report": report}


# Recognize a spoken WAV command using MFCC features and GMM-HMMs.
@app.post("/api/voice/recognize")
async def recognize_voice(file: UploadFile = File(...)) -> dict[str, Any]:
    _require_voice_deps()
    if session.voice is None or not session.voice.is_trained:
        raise HTTPException(status_code=400, detail="Voice recognizer is not trained yet. Record samples and train first.")
    raw = await file.read()
    try:
        audio, sr = read_wav_bytes(raw)
        feats = extract_mfcc(audio, sr)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode WAV audio: {exc}") from exc
    return session.voice.predict(feats)
