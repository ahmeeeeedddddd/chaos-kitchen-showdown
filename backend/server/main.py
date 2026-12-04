"""FastAPI server stub for Chaos Kitchen."""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    AgentId,
    KitchenState,
    QValueEntry,
    ResetRequest,
    Result,
    RunBatchRequest,
    SetVoteModeRequest,
    Settings,
    StepRequest,
    VotesResponse,
)

app = FastAPI(title="Chaos Kitchen RL API", version="0.1.0")

# Allow Vite / TanStack Start dev server origins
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


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/api/reset", response_model=KitchenState)
def reset(payload: ResetRequest | None = None) -> KitchenState:
    """Reset the kitchen simulation (mirrors engine.reset)."""
    # TODO: Wire to ChaosKitchenEnv.reset()
    raise HTTPException(status_code=501, detail="Not implemented yet.")


@app.post("/api/step", response_model=KitchenState)
def step(payload: StepRequest) -> KitchenState:
    """Advance one simulation step for the selected agent (mirrors engine.step)."""
    # TODO: Wire to selected agent + ChaosKitchenEnv.step()
    raise HTTPException(status_code=501, detail="Not implemented yet.")


@app.get("/api/state", response_model=KitchenState)
def get_state() -> KitchenState:
    """Return the current kitchen state (mirrors engine.getState)."""
    # TODO: Return current ChaosKitchenEnv state
    raise HTTPException(status_code=501, detail="Not implemented yet.")


@app.get("/api/q-values", response_model=list[QValueEntry])
def get_q_values(agent: AgentId = Query(default="Ensemble")) -> list[QValueEntry]:
    """Return per-action Q-values for the requested agent (mirrors engine.getQValues)."""
    # TODO: Query loaded agent Q-table for current state
    raise HTTPException(status_code=501, detail="Not implemented yet.")


@app.get("/api/votes", response_model=VotesResponse)
def get_votes() -> VotesResponse:
    """Return ensemble member votes and final decision (mirrors engine.getVotes)."""
    # TODO: Query EnsembleAgent votes and counts for current state
    raise HTTPException(status_code=501, detail="Not implemented yet.")


@app.post("/api/configure")
def configure(patch: Settings) -> dict[str, str]:
    """Update environment settings (mirrors engine.configure)."""
    # TODO: Apply Settings patch to KitchenConfig
    raise HTTPException(status_code=501, detail="Not implemented yet.")


@app.post("/api/vote-mode")
def set_vote_mode(payload: SetVoteModeRequest) -> dict[str, str]:
    """Set ensemble voting strategy (mirrors engine.setVoteMode)."""
    # TODO: Update EnsembleAgent.mode
    raise HTTPException(status_code=501, detail="Not implemented yet.")


@app.post("/api/run-batch", response_model=list[Result])
def run_batch(payload: RunBatchRequest) -> list[Result]:
    """Run batch evaluation episodes across all agents (mirrors engine.runBatch)."""
    # TODO: Run evaluation or return saved training/evaluation curves
    raise HTTPException(status_code=501, detail="Not implemented yet.")
