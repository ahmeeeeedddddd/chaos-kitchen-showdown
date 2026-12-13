from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

AgentId = Literal["Q-Learning", "SARSA", "Monte Carlo", "Ensemble"]
Action = Literal[
    "up",
    "down",
    "left",
    "right",
    "pick up",
    "chop",
    "cook",
    "plate",
    "serve",
    "wait",
]
Condition = Literal["Normal", "Rush Hour", "Low Patience"]
VoteMode = Literal["Majority Voting", "Q-Value Averaging"]
LogKind = Literal["good", "bad", "info"]


# Environment settings shared between the GUI and KitchenConfig.
class Settings(BaseModel):
    arrivalRate: int = 35
    customers: int = 4
    patienceMin: int = 100
    patienceMax: int = 180
    burnTime: int = 16
    rush: bool = True
    intensity: int = 2
    episodeLimit: int = 240
    nChefs: int = 1
    adaptive: bool = False


# Active adaptive difficulty snapshot sent with KitchenState.
class AdaptiveStatus(BaseModel):
    enabled: bool = False
    level: int = 3
    maxLevel: int = 5
    label: str = "Normal"
    arrivalRate: int = 35
    patienceMin: int = 100
    patienceMax: int = 180
    burnTime: int = 16
    rush: bool = True
    intensity: int = 2
    deltas: dict[str, int] = {}
    recentAvgReward: float = 0.0
    recentSuccessRate: float = 0.0
    windowCount: int = 0
    windowSize: int = 5
    cooldownRemaining: int = 0
    episodesSeen: int = 0
    lastTransition: dict[str, Any] | None = None


# Active customer order shown at the bottom pass.
class OrderSchema(BaseModel):
    id: int
    name: str
    icon: str
    patience: int
    maxPatience: int


# One chef's grid position, held item icon, and last action.
class ChefState(BaseModel):
    x: int
    y: int
    held: str | None = None
    action: Action = "wait"


# Event entry displayed in the Brain drawer log.
class LogEntry(BaseModel):
    id: int
    text: str
    kind: LogKind


# Full simulation snapshot consumed by KitchenCanvas, TopHud, and BrainDrawer.
class KitchenState(BaseModel):
    chef: ChefState
    chefs: list[ChefState]
    nChefs: int = 1
    steps: int
    reward: float
    served: int
    failed: int
    orders: list[OrderSchema]
    logs: list[LogEntry]
    progress: float
    phase: int
    stoveStatus: Literal["empty", "cooking", "ready"] = "empty"
    action: Action
    rush: bool
    burnt: bool
    complete: bool
    episode: int
    rewardPulse: float
    cookAge: int
    events: list[dict[str, Any]] = []
    adaptive: AdaptiveStatus | None = None


# Single action's Q-value bar in the Agent Brain drawer.
class QValueEntry(BaseModel):
    action: Action
    value: float
    chosen: bool


# One ensemble member's action vote.
class VoteEntry(BaseModel):
    agent: AgentId
    action: Action


# Total votes cast for an action.
class ActionCount(BaseModel):
    action: Action
    count: int


# Ensemble decision breakdown.
class VotesResponse(BaseModel):
    votes: list[VoteEntry]
    counts: list[ActionCount]
    final: Action
    tied: bool
    mode: VoteMode


# Single point on an agent's reward learning curve.
class CurvePoint(BaseModel):
    episode: int
    reward: float


# Batch evaluation summary per agent for ResultsSheet.
class Result(BaseModel):
    agent: AgentId
    reward: float
    success: float
    steps: float
    satisfaction: float
    curve: list[CurvePoint]
    convergence: int


# Reset payload.
class ResetRequest(BaseModel):
    nextEpisode: bool = False


# Step payload.
class StepRequest(BaseModel):
    agent: AgentId = "Ensemble"


# Ensemble mode switch payload.
class SetVoteModeRequest(BaseModel):
    mode: VoteMode


# Batch evaluation request payload.
class RunBatchRequest(BaseModel):
    n: int = 50
    condition: Condition = "Normal"


# Adaptive difficulty toggle/configuration request payload.
class AdaptiveToggleRequest(BaseModel):
    enabled: bool
    resetController: bool = False
    level: int | None = None
