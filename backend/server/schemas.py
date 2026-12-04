"""Pydantic schemas mirroring the TypeScript types in src/mock/mockEngine.ts."""

from typing import Literal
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


class Settings(BaseModel):
    arrivalRate: int = 35
    customers: int = 4
    patienceMin: int = 100
    patienceMax: int = 180
    burnTime: int = 16
    rush: bool = True
    intensity: int = 2
    episodeLimit: int = 240


class Order(BaseModel):
    id: int
    name: str
    icon: str
    patience: int
    maxPatience: int


class ChefState(BaseModel):
    x: int
    y: int
    held: str | None = None


class LogEntry(BaseModel):
    id: int
    text: str
    kind: LogKind


class KitchenState(BaseModel):
    chef: ChefState
    steps: int
    reward: float
    served: int
    failed: int
    orders: list[Order]
    logs: list[LogEntry]
    progress: float
    phase: int
    action: Action
    rush: bool
    burnt: bool
    complete: bool
    episode: int
    rewardPulse: float
    cookAge: int


class QValueEntry(BaseModel):
    action: Action
    value: float
    chosen: bool


class VoteEntry(BaseModel):
    agent: AgentId
    action: Action


class ActionCount(BaseModel):
    action: Action
    count: int


class VotesResponse(BaseModel):
    votes: list[VoteEntry]
    counts: list[ActionCount]
    final: Action
    tied: bool
    mode: VoteMode


class CurvePoint(BaseModel):
    episode: int
    reward: float


class Result(BaseModel):
    agent: AgentId
    reward: float
    success: float
    steps: float
    satisfaction: float
    curve: list[CurvePoint]
    convergence: int


class ResetRequest(BaseModel):
    nextEpisode: bool = False


class StepRequest(BaseModel):
    agent: AgentId = "Ensemble"


class SetVoteModeRequest(BaseModel):
    mode: VoteMode


class RunBatchRequest(BaseModel):
    n: int = 100
    condition: Condition = "Normal"
