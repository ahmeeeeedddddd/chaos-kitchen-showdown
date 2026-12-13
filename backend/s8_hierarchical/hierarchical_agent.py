from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from backend.s1_environment.kitchen_env import (
    ACTION_INDEX,
    ACTIONS,
    CHOPPED,
    COOKED,
    NONE,
    PLATED,
    RAW,
    ChaosKitchenEnv,
)
from backend.s2_agents.tabular_agent import Agent, State, key_to_state, state_to_key
from backend.s3_training.episode_runner import EpisodeResult

# ---------------------------------------------------------------------------------------------
# Two-level agent.
#
# High level  : picks a SUBGOAL from an abstract state (held item, stove, order urgency, rush).
#               Learned with SMDP Q-learning: an option that ran for k steps and collected the
#               discounted reward R updates  Q(s,o) += a [R + g^k max_o' Q(s',o') - Q(s,o)].
# Low level   : given (chef position, subgoal), picks one of 5 primitive choices
#               (up/down/left/right/interact) and is trained with Q-learning on an *intrinsic*
#               reward: +5 for completing the subgoal, -1 for an invalid move/interaction,
#               -0.1 per step. "interact" maps to the subgoal's station action.
# Each subgoal has an initiation set (when it may be chosen) read off the observation; the subgoal
# terminates as soon as its initiation condition stops holding (it succeeded, or the world changed,
# e.g. the food burnt), when it times out, or after one step for "wait".
# ---------------------------------------------------------------------------------------------

SUBGOALS: tuple[str, ...] = ("fetch", "chop", "cook", "collect", "plate", "serve", "wait")
INTERACT = {
    "fetch": "pick up",
    "chop": "chop",
    "cook": "cook",
    "collect": "pick up",
    "plate": "plate",
    "serve": "serve",
    "wait": "wait",
}
# Pipeline event the environment reports in info["subgoals"] when each subgoal succeeds.
SUCCESS_EVENT = {
    "fetch": "picked",
    "chop": "chopped",
    "cook": "cooking",
    "collect": "collected",
    "plate": "plated",
    "serve": "served",
}
LOW_ACTIONS: tuple[str, ...] = ("up", "down", "left", "right", "interact")
WAIT = SUBGOALS.index("wait")

HighState = tuple[int, int, int, int]
LowState = tuple[int, int]


# Abstract high-level state: (held, stove, order status, rush); position is the low level's job.
def high_state(obs: tuple[int, ...]) -> HighState:
    return obs[1], obs[2], obs[3], obs[4]


# Initiation set of every subgoal for this observation.
def subgoal_mask(obs: tuple[int, ...]) -> list[bool]:
    held, stove, orders = obs[1], obs[2], obs[3]
    return [
        held == NONE,  # fetch
        held == RAW,  # chop
        held == CHOPPED and stove == 0,  # cook
        held == NONE and stove in (2, 3),  # collect
        held == COOKED,  # plate
        held == PLATED and orders > 0,  # serve
        True,  # wait
    ]


# Hierarchical (two-level) tabular agent exposing the same select_action interface as flat agents.
class HierarchicalAgent(Agent):
    name = "Hierarchical"

    # Learning rates / discounts per level and one shared exploration schedule.
    def __init__(
        self,
        alpha_high: float = 0.1,
        gamma_high: float = 0.95,
        alpha_low: float = 0.2,
        gamma_low: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.998,
        max_option_steps: int = 25,
        seed: int | None = None,
    ) -> None:
        self.alpha_high, self.gamma_high = alpha_high, gamma_high
        self.alpha_low, self.gamma_low = alpha_low, gamma_low
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.max_option_steps = max_option_steps
        self.rng = random.Random(seed)
        self.high: dict[HighState, list[float]] = {}
        self.low: dict[LowState, list[float]] = {}
        self.episodes_trained = 0
        self.reset_option()

    # Forget the running subgoal (call at the start of every shift).
    def reset_option(self) -> None:
        self.option: int | None = None
        self.option_steps = 0

    # ----------------------------------------------------------------------------- tables
    def _high_row(self, s: HighState) -> list[float]:
        return self.high.setdefault(s, [0.0] * len(SUBGOALS))

    def _low_row(self, s: LowState) -> list[float]:
        return self.low.setdefault(s, [0.0] * len(LOW_ACTIONS))

    # Masked argmax / epsilon-greedy over a row.
    def _pick(self, row: list[float], allowed: list[int], greedy: bool) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.choice(allowed)
        best = max(row[i] for i in allowed)
        return self.rng.choice([i for i in allowed if row[i] == best])

    # ----------------------------------------------------------------------------- acting
    # High-level choice among subgoals whose initiation condition holds.
    def choose_subgoal(self, obs: tuple[int, ...], greedy: bool = False) -> int:
        mask = subgoal_mask(obs)
        allowed = [i for i, ok in enumerate(mask) if ok]
        return self._pick(self.high.get(high_state(obs)) or [0.0] * len(SUBGOALS), allowed, greedy)

    # Low-level choice for the running subgoal.
    def choose_low(self, obs: tuple[int, ...], option: int, greedy: bool = False) -> int:
        row = self.low.get((obs[0], option)) or [0.0] * len(LOW_ACTIONS)
        return self._pick(row, list(range(len(LOW_ACTIONS))), greedy)

    # Map a low-level choice to an environment action index.
    @staticmethod
    def primitive(option: int, low: int) -> int:
        name = LOW_ACTIONS[low]
        return ACTION_INDEX[INTERACT[SUBGOALS[option]] if name == "interact" else name]

    # Does the running subgoal end before acting on this observation?
    def option_finished(self, obs: tuple[int, ...]) -> bool:
        if self.option is None:
            return True
        if self.option == WAIT:
            return self.option_steps >= 1
        return self.option_steps >= self.max_option_steps or not subgoal_mask(obs)[self.option]

    # Flat-agent interface: start a new subgoal if needed, then return a primitive action.
    def select_action(self, state: State, greedy: bool = False) -> int:
        obs = tuple(state)  # type: ignore[arg-type]
        if self.option_finished(obs):
            self.option, self.option_steps = self.choose_subgoal(obs, greedy), 0
        assert self.option is not None
        self.option_steps += 1
        if self.option == WAIT:
            return ACTION_INDEX["wait"]
        return self.primitive(self.option, self.choose_low(obs, self.option, greedy))

    # Learning happens in run_hrl_episode (it needs option boundaries); this is a no-op.
    def update(self, *args: Any, **kwargs: Any) -> None:
        pass

    # Low-level Q-values of the running subgoal, mapped onto primitive action names.
    def q_values(self, state: State) -> dict[str, float]:
        out = {a: 0.0 for a in ACTIONS}
        if self.option is None or self.option == WAIT:
            return out
        row = self.low.get((tuple(state)[0], self.option), [0.0] * len(LOW_ACTIONS))  # type: ignore[arg-type]
        for i, v in enumerate(row):
            out[ACTIONS[self.primitive(self.option, i)]] = float(v)
        return out

    # High-level Q-values per subgoal for an observation.
    def subgoal_values(self, state: State) -> dict[str, float]:
        row = self.high.get(high_state(tuple(state)), [0.0] * len(SUBGOALS))  # type: ignore[arg-type]
        return dict(zip(SUBGOALS, row))

    # ----------------------------------------------------------------------------- learning
    # SMDP Q-learning update for one finished subgoal.
    def update_high(
        self, s: HighState, o: int, R: float, k: int, next_obs: tuple[int, ...] | None, done: bool
    ) -> None:
        row = self._high_row(s)
        target = R
        if not done and next_obs is not None:
            nxt = self.high.get(high_state(next_obs)) or [0.0] * len(SUBGOALS)
            target += (self.gamma_high**k) * max(v for v, ok in zip(nxt, subgoal_mask(next_obs)) if ok)
        row[o] += self.alpha_high * (target - row[o])

    # Q-learning update for one low-level step on the intrinsic reward.
    def update_low(self, s: LowState, a: int, r: float, s2: LowState, terminal: bool) -> None:
        row = self._low_row(s)
        target = r if terminal else r + self.gamma_low * max(self._low_row(s2))
        row[a] += self.alpha_low * (target - row[a])

    # Decay exploration after each shift.
    def end_episode(self) -> None:
        self.episodes_trained += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.reset_option()

    # ----------------------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent": self.name,
            "episodes_trained": self.episodes_trained,
            "hyperparams": {
                "alpha_high": self.alpha_high,
                "gamma_high": self.gamma_high,
                "alpha_low": self.alpha_low,
                "gamma_low": self.gamma_low,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
                "max_option_steps": self.max_option_steps,
            },
            "subgoals": list(SUBGOALS),
            "low_actions": list(LOW_ACTIONS),
            "high": {state_to_key(s): r for s, r in self.high.items()},
            "low": {state_to_key(s): r for s, r in self.low.items()},
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for k, v in data.get("hyperparams", {}).items():
            setattr(self, k, v)
        self.episodes_trained = data.get("episodes_trained", 0)
        self.high = {key_to_state(k): list(r) for k, r in data["high"].items()}  # type: ignore[misc]
        self.low = {key_to_state(k): list(r) for k, r in data["low"].items()}  # type: ignore[misc]
        self.reset_option()


INTRINSIC_SUCCESS = 5.0
INTRINSIC_INVALID = -1.0
INTRINSIC_STEP = -0.1


# One shift with the two-level agent; learns both levels when learn=True.
def run_hrl_episode(
    env: ChaosKitchenEnv,
    agent: HierarchicalAgent,
    learn: bool = True,
    greedy: bool = False,
    seed: int | None = None,
) -> tuple[EpisodeResult, dict[str, int]]:
    obs = env.reset(seed=seed)
    agent.reset_option()
    total, done = 0.0, False
    s0: HighState | None = None
    R, k = 0.0, 0
    started = {g: 0 for g in SUBGOALS}
    completed = {g: 0 for g in SUBGOALS}

    while not done:
        if agent.option_finished(obs):  # type: ignore[arg-type]
            if learn and s0 is not None and agent.option is not None:
                agent.update_high(s0, agent.option, R, k, obs, False)  # type: ignore[arg-type]
            agent.option, agent.option_steps = agent.choose_subgoal(obs, greedy), 0  # type: ignore[arg-type]
            s0, R, k = high_state(obs), 0.0, 0  # type: ignore[arg-type]
            started[SUBGOALS[agent.option]] += 1
        option = agent.option
        assert option is not None
        agent.option_steps += 1
        if option == WAIT:
            low, action = -1, ACTION_INDEX["wait"]
        else:
            low = agent.choose_low(obs, option, greedy)  # type: ignore[arg-type]
            action = agent.primitive(option, low)

        invalid_before = env.stats.invalid
        obs2, reward, done, info = env.step(action)
        total += reward  # type: ignore[operator]
        R += (agent.gamma_high**k) * reward  # type: ignore[operator]
        k += 1

        name = SUBGOALS[option]
        success = name != "wait" and any(e["type"] == SUCCESS_EVENT[name] for e in info["subgoals"])
        completed[name] += success or name == "wait"
        if learn and low >= 0:
            r_int = INTRINSIC_STEP + (INTRINSIC_SUCCESS if success else 0.0)
            r_int += INTRINSIC_INVALID if env.stats.invalid > invalid_before else 0.0
            terminal = (
                success
                or done
                or not subgoal_mask(obs2)[option]  # type: ignore[arg-type]
                or agent.option_steps >= agent.max_option_steps
            )
            agent.update_low((obs[0], option), low, r_int, (obs2[0], option), terminal)  # type: ignore[index]
        obs = obs2

    if learn:
        if s0 is not None and agent.option is not None:
            agent.update_high(s0, agent.option, R, k, None, True)
        agent.end_episode()
    else:
        agent.reset_option()
    result = EpisodeResult(
        reward=total,
        team_reward=env.stats.team_reward,
        steps=env.t,
        served=env.stats.served,
        failed=env.stats.failed,
        burnt=env.stats.burnt,
        collisions=env.stats.collisions,
        satisfaction=env.satisfaction(),
    )
    return result, {"started": started, "completed": completed}  # type: ignore[dict-item]


# Greedy evaluation over fixed shift seeds (same seeds as the flat agents' evaluate()).
def evaluate_hrl(env: ChaosKitchenEnv, agent: HierarchicalAgent, episodes: int = 50, seed: int = 10_000) -> list[EpisodeResult]:
    return [run_hrl_episode(env, agent, learn=False, greedy=True, seed=seed + i)[0] for i in range(episodes)]
