from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from backend.s1_environment.kitchen_env import ChaosKitchenEnv
from backend.s2_agents.tabular_agent import Agent


# Summary metrics collected from one completed shift.
@dataclass
class EpisodeResult:
    reward: float  # total reward (team + individual penalties)
    team_reward: float
    steps: int
    served: int
    failed: int
    burnt: int
    collisions: int
    satisfaction: float  # 0..5

    # Fraction of completed/expired orders that were served.
    @property
    def success(self) -> float:
        total = self.served + self.failed
        return self.served / total if total else 0.0

    # Plain-dict view for JSON / CSV export.
    def to_dict(self) -> dict:
        return {**asdict(self), "success": self.success}


# Run one shift; chooses a' before update() so SARSA stays strictly on-policy.
def run_episode(
    env: ChaosKitchenEnv,
    agents: Agent | Sequence[Agent],
    learn: bool = True,
    greedy: bool = False,
    seed: int | None = None,
    exploring_start: bool = False,
) -> EpisodeResult:
    team = list(agents) if isinstance(agents, Sequence) else [agents]
    if len(team) != env.n_chefs:
        raise ValueError(f"Environment has {env.n_chefs} chef(s) but {len(team)} agent(s) given.")
    multi = env.n_chefs > 1

    obs = env.reset(seed=seed, exploring_start=exploring_start)
    states = list(obs) if multi else [obs]
    # Monte Carlo ES: random initial action when exploring_start is active.
    if exploring_start and learn:
        actions = [env.sample_action() for _ in team]
    else:
        actions = [ag.select_action(s, greedy=greedy) for ag, s in zip(team, states)]

    total = 0.0
    done = False
    while not done:
        next_obs, rewards, done, _ = env.step(actions if multi else actions[0])
        next_states = list(next_obs) if multi else [next_obs]
        reward_list = list(rewards) if multi else [rewards]
        next_actions: list[int | None] = [
            None if done else ag.select_action(s2, greedy=greedy) for ag, s2 in zip(team, next_states)
        ]
        if learn:
            for i, ag in enumerate(team):
                ag.update(states[i], actions[i], reward_list[i], next_states[i], done, next_actions[i])
        total += sum(reward_list)
        states = next_states
        actions = [a for a in next_actions if a is not None] if not done else actions

    if learn:
        for ag in team:
            ag.end_episode()
    return EpisodeResult(
        reward=total,
        team_reward=env.stats.team_reward,
        steps=env.t,
        served=env.stats.served,
        failed=env.stats.failed,
        burnt=env.stats.burnt,
        collisions=env.stats.collisions,
        satisfaction=env.satisfaction(),
    )


# Greedy evaluation across fixed seeds for fair agent comparison.
def evaluate(
    env: ChaosKitchenEnv,
    agents: Agent | Sequence[Agent],
    episodes: int = 50,
    seed: int = 10_000,
) -> list[EpisodeResult]:
    return [run_episode(env, agents, learn=False, greedy=True, seed=seed + i) for i in range(episodes)]


# Average metrics across a list of episodes.
def summarize(results: Sequence[EpisodeResult]) -> dict[str, float]:
    n = max(1, len(results))
    return {
        "reward": sum(r.reward for r in results) / n,
        "team_reward": sum(r.team_reward for r in results) / n,
        "steps": sum(r.steps for r in results) / n,
        "served": sum(r.served for r in results) / n,
        "failed": sum(r.failed for r in results) / n,
        "burnt": sum(r.burnt for r in results) / n,
        "collisions": sum(r.collisions for r in results) / n,
        "success": sum(r.success for r in results) / n,
        "satisfaction": sum(r.satisfaction for r in results) / n,
    }
