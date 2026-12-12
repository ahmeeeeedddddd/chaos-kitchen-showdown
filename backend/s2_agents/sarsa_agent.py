from __future__ import annotations

from .tabular_agent import State, TabularAgent


# On-policy TD(0) control: bootstraps from the action actually taken next.
class SarsaAgent(TabularAgent):
    name = "SARSA"

    # Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)].
    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
        next_action: int | None = None,
    ) -> None:
        row = self._row(state)
        if done:
            target = reward
        else:
            if next_action is None:
                raise ValueError("SARSA needs the next action actually taken (on-policy).")
            target = reward + self.gamma * self._row(next_state)[next_action]
        row[action] += self.alpha * (target - row[action])
