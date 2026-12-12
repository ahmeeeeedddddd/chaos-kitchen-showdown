from __future__ import annotations

from .tabular_agent import State, TabularAgent


# Off-policy TD(0) control: bootstraps from the greedy next action.
class QLearningAgent(TabularAgent):
    name = "Q-Learning"

    # Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)].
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
        target = reward if done else reward + self.gamma * max(self._row(next_state))
        row[action] += self.alpha * (target - row[action])
