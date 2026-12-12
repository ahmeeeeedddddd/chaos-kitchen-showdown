from .ensemble_agent import EnsembleAgent
from .monte_carlo_agent import MonteCarloAgent
from .q_learning_agent import QLearningAgent
from .sarsa_agent import SarsaAgent
from .tabular_agent import ACTIONS, Agent, RandomAgent, TabularAgent

AGENT_CLASSES = {
    "q_learning": QLearningAgent,
    "sarsa": SarsaAgent,
    "monte_carlo": MonteCarloAgent,
}
DISPLAY_NAMES = {"q_learning": "Q-Learning", "sarsa": "SARSA", "monte_carlo": "Monte Carlo"}


# Construct a tabular agent by short key (q_learning | sarsa | monte_carlo).
def make_agent(kind: str, **kwargs) -> TabularAgent:
    return AGENT_CLASSES[kind](**kwargs)


__all__ = [
    "ACTIONS",
    "AGENT_CLASSES",
    "DISPLAY_NAMES",
    "Agent",
    "EnsembleAgent",
    "MonteCarloAgent",
    "QLearningAgent",
    "RandomAgent",
    "SarsaAgent",
    "TabularAgent",
    "make_agent",
]
