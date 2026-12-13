from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from .kitchen_config import KitchenConfig

# Discrete action space (same order as the GUI).
ACTIONS: tuple[str, ...] = (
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
)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

# Item a chef can hold, in pipeline order.
HELD = ("none", "raw", "chopped", "cooked", "plated")
NONE, RAW, CHOPPED, COOKED, PLATED = range(5)
HELD_ICONS = {NONE: None, RAW: "🍅", CHOPPED: "🥬", COOKED: "🥩", PLATED: "🍔"}

STOVE_STATES = ("empty", "cooking", "ready", "burning")
ORDER_STATUS = ("none", "calm", "worried", "angry")

# Walkable 6x4 interior of the 8x6 kitchen; stations sit on the border.
FLOOR_X = range(1, 7)
FLOOR_Y = range(1, 5)
FLOOR_W = len(FLOOR_X)
N_CELLS = FLOOR_W * len(FLOOR_Y)
FLOOR_CELLS = tuple((x, y) for y in FLOOR_Y for x in FLOOR_X)

# Access cells: where a chef must stand to use each station.
CRATE_CELLS = frozenset({(1, 1), (2, 1), (3, 1)})
PREP_CELLS = frozenset({(5, 1)})
STOVE_CELLS = frozenset({(6, 2)})
PLATE_CELLS = frozenset({(1, 4)})
PASS_CELLS = frozenset({(2, 4), (3, 4), (4, 4)})
START_CELLS = ((3, 2), (4, 3))

DISHES = (
    ("Garden burger", "🍔"),
    ("Fresh salad", "🥗"),
    ("Pan-seared steak", "🥩"),
    ("Veggie wrap", "🌯"),
)

Obs = tuple[int, ...]


# Interior (x, y) cell for an observation's position index.
def obs_cell(obs: Obs) -> tuple[int, int]:
    return obs[0] % FLOOR_W + FLOOR_X.start, obs[0] // FLOOR_W + FLOOR_Y.start


# Per-action validity derived from an observation alone (used by the ensemble and HRL).
# Moves into the other chef are still reported valid: partner position is not observed.
def valid_action_mask(obs: Obs) -> list[bool]:
    x, y = obs_cell(obs)
    held, stove, orders = obs[1], obs[2], obs[3]
    stove_ready = stove in (2, 3)
    mask = [nx in FLOOR_X and ny in FLOOR_Y for nx, ny in ((x + dx, y + dy) for dx, dy in MOVES.values())]
    pos = (x, y)
    mask += [
        (pos in CRATE_CELLS and held == NONE) or (pos in STOVE_CELLS and held == NONE and stove_ready),  # pick up
        pos in PREP_CELLS and held == RAW,  # chop
        pos in STOVE_CELLS and held == CHOPPED and stove == 0,  # cook
        pos in PLATE_CELLS and held == COOKED,  # plate
        pos in PASS_CELLS and held == PLATED and orders > 0,  # serve
        True,  # wait
    ]
    return mask


# One chef: grid position, held item and last action.
@dataclass
class Chef:
    x: int
    y: int
    held: int = NONE
    last_action: str = "wait"

    # Current (x, y) cell.
    @property
    def pos(self) -> tuple[int, int]:
        return (self.x, self.y)


# One waiting customer order with its patience countdown.
@dataclass
class Order:
    id: int
    dish: str
    icon: str
    patience: int
    max_patience: int

    # Remaining patience as a 0..1 fraction.
    @property
    def ratio(self) -> float:
        return self.patience / self.max_patience if self.max_patience else 0.0


# Shared stove that cooks (and burns) food on its own.
@dataclass
class Stove:
    status: str = "empty"  # empty | cooking | ready
    timer: int = 0
    ready_age: int = 0


# Per-episode counters used for evaluation and the GUI.
@dataclass
class EpisodeStats:
    served: int = 0
    failed: int = 0
    burnt: int = 0
    collisions: int = 0
    invalid: int = 0
    team_reward: float = 0.0
    satisfaction: list[float] = field(default_factory=list)


# Discrete, stochastic kitchen MDP for one or two chefs.
class ChaosKitchenEnv:
    actions = ACTIONS
    n_actions = len(ACTIONS)

    # Create the env with a config and an optional RNG seed.
    def __init__(self, config: KitchenConfig | None = None, seed: int | None = None) -> None:
        self.config = config or KitchenConfig()
        self.rng = random.Random(seed)
        self.episode = 0
        self._next_order_id = 1
        self.reset()

    # Number of chefs in the kitchen.
    @property
    def n_chefs(self) -> int:
        return self.config.n_chefs

    # Size of each observation feature.
    @property
    def state_shape(self) -> tuple[int, ...]:
        base = (N_CELLS, len(HELD), len(STOVE_STATES), len(ORDER_STATUS), 2)
        return base + ((len(HELD), 2) if self.n_chefs == 2 else ())

    # Total number of discrete states per chef.
    @property
    def n_states(self) -> int:
        total = 1
        for size in self.state_shape:
            total *= size
        return total

    # Uniform random action index.
    def sample_action(self) -> int:
        return self.rng.randrange(self.n_actions)

    # Swap the config; takes effect on the next reset.
    def configure(self, config: KitchenConfig) -> None:
        self.config = config

    # Start a new shift; exploring_start randomizes the start state (Monte Carlo ES).
    def reset(
        self, seed: int | None = None, next_episode: bool = True, exploring_start: bool = False
    ) -> Obs | list[Obs]:
        if seed is not None:
            self.rng.seed(seed)
        self.episode = self.episode + 1 if next_episode else 1
        cfg = self.config
        self.t = 0
        self.chefs = [Chef(*START_CELLS[i]) for i in range(cfg.n_chefs)]
        self.stove = Stove()
        self.orders: list[Order] = []
        self.stats = EpisodeStats()
        self.rush_active = False
        self.done = False
        self.closed = False
        self._next_order_id = 1
        if exploring_start:
            self._randomize_start()
        else:
            for _ in range(min(cfg.initial_orders, cfg.customers)):
                self._spawn_order()
        return self._observations()

    # Random chef cells/items, stove state and orders so every state can be a start state.
    def _randomize_start(self) -> None:
        cfg = self.config
        cells = self.rng.sample(FLOOR_CELLS, cfg.n_chefs)
        for chef, (x, y) in zip(self.chefs, cells):
            chef.x, chef.y, chef.held = x, y, self.rng.randrange(len(HELD))
        status = self.rng.choice(("empty", "cooking", "ready"))
        self.stove = Stove(
            status=status,
            timer=self.rng.randrange(cfg.cook_time) if status == "cooking" else 0,
            ready_age=self.rng.randrange(cfg.burn_time) if status == "ready" else 0,
        )
        for _ in range(self.rng.randint(1, cfg.customers)):
            order = self._spawn_order()
            order.patience = self.rng.randint(10, order.max_patience)

    # Stove feature: empty / cooking / ready / burning-soon.
    def _stove_obs(self) -> int:
        if self.stove.status == "empty":
            return 0
        if self.stove.status == "cooking":
            return 1
        return 3 if self.stove.ready_age > self.config.burn_time / 2 else 2

    # Combined order availability and urgency: none / calm / worried / angry.
    def _order_status(self) -> int:
        if not self.orders:
            return 0
        worst = min(o.ratio for o in self.orders)
        return 1 if worst > 0.6 else 2 if worst >= 0.3 else 3

    # Discrete observation tuple for chef i.
    def observe(self, i: int = 0) -> Obs:
        chef = self.chefs[i]
        pos = (chef.y - 1) * FLOOR_W + (chef.x - 1)
        obs: tuple[int, ...] = (
            pos,
            chef.held,
            self._stove_obs(),
            self._order_status(),
            int(self.rush_active),
        )
        if self.n_chefs == 2:
            partner = self.chefs[1 - i]
            adjacent = abs(partner.x - chef.x) + abs(partner.y - chef.y) <= 1
            obs += (partner.held, int(adjacent))
        return obs

    # One obs (single chef) or a list of obs (two chefs).
    def _observations(self) -> Obs | list[Obs]:
        obs = [self.observe(i) for i in range(self.n_chefs)]
        return obs[0] if self.n_chefs == 1 else obs

    # True while the clock is inside the rush-hour window.
    def _rush_window(self) -> bool:
        cfg = self.config
        if not cfg.rush:
            return False
        frac = self.t / cfg.episode_limit
        return cfg.rush_start <= frac < cfg.rush_end

    # Add a random customer order (less patient during rush hour).
    def _spawn_order(self) -> Order:
        cfg = self.config
        dish, icon = self.rng.choice(DISHES)
        patience = self.rng.randint(cfg.patience_min, cfg.patience_max)
        if self.rush_active:
            patience = max(10, int(patience * cfg.rush_patience_factor))
        order = Order(self._next_order_id, dish, icon, patience, patience)
        self._next_order_id += 1
        self.orders.append(order)
        return order

    # Accept an action as an index or a name.
    @staticmethod
    def _to_index(action: int | str) -> int:
        return ACTION_INDEX[action] if isinstance(action, str) else int(action)

    # Advance one time step: chefs act, stove ticks, customers wait, orders arrive.
    def step(
        self, action: int | str | Sequence[int | str]
    ) -> tuple[Obs | list[Obs], float | list[float], bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode finished; call reset() first.")
        cfg, R = self.config, self.config.rewards
        if self.n_chefs == 1:
            actions = [self._to_index(action)]  # type: ignore[arg-type]
        else:
            if isinstance(action, (int, str)):
                raise ValueError("Two-chef mode expects a list of actions.")
            actions = [self._to_index(a) for a in action]
            if len(actions) != self.n_chefs:
                raise ValueError(f"Expected {self.n_chefs} actions.")

        self.t += 1
        events: list[dict[str, Any]] = []
        subgoals: list[dict[str, Any]] = []
        team = R.step
        individual = [0.0] * self.n_chefs

        # rush hour on/off
        rush = self._rush_window()
        if rush and not self.rush_active:
            events.append({"type": "rush_start", "text": "Rush hour! Orders are piling up."})
        elif not rush and self.rush_active:
            events.append({"type": "rush_end", "text": "Rush hour is over."})
        self.rush_active = rush

        # chef actions, resolved in random order when there are two chefs
        order_ids = list(range(self.n_chefs))
        if self.n_chefs > 1:
            self.rng.shuffle(order_ids)
        for i in order_ids:
            name = ACTIONS[actions[i]]
            self.chefs[i].last_action = name
            team_delta, indiv_delta = self._apply(i, name, events, subgoals)
            team += team_delta
            individual[i] += indiv_delta

        # stove cooks and burns by itself
        st = self.stove
        if st.status == "cooking":
            st.timer += 1
            if st.timer >= cfg.cook_time:
                st.status, st.ready_age = "ready", 0
                events.append({"type": "food_ready", "text": "Food is ready on the stove."})
        elif st.status == "ready":
            st.ready_age += 1
            if st.ready_age > cfg.burn_time:
                self.stove = Stove()
                self.stats.burnt += 1
                team += R.burnt
                events.append({"type": "burnt", "text": "The food burnt on the stove!"})

        # customers lose patience and may leave
        remaining: list[Order] = []
        for order in self.orders:
            order.patience -= 1
            if order.patience <= 0:
                self.stats.failed += 1
                self.stats.satisfaction.append(0.0)
                team += R.customer_left
                events.append(
                    {"type": "customer_left", "order": order.id, "text": f"Customer #{order.id} left angry."}
                )
            else:
                remaining.append(order)
        self.orders = remaining

        # random arrivals (faster during rush hour)
        p = (1.0 / cfg.arrival_rate) * (cfg.intensity if self.rush_active else 1)
        if len(self.orders) < cfg.customers and self.rng.random() < min(1.0, p):
            o = self._spawn_order()
            events.append({"type": "order_arrived", "order": o.id, "text": f"New order: {o.dish}."})

        # termination: kitchen closed or shift over
        if self.stats.failed >= cfg.max_failures:
            self.done = self.closed = True
            team += R.kitchen_closed
            events.append({"type": "kitchen_closed", "text": "Too many angry customers. Kitchen closed!"})
        elif self.t >= cfg.episode_limit:
            self.done = True
            events.append({"type": "shift_complete", "text": "Shift complete."})

        self.stats.team_reward += team
        rewards = [team + individual[i] for i in range(self.n_chefs)]
        info: dict[str, Any] = {
            "t": self.t,
            "events": events,
            "subgoals": subgoals,
            "team_reward": team,
            "individual": individual,
            "served": self.stats.served,
            "failed": self.stats.failed,
            "truncated": self.done and not self.closed,
        }
        obs = self._observations()
        if self.n_chefs == 1:
            return obs, rewards[0], self.done, info
        return obs, rewards, self.done, info

    # Apply one chef's action; returns (team reward, individual reward).
    def _apply(
        self, i: int, name: str, events: list[dict[str, Any]], subgoals: list[dict[str, Any]]
    ) -> tuple[float, float]:
        R = self.config.rewards
        chef = self.chefs[i]
        pos = chef.pos

        # invalid action: no effect, small personal penalty
        def invalid() -> tuple[float, float]:
            self.stats.invalid += 1
            return 0.0, R.invalid

        # pipeline progress: log the subgoal and pay the shaping reward
        def subgoal(kind: str, text: str, reward: float) -> tuple[float, float]:
            subgoals.append({"chef": i, "type": kind})
            events.append({"type": kind, "chef": i, "text": text})
            return reward, 0.0

        if name in MOVES:
            dx, dy = MOVES[name]
            nx, ny = chef.x + dx, chef.y + dy
            if nx not in FLOOR_X or ny not in FLOOR_Y:
                return invalid()
            if any(j != i and c.pos == (nx, ny) for j, c in enumerate(self.chefs)):
                self.stats.collisions += 1
                events.append({"type": "collision", "chef": i, "text": "Chefs bumped into each other."})
                return 0.0, R.collision
            chef.x, chef.y = nx, ny
            return 0.0, 0.0

        if name == "wait":
            return 0.0, 0.0

        if name == "pick up":
            if pos in CRATE_CELLS and chef.held == NONE:
                chef.held = RAW
                return subgoal("picked", "Picked up fresh ingredients.", 0.0)
            if pos in STOVE_CELLS and chef.held == NONE and self.stove.status == "ready":
                chef.held = COOKED
                self.stove = Stove()
                return subgoal("collected", "Took the cooked food off the stove.", R.collect_cooked)
            return invalid()

        if name == "chop":
            if pos in PREP_CELLS and chef.held == RAW:
                chef.held = CHOPPED
                return subgoal("chopped", "Ingredients chopped.", R.chop)
            return invalid()

        if name == "cook":
            if pos in STOVE_CELLS and chef.held == CHOPPED and self.stove.status == "empty":
                chef.held = NONE
                self.stove = Stove(status="cooking")
                return subgoal("cooking", "Food is on the stove.", R.start_cooking)
            return invalid()

        if name == "plate":
            if pos in PLATE_CELLS and chef.held == COOKED:
                chef.held = PLATED
                return subgoal("plated", "Order plated and ready.", R.plate)
            return invalid()

        if name == "serve":
            if pos in PASS_CELLS and chef.held == PLATED and self.orders:
                order = min(self.orders, key=lambda o: o.patience)
                self.orders.remove(order)
                chef.held = NONE
                self.stats.served += 1
                self.stats.satisfaction.append(order.ratio)
                reward = R.serve + R.serve_patience_bonus * order.ratio
                subgoals.append({"chef": i, "type": "served"})
                events.append(
                    {
                        "type": "served",
                        "chef": i,
                        "order": order.id,
                        "reward": reward,
                        "text": f"Order #{order.id} ({order.dish}) served.",
                    }
                )
                return reward, 0.0
            return invalid()

        raise ValueError(f"Unknown action {name!r}")

    # Render-friendly view of the whole kitchen (used by the API server).
    def snapshot(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "episode": self.episode,
            "chefs": [
                {"x": c.x, "y": c.y, "held": HELD[c.held], "icon": HELD_ICONS[c.held], "action": c.last_action}
                for c in self.chefs
            ],
            "stove": {
                "status": self.stove.status,
                "timer": self.stove.timer,
                "ready_age": self.stove.ready_age,
                "cook_time": self.config.cook_time,
                "burn_time": self.config.burn_time,
            },
            "orders": [
                {"id": o.id, "dish": o.dish, "icon": o.icon, "patience": o.patience, "max_patience": o.max_patience}
                for o in self.orders
            ],
            "rush": self.rush_active,
            "served": self.stats.served,
            "failed": self.stats.failed,
            "burnt": self.stats.burnt,
            "team_reward": self.stats.team_reward,
            "done": self.done,
            "closed": self.closed,
        }

    # Average customer satisfaction this episode on a 0-5 scale.
    def satisfaction(self) -> float:
        scores = self.stats.satisfaction
        return 5.0 * sum(scores) / len(scores) if scores else 0.0
