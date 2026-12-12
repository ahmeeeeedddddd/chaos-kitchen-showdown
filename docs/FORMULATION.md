# Chaos Kitchen: RL Formulation

This is the formal MDP behind `backend/s1_environment/kitchen_env.py` (`ChaosKitchenEnv`). All the numbers below are defaults from `backend/s1_environment/kitchen_config.py` (`KitchenConfig`, `RewardConfig`) and can be changed there.

## 1. Kitchen layout

The kitchen uses the same 8×6 grid as the GUI. The border holds stations; chefs walk on the **6×4 interior** (x = 1..6, y = 1..4, 24 cells). A station is used by standing on its *access cell* and choosing the matching action.

| Station | Grid cell | Access cell(s) | Action(s) |
|---|---|---|---|
| Ingredient crates | (1..3, 0) | (1,1), (2,1), (3,1) | `pick up`: hands empty → **raw** |
| Prep board | (5, 0) | (5,1) | `chop`: raw → **chopped** |
| Stove | (7, 2) | (6,2) | `cook`: chopped → stove *cooking* · `pick up`: stove *ready* → **cooked** |
| Plate stack | (1, 5) | (1,4) | `plate`: cooked → **plated** |
| Pass ("ORDER UP") | (2..4, 5) | (2,4), (3,4), (4,4) | `serve`: plated → serve the most urgent order |

Chefs start at (3,2) and, in two-chef mode, (4,3).

Every dish follows the same pipeline: **pick up → chop → cook → (collect) → plate → serve**.

## 2. State space (discrete, per chef)

| # | Feature | Values | Size |
|---|---|---|---|
| 1 | Position | interior cell index `(y−1)·6 + (x−1)` | 24 |
| 2 | Held item | none, raw, chopped, cooked, plated | 5 |
| 3 | Stove | empty, cooking, ready, burning-soon (ready for more than `burn_time/2` steps) | 4 |
| 4 | Order status (most urgent customer) | none, calm (>60% patience), worried (30–60%), angry (<30%) | 4 |
| 5 | Rush hour | off, on | 2 |
| 6* | Partner's held item | none … plated | 5 |
| 7* | Partner adjacent | Manhattan distance ≤ 1: no / yes | 2 |

\* Only present in two-chef mode (Task 11).

* One chef: 24·5·4·4·2 = **3,840 states**
* Two chefs: 3,840·5·2 = **38,400 states per chef**. In practice only a few thousand are ever visited, and the Q-table is a sparse dict.

The observation is a tuple of ints, which is hashable and used directly as the Q-table key.

## 3. Action space (10 discrete actions)

| Index | Action | Effect when valid | Valid when |
|---|---|---|---|
| 0–3 | `up`, `down`, `left`, `right` | move one cell | target is inside the interior and not occupied by the other chef |
| 4 | `pick up` | take raw ingredient / take cooked food off the stove | at a crate with empty hands / at the stove with empty hands and the stove ready |
| 5 | `chop` | raw → chopped | at the prep board holding raw |
| 6 | `cook` | put chopped food on the stove | at the stove holding chopped, stove empty |
| 7 | `plate` | cooked → plated | at the plate stack holding cooked |
| 8 | `serve` | deliver to the customer with the lowest patience | at the pass holding plated, at least one order waiting |
| 9 | `wait` | nothing | always |

An invalid action leaves the state unchanged and is penalised.

## 4. Transition dynamics (order within one step)

1. **Clock**: `t ← t + 1`. Rush hour is active while `rush_start ≤ t / episode_limit < rush_end` (by default 40–65% of the shift).
2. **Chef actions**: applied one chef at a time, in random order when there are two chefs. Moving into the other chef is a *collision*: the move fails.
3. **Stove** (it runs by itself):
   * *cooking*: the timer goes up; after `cook_time` = 4 steps the stove is *ready*.
   * *ready*: the age goes up; once age > `burn_time` = 16 steps the food **burns** and the stove clears.
4. **Customers**: every waiting order loses 1 patience. At 0 the customer **leaves angry**.
5. **Random arrivals**: with probability `p = 1/arrival_rate` (×`intensity` during rush), a new order arrives, as long as fewer than `customers` = 4 are waiting. Patience is drawn uniformly from `U[patience_min, patience_max]` = U[100, 180] and multiplied by 0.75 during rush. The dish name is random (cosmetic).
6. **Termination**: see §6.

The environment is stochastic in its arrival times, patience values and (with two chefs) action order. Chef moves themselves are deterministic.

## 5. Reward function

| Event | Reward | Paid to |
|---|---|---|
| Order served | **+20 + 5 × (remaining patience ratio)** | team |
| Chop ingredients | +1 | team |
| Put food on the stove | +1 | team |
| Collect cooked food | +2 | team |
| Plate food | +1 | team |
| Food burns | **−8** | team |
| Customer leaves angry | **−10** | team |
| Kitchen closed early | −20 | team |
| Time step | −0.1 | team |
| Invalid action | −1 | acting chef |
| Collision | −1 | acting chef |

With one chef, reward = team + individual. With two chefs, each chef receives `team + its own individual penalties`, so the reward is **cooperative and shared**.

The shaping rewards (+1/+1/+2/+1) can each be earned only once per dish, because the pipeline only moves forward (a chef can't put an item back), so they can't be farmed. Their total (5) is small compared with a serve (≥ 20).

## 6. Termination

| Condition | Type |
|---|---|
| `t ≥ episode_limit` (240 steps, the end of the shift) | truncation (`info["truncated"] = True`) |
| `failed ≥ max_failures` (6 angry customers) | terminal: "kitchen closed", −20 |

## 7. Challenging features

| Feature | Where it lives |
|---|---|
| Random orders | Bernoulli arrivals with random patience and dish (§4.5) |
| Burning food | stove timer runs independently of the chef (§4.3) |
| Customer patience levels | per-order countdown, encoded in `order_status` as none/calm/worried/angry (§2.4) |
| Rush hour | arrival rate ×`intensity`, patience ×0.75, flag in the state (§2.5) |

## 8. Extension points

| Bonus | Hook |
|---|---|
| Second chef | `KitchenConfig(n_chefs=2)`; `step([a0, a1])` returns per-chef observations and rewards |
| Subgoals / hierarchical RL | `info["subgoals"]` lists pipeline events (`picked`, `chopped`, `cooking`, `collected`, `plated`, `served`) |
| Adjustable difficulty | `KitchenConfig.preset("easy" \| "normal" \| "hard")`, `KitchenConfig.for_condition("Normal" \| "Rush Hour" \| "Low Patience")` |
| GUI / narration | `info["events"]` gives a human-readable event stream; `env.snapshot()` gives a render-friendly state |

## 9. Environment API

```python
env = ChaosKitchenEnv(KitchenConfig(), seed=0)
obs = env.reset(seed=None)                 # tuple (or list of tuples with 2 chefs)
obs, reward, done, info = env.step("chop") # index or action name
env.n_actions, env.state_shape, env.n_states, env.snapshot()
```
