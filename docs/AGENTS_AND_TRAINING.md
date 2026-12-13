# Training, Ensemble, Online RL and Hierarchical RL

This document covers Tasks 3, 4, 9 and 10: the fair training pipeline, the ensemble agent, online learning under a changing kitchen, and the two-level (hierarchical) agent. Every number below comes from the commands in §5, run with the default seeds. Figures are copied into `docs/figures/`. Raw outputs go to `backend/artifacts/`, which is gitignored.

Unless stated otherwise, the test results are greedy policies on the **same 50 held-out shifts** (env seed 10 000). Those shifts are never used for training or tuning.

---

## 1. Fair training pipeline (Task 3)

`backend/s3_training/train_agents.py` trains Q-Learning, SARSA and Monte Carlo under a single `TrainingSchedule`.

| Kept identical for every algorithm | Value |
|---|---|
| Environment and rewards | `KitchenConfig()` defaults (docs/FORMULATION.md) |
| Episode budget and limit | 3 000 shifts of 240 steps |
| Training shifts | shift *ep* is reset with seed `42·1 000 003 + ep`, so all three agents see the exact same orders, patience values and rush timing |
| Exploration schedule | ε-greedy, ε = 1.0 → ×0.998 per shift → floor 0.05 |
| Exploring starts | off for all agents (`--exploring-starts` turns them on for all agents) |
| Checkpoints | greedy evaluation every 100 shifts on 20 fixed shifts (seed 50 000) |

Only the algorithm's own learning rate α and discount γ differ, and both come from tuning (below).

**Per-episode logs.** `<agent>_log.csv` records reward, success, served, failed, burnt, steps and ε for every training shift. `<agent>_metrics.json` holds the greedy checkpoint curve, the convergence episode and the final test result.

**Hyperparameter tuning** (`tune_hyperparams.py`). This is a grid search with the same space and budget for every algorithm: α ∈ {0.02, 0.05, 0.1, 0.2, 0.3} × γ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99}. Each configuration runs for 1 500 shifts with 3 seeds and is scored on 20 validation shifts (seed 30 000, separate from the test shifts). The grid was widened once because Monte Carlo's first optimum sat on its edge. Every chosen value is now inside the grid.

| Agent | Best α | Best γ | Validation reward (mean ± sd over 3 seeds) |
|---|---|---|---|
| Q-Learning | 0.10 | 0.80 | 194.0 ± 0.8 |
| SARSA | 0.05 | 0.90 | 191.7 ± 1.3 |
| Monte Carlo | 0.05 | 0.70 | 130.7 ± 10.7 |

Tuning matters most for Monte Carlo. With γ ≥ 0.9 it **never learned to serve a single order** (0 served). A full-episode return over 240 steps adds up the −10 penalties from customers who left for reasons unrelated to the current action, so the noise swamps the signal. A shorter horizon (γ = 0.7) brings the variance down to a level that can be learned from.

**Results (3 000 shifts, tuned):**

| Agent | Test reward | Served / shift | Success | Greedy convergence* | Training success ≥ 90%† | Q-table states |
|---|---|---|---|---|---|---|
| Q-Learning | 200.2 | 7.72 | 99.8% | ep 600 | ep 581 | 1 258 |
| SARSA | 201.1 | 7.76 | 99.8% | ep 1 000 | ep 957 | 1 359 |
| Monte Carlo | 175.3 | 7.02 | 98.6% | ep 1 100 | ep 1 061 | 1 109 |
| *Random (baseline)* | *−202.1* | *0.00* | *0%* | – | – | – |

\* First checkpoint at 90% of the way from the first to the final greedy reward. † 50-shift moving average of training success.

![Task 3 learning curves](figures/task3_learning_curves.png)

**Why the results look like this.** Q-Learning learns fastest: it is off-policy, so it bootstraps toward the greedy action and does not pay for its own exploration. SARSA learns the value of the ε-greedy policy it is actually following, so it is more cautious early on and catches up once ε has decayed. Monte Carlo waits until the end of the shift and averages noisy full returns, so it is the slowest and settles about 25 reward lower.

---

## 2. Ensemble agent (Task 4)

`backend/s2_agents/ensemble_agent.py` combines the three saved agents at decision time.

| Rule | Definition |
|---|---|
| **Majority Voting** | Each member casts one vote: its greedy action. The most-voted action wins. |
| **Q-Value Averaging** | Average the members' *normalized* Q-values and pick the highest valid action. |
| **Normalization** | Each member's Q-values are z-scored with the mean and standard deviation of **its own whole Q-table**: (Q − μ_agent) / σ_agent. Members trained with different γ have different Q-value scales, and this keeps any one of them from dominating. Within a state, a confident member still shows a larger spread than an unsure one. |
| **Invalid actions** | Validity is worked out from the observation alone (`valid_action_mask`, checked against the environment on 352 300 state-action probes with 0 mismatches). A member whose greedy action is invalid votes for its best *valid* action instead, and the vote is marked `overridden`. Q-averaging only ranks valid actions. |
| **Ties (majority)** | The tied action with the highest mean normalized Q wins. If that is also tied, a seeded random choice decides. |
| **Ties (Q-averaging)** | Seeded random choice among the tied valid actions (0% of decisions in practice). |

**Exposing votes.** `ensemble.decide(obs)` returns every member's vote, its raw choice, whether it was overridden, the vote counts, the tie-break used, the normalized scores and the final action. `votes()`, `majority_vote()` and `q_value_average()` keep their old signatures, so the API's `/api/votes` and the GUI Brain drawer work unchanged.

**Results** (100 held-out shifts, `run_ensemble.py`):

| Policy | Reward | Served | Success |
|---|---|---|---|
| Q-Learning | 198.7 | 7.70 | 98.9% |
| SARSA | 200.2 | 7.76 | 99.3% |
| Monte Carlo | 175.3 | 7.04 | 98.2% |
| **Ensemble: Majority Voting** | **202.4** | **7.82** | **99.7%** |
| **Ensemble: Q-Value Averaging** | **201.0** | **7.78** | **99.6%** |
| ablation: Q-avg with per-state min-max normalization | 186.7 | 7.36 | 98.7% |
| ablation: Q-avg with raw Q-values | 201.0 | 7.78 | 99.6% |
| ablation: Majority without invalid-action masking | 201.6 | 7.79 | 99.7% |

Voting behaviour over 30 shifts: the members agree unanimously on about 40% of decisions, majority voting needs a tie-break on 11% of them, and about 35 member votes per shift are redirected away from invalid actions.

**Did the ensemble help?** Only slightly. Both modes match or beat the best single agent (+2.2 reward over SARSA, with fewer angry customers), and the ensemble clearly outperforms Monte Carlo on its own. The gain is small because two of the three members are already near the ceiling and agree on most decisions. Majority voting mainly helps by out-voting Monte Carlo's mistakes. **Per-state min-max normalization hurt** (−14 reward): it stretches a member's near-indifference across the full [0, 1] range, so an unsure member counts as much as a confident one. That is why the per-agent z-score was chosen (picked on validation shifts, not test shifts).

---

## 3. Online reinforcement learning (Task 9)

`backend/s7_online_rl/online_learning.py` copies a trained agent twice:

- **Frozen:** the greedy policy, no updates.
- **Online:** keeps learning while it plays, with a small learning rate α = 0.05 and constant exploration ε = 0.03. TD agents update every step, so they adapt during a shift. Monte Carlo updates at the end of each shift.

Both copies play **identical shifts**. At shift 200 of 600 the kitchen changes to a **new rush pattern**: rush hour now lasts the whole shift (previously 40–65% of it), arrivals are 3× faster during rush, and rush customers are 40% less patient. The run is repeated 5 times. A greedy snapshot of the online policy is evaluated every 25 shifts on fixed shifts.

| Agent | Before change (F / O) | 50 shifts after (F / O) | Last 100 shifts (F / O) | Greedy policy after (F / O) | Online overtakes frozen for good |
|---|---|---|---|---|---|
| Q-Learning | 195.7 / 186.9 | 126.1 / 121.9 | 129.9 / **183.8** | 137.8 / **206.8** | 100 shifts after the change |
| SARSA | 196.7 / 186.9 | 112.2 / 103.7 | 120.0 / **190.2** | 121.8 / **205.1** | 48 shifts |
| Monte Carlo | 174.0 / 163.8 | 53.0 / 28.1 | 57.9 / **74.9** | 69.5 / **129.0** | 265 shifts |

(F = frozen, O = online; reward per shift, averaged over 5 repeats)

![Task 9 online vs frozen](figures/task9_online_vs_frozen.png)

**Reading the plot.** Before the change, online learning costs about 9 reward per shift: that is the price of ε = 0.03 exploration in a stable kitchen. After the change, both agents crash. The frozen agent stays down because its Q-values for "rush + angry customers" states were barely trained (rush covered only a quarter of every training shift). The online agent visits those states constantly, so it corrects them and recovers almost to its pre-change level. Its greedy policy ends up **+69 (Q-Learning) and +83 (SARSA)** above the frozen one. Monte Carlo adapts slowly and noisily because it gets only one update per shift and its returns have high variance. This is the same weakness Task 3 showed.

Other drifts can be run with `--drift burn` (faster burning on a slower stove) and `--drift rush+burn`. The trained policies already wait at the stove, so a burn-only drift barely hurts the frozen agent, and online learning then just pays its exploration cost. That is why the rush pattern is the default demonstration.

---

## 4. Hierarchical reinforcement learning (Task 10)

`backend/s8_hierarchical/hierarchical_agent.py` implements a two-level agent.

| Level | Chooses | State | Learning |
|---|---|---|---|
| **High** | a subgoal: `fetch`, `chop`, `cook`, `collect`, `plate`, `serve`, `wait` | (held item, stove, order urgency, rush): 160 abstract states, with no position | SMDP Q-learning: `Q(s,o) ← Q(s,o) + α[R + γᵏ max Q(s′,o′) − Q(s,o)]`, where R is the discounted environment reward collected over the k steps the subgoal ran |
| **Low** | `up`/`down`/`left`/`right`/`interact`, where interact means the subgoal's station action | (chef position, subgoal) | Q-learning on an intrinsic reward: +5 for completing the subgoal, −1 for an invalid move or interaction, −0.1 per step |

Each subgoal has an **initiation condition** read from the observation (for example, `cook` needs chopped food in hand and an empty stove). A subgoal ends as soon as that condition stops holding (it succeeded, or the world changed, e.g. the food burnt), after 25 steps, or after one step for `wait`. `collect` (taking cooked food off the stove) is a separate subgoal because the stove runs by itself. Separating it lets the high level decide whether to start the next ingredient while food is cooking.

**Comparison** (`train_hierarchical.py`): the agent is trained with the **same** 3 000 shifts, shift seeds, ε schedule and checkpoints as the flat agents, then tested on the same 50 held-out shifts in each condition.

| Agent | Levels | Table states | Greedy convergence | Training success ≥ 90% | Normal | Rush Hour | Low Patience |
|---|---|---|---|---|---|---|---|
| Q-Learning | 1 | 1 258 | ep 600 | ep 581 | 200.2 / 99.8% | 196.8 / 92.4% | 180.9 / 93.6% |
| SARSA | 1 | 1 359 | ep 1 000 | ep 957 | 201.1 / 99.8% | 205.5 / 93.9% | 180.6 / 92.8% |
| Monte Carlo | 1 | 1 109 | ep 1 100 | ep 1 061 | 175.3 / 98.6% | 163.1 / 86.5% | 138.1 / 85.6% |
| **Hierarchical** | 2 | **233** | ep 700 | ep 806 | **204.9 / 100%** | **224.7 / 98.4%** | **192.3 / 95.4%** |

(reward / success on held-out shifts)

![Task 10 hierarchical vs flat](figures/task10_hierarchical_vs_flat.png)

**Why.** The high level reasons over only 160 abstract states. "Where am I?" is left to the low level, and the low level's navigation skill is shared across every dish. The two-level agent therefore needs about 5× fewer table entries, and it **generalizes better to conditions it was not trained on**: +19 reward over the best flat agent in Rush Hour, +11 in Low Patience. It is **not** the fastest learner. Q-Learning reaches 90% success about 225 shifts earlier, because at the start the low level has to learn to walk to stations before the high level gets any useful reward. In the last 100 training shifts, 98% of started subgoals were completed (for example `serve`: 740 started, 739 completed).

---

## 5. Reproduce

Run from the repository root (about 7 minutes in total on 12 cores; tuning takes most of it):

```powershell
python -m backend.s3_training.tune_hyperparams --seeds 1 2 3    # Task 3: alpha/gamma grid -> best_hyperparams.json
python -m backend.s3_training.train_agents                       # Task 3: train all 3 with the shared schedule
python -m backend.s3_training.run_ensemble                       # Task 4: vote trace + ensemble vs members
python -m backend.s7_online_rl.online_learning                   # Task 9: online vs frozen (--drift rush|burn|rush+burn)
python -m backend.s8_hierarchical.train_hierarchical             # Task 10: train HRL + compare with flat agents
```

| Output (in `backend/artifacts/`) | Contents |
|---|---|
| `q_learning.json`, `sarsa.json`, `monte_carlo.json`, `ensemble.json` | trained Q-tables and ensemble settings (loaded by the API/GUI) |
| `*_log.csv`, `*_metrics.json`, `training_summary.json`, `learning_curves.png` | per-episode logs, checkpoint curves, final evaluations |
| `best_hyperparams.json`, `tuning_results.csv` | tuning results |
| `ensemble_report.json` | Task 4 comparison and voting statistics |
| `online/` | Task 9 per-shift log, summary JSON and plot |
| `hierarchical/` | Task 10 agent, log, comparison JSON and plot |
