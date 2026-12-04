/** MOCK LAYER: browser-only synthetic trajectories, Q-tables, and evaluation data.
 * Replace this engine with a JSON trajectory adapter without changing the UI.
 * No external calls, storage, or trained-model inference occur here. */
export const AGENTS = ["Q-Learning", "SARSA", "Monte Carlo", "Ensemble"] as const;
export type AgentId = (typeof AGENTS)[number];
export const ACTIONS = [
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
] as const;
export type Action = (typeof ACTIONS)[number];
export type Condition = "Normal" | "Rush Hour" | "Low Patience";
export type VoteMode = "Majority Voting" | "Q-Value Averaging";
export interface Settings {
  arrivalRate: number;
  customers: number;
  patienceMin: number;
  patienceMax: number;
  burnTime: number;
  rush: boolean;
  intensity: number;
  episodeLimit: number;
}
export const DEFAULT_SETTINGS: Settings = {
  arrivalRate: 35,
  customers: 4,
  patienceMin: 100,
  patienceMax: 180,
  burnTime: 16,
  rush: true,
  intensity: 2,
  episodeLimit: 240,
};
export interface Order {
  id: number;
  name: string;
  icon: string;
  patience: number;
  maxPatience: number;
}
export interface KitchenState {
  chef: { x: number; y: number; held: string | null };
  steps: number;
  reward: number;
  served: number;
  failed: number;
  orders: Order[];
  logs: { id: number; text: string; kind: "good" | "bad" | "info" }[];
  progress: number;
  phase: number;
  action: Action;
  rush: boolean;
  burnt: boolean;
  complete: boolean;
  episode: number;
  rewardPulse: number;
  cookAge: number;
}
export interface Result {
  agent: AgentId;
  reward: number;
  success: number;
  steps: number;
  satisfaction: number;
  curve: { episode: number; reward: number }[];
  convergence: number;
}
const targets = [
  { x: 1, y: 1, action: "pick up" },
  { x: 2, y: 1, action: "chop" },
  { x: 6, y: 2, action: "cook" },
  { x: 5, y: 4, action: "plate" },
  { x: 3, y: 4, action: "serve" },
] as const;
const dishes = [
  { name: "Garden burger", icon: "🍔" },
  { name: "Fresh salad", icon: "🥗" },
  { name: "Pan-seared steak", icon: "🥩" },
];
export function createMockEngine(random: () => number = Math.random) {
  let settings = { ...DEFAULT_SETTINGS };
  let voteMode: VoteMode = "Majority Voting";
  let nextOrder = 1;
  let logId = 0;
  let state: KitchenState;
  function addOrder(): Order {
    const dish = dishes[Math.floor(random() * dishes.length)] ?? dishes[0];
    const patience =
      settings.patienceMin + Math.round(random() * (settings.patienceMax - settings.patienceMin));
    return {
      id: nextOrder++,
      name: dish?.name ?? "Garden burger",
      icon: dish?.icon ?? "🍔",
      patience,
      maxPatience: patience,
    };
  }
  function log(text: string, kind: "good" | "bad" | "info" = "info") {
    state.logs = [{ id: ++logId, text, kind }, ...state.logs].slice(0, 80);
  }
  function reset(nextEpisode = false) {
    const episode = nextEpisode && state ? state.episode + 1 : 1;
    nextOrder = 1;
    state = {
      chef: { x: 3, y: 2, held: null },
      steps: 0,
      reward: 0,
      served: 0,
      failed: 0,
      orders: Array.from({ length: Math.min(3, settings.customers) }, addOrder),
      logs: [],
      progress: 0,
      phase: 0,
      action: "wait",
      rush: false,
      burnt: false,
      complete: false,
      episode,
      rewardPulse: 0,
      cookAge: 0,
    };
    log("Kitchen ready. A fresh shift begins.");
    return getState();
  }
  function getState(): KitchenState {
    return structuredClone(state);
  }
  function nextAction(): Action {
    const target = targets[state.phase] ?? targets[0];
    if (state.chef.x < target.x) return "right";
    if (state.chef.x > target.x) return "left";
    if (state.chef.y < target.y) return "down";
    if (state.chef.y > target.y) return "up";
    return target.action;
  }
  function getQValues(agent: AgentId = "Ensemble") {
    const best = nextAction();
    const offset = AGENTS.indexOf(agent);
    return ACTIONS.map((action, i) => ({
      action,
      value: Number(
        (action === best
          ? 8.2 + offset * 0.4
          : 1.2 + Math.sin(state.steps * 0.4 + i * 2 + offset) * 2.5
        ).toFixed(2),
      ),
      chosen: action === state.action,
    }));
  }
  function getVotes() {
    const preferred = nextAction();
    const votes = AGENTS.slice(0, 3).map((agent, i) => ({
      agent,
      action:
        state.steps % 7 === 3 && i === 1
          ? ("wait" as Action)
          : state.steps % 13 === 5 && i === 2
            ? ("chop" as Action)
            : preferred,
    }));
    const counts = ACTIONS.map((action) => ({
      action,
      count: votes.filter((v) => v.action === action).length,
    }));
    const highest = Math.max(...counts.map((c) => c.count));
    const tied = counts.filter((c) => c.count === highest).length > 1;
    const final =
      voteMode === "Q-Value Averaging"
        ? (getQValues().sort((a, b) => b.value - a.value)[0]?.action ?? preferred)
        : (counts.find((c) => c.count === highest)?.action ?? preferred);
    return { votes, counts, final, tied, mode: voteMode };
  }
  function step(agent: AgentId) {
    if (state.complete) return getState();
    state.steps++;
    state.burnt = false;
    state.rewardPulse = 0;
    const rush = settings.rush && state.steps % 100 >= 65 && state.steps % 100 < 90;
    if (rush && !state.rush) log("Rush hour! Orders are piling up.");
    state.rush = rush;
    const arrival = Math.max(5, Math.round(settings.arrivalRate / (rush ? settings.intensity : 1)));
    if (state.steps % arrival === 0 && state.orders.length < settings.customers) {
      state.orders.push(addOrder());
      log("A new order just arrived.");
    }
    state.orders = state.orders.filter((order) => {
      order.patience--;
      if (order.patience <= 0) {
        state.failed++;
        state.reward -= 5;
        log(`Customer #${order.id} left angry`, "bad");
        return false;
      }
      return true;
    });
    let action = agent === "Ensemble" ? getVotes().final : nextAction();
    if (
      (agent === "SARSA" && state.steps % 6 === 0) ||
      (agent === "Monte Carlo" && state.steps % 11 === 0)
    )
      action = "wait";
    state.action = action;
    if (action === "up") state.chef.y = Math.max(1, state.chef.y - 1);
    else if (action === "down") state.chef.y = Math.min(4, state.chef.y + 1);
    else if (action === "left") state.chef.x = Math.max(1, state.chef.x - 1);
    else if (action === "right") state.chef.x = Math.min(6, state.chef.x + 1);
    else if (action === "pick up") {
      state.chef.held = "🍅";
      state.phase = 1;
      log("Picked up tomato");
    } else if (action === "chop") {
      state.progress += agent === "Q-Learning" ? 50 : 34;
      if (state.progress >= 100) {
        state.progress = 0;
        state.phase = 2;
        state.chef.held = "🥬";
        log("Ingredients chopped");
      }
    } else if (action === "cook") {
      state.cookAge++;
      state.progress += agent === "Q-Learning" ? 45 : 34;
      if ((agent === "Q-Learning" && random() < 0.13) || state.cookAge >= settings.burnTime) {
        state.burnt = true;
        state.reward -= 3;
        state.phase = 0;
        state.progress = 0;
        state.cookAge = 0;
        state.chef.held = null;
        log("Burnt the steak!", "bad");
      } else if (state.progress >= 100) {
        state.progress = 0;
        state.phase = 3;
        state.cookAge = 0;
        state.chef.held = "🥩";
        log("Cooked to perfection", "good");
      }
    } else if (action === "plate") {
      state.chef.held = "🍔";
      state.phase = 4;
      log("Order plated and ready");
    } else if (action === "serve") {
      const order = state.orders.shift();
      if (order) {
        state.reward += 10;
        state.served++;
        state.rewardPulse = 10;
        log(`Order #${order.id} served`, "good");
      }
      state.chef.held = null;
      state.phase = 0;
    }
    state.complete = state.steps >= settings.episodeLimit;
    if (state.complete) log("Shift complete. Great work, chef!", "good");
    return getState();
  }
  function configure(patch: Partial<Settings>) {
    settings = { ...settings, ...patch };
    if (settings.patienceMax < settings.patienceMin) settings.patienceMax = settings.patienceMin;
  }
  function runBatch(n: number, condition: Condition = "Normal"): Result[] {
    const difficulty = condition === "Normal" ? 1 : condition === "Rush Hour" ? 0.78 : 0.64;
    return AGENTS.map((agent, i) => {
      const bases = [68, 63, 71, 78];
      const reward = Math.round(((bases[i] ?? 70) + random() * 20 - 10) * difficulty);
      return {
        agent,
        reward,
        success: Math.min(99, Math.round(reward + 15)),
        steps: Math.round(148 + i * 12 + random() * 15),
        satisfaction: Number(Math.min(4.9, 2 + reward / 30).toFixed(1)),
        convergence: [64, 78, 71, 52][i] ?? 60,
        curve: Array.from({ length: Math.max(2, n) }, (_, episode) => ({
          episode: episode + 1,
          reward: Math.round(
            reward * (1 - Math.exp(-episode / (18 + i * 3))) + (random() - 0.5) * 16,
          ),
        })),
      };
    });
  }
  reset();
  return {
    reset,
    step,
    getState,
    getQValues,
    getVotes,
    configure,
    runBatch,
    setVoteMode: (mode: VoteMode) => {
      voteMode = mode;
    },
  };
}
export type MockEngine = ReturnType<typeof createMockEngine>;
