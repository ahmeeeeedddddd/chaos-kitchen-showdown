// Browser-only mock engine used offline or before the Python backend connects.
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
  nChefs?: number;
  adaptive?: boolean;
}

export interface AdaptiveStatus {
  enabled: boolean;
  level: number;
  maxLevel: number;
  label: string;
  arrivalRate: number;
  patienceMin: number;
  patienceMax: number;
  burnTime: number;
  rush: boolean;
  intensity: number;
  deltas: Record<string, number>;
  recentAvgReward: number;
  recentSuccessRate: number;
  windowCount: number;
  windowSize: number;
  cooldownRemaining: number;
  episodesSeen: number;
  lastTransition: Record<string, unknown> | null;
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
  nChefs: 1,
  adaptive: false,
};

export interface Order {
  id: number;
  name: string;
  icon: string;
  patience: number;
  maxPatience: number;
}

export interface ChefState {
  x: number;
  y: number;
  held: string | null;
  action?: Action;
}

export interface KitchenEvent {
  type: string;
  text: string;
  chef?: number;
  order?: number;
  reward?: number;
}

export interface KitchenState {
  chef: ChefState;
  chefs: ChefState[];
  nChefs: number;
  steps: number;
  reward: number;
  served: number;
  failed: number;
  orders: Order[];
  logs: { id: number; text: string; kind: "good" | "bad" | "info" }[];
  progress: number;
  phase: number;
  stoveStatus?: "empty" | "cooking" | "ready";
  action: Action;
  rush: boolean;
  burnt: boolean;
  complete: boolean;
  episode: number;
  rewardPulse: number;
  cookAge: number;
  events?: KitchenEvent[];
  adaptive?: AdaptiveStatus;
}

export interface QValueEntry {
  action: Action;
  value: number;
  chosen: boolean;
}

export interface VotesResponse {
  votes: { agent: AgentId; action: Action }[];
  counts: { action: Action; count: number }[];
  final: Action;
  tied: boolean;
  mode: VoteMode;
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

// Station access cells matching KitchenCanvas and ChaosKitchenEnv.
const targets = [
  { x: 1, y: 1, action: "pick up" },
  { x: 5, y: 1, action: "chop" },
  { x: 6, y: 2, action: "cook" },
  { x: 1, y: 4, action: "plate" },
  { x: 3, y: 4, action: "serve" },
] as const;

const dishes = [
  { name: "Garden burger", icon: "🍔" },
  { name: "Fresh salad", icon: "🥗" },
  { name: "Pan-seared steak", icon: "🥩" },
];

const LEVEL_LABELS: Record<number, string> = {
  1: "Relaxed",
  2: "Easy",
  3: "Normal",
  4: "Challenging",
  5: "Chaos",
};

// Instantiate a deterministic or seeded mock engine per mounted app.
export function createMockEngine(random: () => number = Math.random) {
  let settings: Settings = { ...DEFAULT_SETTINGS };
  let voteMode: VoteMode = "Majority Voting";
  let nextOrder = 1;
  let logId = 0;
  let partnerPhase = 2;
  let difficultyLevel = 3;
  let episodesSeen = 0;
  let state: KitchenState;

  function buildAdaptiveStatus(): AdaptiveStatus {
    return {
      enabled: Boolean(settings.adaptive),
      level: difficultyLevel,
      maxLevel: 5,
      label: LEVEL_LABELS[difficultyLevel] ?? "Normal",
      arrivalRate: settings.arrivalRate,
      patienceMin: settings.patienceMin,
      patienceMax: settings.patienceMax,
      burnTime: settings.burnTime,
      rush: settings.rush,
      intensity: settings.intensity,
      deltas: {
        arrivalRate: settings.arrivalRate - DEFAULT_SETTINGS.arrivalRate,
        patienceMin: settings.patienceMin - DEFAULT_SETTINGS.patienceMin,
        patienceMax: settings.patienceMax - DEFAULT_SETTINGS.patienceMax,
        burnTime: settings.burnTime - DEFAULT_SETTINGS.burnTime,
      },
      recentAvgReward: state ? state.reward : 0,
      recentSuccessRate:
        state && state.served + state.failed > 0
          ? Math.round((state.served / (state.served + state.failed)) * 100)
          : 0,
      windowCount: Math.min(5, episodesSeen),
      windowSize: 5,
      cooldownRemaining: 0,
      episodesSeen,
      lastTransition: null,
    };
  }

  // Create one synthetic customer order with randomized patience.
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

  // Push a log entry onto the event history.
  function log(text: string, kind: "good" | "bad" | "info" = "info") {
    state.logs = [{ id: ++logId, text, kind }, ...state.logs].slice(0, 80);
  }

  // Reset shift state for 1 or 2 chefs.
  function reset(nextEpisode = false) {
    const episode = nextEpisode && state ? state.episode + 1 : 1;
    const nChefs = (settings.nChefs ?? 1) >= 2 ? 2 : 1;
    nextOrder = 1;
    partnerPhase = 2;
    const chef0: ChefState = { x: 3, y: 2, held: null, action: "wait" };
    const chefs: ChefState[] =
      nChefs === 2 ? [chef0, { x: 4, y: 3, held: null, action: "wait" }] : [chef0];
    state = {
      chef: chef0,
      chefs,
      nChefs,
      steps: 0,
      reward: 0,
      served: 0,
      failed: 0,
      orders: Array.from({ length: Math.min(3, settings.customers) }, addOrder),
      logs: [],
      progress: 0,
      phase: 0,
      stoveStatus: "empty",
      action: "wait",
      rush: false,
      burnt: false,
      complete: false,
      episode,
      rewardPulse: 0,
      cookAge: 0,
      events: [],
      adaptive: buildAdaptiveStatus(),
    };
    log("Kitchen ready. A fresh shift begins.");
    return getState();
  }

  // Deep-clone current state so callers cannot mutate engine internals.
  function getState(): KitchenState {
    return structuredClone({ ...state, adaptive: buildAdaptiveStatus() });
  }

  // Scripted navigation step toward the current pipeline station.
  function nextActionFor(chef: ChefState, phase: number): Action {
    const target = targets[phase] ?? targets[0];
    if (chef.x < target.x) return "right";
    if (chef.x > target.x) return "left";
    if (chef.y < target.y) return "down";
    if (chef.y > target.y) return "up";
    return target.action;
  }

  // Next scripted action for chef 0.
  function nextAction(): Action {
    return nextActionFor(state.chef, state.phase);
  }

  // Synthetic per-action Q-values for offline visualization.
  function getQValues(agent: AgentId = "Ensemble"): QValueEntry[] {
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
      chosen: action === best,
    }));
  }

  // Synthetic ensemble votes for offline visualization.
  function getVotes(): VotesResponse {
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

  // Advance one mock simulation step.
  function step(agent: AgentId) {
    if (state.complete) return getState();
    state.steps++;
    state.burnt = false;
    state.rewardPulse = 0;
    const events: KitchenEvent[] = [];

    const rush = settings.rush && state.steps % 100 >= 65 && state.steps % 100 < 90;
    if (rush && !state.rush) {
      log("Rush hour! Orders are piling up.");
      events.push({ type: "rush_start", text: "Rush hour! Orders are piling up." });
    }
    state.rush = rush;

    const arrival = Math.max(5, Math.round(settings.arrivalRate / (rush ? settings.intensity : 1)));
    if (state.steps % arrival === 0 && state.orders.length < settings.customers) {
      const o = addOrder();
      state.orders.push(o);
      log("A new order just arrived.");
      events.push({ type: "order_arrived", text: `New order: ${o.name}.` });
    }

    state.orders = state.orders.filter((order) => {
      order.patience--;
      if (order.patience <= 0) {
        state.failed++;
        state.reward -= 5;
        log(`Customer #${order.id} left angry`, "bad");
        events.push({ type: "customer_left", text: `Customer #${order.id} left angry.` });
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
    state.chef.action = action;

    if (action === "up") state.chef.y = Math.max(1, state.chef.y - 1);
    else if (action === "down") state.chef.y = Math.min(4, state.chef.y + 1);
    else if (action === "left") state.chef.x = Math.max(1, state.chef.x - 1);
    else if (action === "right") state.chef.x = Math.min(6, state.chef.x + 1);
    else if (action === "pick up") {
      state.chef.held = "🍅";
      state.phase = 1;
      log("Picked up tomato");
      events.push({ type: "picked", text: "Picked up fresh ingredients." });
    } else if (action === "chop") {
      state.progress += agent === "Q-Learning" ? 50 : 34;
      if (state.progress >= 100) {
        state.progress = 0;
        state.phase = 2;
        state.chef.held = "🥬";
        log("Ingredients chopped");
        events.push({ type: "chopped", text: "Ingredients chopped." });
      }
    } else if (action === "cook") {
      state.cookAge++;
      state.stoveStatus = "cooking";
      state.progress += agent === "Q-Learning" ? 45 : 34;
      if ((agent === "Q-Learning" && random() < 0.13) || state.cookAge >= settings.burnTime) {
        state.burnt = true;
        state.reward -= 3;
        state.phase = 0;
        state.progress = 0;
        state.cookAge = 0;
        state.stoveStatus = "empty";
        state.chef.held = null;
        log("Burnt the steak!", "bad");
        events.push({ type: "burnt", text: "Burnt the steak!" });
      } else if (state.progress >= 100) {
        state.progress = 0;
        state.phase = 3;
        state.cookAge = 0;
        state.stoveStatus = "ready";
        state.chef.held = "🥩";
        log("Cooked to perfection", "good");
        events.push({ type: "collected", text: "Cooked to perfection." });
      }
    } else if (action === "plate") {
      state.chef.held = "🍔";
      state.phase = 4;
      state.stoveStatus = "empty";
      log("Order plated and ready");
      events.push({ type: "plated", text: "Order plated and ready." });
    } else if (action === "serve") {
      const order = state.orders.shift();
      if (order) {
        state.reward += 10;
        state.served++;
        state.rewardPulse = 10;
        log(`Order #${order.id} served`, "good");
        events.push({ type: "served", text: `Order #${order.id} served.` });
      }
      state.chef.held = null;
      state.phase = 0;
    }

    // Move second chef in mock 2-chef mode while avoiding chef 0's cell.
    if (state.chefs.length > 1) {
      const p = state.chefs[1]!;
      const pAct = nextActionFor(p, partnerPhase);
      p.action = pAct;
      const nx = p.x + (pAct === "right" ? 1 : pAct === "left" ? -1 : 0);
      const ny = p.y + (pAct === "down" ? 1 : pAct === "up" ? -1 : 0);
      if (["up", "down", "left", "right"].includes(pAct)) {
        if (nx !== state.chef.x || ny !== state.chef.y) {
          p.x = Math.max(1, Math.min(6, nx));
          p.y = Math.max(1, Math.min(4, ny));
        }
      } else {
        partnerPhase = (partnerPhase + 1) % targets.length;
        p.held = [null, "🍅", "🥬", "🥩", "🍔"][partnerPhase] ?? null;
      }
    }

    state.chefs[0] = state.chef;
    state.complete = state.steps >= settings.episodeLimit;
    if (state.complete) {
      episodesSeen++;
      if (settings.adaptive && state.served > state.failed && difficultyLevel < 5) {
        difficultyLevel++;
      }
      log("Shift complete. Great work, chef!", "good");
      events.push({ type: "shift_complete", text: "Shift complete." });
    }
    state.events = events;
    return getState();
  }

  // Apply settings updates and resize chef roster if nChefs changed.
  function configure(patch: Partial<Settings>) {
    const prevChefs = settings.nChefs ?? 1;
    settings = { ...settings, ...patch };
    if (settings.patienceMax < settings.patienceMin) settings.patienceMax = settings.patienceMin;
    if ((settings.nChefs ?? 1) !== prevChefs) reset(false);
  }

  // Generate synthetic batch evaluation curves for offline demo mode.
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
    setAdaptive: (enabled: boolean, _resetController = false, level?: number) => {
      settings = { ...settings, adaptive: enabled };
      if (typeof level === "number") difficultyLevel = Math.max(1, Math.min(5, level));
      return getState();
    },
  };
}

export type MockEngine = ReturnType<typeof createMockEngine>;
