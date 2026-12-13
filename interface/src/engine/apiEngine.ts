import {
  createMockEngine,
  type AgentId,
  type Condition,
  type KitchenState,
  type QValueEntry,
  type Result,
  type Settings,
  type VoteMode,
  type VotesResponse,
} from "@/mock/mockEngine";

export interface VoiceStatus {
  commands: string[];
  counts: Record<string, number>;
  trained: boolean;
  available?: boolean;
  report: {
    commands_trained: string[];
    samples: Record<string, number>;
    evaluation: {
      accuracy: number | null;
      tested: number;
      correct: number;
      labels: string[];
      confusion_matrix: Record<string, Record<string, number>>;
    };
  } | null;
}

export interface VoicePrediction {
  command: string;
  top_command?: string;
  accepted: boolean;
  confidence: number;
  scores: Record<string, number>;
}

export interface EvaluationConditionRow {
  agent: string;
  reward: number;
  success: number;
  served: number;
  failed: number;
  burnt: number;
  steps: number;
  satisfaction: number;
}

export interface EvaluationVariationRow extends EvaluationConditionRow {
  parameter: string;
  setting: string;
}

export interface LearningStatsRow {
  agent: string;
  alpha: number | null;
  gamma: number | null;
  statesVisited: number;
  greedyConvergenceEp: number;
  trainSuccess90Ep: number | null;
  finalTestReward: number | null;
  finalTestSuccess: number | null;
  curve: { episode: number; reward: number; success?: number }[];
}

export interface EvaluationReport {
  episodesPerCondition: number;
  seed: number;
  conditions: Record<string, EvaluationConditionRow[]>;
  variations: Record<string, EvaluationVariationRow[]>;
  learning: LearningStatsRow[];
  analysis: { title: string; body: string }[];
  plots: { id: string; title: string; url: string }[];
}

export interface AdaptiveReport {
  levelComparison: {
    level: number;
    label: string;
    arrivalRate: number;
    patience: string;
    burnTime: number;
    agent: string;
    reward: number;
    success: number;
    served: number;
    failed: number;
  }[];
  trajectory: {
    episodes: number;
    switchEpisode: number;
    history: {
      episode: number;
      policy: string;
      level: number;
      label: string;
      newLevel: number;
      newLabel: string;
      reward: number;
      success: number;
      transition: string;
    }[];
    transitions: {
      episode: number;
      prev_level: number;
      new_level: number;
      prev_label: string;
      new_label: string;
      direction: string;
      reason: string;
      avg_reward: number;
      avg_success: number;
    }[];
  };
  plotUrl: string;
}

export type EngineMode = "live" | "mock";

export const DEFAULT_API_BASE =
  (typeof import.meta !== "undefined" &&
    (import.meta as { env?: Record<string, string | undefined> }).env?.["VITE_API_URL"]) ||
  "http://127.0.0.1:8000";

// Create a per-app kitchen engine that prefers the Python FastAPI backend and falls back to mock.
export function createKitchenEngine(
  baseUrl: string = DEFAULT_API_BASE,
  random?: () => number,
) {
  const mock = createMockEngine(random);
  const forceMock =
    typeof import.meta !== "undefined" &&
    (import.meta as { env?: Record<string, string | undefined> }).env?.["VITE_USE_MOCK"] === "true";
  let mode: EngineMode = "mock";

  // Helper for JSON API requests with a short timeout.
  async function apiJson<T>(path: string, init?: RequestInit, timeoutMs = 15000): Promise<T> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(`${baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
        headers: {
          "Content-Type": "application/json",
          ...(init?.headers ?? {}),
        },
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return (await res.json()) as T;
    } finally {
      clearTimeout(timer);
    }
  }

  // Probe the FastAPI health endpoint and activate live mode if reachable.
  async function connect(): Promise<{ mode: EngineMode; state: KitchenState; voiceTrained: boolean }> {
    if (forceMock) {
      mode = "mock";
      return { mode, state: mock.getState(), voiceTrained: false };
    }
    try {
      const health = await apiJson<{ status: string; voiceTrained?: boolean }>("/health", undefined, 5000);
      if (health.status === "ok") {
        mode = "live";
        const state = await apiJson<KitchenState>("/api/state");
        return { mode, state, voiceTrained: Boolean(health.voiceTrained) };
      }
    } catch {
      mode = "mock";
    }
    return { mode: "mock", state: mock.getState(), voiceTrained: false };
  }

  // Current engine mode ("live" Python backend or "mock" fallback).
  function getMode(): EngineMode {
    return mode;
  }

  // Synchronous initial state (safe for SSR and first paint before connect()).
  function getInitialState(): KitchenState {
    return mock.getState();
  }

  // Synchronous fallback Q-values for initial render.
  function getInitialQValues(agent: AgentId): QValueEntry[] {
    return mock.getQValues(agent);
  }

  // Synchronous fallback votes for initial render.
  function getInitialVotes(): VotesResponse {
    return mock.getVotes();
  }

  // Reset the shift on the live backend (or mock if offline).
  async function reset(nextEpisode = false): Promise<KitchenState> {
    if (mode === "live") {
      try {
        return await apiJson<KitchenState>("/api/reset", {
          method: "POST",
          body: JSON.stringify({ nextEpisode }),
        });
      } catch {
        mode = "mock";
      }
    }
    return mock.reset(nextEpisode);
  }

  // Advance one step using the selected RL agent.
  async function step(agent: AgentId): Promise<KitchenState> {
    if (mode === "live") {
      try {
        return await apiJson<KitchenState>("/api/step", {
          method: "POST",
          body: JSON.stringify({ agent }),
        });
      } catch {
        mode = "mock";
      }
    }
    return mock.step(agent);
  }

  // Fetch per-action Q-values for the Agent Brain drawer.
  async function getQValues(agent: AgentId): Promise<QValueEntry[]> {
    if (mode === "live") {
      try {
        return await apiJson<QValueEntry[]>(`/api/q-values?agent=${encodeURIComponent(agent)}`);
      } catch {
        mode = "mock";
      }
    }
    return mock.getQValues(agent);
  }

  // Fetch ensemble votes and final decision.
  async function getVotes(): Promise<VotesResponse> {
    if (mode === "live") {
      try {
        return await apiJson<VotesResponse>("/api/votes");
      } catch {
        mode = "mock";
      }
    }
    return mock.getVotes();
  }

  // Push updated kitchen settings (including 1-chef / 2-chef toggle and adaptive difficulty).
  async function configure(settings: Settings): Promise<KitchenState> {
    mock.configure(settings);
    if (mode === "live") {
      try {
        return await apiJson<KitchenState>("/api/configure", {
          method: "POST",
          body: JSON.stringify(settings),
        });
      } catch {
        mode = "mock";
      }
    }
    return mock.getState();
  }

  // Toggle adaptive difficulty controller on the live backend (or mock).
  async function setAdaptive(
    enabled: boolean,
    resetController = false,
    level?: number,
  ): Promise<KitchenState> {
    mock.setAdaptive(enabled, resetController, level);
    if (mode === "live") {
      try {
        return await apiJson<KitchenState>("/api/adaptive", {
          method: "POST",
          body: JSON.stringify({ enabled, resetController, level }),
        });
      } catch {
        mode = "mock";
      }
    }
    return mock.getState();
  }

  // Switch ensemble decision strategy.
  async function setVoteMode(voteMode: VoteMode): Promise<void> {
    mock.setVoteMode(voteMode);
    if (mode === "live") {
      try {
        await apiJson("/api/vote-mode", {
          method: "POST",
          body: JSON.stringify({ mode: voteMode }),
        });
      } catch {
        mode = "mock";
      }
    }
  }

  // Run batch evaluation across all agents under the requested condition.
  async function runBatch(n: number, condition: Condition = "Normal"): Promise<Result[]> {
    if (mode === "live") {
      try {
        return await apiJson<Result[]>("/api/run-batch", {
          method: "POST",
          body: JSON.stringify({ n, condition }),
        });
      } catch {
        mode = "mock";
      }
    }
    return mock.runBatch(n, condition);
  }

  // Fetch Task 6 full controlled evaluation report (tables, variations, plots, analysis).
  async function getEvaluationReport(): Promise<EvaluationReport | null> {
    if (mode !== "live") return null;
    try {
      return await apiJson<EvaluationReport>("/api/evaluation-report", undefined, 30000);
    } catch {
      return null;
    }
  }

  // Fetch Task 8 adaptive difficulty report.
  async function getAdaptiveReport(): Promise<AdaptiveReport | null> {
    if (mode !== "live") return null;
    try {
      return await apiJson<AdaptiveReport>("/api/adaptive-report", undefined, 30000);
    } catch {
      return null;
    }
  }

  // Resolve backend plot URL against the configured API base.
  function getPlotUrl(relativePath: string): string {
    if (relativePath.startsWith("http")) return relativePath;
    return `${baseUrl}${relativePath}`;
  }

  // Fetch voice command list, recorded sample counts, and HMM training status.
  async function getVoiceStatus(): Promise<VoiceStatus | null> {
    try {
      return await apiJson<VoiceStatus>("/api/voice/status");
    } catch {
      return null;
    }
  }

  // Upload one recorded WAV training sample for a command.
  async function uploadVoiceSample(command: string, wavBlob: Blob): Promise<Record<string, number>> {
    const form = new FormData();
    form.append("command", command);
    form.append("file", wavBlob, "sample.wav");
    const res = await fetch(`${baseUrl}/api/voice/sample`, { method: "POST", body: form });
    if (!res.ok) throw new Error(await res.text());
    const data = (await res.json()) as { counts: Record<string, number> };
    return data.counts;
  }

  // Delete all saved WAV clips for one voice command.
  async function clearVoiceSamples(command: string): Promise<Record<string, number>> {
    const res = await fetch(`${baseUrl}/api/voice/samples?command=${encodeURIComponent(command)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(await res.text());
    const data = (await res.json()) as { counts: Record<string, number> };
    return data.counts;
  }

  // Trigger MFCC + GMM-HMM training on the Python backend.
  async function trainVoice(): Promise<VoiceStatus["report"]> {
    const res = await fetch(`${baseUrl}/api/voice/train`, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    const data = (await res.json()) as { report: VoiceStatus["report"] };
    return data.report;
  }

  // Send a recorded WAV command clip to the backend GMM-HMM recognizer.
  async function recognizeVoice(wavBlob: Blob): Promise<VoicePrediction> {
    const form = new FormData();
    form.append("file", wavBlob, "command.wav");
    const res = await fetch(`${baseUrl}/api/voice/recognize`, { method: "POST", body: form });
    if (!res.ok) {
      const err = (await res.json().catch(() => ({ detail: "Recognition failed" }))) as { detail?: string };
      throw new Error(err.detail ?? "Recognition failed");
    }
    return (await res.json()) as VoicePrediction;
  }

  return {
    connect,
    getMode,
    getInitialState,
    getInitialQValues,
    getInitialVotes,
    reset,
    step,
    getQValues,
    q_values: getQValues,
    getVotes,
    votes: getVotes,
    configure,
    setAdaptive,
    setVoteMode,
    runBatch,
    run_batch: runBatch,
    getEvaluationReport,
    getAdaptiveReport,
    getPlotUrl,
    getVoiceStatus,
    uploadVoiceSample,
    clearVoiceSamples,
    trainVoice,
    recognizeVoice,
  };
}

export type KitchenEngine = ReturnType<typeof createKitchenEngine>;
