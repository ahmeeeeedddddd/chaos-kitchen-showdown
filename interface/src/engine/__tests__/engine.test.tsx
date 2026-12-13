// @vitest-environment jsdom
import { describe, it, expect, vi, afterEach } from "vitest";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { createEngine, DEFAULT_SETTINGS } from "@/engine";
import { TopHud } from "@/components/kitchen/TopHud";
import { ResultsSheet } from "@/components/kitchen/ResultsSheet";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
if (typeof globalThis.ResizeObserver === "undefined") {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

describe("Kitchen engine adapter and UI integration", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.innerHTML = "";
  });

  it("exposes adapter methods (reset, step, q_values, votes, run_batch) in mock fallback", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new Error("offline")),
    );

    const engine = createEngine("http://127.0.0.1:8000", () => 0.5);
    const conn = await engine.connect();
    expect(conn.mode).toBe("mock");

    const resetState = await engine.reset(false);
    expect(resetState.steps).toBe(0);

    const nextState = await engine.step("Ensemble");
    expect(nextState.steps).toBe(1);

    const qv = await engine.q_values("Q-Learning");
    expect(qv).toHaveLength(10);

    const vt = await engine.votes();
    expect(vt.votes).toHaveLength(3);

    const batch = await engine.run_batch(10, "Normal");
    expect(batch).toHaveLength(4);

    const adaptiveState = await engine.setAdaptive(true);
    expect(adaptiveState.adaptive?.enabled).toBe(true);
  });

  it("connects to live FastAPI backend when /health returns ok", async () => {
    const mockState = {
      chef: { x: 3, y: 2, held: null, action: "wait" },
      chefs: [{ x: 3, y: 2, held: null, action: "wait" }],
      nChefs: 1,
      steps: 1,
      reward: 1.0,
      served: 0,
      failed: 0,
      orders: [],
      logs: [],
      progress: 0,
      phase: 0,
      stoveStatus: "empty",
      action: "wait",
      rush: false,
      burnt: false,
      complete: false,
      episode: 1,
      rewardPulse: 0,
      cookAge: 0,
      events: [],
      adaptive: {
        enabled: true,
        level: 4,
        maxLevel: 5,
        label: "Challenging",
        arrivalRate: 26,
        patienceMin: 80,
        patienceMax: 140,
        burnTime: 12,
        rush: true,
        intensity: 3,
        deltas: { arrivalRate: -9, patienceMin: -20, patienceMax: -40, burnTime: -4 },
        recentAvgReward: 185,
        recentSuccessRate: 95,
        windowCount: 4,
        windowSize: 5,
        cooldownRemaining: 2,
        episodesSeen: 10,
        lastTransition: null,
      },
    };

    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/health")) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ status: "ok", voiceTrained: false }),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve(mockState),
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const engine = createEngine("http://127.0.0.1:8000");
    const conn = await engine.connect();
    expect(conn.mode).toBe("live");
    expect(engine.getMode()).toBe("live");

    const stepped = await engine.step("SARSA");
    expect(stepped.reward).toBe(1.0);
    expect(stepped.adaptive?.label).toBe("Challenging");
  });

  it("renders TopHud adaptive difficulty badge and ResultsSheet live label", async () => {
    const engine = createEngine(undefined, () => 0.4);
    const state = engine.getInitialState();
    state.adaptive = {
      enabled: true,
      level: 4,
      maxLevel: 5,
      label: "Challenging",
      arrivalRate: 26,
      patienceMin: 80,
      patienceMax: 140,
      burnTime: 12,
      rush: true,
      intensity: 3,
      deltas: { arrivalRate: -9, patienceMin: -20, patienceMax: -40, burnTime: -4 },
      recentAvgReward: 180,
      recentSuccessRate: 94,
      windowCount: 4,
      windowSize: 5,
      cooldownRemaining: 1,
      episodesSeen: 8,
      lastTransition: null,
    };

    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    await act(async () => {
      root.render(
        <div>
          <TopHud
            state={state}
            agent="Ensemble"
            onAgent={() => {}}
            nChefs={DEFAULT_SETTINGS.nChefs ?? 1}
          />
          <ResultsSheet
            results={[
              {
                agent: "Ensemble",
                reward: 201.4,
                success: 100,
                steps: 240,
                satisfaction: 3.8,
                convergence: 600,
                curve: [
                  { episode: 1, reward: 10 },
                  { episode: 100, reward: 200 },
                ],
              },
            ]}
            condition="Normal"
            onCondition={() => {}}
            onClose={() => {}}
            isLive={true}
          />
        </div>,
      );
    });

    expect(container.textContent).toContain("Adaptive Lv.4 Challenging");
    expect(container.textContent).toContain("live Python RL evaluation");

    await act(async () => {
      root.unmount();
    });
  });
});
