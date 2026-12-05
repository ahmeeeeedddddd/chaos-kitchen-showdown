import { describe, expect, it } from "vitest";
import { ACTIONS, AGENTS, createMockEngine } from "./mockEngine";
describe("browser kitchen mock", () => {
  it("exposes all four requested agents", () => {
    expect([...AGENTS]).toEqual(["Q-Learning", "SARSA", "Monte Carlo", "Ensemble"]);
  });
  it("exposes all ten actions", () => {
    expect([...ACTIONS]).toEqual([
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
    ]);
  });
  it("keeps the chef inside the 8 by 6 kitchen", () => {
    const engine = createMockEngine(() => 0.5);
    for (let i = 0; i < 240; i++) {
      const s = engine.step("Ensemble");
      expect(s.chef.x).toBeGreaterThanOrEqual(0);
      expect(s.chef.x).toBeLessThan(8);
      expect(s.chef.y).toBeGreaterThanOrEqual(0);
      expect(s.chef.y).toBeLessThan(6);
    }
  });
  it("serves orders for a +10 reward", () => {
    const engine = createMockEngine(() => 0.5);
    let s = engine.getState();
    for (let i = 0; i < 40 && !s.served; i++) s = engine.step("Ensemble");
    expect(s.served).toBe(1);
    expect(s.reward).toBe(10);
  });
  it("ends a shift at the configured time limit", () => {
    const engine = createMockEngine(() => 0.5);
    engine.configure({ episodeLimit: 12 });
    for (let i = 0; i < 12; i++) engine.step("SARSA");
    expect(engine.getState().complete).toBe(true);
    expect(engine.step("SARSA").steps).toBe(12);
  });
  it("resets all episode statistics", () => {
    const engine = createMockEngine();
    engine.step("Q-Learning");
    expect(engine.reset().steps).toBe(0);
    expect(engine.getState().reward).toBe(0);
  });
  it("generates 100 episodes for each algorithm", () => {
    expect(
      createMockEngine()
        .runBatch(100)
        .map((r) => r.curve.length),
    ).toEqual([100, 100, 100, 100]);
  });
  it("low patience lowers the evaluation reward", () => {
    const engine = createMockEngine(() => 0.5);
    expect(engine.runBatch(100, "Low Patience")[0]?.reward).toBeLessThan(
      engine.runBatch(100, "Normal")[0]?.reward ?? 0,
    );
  });
  it("three individual agents vote with a counted final decision", () => {
    const votes = createMockEngine().getVotes();
    expect(votes.votes).toHaveLength(3);
    expect(votes.counts.reduce((n, v) => n + v.count, 0)).toBe(3);
    expect(ACTIONS).toContain(votes.final);
  });
});
