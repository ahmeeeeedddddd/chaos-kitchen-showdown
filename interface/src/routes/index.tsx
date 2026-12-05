import { createFileRoute } from "@tanstack/react-router";
import { useState, useEffect, useCallback } from "react";
import { AnimatePresence, motion, MotionConfig } from "framer-motion";
import { Brain, SlidersHorizontal, CircleDot, Flame } from "lucide-react";
import { Button } from "@/components/ui/button";
import { KitchenCanvas } from "@/components/kitchen/KitchenCanvas";
import { TopHud } from "@/components/kitchen/TopHud";
import { ControlDock } from "@/components/kitchen/ControlDock";
import { SettingsDrawer } from "@/components/kitchen/SettingsDrawer";
import { BrainDrawer } from "@/components/kitchen/BrainDrawer";
import { ResultsSheet } from "@/components/kitchen/ResultsSheet";
import { IntroOverlay, EpisodeSummary } from "@/components/kitchen/IntroOverlay";
import {
  createMockEngine,
  DEFAULT_SETTINGS,
  type AgentId,
  type Settings,
  type Condition,
  type VoteMode,
} from "@/mock/mockEngine";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "CHAOS KITCHEN — Four Agents. One Kitchen." },
      {
        name: "description",
        content:
          "An animated, browser-only kitchen playground. Watch Q-Learning, SARSA, Monte Carlo, and Ensemble agents cook and compare their decisions.",
      },
      { property: "og:title", content: "CHAOS KITCHEN — Four Agents. One Kitchen." },
      {
        property: "og:description",
        content:
          "A little chaos, a lot of learning. Explore live agent decisions in a playful kitchen simulation.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});
function Index() {
  // A repeatable initial seed prevents SSR/client mismatches; subsequent steps remain varied.
  const [engine] = useState(() => {
    let seed = 47291;
    return createMockEngine(() => {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647;
    });
  });
  const [state, setState] = useState(() => engine.getState());
  const [agent, setAgent] = useState<AgentId>("Ensemble");
  const [started, setStarted] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [drawer, setDrawer] = useState<"settings" | "brain" | "results" | null>(null);
  const [settings, setSettings] = useState<Settings>({ ...DEFAULT_SETTINGS });
  const [heatmap, setHeatmap] = useState(false);
  const [mode, setMode] = useState<VoteMode>("Majority Voting");
  const [condition, setCondition] = useState<Condition>("Normal");
  const [results, setResults] = useState(() => engine.runBatch(100));
  const [batch, setBatch] = useState<number | null>(null);
  const step = useCallback(() => {
    if (!started || batch !== null) return;
    const next = engine.step(agent);
    setState(next);
    if (next.complete) setPlaying(false);
  }, [engine, agent, started, batch]);
  const togglePlay = useCallback(() => {
    if (started && !state.complete && batch === null) setPlaying((p) => !p);
  }, [started, state.complete, batch]);
  const openDrawer = useCallback(
    (target: "settings" | "brain" | "results") => {
      if (!started) return;
      setPlaying(false);
      setDrawer((current) => (current === target ? null : target));
    },
    [started],
  );
  const reset = useCallback(() => {
    setPlaying(false);
    setState(engine.reset());
  }, [engine]);
  useEffect(() => {
    if (!playing || drawer || !started) return;
    const timer = window.setInterval(step, 480 / speed);
    return () => window.clearInterval(timer);
  }, [playing, drawer, started, speed, step]);
  useEffect(() => {
    if (batch === null) return;
    const timer = window.setTimeout(() => {
      if (batch >= 100) {
        setResults(engine.runBatch(100, condition));
        setBatch(null);
        setDrawer("results");
      } else setBatch(batch + 2);
    }, 30);
    return () => window.clearTimeout(timer);
  }, [batch, engine, condition]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setDrawer(null);
        return;
      }
      if (
        event.target instanceof HTMLElement &&
        ["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(event.target.tagName)
      )
        return;
      if (!started) return;
      switch (event.key.toLowerCase()) {
        case " ":
          event.preventDefault();
          togglePlay();
          break;
        case "n":
          step();
          break;
        case "s":
          openDrawer("settings");
          break;
        case "b":
          openDrawer("brain");
          break;
        case "r":
          openDrawer("results");
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [started, togglePlay, step, openDrawer]);
  function changeSettings(next: Settings) {
    const normalized = { ...next, patienceMax: Math.max(next.patienceMin, next.patienceMax) };
    setSettings(normalized);
    engine.configure(normalized);
  }
  return (
    <MotionConfig reducedMotion="user">
      <main className="kitchen-app">
        <KitchenCanvas state={state} heatmap={heatmap} onClick={() => setDrawer(null)} />
        <TopHud state={state} agent={agent} onAgent={setAgent} />
        <Button
          variant="ghost"
          className="edge-handle left glass h-auto px-0"
          title="Settings"
          aria-label="Settings"
          onClick={() => openDrawer("settings")}
        >
          <span className="handle-content">
            <SlidersHorizontal />
            <span>SETTINGS</span>
          </span>
        </Button>
        <Button
          variant="ghost"
          className="edge-handle right glass h-auto px-0"
          title="Agent Brain"
          aria-label="Agent Brain"
          onClick={() => openDrawer("brain")}
        >
          <span className="handle-content">
            <Brain />
            <span>AGENT BRAIN</span>
          </span>
        </Button>
        <div className="scene-footer">
          <CircleDot size={12} />
          <span>EPISODE {String(state.episode).padStart(2, "0")}</span>
          <span>·</span>
          <span>{playing ? "KITCHEN IS LIVE" : "READY WHEN YOU ARE"}</span>
        </div>
        <div className="scene-footer-right">
          MOCK ENVIRONMENT <span className="ml-2">8 × 6</span>
        </div>
        <ControlDock
          playing={playing}
          onPlay={togglePlay}
          onStep={step}
          onReset={reset}
          speed={speed}
          onSpeed={setSpeed}
          onBatch={() => {
            if (!started) return;
            setPlaying(false);
            setBatch(0);
            setDrawer(null);
          }}
          onResults={() => openDrawer("results")}
          batch={batch}
        />
        <AnimatePresence>
          {state.rush && (
            <>
              <motion.div
                key="tint"
                className="rush-tint"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
              />
              <motion.div
                key="rush"
                className="rush-banner"
                initial={{ y: -20, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                exit={{ opacity: 0 }}
              >
                <Flame className="inline mr-2" size={20} />
                Rush Hour!
              </motion.div>
            </>
          )}
        </AnimatePresence>
        <AnimatePresence>
          {drawer && (
            <motion.div
              key="backdrop"
              className="overlay-backdrop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setDrawer(null)}
            />
          )}
        </AnimatePresence>
        <AnimatePresence mode="wait">
          {drawer === "settings" && (
            <SettingsDrawer
              key="settings"
              settings={settings}
              onChange={changeSettings}
              onClose={() => setDrawer(null)}
            />
          )}
          {drawer === "brain" && (
            <BrainDrawer
              key="brain"
              state={state}
              agent={agent}
              engine={engine}
              heatmap={heatmap}
              onHeatmap={setHeatmap}
              onClose={() => setDrawer(null)}
              mode={mode}
              onMode={(m) => {
                setMode(m);
                engine.setVoteMode(m);
              }}
            />
          )}
          {drawer === "results" && (
            <ResultsSheet
              key="results"
              results={results}
              condition={condition}
              onCondition={(c) => {
                setCondition(c);
                setResults(engine.runBatch(100, c));
              }}
              onClose={() => setDrawer(null)}
            />
          )}
        </AnimatePresence>
        <AnimatePresence>
          {!started && (
            <IntroOverlay
              key="intro"
              onStart={() => {
                setStarted(true);
                setPlaying(true);
              }}
            />
          )}
        </AnimatePresence>
        {started && state.complete && (
          <EpisodeSummary
            state={state}
            onNext={() => {
              setState(engine.reset(true));
              setDrawer(null);
              setPlaying(true);
            }}
          />
        )}
      </main>
    </MotionConfig>
  );
}
