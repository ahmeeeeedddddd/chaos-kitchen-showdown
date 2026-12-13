import { createFileRoute } from "@tanstack/react-router";
import { useState, useEffect, useCallback, useRef } from "react";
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
import { VoiceTrainer } from "@/components/kitchen/VoiceTrainer";
import {
  AGENTS,
  DEFAULT_SETTINGS,
  createEngine,
  type AdaptiveReport,
  type AgentId,
  type Condition,
  type EngineMode,
  type EvaluationReport,
  type QValueEntry,
  type Result,
  type Settings,
  type VoteMode,
  type VotesResponse,
} from "@/engine";
import { Narrator } from "@/voice/Narrator";
import { WavRecorder } from "@/voice/wavRecorder";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "CHAOS KITCHEN — Four Agents. One Kitchen." },
      {
        name: "description",
        content:
          "Watch Q-Learning, SARSA, Monte Carlo, and Ensemble agents cook in single-chef or cooperative two-chef mode, with MFCC + GMM-HMM voice control.",
      },
      { property: "og:title", content: "CHAOS KITCHEN — Four Agents. One Kitchen." },
      {
        property: "og:description",
        content:
          "A little chaos, a lot of learning. Explore live RL agent decisions in a playful kitchen simulation.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function Index() {
  // Instantiate engine and narrator per mounted app (never at module scope for SSR safety).
  const [engine] = useState(() => {
    let seed = 47291;
    return createEngine(undefined, () => {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647;
    });
  });
  const [narrator] = useState(() => new Narrator());

  const [engineMode, setEngineMode] = useState<EngineMode>("mock");
  const [state, setState] = useState(() => engine.getInitialState());
  const [agent, setAgent] = useState<AgentId>("Ensemble");
  const [started, setStarted] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [drawer, setDrawer] = useState<"settings" | "brain" | "results" | "voice" | null>(null);
  const [settings, setSettings] = useState<Settings>({ ...DEFAULT_SETTINGS });
  const [heatmap, setHeatmap] = useState(false);
  const [mode, setMode] = useState<VoteMode>("Majority Voting");
  const [condition, setCondition] = useState<Condition>("Normal");
  const [results, setResults] = useState<Result[]>([]);
  const [evaluationReport, setEvaluationReport] = useState<EvaluationReport | null>(null);
  const [adaptiveReport, setAdaptiveReport] = useState<AdaptiveReport | null>(null);
  const [batch, setBatch] = useState<number | null>(null);
  const [qValues, setQValues] = useState<QValueEntry[]>(() => engine.getInitialQValues("Ensemble"));
  const [votes, setVotes] = useState<VotesResponse>(() => engine.getInitialVotes());
  const [narratorEnabled, setNarratorEnabled] = useState(true);
  const [listening, setListening] = useState(false);
  const [voiceChip, setVoiceChip] = useState<string | null>(null);

  const steppingRef = useRef(false);
  const recorderRef = useRef<WavRecorder | null>(null);
  const chipTimerRef = useRef<number | null>(null);

  // Flash a temporary voice feedback badge in the top HUD.
  const flashVoiceChip = useCallback((text: string) => {
    setVoiceChip(text);
    if (chipTimerRef.current) window.clearTimeout(chipTimerRef.current);
    chipTimerRef.current = window.setTimeout(() => setVoiceChip(null), 3500);
  }, []);

  // Refresh Q-values and ensemble votes whenever state/agent/drawer changes.
  const refreshBrain = useCallback(
    async (activeAgent: AgentId) => {
      const [qv, vt] = await Promise.all([engine.getQValues(activeAgent), engine.getVotes()]);
      setQValues(qv);
      setVotes(vt);
    },
    [engine],
  );

  // Connect to the Python FastAPI backend on mount (falls back cleanly to mock).
  useEffect(() => {
    let alive = true;
    engine.connect().then(async (res) => {
      if (!alive) return;
      setEngineMode(res.mode);
      setState(res.state);
      if (res.state.adaptive) {
        setSettings((prev) => ({
          ...prev,
          adaptive: res.state.adaptive?.enabled ?? Boolean(prev.adaptive),
          arrivalRate: res.state.adaptive?.arrivalRate ?? prev.arrivalRate,
          patienceMin: res.state.adaptive?.patienceMin ?? prev.patienceMin,
          patienceMax: res.state.adaptive?.patienceMax ?? prev.patienceMax,
          burnTime: res.state.adaptive?.burnTime ?? prev.burnTime,
        }));
      }
      const [batchRes, evalRep, adaptRep] = await Promise.all([
        engine.runBatch(30, "Normal"),
        engine.getEvaluationReport(),
        engine.getAdaptiveReport(),
      ]);
      if (!alive) return;
      setResults(batchRes);
      if (evalRep) setEvaluationReport(evalRep);
      if (adaptRep) setAdaptiveReport(adaptRep);
      refreshBrain(agent);
    });
    return () => {
      alive = false;
      narrator.cancel();
    };
  }, [engine, narrator]);

  // Keep Brain drawer readouts synchronized when open or agent changes.
  useEffect(() => {
    if (drawer === "brain") refreshBrain(agent);
  }, [drawer, agent, state.steps, mode, refreshBrain]);

  // Advance one simulation step and narrate notable events.
  const step = useCallback(async () => {
    if (!started || batch !== null || steppingRef.current) return;
    steppingRef.current = true;
    try {
      const next = await engine.step(agent);
      setState(next);
      setEngineMode(engine.getMode());
      if (next.adaptive?.enabled) {
        setSettings((prev) => ({
          ...prev,
          adaptive: true,
          arrivalRate: next.adaptive?.arrivalRate ?? prev.arrivalRate,
          patienceMin: next.adaptive?.patienceMin ?? prev.patienceMin,
          patienceMax: next.adaptive?.patienceMax ?? prev.patienceMax,
          burnTime: next.adaptive?.burnTime ?? prev.burnTime,
          rush: next.adaptive?.rush ?? prev.rush,
          intensity: next.adaptive?.intensity ?? prev.intensity,
        }));
      }
      narrator.narrateStep(next, agent);
      if (next.complete) setPlaying(false);
    } finally {
      steppingRef.current = false;
    }
  }, [engine, agent, started, batch, narrator]);

  const togglePlay = useCallback(() => {
    if (started && !state.complete && batch === null) setPlaying((p) => !p);
  }, [started, state.complete, batch]);

  const openDrawer = useCallback(
    (target: "settings" | "brain" | "results" | "voice") => {
      if (!started) return;
      setPlaying(false);
      setDrawer((current) => (current === target ? null : target));
    },
    [started],
  );

  const reset = useCallback(async () => {
    setPlaying(false);
    const fresh = await engine.reset(false);
    setState(fresh);
    refreshBrain(agent);
  }, [engine, agent, refreshBrain]);

  // Update settings on the backend and sync any state change (e.g. 1-chef <-> 2-chef).
  const changeSettings = useCallback(
    async (next: Settings) => {
      const normalized = { ...next, patienceMax: Math.max(next.patienceMin, next.patienceMax) };
      setSettings(normalized);
      const updated = await engine.configure(normalized);
      setState(updated);
      refreshBrain(agent);
    },
    [engine, agent, refreshBrain],
  );

  // Toggle adaptive difficulty controller and sync adapted parameters.
  const toggleAdaptive = useCallback(
    async (enabled: boolean) => {
      const updated = await engine.setAdaptive(enabled);
      setState(updated);
      setSettings((prev) => ({
        ...prev,
        adaptive: enabled,
        arrivalRate: updated.adaptive?.arrivalRate ?? prev.arrivalRate,
        patienceMin: updated.adaptive?.patienceMin ?? prev.patienceMin,
        patienceMax: updated.adaptive?.patienceMax ?? prev.patienceMax,
        burnTime: updated.adaptive?.burnTime ?? prev.burnTime,
        rush: updated.adaptive?.rush ?? prev.rush,
        intensity: updated.adaptive?.intensity ?? prev.intensity,
      }));
      refreshBrain(agent);
    },
    [engine, agent, refreshBrain],
  );

  // Toggle between 1-chef and 2-chef cooperative multi-agent mode.
  const toggleChefs = useCallback(() => {
    const nextChefs = (settings.nChefs ?? 1) === 2 ? 1 : 2;
    setPlaying(false);
    changeSettings({ ...settings, nChefs: nextChefs });
    narrator.speak(nextChefs === 2 ? "Two-chef cooperative mode enabled." : "Single-chef mode enabled.", true);
  }, [settings, changeSettings, narrator]);

  // Execute a recognized spoken command against the live simulation.
  const executeVoiceCommand = useCallback(
    async (cmd: string) => {
      switch (cmd) {
        case "start":
          setStarted(true);
          setDrawer(null);
          setPlaying(true);
          narrator.speak("Starting simulation.", true);
          break;
        case "pause":
          setPlaying(false);
          narrator.speak("Simulation paused.", true);
          break;
        case "reset":
          await reset();
          narrator.speak("Kitchen reset.", true);
          break;
        case "step":
          setStarted(true);
          setPlaying(false);
          await step();
          break;
        case "status":
          narrator.speakStatus(state, agent);
          break;
        case "next agent": {
          const next = AGENTS[(AGENTS.indexOf(agent) + 1) % AGENTS.length]!;
          setAgent(next);
          narrator.speak(`Switched to ${next}.`, true);
          break;
        }
        case "q learning":
          setAgent("Q-Learning");
          narrator.speak("Switched to Q-Learning.", true);
          break;
        case "sarsa":
          setAgent("SARSA");
          narrator.speak("Switched to SARSA.", true);
          break;
        case "monte carlo":
          setAgent("Monte Carlo");
          narrator.speak("Switched to Monte Carlo.", true);
          break;
        case "ensemble":
          setAgent("Ensemble");
          narrator.speak("Switched to Ensemble.", true);
          break;
      }
    },
    [agent, state, narrator, reset, step],
  );

  // Toggle push-to-talk mic recording and classify with backend MFCC + GMM-HMM.
  const toggleVoiceCommand = useCallback(async () => {
    if (listening && recorderRef.current) {
      setListening(false);
      flashVoiceChip("Recognizing…");
      try {
        const wav = await recorderRef.current.stop();
        const pred = await engine.recognizeVoice(wav);
        if (pred.command === "unknown") {
          flashVoiceChip(`Heard: unknown (${Math.round(pred.confidence * 100)}%)`);
          narrator.speak("Sorry, I did not recognize that command.", true);
        } else {
          flashVoiceChip(`Heard: ${pred.command} (${Math.round(pred.confidence * 100)}%)`);
          await executeVoiceCommand(pred.command);
        }
      } catch (e) {
        const msg = e instanceof Error ? e.message : "Voice error";
        flashVoiceChip(msg);
      }
      return;
    }
    try {
      const rec = new WavRecorder();
      recorderRef.current = rec;
      await rec.start();
      setListening(true);
      flashVoiceChip("Listening… speak command");
    } catch {
      flashVoiceChip("Mic unavailable");
    }
  }, [listening, engine, narrator, executeVoiceCommand, flashVoiceChip]);

  // Auto-step loop when playing.
  useEffect(() => {
    if (!playing || drawer || !started) return;
    const timer = window.setInterval(() => {
      step();
    }, 480 / speed);
    return () => window.clearInterval(timer);
  }, [playing, drawer, started, speed, step]);

  // Batch evaluation runner with smooth progress bar.
  useEffect(() => {
    if (batch === null) return;
    if (batch === 0) {
      let alive = true;
      Promise.all([
        engine.runBatch(50, condition),
        engine.getEvaluationReport(),
        engine.getAdaptiveReport(),
      ]).then(([res, evalRep, adaptRep]) => {
        if (!alive) return;
        setResults(res);
        if (evalRep) setEvaluationReport(evalRep);
        if (adaptRep) setAdaptiveReport(adaptRep);
        setBatch(100);
      });
      return () => {
        alive = false;
      };
    }
    const timer = window.setTimeout(() => {
      if (batch >= 100) {
        setBatch(null);
        setDrawer("results");
      } else {
        setBatch(Math.min(95, batch + 10));
      }
    }, 80);
    return () => window.clearTimeout(timer);
  }, [batch, engine, condition]);

  // Keyboard shortcuts (Space, N, S, B, R, V, Escape).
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
        case "v":
          toggleVoiceCommand();
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [started, togglePlay, step, openDrawer, toggleVoiceCommand]);

  return (
    <MotionConfig reducedMotion="user">
      <main className="kitchen-app">
        <KitchenCanvas state={state} heatmap={heatmap} onClick={() => setDrawer(null)} />
        <TopHud
          state={state}
          agent={agent}
          onAgent={setAgent}
          nChefs={settings.nChefs ?? 1}
          onToggleChefs={toggleChefs}
          voiceChip={voiceChip}
        />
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
          {engineMode === "live" ? "PYTHON RL BACKEND" : "MOCK ENVIRONMENT"}{" "}
          <span className="ml-2">
            {state.nChefs === 2 ? "2 CHEFS · " : ""}8 × 6
          </span>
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
          listening={listening}
          onVoiceToggle={toggleVoiceCommand}
          onOpenVoiceTrainer={() => openDrawer("voice")}
          isLive={engineMode === "live"}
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
              narratorEnabled={narratorEnabled}
              onNarrator={(enabled) => {
                setNarratorEnabled(enabled);
                narrator.enabled = enabled;
                if (!enabled) narrator.cancel();
              }}
              onAdaptiveToggle={toggleAdaptive}
            />
          )}
          {drawer === "brain" && (
            <BrainDrawer
              key="brain"
              state={state}
              agent={agent}
              qValues={qValues}
              votes={votes}
              heatmap={heatmap}
              onHeatmap={setHeatmap}
              onClose={() => setDrawer(null)}
              mode={mode}
              onMode={async (m) => {
                setMode(m);
                await engine.setVoteMode(m);
                refreshBrain(agent);
              }}
            />
          )}
          {drawer === "results" && (
            <ResultsSheet
              key="results"
              results={results}
              condition={condition}
              onCondition={async (c) => {
                setCondition(c);
                const res = await engine.runBatch(50, c);
                setResults(res);
              }}
              onClose={() => setDrawer(null)}
              isLive={engineMode === "live"}
              evaluationReport={evaluationReport}
              adaptiveReport={adaptiveReport}
              resolvePlotUrl={(u) => engine.getPlotUrl(u)}
            />
          )}
          {drawer === "voice" && (
            <VoiceTrainer
              key="voice"
              engine={engine}
              onClose={() => setDrawer(null)}
              onTrained={() => flashVoiceChip("GMM-HMM voice ready")}
            />
          )}
        </AnimatePresence>
        <AnimatePresence>
          {!started && (
            <IntroOverlay
              key="intro"
              engineMode={engineMode}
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
            onNext={async () => {
              const next = await engine.reset(true);
              setState(next);
              setDrawer(null);
              setPlaying(true);
            }}
          />
        )}
      </main>
    </MotionConfig>
  );
}
