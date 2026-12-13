import { motion } from "framer-motion";
import { ArrowRight, ChefHat, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { EngineMode } from "@/engine/apiEngine";

export function IntroOverlay({
  onStart,
  engineMode = "mock",
}: {
  onStart: () => void;
  engineMode?: EngineMode;
}) {
  return (
    <motion.div className="intro" exit={{ opacity: 0 }} transition={{ duration: 0.5 }}>
      <motion.div
        className="intro-content"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="intro-kicker">
          <ChefHat size={15} /> THE REINFORCEMENT LEARNING PLAYGROUND
        </div>
        <h1>
          CHAOS<span>KITCHEN</span>
        </h1>
        <p className="intro-tagline">Four agents. One kitchen. Delicious decisions.</p>
        <Button variant="game" size="cinematic" onClick={onStart}>
          Start Cooking <ArrowRight />
        </Button>
        <div className="intro-note flex items-center justify-center gap-2">
          <Sparkles size={12} />{" "}
          {engineMode === "live"
            ? "LIVE PYTHON RL BACKEND · TRAINED POLICIES"
            : "MOCK FALLBACK · START BACKEND FOR TRAINED POLICIES"}
        </div>
      </motion.div>
    </motion.div>
  );
}

export function EpisodeSummary({
  state,
  onNext,
}: {
  state: import("@/mock/mockEngine").KitchenState;
  onNext: () => void;
}) {
  return (
    <div className="overlay-backdrop">
      <motion.section
        className="summary glass"
        role="dialog"
        aria-label="Shift Complete"
        initial={{ opacity: 0, scale: 0.9 }}
        animate={{ opacity: 1, scale: 1 }}
      >
        <div className="text-5xl">👨‍🍳</div>
        <h2>Shift Complete!</h2>
        <p className="text-sm text-muted-foreground">Episode {state.episode} is in the books.</p>
        <div className="summary-stats">
          {[
            ["Reward", state.reward],
            ["Served", state.served],
            ["Failed", state.failed],
          ].map(([label, value]) => (
            <div key={label}>
              <div className="text-2xl font-black">{value}</div>
              <div className="eyebrow">{label}</div>
            </div>
          ))}
        </div>
        <Button variant="game" size="lg" onClick={onNext}>
          Next Episode <ArrowRight />
        </Button>
      </motion.section>
    </div>
  );
}
