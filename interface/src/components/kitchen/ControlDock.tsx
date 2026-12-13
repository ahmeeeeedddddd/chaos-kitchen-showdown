import {
  Play,
  Pause,
  SkipForward,
  RotateCcw,
  ChartNoAxesCombined,
  FlaskConical,
  LoaderCircle,
  Mic,
  Square,
  AudioLines,
} from "lucide-react";
import { Button } from "@/components/ui/button";

export function ControlDock({
  playing,
  onPlay,
  onStep,
  onReset,
  speed,
  onSpeed,
  onBatch,
  onResults,
  batch,
  listening,
  onVoiceToggle,
  onOpenVoiceTrainer,
  isLive = false,
}: {
  playing: boolean;
  onPlay: () => void;
  onStep: () => void;
  onReset: () => void;
  speed: number;
  onSpeed: (v: number) => void;
  onBatch: () => void;
  onResults: () => void;
  batch: number | null;
  listening?: boolean;
  onVoiceToggle?: () => void;
  onOpenVoiceTrainer?: () => void;
  isLive?: boolean;
}) {
  return (
    <nav className="control-dock glass" aria-label="Simulation controls">
      <Button
        variant="game"
        size="icon"
        title={playing ? "Pause" : "Play"}
        aria-label={playing ? "Pause" : "Play"}
        onClick={onPlay}
      >
        {playing ? <Pause /> : <Play fill="currentColor" />}
      </Button>
      <Button variant="ghost" size="icon" title="Step" aria-label="Step" onClick={onStep}>
        <SkipForward />
      </Button>
      <Button variant="ghost" size="icon" title="Reset" aria-label="Reset" onClick={onReset}>
        <RotateCcw />
      </Button>
      <div className="dock-divider" />
      <label className="speed-control">
        <span className="speed-label">
          SPEED <span>{speed}×</span>
        </span>
        <input
          aria-label="Simulation speed"
          type="range"
          min="0.25"
          max="4"
          step="0.25"
          value={speed}
          onChange={(e) => onSpeed(Number(e.target.value))}
        />
      </label>
      <div className="dock-divider" />
      <Button
        variant="dock"
        onClick={onBatch}
        disabled={batch !== null}
        title={isLive ? "Run 50 greedy RL episodes" : "Run 50 mock episodes"}
      >
        {batch !== null ? <LoaderCircle className="animate-spin" /> : <FlaskConical />}
        <span>{batch !== null ? `${batch}%` : "Run 50 Episodes"}</span>
      </Button>
      <Button variant="ghost" size="icon" title="Results" aria-label="Results" onClick={onResults}>
        <ChartNoAxesCombined />
      </Button>
      {onVoiceToggle && (
        <>
          <div className="dock-divider" />
          <Button
            variant={listening ? "destructive" : "ghost"}
            size="icon"
            title={listening ? "Stop & recognize command" : "Speak voice command (V)"}
            aria-label={listening ? "Stop voice command" : "Speak voice command"}
            onClick={onVoiceToggle}
          >
            {listening ? <Square size={15} /> : <Mic />}
          </Button>
          {onOpenVoiceTrainer && (
            <Button
              variant="ghost"
              size="icon"
              title="Voice Trainer (MFCC + GMM-HMM)"
              aria-label="Voice Trainer"
              onClick={onOpenVoiceTrainer}
            >
              <AudioLines />
            </Button>
          )}
        </>
      )}
    </nav>
  );
}
