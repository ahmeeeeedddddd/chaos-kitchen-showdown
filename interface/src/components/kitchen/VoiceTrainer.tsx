import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { Mic, Square, Trash2, X, Sparkles, CheckCircle2, AlertCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { KitchenEngine, VoiceStatus } from "@/engine/apiEngine";
import { WavRecorder } from "@/voice/wavRecorder";

// Drawer for recording spoken command WAV samples and training the backend GMM-HMMs.
export function VoiceTrainer({
  engine,
  onClose,
  onTrained,
}: {
  engine: KitchenEngine;
  onClose: () => void;
  onTrained: () => void;
}) {
  const [status, setStatus] = useState<VoiceStatus | null>(null);
  const [recordingCmd, setRecordingCmd] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const recorderRef = useRef<WavRecorder | null>(null);

  // Load current sample counts and training status from the backend.
  async function refresh() {
    const s = await engine.getVoiceStatus();
    setStatus(s);
    if (!s) setError("Python backend not reachable at http://127.0.0.1:8000.");
  }

  useEffect(() => {
    refresh();
  }, []);

  // Toggle recording one WAV clip for the selected command.
  async function toggleRecord(cmd: string) {
    setError(null);
    setMessage(null);
    if (recordingCmd === cmd && recorderRef.current) {
      setRecordingCmd(null);
      setBusy(true);
      try {
        const wav = await recorderRef.current.stop();
        const counts = await engine.uploadVoiceSample(cmd, wav);
        setStatus((prev) => (prev ? { ...prev, counts } : prev));
        setMessage(`Saved sample #${counts[cmd]} for "${cmd}".`);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to save sample.");
      } finally {
        setBusy(false);
      }
      return;
    }
    if (recordingCmd) return;
    try {
      const rec = new WavRecorder();
      recorderRef.current = rec;
      await rec.start();
      setRecordingCmd(cmd);
    } catch {
      setError("Microphone access denied or unavailable.");
    }
  }

  // Remove all recorded clips for a command.
  async function clearCommand(cmd: string) {
    setError(null);
    try {
      const counts = await engine.clearVoiceSamples(cmd);
      setStatus((prev) => (prev ? { ...prev, counts } : prev));
      setMessage(`Cleared samples for "${cmd}".`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not clear samples.");
    }
  }

  // Fit MFCC + GMM-HMM models on all saved samples.
  async function handleTrain() {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const report = await engine.trainVoice();
      await refresh();
      onTrained();
      const acc = report?.evaluation.accuracy;
      setMessage(
        acc !== null && acc !== undefined
          ? `GMM-HMM trained! Held-out accuracy: ${(acc * 100).toFixed(1)}% (${report?.evaluation.correct}/${report?.evaluation.tested}).`
          : "GMM-HMM trained! Add at least 2 samples per command for held-out accuracy.",
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : "Training failed.");
    } finally {
      setBusy(false);
    }
  }

  const totalSamples = status ? Object.values(status.counts).reduce((a, b) => a + b, 0) : 0;

  return (
    <motion.aside
      className="drawer right glass"
      initial={{ x: 380, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      exit={{ x: 380, opacity: 0 }}
      transition={{ type: "spring", damping: 30, stiffness: 250 }}
      aria-label="Voice Trainer"
    >
      <div className="panel-header">
        <div>
          <div className="eyebrow flex items-center gap-2">
            <Mic size={12} /> MFCC + GMM-HMM (No Deep Learning)
          </div>
          <h2>Voice Trainer</h2>
        </div>
        <Button variant="ghost" size="icon" aria-label="Close voice trainer" onClick={onClose}>
          <X />
        </Button>
      </div>

      <p className="text-xs text-muted-foreground mb-4">
        Record 5–10 short clips per command (click mic to start, click stop after speaking), then
        train the GMM-HMM recognizer.
      </p>

      {error && (
        <div className="mb-3 p-2.5 rounded-lg bg-primary/15 text-xs font-bold flex items-center gap-2">
          <AlertCircle size={14} /> {error}
        </div>
      )}
      {message && (
        <div className="mb-3 p-2.5 rounded-lg bg-success/15 text-xs font-bold flex items-center gap-2">
          <CheckCircle2 size={14} /> {message}
        </div>
      )}

      {status && (
        <div className="space-y-2 mb-5">
          {status.commands.map((cmd) => {
            const count = status.counts[cmd] ?? 0;
            const isRec = recordingCmd === cmd;
            return (
              <div
                key={cmd}
                className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl border border-border bg-card/60"
              >
                <div>
                  <div className="text-sm font-extrabold capitalize">{cmd}</div>
                  <div className="text-[11px] text-muted-foreground">
                    {count} {count === 1 ? "sample" : "samples"}
                  </div>
                </div>
                <div className="flex items-center gap-1">
                  <Button
                    size="sm"
                    variant={isRec ? "destructive" : "secondary"}
                    disabled={busy || (recordingCmd !== null && !isRec)}
                    onClick={() => toggleRecord(cmd)}
                  >
                    {isRec ? <Square size={12} /> : <Mic size={12} />}
                    <span>{isRec ? "Stop" : "Rec"}</span>
                  </Button>
                  {count > 0 && (
                    <Button
                      size="icon"
                      variant="ghost"
                      title={`Clear ${cmd}`}
                      disabled={busy || recordingCmd !== null}
                      onClick={() => clearCommand(cmd)}
                    >
                      <Trash2 size={13} />
                    </Button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      <Button
        variant="game"
        className="w-full"
        disabled={busy || recordingCmd !== null || totalSamples === 0}
        onClick={handleTrain}
      >
        <Sparkles size={15} />
        <span>
          {busy ? "Training GMM-HMM…" : `Train GMM-HMM (${totalSamples} clips)`}
        </span>
      </Button>

      {status?.report?.evaluation.accuracy !== null &&
        status?.report?.evaluation.accuracy !== undefined && (
          <div className="mt-4 p-3 rounded-xl border border-border bg-card/70 text-xs">
            <div className="eyebrow mb-1">Latest model</div>
            <div className="font-extrabold">
              Held-out accuracy: {(status.report.evaluation.accuracy * 100).toFixed(1)}% (
              {status.report.evaluation.correct}/{status.report.evaluation.tested})
            </div>
            <div className="text-muted-foreground mt-1">
              Commands: {status.report.commands_trained.join(", ")}
            </div>
          </div>
        )}
    </motion.aside>
  );
}
