import { useState } from "react";
import { motion } from "framer-motion";
import {
  Brain,
  X,
  ArrowUp,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  Hand,
  Scissors,
  Flame,
  Circle,
  Check,
  Clock,
  CheckCheck,
  Activity,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import type { Action, AgentId, KitchenState, MockEngine, VoteMode } from "@/mock/mockEngine";
const icons: Record<Action, typeof ArrowUp> = {
  up: ArrowUp,
  down: ArrowDown,
  left: ArrowLeft,
  right: ArrowRight,
  "pick up": Hand,
  chop: Scissors,
  cook: Flame,
  plate: Circle,
  serve: Check,
  wait: Clock,
};
export function BrainDrawer({
  state,
  agent,
  engine,
  heatmap,
  onHeatmap,
  onClose,
  mode,
  onMode,
}: {
  state: KitchenState;
  agent: AgentId;
  engine: MockEngine;
  heatmap: boolean;
  onHeatmap: (v: boolean) => void;
  onClose: () => void;
  mode: VoteMode;
  onMode: (v: VoteMode) => void;
}) {
  const [tab, setTab] = useState("Live");
  const qValues = engine.getQValues(agent);
  const votes = engine.getVotes();
  const DecisionIcon = icons[votes.final];
  return (
    <motion.aside
      className="drawer right glass"
      initial={{ x: 380, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      exit={{ x: 380, opacity: 0 }}
      transition={{ type: "spring", damping: 30, stiffness: 250 }}
      aria-label="Agent Brain"
    >
      <div className="panel-header">
        <div>
          <div className="eyebrow flex items-center gap-2">
            <Brain size={12} /> Inside the decision
          </div>
          <h2>Agent Brain</h2>
        </div>
        <Button
          variant="ghost"
          size="icon"
          title="Close brain"
          aria-label="Close brain"
          onClick={onClose}
        >
          <X />
        </Button>
      </div>
      <div className="tabs" role="tablist">
        {["Live", "Ensemble", "Log"].map((t) => (
          <Button
            key={t}
            role="tab"
            aria-selected={tab === t}
            variant={tab === t ? "dock" : "ghost"}
            size="sm"
            onClick={() => setTab(t)}
          >
            {t}
          </Button>
        ))}
      </div>
      {tab === "Live" && (
        <>
          <div className="flex items-center justify-between">
            <span className="eyebrow">Action Q-values</span>
            <span className="text-xs font-extrabold text-success">Step {state.steps}</span>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">
            {agent} · state ({state.chef.x}, {state.chef.y})
          </p>
          {qValues.map((q) => {
            const Icon = icons[q.action];
            return (
              <div className={`q-row ${q.chosen ? "chosen" : ""}`} key={q.action}>
                <span className="flex items-center gap-2 capitalize">
                  <Icon size={12} />
                  {q.action}
                </span>
                <div className="q-track">
                  <motion.div
                    className="q-bar"
                    animate={{ width: `${Math.max(3, ((q.value + 2) / 14) * 100)}%` }}
                  />
                </div>
                <span className="text-right">{q.value.toFixed(1)}</span>
              </div>
            );
          })}
          <div className="flex justify-between items-center border-t border-border pt-5 mt-5">
            <label htmlFor="heatmap" className="text-xs font-extrabold">
              Q-value heat map
            </label>
            <Switch id="heatmap" checked={heatmap} onCheckedChange={onHeatmap} />
          </div>
        </>
      )}
      {tab === "Ensemble" && (
        <>
          <div className="eyebrow">Three minds. One decision.</div>
          {votes.votes.map((v) => {
            const Icon = icons[v.action];
            return (
              <div key={v.agent} className="vote-row">
                <span>{v.agent}</span>
                <span className="flex items-center gap-2 capitalize">
                  <Icon size={16} />
                  {v.action}
                </span>
              </div>
            );
          })}
          <div className="decision">
            <span className="eyebrow">Final decision</span>
            <div className="flex items-center justify-between mt-3">
              <span className="text-xl font-black capitalize flex items-center gap-2">
                <DecisionIcon />
                {votes.final}
              </span>
              <span className="text-xs font-extrabold">
                {votes.counts.find((v) => v.action === votes.final)?.count ?? 0}/3 votes
              </span>
            </div>
            <div className="text-xs mt-3 flex gap-1 items-center">
              <CheckCheck size={14} />
              {votes.tied ? "Tie broken by Q-value confidence" : "No tie-break needed"}
            </div>
          </div>
          <div className="eyebrow mb-3">Voting strategy</div>
          {(["Majority Voting", "Q-Value Averaging"] as const).map((m) => (
            <Button
              key={m}
              className="w-full mb-2"
              variant={mode === m ? "secondary" : "outline"}
              onClick={() => onMode(m)}
            >
              {mode === m && <Check size={14} />} {m}
            </Button>
          ))}
        </>
      )}
      {tab === "Log" && (
        <>
          <div className="eyebrow mb-3">Live kitchen events</div>
          {state.logs.map((log) => (
            <div key={log.id} className={`log-row ${log.kind}`}>
              <Activity size={13} className="mt-1 shrink-0" />
              <div>
                <span className="text-[9px] text-muted-foreground">
                  EVENT {String(log.id).padStart(3, "0")}
                </span>
                <p className="mt-1 font-bold">{log.text}</p>
              </div>
            </div>
          ))}
        </>
      )}
    </motion.aside>
  );
}
