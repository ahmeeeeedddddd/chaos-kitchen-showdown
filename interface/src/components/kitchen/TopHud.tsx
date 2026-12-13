import { AnimatePresence, motion } from "framer-motion";
import { AGENTS, type AgentId, type KitchenState } from "@/mock/mockEngine";
import { Clock3, Gauge, Sparkles, Users } from "lucide-react";

function formatDelta(val: number | undefined): string {
  if (!val) return "";
  return val > 0 ? `+${val}` : `${val}`;
}

export function TopHud({
  state,
  agent,
  onAgent,
  nChefs = 1,
  onToggleChefs,
  voiceChip,
}: {
  state: KitchenState;
  agent: AgentId;
  onAgent: (id: AgentId) => void;
  nChefs?: number;
  onToggleChefs?: () => void;
  voiceChip?: string | null;
}) {
  const success =
    state.served + state.failed
      ? Math.round((state.served / (state.served + state.failed)) * 100)
      : 0;
  const adaptive = state.adaptive;
  const arrivalDelta = formatDelta(adaptive?.deltas?.["arrivalRate"]);
  const burnDelta = formatDelta(adaptive?.deltas?.["burnTime"]);
  const patDelta = formatDelta(adaptive?.deltas?.["patienceMin"]);

  return (
    <header className="top-hud">
      <div>
        <div className="wordmark">
          CHAOS <span>KITCHEN</span>
        </div>
        <div className="brand-sub">A LITTLE CHAOS. A LOT OF LEARNING.</div>
        <div className="flex items-center gap-2 flex-wrap">
          <label className="agent-pill glass">
            <span className="live-dot" />
            <select
              aria-label="Active agent"
              value={agent}
              onChange={(e) => onAgent(e.target.value as AgentId)}
            >
              {AGENTS.map((a) => (
                <option key={a}>{a}</option>
              ))}
            </select>
            <Sparkles size={13} />
          </label>
          {onToggleChefs && (
            <button
              type="button"
              className="agent-pill glass cursor-pointer"
              title="Toggle 1-Chef / 2-Chef Multi-Agent mode"
              onClick={onToggleChefs}
            >
              <Users size={13} />
              <span className="text-xs font-extrabold">{nChefs === 2 ? "2 Chefs" : "1 Chef"}</span>
            </button>
          )}
          {adaptive && (
            <span
              className="agent-pill glass text-xs font-extrabold"
              title={`Difficulty Lv.${adaptive.level}/${adaptive.maxLevel} (${adaptive.label}) · Arrival: ${adaptive.arrivalRate} steps · Patience: ${adaptive.patienceMin}-${adaptive.patienceMax} · Burn: ${adaptive.burnTime} steps`}
              aria-label="Difficulty status"
            >
              <Gauge size={13} className={adaptive.enabled ? "text-success" : "text-muted-foreground"} />
              <span>
                {adaptive.enabled ? "Adaptive " : ""}Lv.{adaptive.level} {adaptive.label}
              </span>
              {adaptive.enabled && (
                <span className="text-[10px] font-bold text-muted-foreground">
                  arr {adaptive.arrivalRate}
                  {arrivalDelta ? ` (${arrivalDelta})` : ""} · pat {adaptive.patienceMin}-{adaptive.patienceMax}
                  {patDelta ? ` (${patDelta})` : ""} · burn {adaptive.burnTime}
                  {burnDelta ? ` (${burnDelta})` : ""}
                </span>
              )}
            </span>
          )}
          {voiceChip && (
            <span className="agent-pill glass text-xs font-extrabold">{voiceChip}</span>
          )}
        </div>
      </div>
      <div className="order-rail" aria-label="Order queue">
        <AnimatePresence mode="popLayout">
          {state.orders.slice(0, 3).map((o) => (
            <motion.div
              layout
              key={o.id}
              initial={{ y: -30, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              exit={{ y: -30, scale: 1.15, opacity: 0 }}
              className="order-ticket glass"
            >
              <div className="ticket-top">
                <span>ORDER #{String(o.id).padStart(2, "0")}</span>
                <span className="flex items-center gap-1">
                  <Clock3 size={9} />
                  {o.patience}s
                </span>
              </div>
              <div className="ticket-food">{o.icon}</div>
              <div className="ticket-name">{o.name}</div>
              <div className="progress-track">
                <div
                  className={`progress-fill ${o.patience / o.maxPatience < 0.3 ? "warning" : ""}`}
                  style={{ width: `${(o.patience / o.maxPatience) * 100}%` }}
                />
              </div>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
      <div className="stats">
        <div className="stat glass">
          <div className="stat-label">Total reward</div>
          <div className="stat-value reward">
            {state.reward >= 0 ? "+" : ""}
            {state.reward}
          </div>
        </div>
        <div className="stat glass">
          <div className="stat-label">Steps</div>
          <div className="stat-value">{state.steps}</div>
        </div>
        <div className="stat glass">
          <div className="stat-label">Success</div>
          <div className="stat-value">
            {success}
            <span className="text-xs">%</span>
          </div>
        </div>
      </div>
    </header>
  );
}
