import { useState } from "react";
import { motion } from "framer-motion";
import { X, Trophy, FlaskConical, BarChart3, Sliders, FileText } from "lucide-react";
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Cell,
} from "recharts";
import { Button } from "@/components/ui/button";
import { AGENTS, type Condition, type Result } from "@/mock/mockEngine";
import type { AdaptiveReport, EvaluationReport } from "@/engine/apiEngine";

const COLORS = ["var(--algo-a)", "var(--algo-b)", "var(--algo-c)", "var(--algo-d)"];

export function ResultsSheet({
  results,
  condition,
  onCondition,
  onClose,
  isLive = false,
  evaluationReport = null,
  adaptiveReport = null,
  resolvePlotUrl = (u: string) => u,
}: {
  results: Result[];
  condition: Condition;
  onCondition: (c: Condition) => void;
  onClose: () => void;
  isLive?: boolean;
  evaluationReport?: EvaluationReport | null;
  adaptiveReport?: AdaptiveReport | null;
  resolvePlotUrl?: (url: string) => string;
}) {
  const [tab, setTab] = useState<"overview" | "variations" | "analysis">("overview");
  const curves =
    results[0]?.curve.map((point, i) =>
      Object.fromEntries([
        ["episode", point.episode],
        ...results.map((result) => [result.agent, result.curve[i]?.reward ?? 0]),
      ]),
    ) ?? [];

  const variationGroups = evaluationReport ? Object.entries(evaluationReport.variations) : [];
  const learningRows = evaluationReport?.learning ?? [];
  const adaptiveRows = adaptiveReport?.levelComparison ?? [];
  const adaptiveTransitions = adaptiveReport?.trajectory?.transitions ?? [];

  return (
    <motion.section
      className="results-sheet glass overflow-y-auto"
      role="dialog"
      aria-label="Results"
      initial={{ y: "100%" }}
      animate={{ y: 0 }}
      exit={{ y: "100%" }}
      transition={{ type: "spring", damping: 30, stiffness: 230 }}
    >
      <div className="sheet-grip" />
      <div className="panel-header flex-wrap gap-3">
        <div>
          <div className="eyebrow flex gap-2 items-center">
            <FlaskConical size={12} />{" "}
            {isLive
              ? `${evaluationReport?.episodesPerCondition ?? 50} episodes · live Python RL evaluation`
              : "50 episodes · synthetic fallback evaluation"}
          </div>
          <h2>Every chef has a strategy.</h2>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <div className="tabs mb-0" role="tablist" aria-label="Results sections" style={{ marginBottom: 0 }}>
            <Button
              role="tab"
              aria-selected={tab === "overview"}
              variant={tab === "overview" ? "dock" : "ghost"}
              size="sm"
              onClick={() => setTab("overview")}
            >
              <BarChart3 size={13} /> Overview
            </Button>
            <Button
              role="tab"
              aria-selected={tab === "variations"}
              variant={tab === "variations" ? "dock" : "ghost"}
              size="sm"
              onClick={() => setTab("variations")}
            >
              <Sliders size={13} /> Variations &amp; Speed
            </Button>
            <Button
              role="tab"
              aria-selected={tab === "analysis"}
              variant={tab === "analysis" ? "dock" : "ghost"}
              size="sm"
              onClick={() => setTab("analysis")}
            >
              <FileText size={13} /> Plots &amp; Analysis
            </Button>
          </div>
          {tab === "overview" && (
            <select
              aria-label="Test conditions"
              value={condition}
              onChange={(e) => onCondition(e.target.value as Condition)}
              className="bg-muted rounded-lg p-2 text-xs font-bold"
            >
              <option>Normal</option>
              <option>Rush Hour</option>
              <option>Low Patience</option>
            </select>
          )}
          <Button
            variant="ghost"
            size="icon"
            title="Close results"
            aria-label="Close results"
            onClick={onClose}
          >
            <X />
          </Button>
        </div>
      </div>

      {tab === "overview" && (
        <div className="results-grid">
          <div>
            <div className="chart-title flex gap-2 items-center">
              <Trophy size={15} /> Algorithm comparison ({condition})
            </div>
            <table className="result-table">
              <thead>
                <tr>
                  <th>AGENT</th>
                  <th>AVG REWARD</th>
                  <th>SUCCESS</th>
                  <th>AVG STEPS</th>
                  <th>SATISFACTION</th>
                  <th>CONV EP</th>
                </tr>
              </thead>
              <tbody>
                {results.map((r, i) => (
                  <tr key={r.agent}>
                    <td>
                      <span className="algo-dot" style={{ background: COLORS[i] }} />
                      {r.agent}
                    </td>
                    <td>{r.reward}</td>
                    <td>{r.success}%</td>
                    <td>{r.steps}</td>
                    <td>{r.satisfaction}/5</td>
                    <td>{r.convergence}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="chart-title">Average reward by agent</div>
            <div className="h-[180px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={results} margin={{ top: 10, right: 5, left: -25, bottom: 0 }}>
                  <CartesianGrid stroke="var(--border)" vertical={false} />
                  <XAxis
                    dataKey="agent"
                    tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip />
                  <Bar dataKey="reward" radius={[5, 5, 0, 0]} maxBarSize={42}>
                    {results.map((r, i) => (
                      <Cell key={r.agent} fill={COLORS[i]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div>
            <div className="chart-title">
              Learning curves{" "}
              <span className="text-muted-foreground font-normal"> / reward over episodes</span>
            </div>
            <div className="h-[300px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curves} margin={{ top: 12, right: 12, left: -25, bottom: 10 }}>
                  <CartesianGrid stroke="var(--border)" vertical={false} />
                  <XAxis
                    dataKey="episode"
                    tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip />
                  <ReferenceLine
                    x={results[3]?.convergence ?? 52}
                    stroke="var(--algo-d)"
                    strokeDasharray="4 5"
                    label={{
                      value: "Convergence",
                      position: "insideTopRight",
                      fontSize: 10,
                      fill: "var(--algo-d)",
                    }}
                  />
                  {AGENTS.map((agent, i) => (
                    <Line
                      key={agent}
                      type="monotone"
                      dataKey={agent}
                      stroke={COLORS[i]}
                      strokeWidth={agent === "Ensemble" ? 3 : 1.6}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="chart-legend">
              {AGENTS.map((agent, i) => (
                <span key={agent}>
                  <span className="algo-dot" style={{ background: COLORS[i] }} />
                  {agent}
                </span>
              ))}
            </div>
            <p className="text-[11px] text-muted-foreground mt-6">
              {isLive
                ? "Real greedy evaluation from trained Q-tables across shared held-out shift seeds."
                : "Mock results shown while Python RL backend is offline. Test conditions are shared across all four agents."}
            </p>
          </div>
        </div>
      )}

      {tab === "variations" && (
        <div className="space-y-6 pb-6">
          {!evaluationReport ? (
            <p className="text-sm text-muted-foreground">
              Connect to the Python FastAPI backend and run `backend.s3_training.run_experiments` to
              view controlled environment variation tables.
            </p>
          ) : (
            <>
              <div>
                <div className="chart-title">Learning speed &amp; convergence (3,000 training shifts)</div>
                <table className="result-table">
                  <thead>
                    <tr>
                      <th>AGENT</th>
                      <th>ALPHA / GAMMA</th>
                      <th>STATES VISITED</th>
                      <th>GREEDY CONV EP</th>
                      <th>TRAIN MA &ge; 90%</th>
                      <th>TEST REWARD</th>
                      <th>TEST SUCCESS</th>
                    </tr>
                  </thead>
                  <tbody>
                    {learningRows.map((row) => (
                      <tr key={row.agent}>
                        <td>{row.agent}</td>
                        <td>
                          {row.alpha !== null ? `${row.alpha} / ${row.gamma}` : "Member avg"}
                        </td>
                        <td>{row.statesVisited}</td>
                        <td>ep {row.greedyConvergenceEp}</td>
                        <td>{row.trainSuccess90Ep ? `ep ${row.trainSuccess90Ep}` : "—"}</td>
                        <td>{row.finalTestReward ?? "—"}</td>
                        <td>{row.finalTestSuccess !== null ? `${row.finalTestSuccess}%` : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {variationGroups.map(([groupName, rows]) => (
                  <div key={groupName}>
                    <div className="chart-title">Controlled variation: {groupName}</div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th>SETTING</th>
                          <th>AGENT</th>
                          <th>REWARD</th>
                          <th>SUCCESS</th>
                          <th>SERVED</th>
                          <th>FAILED</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rows.map((row) => (
                          <tr key={`${row.setting}-${row.agent}`}>
                            <td>{row.setting}</td>
                            <td>{row.agent}</td>
                            <td>{row.reward}</td>
                            <td>{row.success}%</td>
                            <td>{row.served}</td>
                            <td>{row.failed}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>

              {adaptiveRows.length > 0 && (
                <div>
                  <div className="chart-title">
                    Adaptive difficulty levels comparison ({adaptiveTransitions.length} trajectory transitions)
                  </div>
                  <table className="result-table">
                    <thead>
                      <tr>
                        <th>LEVEL</th>
                        <th>PARAMETERS</th>
                        <th>AGENT</th>
                        <th>REWARD</th>
                        <th>SUCCESS</th>
                        <th>SERVED</th>
                      </tr>
                    </thead>
                    <tbody>
                      {adaptiveRows
                        .filter((r) => r.agent === "Ensemble" || r.agent === "Q-Learning")
                        .map((row) => (
                          <tr key={`${row.level}-${row.agent}`}>
                            <td>
                              Lv.{row.level} {row.label}
                            </td>
                            <td>
                              arr {row.arrivalRate} · pat {row.patience} · burn {row.burnTime}
                            </td>
                            <td>{row.agent}</td>
                            <td>{row.reward}</td>
                            <td>{row.success}%</td>
                            <td>{row.served}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {tab === "analysis" && (
        <div className="space-y-6 pb-6">
          {!evaluationReport ? (
            <p className="text-sm text-muted-foreground">
              Connect to the Python FastAPI backend to load exported evaluation plots and technical
              analysis.
            </p>
          ) : (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {evaluationReport.analysis.map((item) => (
                  <div
                    key={item.title}
                    className="rounded-xl border border-border bg-card/70 p-4 space-y-1.5"
                  >
                    <h3 className="text-xs font-black uppercase tracking-wide">{item.title}</h3>
                    <p className="text-xs leading-relaxed text-muted-foreground">{item.body}</p>
                  </div>
                ))}
              </div>

              <div>
                <div className="chart-title">Exported evaluation &amp; adaptive difficulty plots</div>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  {evaluationReport.plots.map((p) => (
                    <figure
                      key={p.id}
                      className="rounded-xl border border-border bg-card/70 p-3 space-y-2"
                    >
                      <figcaption className="text-xs font-extrabold">{p.title}</figcaption>
                      <img
                        src={resolvePlotUrl(p.url)}
                        alt={p.title}
                        className="w-full rounded-lg border border-border bg-white"
                      />
                    </figure>
                  ))}
                  {adaptiveReport?.plotUrl && (
                    <figure className="rounded-xl border border-border bg-card/70 p-3 space-y-2">
                      <figcaption className="text-xs font-extrabold">
                        Adaptive Difficulty Transitions &amp; Level Comparison
                      </figcaption>
                      <img
                        src={resolvePlotUrl(adaptiveReport.plotUrl)}
                        alt="Adaptive Difficulty Transitions"
                        className="w-full rounded-lg border border-border bg-white"
                      />
                    </figure>
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </motion.section>
  );
}
