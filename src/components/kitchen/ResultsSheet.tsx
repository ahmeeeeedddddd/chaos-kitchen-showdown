import { motion } from "framer-motion";
import { X, Trophy, FlaskConical } from "lucide-react";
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
const COLORS = ["var(--algo-a)", "var(--algo-b)", "var(--algo-c)", "var(--algo-d)"];
export function ResultsSheet({
  results,
  condition,
  onCondition,
  onClose,
}: {
  results: Result[];
  condition: Condition;
  onCondition: (c: Condition) => void;
  onClose: () => void;
}) {
  const curves =
    results[0]?.curve.map((point, i) =>
      Object.fromEntries([
        ["episode", point.episode],
        ...results.map((result) => [result.agent, result.curve[i]?.reward ?? 0]),
      ]),
    ) ?? [];
  return (
    <motion.section
      className="results-sheet glass"
      role="dialog"
      aria-label="Results"
      initial={{ y: "100%" }}
      animate={{ y: 0 }}
      exit={{ y: "100%" }}
      transition={{ type: "spring", damping: 30, stiffness: 230 }}
    >
      <div className="sheet-grip" />
      <div className="panel-header">
        <div>
          <div className="eyebrow flex gap-2 items-center">
            <FlaskConical size={12} /> 100 episodes · synthetic evaluation
          </div>
          <h2>Every chef has a strategy.</h2>
        </div>
        <div className="flex items-center gap-3">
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
      <div className="results-grid">
        <div>
          <div className="chart-title flex gap-2 items-center">
            <Trophy size={15} /> Algorithm comparison
          </div>
          <table className="result-table">
            <thead>
              <tr>
                <th>AGENT</th>
                <th>AVG REWARD</th>
                <th>SUCCESS</th>
                <th>AVG STEPS</th>
                <th>SATISFACTION</th>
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
            Mock results, not trained model performance. Test conditions are shared across all four
            agents.
          </p>
        </div>
      </div>
    </motion.section>
  );
}
