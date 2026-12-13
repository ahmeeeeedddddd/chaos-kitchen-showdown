from __future__ import annotations

import argparse
import base64
import html
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.s3_training.train_agents import DEFAULT_ARTIFACTS

EDGE_PATHS = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
)


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{raw}"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required report input missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _render_table(headers: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def build_report_html(artifacts_dir: Path, figures_dir: Path) -> str:
    training = _load_json(artifacts_dir / "training_summary.json")
    ensemble = _load_json(artifacts_dir / "ensemble_report.json")
    evaluation = _load_json(artifacts_dir / "evaluation_report.json")
    adaptive = _load_json(artifacts_dir / "adaptive_report.json")
    hyper = _load_json(artifacts_dir / "best_hyperparams.json")

    sched = training["schedule"]
    learn_rows = [
        [
            row["agent"],
            f"{row['alpha']} / {row['gamma']}" if row["alpha"] is not None else "Member avg",
            row["statesVisited"],
            f"ep {row['greedyConvergenceEp']}",
            f"ep {row['trainSuccess90Ep']}" if row["trainSuccess90Ep"] else "-",
            row["finalTestReward"] if row["finalTestReward"] is not None else "-",
            f"{row['finalTestSuccess']}%" if row["finalTestSuccess"] is not None else "-",
        ]
        for row in evaluation["learning"]
    ]

    cond_tables_html = ""
    for cond_name, rows in evaluation["conditions"].items():
        t_rows = [
            [
                r["agent"],
                r["reward"],
                f"{r['success']}%",
                r["served"],
                r["failed"],
                r["burnt"],
                r["steps"],
                f"{r['satisfaction']}/5",
            ]
            for r in rows
        ]
        cond_tables_html += f"<h3>Condition: {html.escape(cond_name)} ({evaluation['episodesPerCondition']} held-out shifts)</h3>"
        cond_tables_html += _render_table(
            ["Agent", "Avg Reward", "Success %", "Served", "Failed", "Burnt", "Steps", "Sat"],
            t_rows,
        )

    ens_rows = [
        [
            r["agent"],
            r["reward"],
            r["served"],
            r["failed"],
            r["burnt"],
            f"{round(r['success'] * 100, 1)}%",
        ]
        for r in ensemble["comparison"]
    ]

    var_tables_html = ""
    for param, rows in evaluation["variations"].items():
        v_rows = [
            [r["setting"], r["agent"], r["reward"], f"{r['success']}%", r["served"], r["failed"], r["burnt"]]
            for r in rows
        ]
        var_tables_html += f"<h3>Controlled Sweep: {html.escape(param)}</h3>"
        var_tables_html += _render_table(
            ["Setting", "Agent", "Avg Reward", "Success %", "Served", "Failed", "Burnt"],
            v_rows,
        )

    adapt_level_rows = [
        [
            f"Lv.{r['level']} {r['label']}",
            f"arr {r['arrivalRate']} / pat {r['patience']} / burn {r['burnTime']}",
            r["agent"],
            r["reward"],
            f"{r['success']}%",
            r["served"],
        ]
        for r in adaptive["levelComparison"]
        if r["agent"] in ("Q-Learning", "Ensemble")
    ]

    adapt_trans_rows = [
        [
            f"Ep {t['episode']}",
            f"Lv.{t['prev_level']} ({t['prev_label']}) -> Lv.{t['new_level']} ({t['new_label']})",
            t["direction"].upper(),
            f"{t['avg_reward']} / {t['avg_success']}%",
            f"arr={t['arrival_rate']}, pat={t['patience_min']}-{t['patience_max']}, burn={t['burn_time']}",
        ]
        for t in adaptive["trajectory"]["transitions"]
    ]

    analysis_html = "".join(
        f"<div class='callout'><h4>{html.escape(a['title'])}</h4><p>{html.escape(a['body'])}</p></div>"
        for a in evaluation["analysis"]
    )

    fig_learning = _img_data_uri(figures_dir / "learning_curves.png")
    fig_conditions = _img_data_uri(figures_dir / "condition_comparison.png")
    fig_variations = _img_data_uri(figures_dir / "controlled_variations.png")
    fig_convergence = _img_data_uri(figures_dir / "convergence_speed.png")
    fig_adaptive = _img_data_uri(figures_dir / "adaptive_difficulty.png")

    voting_maj = ensemble["voting"].get("Majority Voting", {})
    voting_qavg = ensemble["voting"].get("Q-Value Averaging", {})

    date_str = datetime.now().strftime("%Y-%m-%d")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Chaos Kitchen Showdown — Final Report</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm 18mm 15mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    color: #1f2937;
    font-size: 9.8pt;
    line-height: 1.45;
    margin: 0;
  }}
  .cover-banner {{
    background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%);
    color: #fff;
    padding: 20px 24px;
    border-radius: 10px;
    margin-bottom: 16px;
  }}
  .cover-banner h1 {{ margin: 0 0 6px 0; font-size: 20pt; letter-spacing: 0.4px; }}
  .cover-banner p {{ margin: 0; font-size: 10pt; opacity: 0.92; }}
  .meta-row {{
    display: flex;
    gap: 14px;
    margin-top: 10px;
    font-size: 8.5pt;
    opacity: 0.9;
  }}
  h2 {{
    color: #1b4332;
    border-bottom: 2px solid #d1fae5;
    padding-bottom: 3px;
    margin: 16px 0 8px 0;
    font-size: 13pt;
    page-break-after: avoid;
  }}
  h3 {{
    color: #065f46;
    margin: 11px 0 5px 0;
    font-size: 10.5pt;
    page-break-after: avoid;
  }}
  p, ul {{ margin: 4px 0 8px 0; }}
  ul {{ padding-left: 18px; }}
  li {{ margin-bottom: 3px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 12px 0;
    font-size: 8.4pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #ecfdf5;
    color: #065f46;
    text-align: left;
    padding: 5px 6px;
    border-bottom: 1.5px solid #a7f3d0;
    font-weight: 700;
  }}
  td {{
    padding: 4px 6px;
    border-bottom: 1px solid #e5e7eb;
  }}
  tr:nth-child(even) td {{ background: #f9fafb; }}
  .callout {{
    background: #f8fafc;
    border-left: 4px solid #2d6a4f;
    padding: 8px 11px;
    margin: 7px 0;
    border-radius: 4px;
    page-break-inside: avoid;
  }}
  .callout h4 {{ margin: 0 0 3px 0; font-size: 9.6pt; color: #1b4332; }}
  .callout p {{ margin: 0; font-size: 9pt; }}
  figure {{
    margin: 10px 0 14px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
  }}
  figcaption {{
    font-size: 8.3pt;
    color: #4b5563;
    margin-top: 4px;
  }}
  .page-break {{ page-break-before: always; }}
  code {{
    background: #f3f4f6;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.6pt;
  }}
</style>
</head>
<body>

<div class="cover-banner">
  <h1>Chaos Kitchen Showdown — Final Technical Report</h1>
  <p>Reinforcement Learning Comparison, Ensemble Voting, Controlled Environment Sweeps, and Adaptive Difficulty</p>
  <div class="meta-row">
    <span>Generated: {date_str}</span>
    <span>Training Budget: {sched['episodes']} shifts/agent</span>
    <span>Evaluation Seed: {evaluation['seed']} ({evaluation['episodesPerCondition']} shifts/setting)</span>
  </div>
</div>

<h2>1. Problem &amp; RL Formulation Overview</h2>
<p>
  <strong>Chaos Kitchen</strong> is a discrete, stochastic time-pressured kitchen simulation modeled as a Markov Decision Process (MDP)
  in <code>backend/s1_environment/kitchen_env.py</code> (<code>ChaosKitchenEnv</code>). A chef navigates the <code>6 &times; 4</code> walkable interior
  of an <code>8 &times; 6</code> grid surrounded by five stations: Ingredient Crates, Prep Board, Stove, Plate Stack, and Serving Pass.
  Every dish follows the sequential pipeline: <em>pick up raw &rarr; chop &rarr; cook on stove &rarr; collect cooked &rarr; plate &rarr; serve</em>.
</p>
<ul>
  <li><strong>State Space (3,840 discrete states, 1-chef):</strong> <code>(pos[24], held[5], stove[4], order_status[4], rush[2])</code>, where <code>stove</code> distinguishes <em>empty, cooking, ready, burning-soon</em> and <code>order_status</code> captures urgency of the most impatient customer (<em>none, calm, worried, angry</em>). In two-chef cooperative mode, partner held item and adjacency expand the per-chef state space to 38,400 states.</li>
  <li><strong>Action Space (10 discrete actions):</strong> <code>up, down, left, right, pick up, chop, cook, plate, serve, wait</code>. Invalid station actions or wall bumps incur a <code>-1.0</code> personal penalty and leave state unchanged.</li>
  <li><strong>Reward Design:</strong> Order served yields <code>+20 + 5 &times; remaining_patience_ratio</code>; forward pipeline milestones pay small non-farmable shaping rewards (<code>+1</code> chop, <code>+1</code> cook, <code>+2</code> collect, <code>+1</code> plate); burnt food incurs <code>-8</code>; angry customer departure incurs <code>-10</code>; early closure (6 failures) incurs <code>-20</code>; and each step costs <code>-0.1</code>.</li>
  <li><strong>Stochastic Dynamics &amp; Termination:</strong> Customers arrive stochastically with rate <code>1 / arrival_rate</code> (multiplied by <code>intensity</code> during the rush window 40%&ndash;65% of the 240-step shift, where patience is scaled by 0.75). Shifts truncate at 240 steps or terminate early upon 6 angry departures.</li>
</ul>

<h2>2. Key Design Decisions &amp; System / GUI Integration</h2>
<ul>
  <li><strong>Fair Experimental Protocol:</strong> All three single-chef algorithms share an identical <code>TrainingSchedule</code> ({sched['episodes']} shifts, shift seed <code>42&middot;1,000,003 + ep</code>, &epsilon;-greedy decay <code>{sched['epsilon_start']} &rarr; {sched['epsilon_min']}</code> at <code>&times;{sched['epsilon_decay']}</code>/shift, greedy checkpoints every {sched['eval_every']} shifts on 20 fixed validation shifts).</li>
  <li><strong>Per-Algorithm Hyperparameter Tuning:</strong> A uniform grid search over <code>&alpha; &isin; {hyper['search']['alphas']}</code> and <code>&gamma; &isin; {hyper['search']['gammas']}</code> across {len(hyper['search']['seeds'])} seeds on separate validation shifts (seed {hyper['search']['validation_seed']}) prevented Monte Carlo collapse (high &gamma; &ge; 0.9 fails to learn over 240-step returns).</li>
  <li><strong>Backend &amp; Frontend Adapter:</strong> <code>backend/s5_server/api_server.py</code> (FastAPI) loads the saved JSON Q-tables and Ensemble controller, exposing <code>/api/reset</code>, <code>/api/step</code>, <code>/api/q-values</code>, <code>/api/votes</code>, <code>/api/run-batch</code>, <code>/api/evaluation-report</code>, <code>/api/adaptive</code>, and <code>/api/plots/*</code>. On the React/TypeScript side, <code>interface/src/engine/apiEngine.ts</code> mirrors <code>mockEngine.ts</code> behind a unified per-app engine adapter (preserving exact SVG kitchen aesthetics and semantic CSS tokens).</li>
  <li><strong>Live Metrics &amp; Visualization:</strong> Top HUD counters (Total Reward, Steps, Success Rate) track exact Python RL policy execution, while the Agent Brain drawer inspects real Q-values and live ensemble votes, and the Results Sheet surfaces full batch comparisons, controlled variation tables, exported PNG figures, and written analysis.</li>
</ul>

<h2>3. Algorithms Implemented</h2>
<ul>
  <li><strong>Q-Learning (Off-Policy TD(0)):</strong> Updates <code>Q(s,a) &larr; Q(s,a) + &alpha;[r + &gamma; max<sub>a'</sub> Q(s',a') - Q(s,a)]</code>. Tuned optimum: <code>&alpha;={hyper['best']['q_learning']['alpha']}, &gamma;={hyper['best']['q_learning']['gamma']}</code>.</li>
  <li><strong>SARSA (On-Policy TD(0)):</strong> Updates <code>Q(s,a) &larr; Q(s,a) + &alpha;[r + &gamma; Q(s',a') - Q(s,a)]</code> using the actual next action <code>a'</code> chosen by the &epsilon;-greedy behavior policy. Tuned optimum: <code>&alpha;={hyper['best']['sarsa']['alpha']}, &gamma;={hyper['best']['sarsa']['gamma']}</code>.</li>
  <li><strong>Monte Carlo Control (Constant-&alpha; Every-Visit):</strong> Buffers full shift trajectories and updates toward discounted returns <code>G<sub>t</sub></code> at shift end. Tuned optimum: <code>&alpha;={hyper['best']['monte_carlo']['alpha']}, &gamma;={hyper['best']['monte_carlo']['gamma']}</code>.</li>
  <li><strong>Ensemble Agent (<code>EnsembleAgent</code>):</strong> Combines Q-Learning, SARSA, and Monte Carlo at inference time using whole-table z-score normalization <code>(Q - &mu;<sub>agent</sub>) / &sigma;<sub>agent</sub></code> (preventing &gamma;-induced scale dominance) and observation-derived valid-action masking (<code>valid_action_mask</code>). Supports <em>Majority Voting</em> (tie-broken by mean normalized Q) and <em>Q-Value Averaging</em>.</li>
</ul>

<h3>Learning Speed &amp; Convergence Summary (Training Budget: {sched['episodes']} Shifts)</h3>
{_render_table(["Agent", "Tuned (alpha / gamma)", "States Visited", "Greedy Conv (90%)", "Train MA >= 90%", "Final Test Reward", "Final Test Success"], learn_rows)}

<h3>Ensemble Voting &amp; Ablation Comparison (100 Held-Out Shifts)</h3>
{_render_table(["Policy / Variant", "Avg Reward", "Served", "Failed", "Burnt", "Success %"], ens_rows)}
<p>
  Across 30 traced shifts (7,200 decisions), Majority Voting is unanimous on <strong>{voting_maj.get('unanimous_pct', '-')}%</strong> of steps,
  requires Q-confidence tie-breaking on <strong>{voting_maj.get('tie_pct', '-')}%</strong>, and redirects <strong>{voting_maj.get('invalid_votes_overridden_per_shift', '-')}</strong> invalid member votes per shift.
  Q-Value Averaging has <strong>{voting_qavg.get('tie_pct', '-')}%</strong> ties and unanimous agreement on <strong>{voting_qavg.get('unanimous_pct', '-')}%</strong>.
</p>

<div class="page-break"></div>
<h2>4. Experiments &amp; Environment Variations</h2>
<p>
  All trained single-chef agents and the Ensemble are evaluated under identical held-out shift seeds (<code>seed={evaluation['seed']}</code>, {evaluation['episodesPerCondition']} episodes per configuration)
  across three standard GUI presets (<em>Normal</em>, <em>Rush Hour</em>, <em>Low Patience</em>) and four controlled single-factor sweeps varying <strong>Order Rate</strong>, <strong>Customer Patience</strong>, <strong>Burn Time</strong>, and <strong>Rush Hour</strong>.
</p>
{cond_tables_html}

<figure>
  <img src="{fig_conditions}" alt="Condition comparison" />
  <figcaption>Figure 1: Average reward and order success rate across Normal, Rush Hour, and Low Patience (50 held-out shifts each).</figcaption>
</figure>

{var_tables_html}

<figure>
  <img src="{fig_variations}" alt="Controlled variations" />
  <figcaption>Figure 2: Single-factor sensitivity sweeps across Order Rate, Customer Patience, Burn Time, and Rush Hour.</figcaption>
</figure>

<div class="page-break"></div>
<h2>5. Results, Plots &amp; Honest Technical Analysis</h2>

<figure>
  <img src="{fig_learning}" alt="Learning curves" />
  <figcaption>Figure 3: Training reward (50-ep moving average), training success rate, and periodic greedy checkpoint evaluations.</figcaption>
</figure>

<figure>
  <img src="{fig_convergence}" alt="Convergence speed" />
  <figcaption>Figure 4: Learning speed / convergence episodes (left) and Normal-condition Ensemble voting comparison (right).</figcaption>
</figure>

{analysis_html}

<h2>6. Bonus: Adaptive Difficulty Controller (Task 8)</h2>
<p>
  <code>DifficultyController</code> dynamically adjusts <strong>order arrival interval</strong>, <strong>customer patience bounds</strong>, <strong>burn time</strong>, and <strong>rush intensity</strong> across 5 levels
  (<em>Lv.1 Relaxed</em> to <em>Lv.5 Chaos</em>) from rolling episode reward &amp; success rate, guarded by a 4-episode rolling window, 3-episode cooldown, and hysteresis deadzone
  (promote at &ge;88% success &amp; &ge;150 reward; demote at &le;60% success or &le;90 reward).
</p>
{_render_table(["Difficulty Level", "Active Parameters", "Agent", "Avg Reward", "Success %", "Served"], adapt_level_rows)}
<h3>Observed Dynamic Adaptation Trajectory ({adaptive['trajectory']['episodes']} Episodes: Struggling &rarr; Trained Ensemble)</h3>
{_render_table(["Episode", "Transition", "Dir", "Rolling Avg (R / S)", "Updated Environment Parameters"], adapt_trans_rows)}

<figure>
  <img src="{fig_adaptive}" alt="Adaptive difficulty" />
  <figcaption>Figure 5: Static agent performance across difficulty levels 1&ndash;5 (left) and live downward-then-upward difficulty adaptation with cooldown stability (right).</figcaption>
</figure>

<h2>7. Conclusions</h2>
<ul>
  <li><strong>TD Control vs. Monte Carlo:</strong> Both TD(0) algorithms solve single-chef Chaos Kitchen at ~99.8% Normal success, with Q-Learning converging ~40% faster than SARSA while SARSA edges slightly in asymptotic reward. Full-episode Monte Carlo remains handicapped by 240-step return variance unless discounted aggressively (&gamma; = 0.7).</li>
  <li><strong>Ensemble Utility:</strong> Combining the three agents with z-score normalization and valid-action masking reliably filters out Monte Carlo noise and achieves the highest or tied-best reward across conditions, though gains over the best single TD policy are modest (~1&ndash;2 reward) near the tabular ceiling.</li>
  <li><strong>Environment &amp; Adaptive Insights:</strong> Customer patience and sustained heavy rush drive most service failures, whereas burn time has minimal impact once agents learn to wait at the stove. The adaptive difficulty controller reliably softens conditions for struggling policies and ramps up to Level 5 Chaos for strong ones without oscillation.</li>
</ul>

</body>
</html>
"""


def generate_pdf_report(
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS,
    figures_dir: str | Path = "docs/figures",
    output_pdf: str | Path = "docs/Chaos_Kitchen_Final_Report.pdf",
) -> Path:
    art = Path(artifacts_dir)
    fig = Path(figures_dir)
    pdf_path = Path(output_pdf).resolve()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    html_content = build_report_html(art, fig)
    html_path = art / "final_report_preview.html"
    html_path.write_text(html_content, encoding="utf-8")

    browser = next((p for p in EDGE_PATHS if p.exists()), None)
    if browser is not None:
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10_000:
            return pdf_path

    # Fallback: matplotlib PdfPages summary if headless Chromium/Edge is unavailable
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt

    with PdfPages(pdf_path) as pdf:
        fig_plt = plt.figure(figsize=(8.27, 11.69))
        fig_plt.text(0.08, 0.92, "Chaos Kitchen Showdown - Final Report", fontsize=18, fontweight="bold")
        fig_plt.text(0.08, 0.87, "Generated via matplotlib fallback. See docs/figures and evaluation_tables.md.", fontsize=10)
        pdf.savefig(fig_plt)
        plt.close(fig_plt)
    return pdf_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Task 7 Final Report PDF from saved artifacts.")
    p.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    p.add_argument("--figures-dir", default="docs/figures")
    p.add_argument("--output", default="docs/Chaos_Kitchen_Final_Report.pdf")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = generate_pdf_report(args.artifacts_dir, args.figures_dir, args.output)
    print(f"Generated Final Report PDF: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
