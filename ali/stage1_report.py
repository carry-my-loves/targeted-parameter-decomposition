"""Build the self-contained interactive HTML report for Stage 1 (ali/stage1_report.html).

Reads:
  - ali/stage1_budget/budget_results.json (if present)
  - ali/stage1_sweep/results.jsonl
  - ali/stage1_sweep/stability.json (if present)

Writes:
  - ali/stage1_report.html (pure inline HTML/CSS/SVG/JS, zero CDN dependencies)
"""

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
BUDGET_PATH = HERE / "stage1_budget" / "budget_results.json"
SWEEP_DIR = HERE / "stage1_sweep"
RESULTS_PATH = SWEEP_DIR / "results.jsonl"
STABILITY_PATH = SWEEP_DIR / "stability.json"
REPORT_PATH = HERE / "stage1_report.html"


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    assert n > 0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(var)


def _load_results() -> list[dict[str, Any]]:
    if not RESULTS_PATH.exists():
        return []
    rows = []
    for line in RESULTS_PATH.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _load_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _aggregate_by_target(
    rows: list[dict[str, Any]],
    stability_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = ",".join(str(x) for x in row["target_indices"])
        grouped[key].append(row)

    summary = []
    for key, grp in grouped.items():
        grp.sort(key=lambda r: r["seed"])
        targets = grp[0]["target_indices"]
        k = len(targets)
        suff_vals = [r["target_var_explained_static"] for r in grp]
        worst_vals = [r["worst_target_feature_var_explained"] for r in grp]
        nt_l0_vals = [r["mlp_in_mean_l0_nontarget"] for r in grp]
        ood_vals = [r["nontarget_var_explained_static"] for r in grp]
        alive_vals = [float(r["total_alive_components"]) for r in grp]
        spec_vals = [float(r["total_specific_components"]) for r in grp]
        shared_vals = [float(r["total_shared_components"]) for r in grp]
        fp_vals = [r["total_param_footprint_frac"] * 100.0 for r in grp]
        wall_vals = [r.get("wall_s", 0.0) for r in grp]

        n_suff_pass = sum(1 for r in grp if r["sufficiency_pass"])
        n_min_pass = sum(1 for r in grp if r["minimality_pass"])
        n_both_pass = sum(1 for r in grp if r["sufficiency_pass"] and r["minimality_pass"])

        stab = stability_map.get(key)
        summary.append(
            {
                "key": key,
                "target_indices": targets,
                "n_targets": k,
                "n_seeds": len(grp),
                "suff_mean": _mean_std(suff_vals)[0],
                "suff_std": _mean_std(suff_vals)[1],
                "worst_mean": _mean_std(worst_vals)[0],
                "nt_l0_mean": _mean_std(nt_l0_vals)[0],
                "ood_mean": _mean_std(ood_vals)[0],
                "alive_mean": _mean_std(alive_vals)[0],
                "alive_std": _mean_std(alive_vals)[1],
                "spec_mean": _mean_std(spec_vals)[0],
                "shared_mean": _mean_std(shared_vals)[0],
                "fp_mean": _mean_std(fp_vals)[0],
                "fp_std": _mean_std(fp_vals)[1],
                "wall_mean": _mean_std(wall_vals)[0],
                "n_suff_pass": n_suff_pass,
                "n_min_pass": n_min_pass,
                "n_both_pass": n_both_pass,
                "stab_in": (
                    stab.get("mlp_in_feat_cos", stab["mlp_in_mean_cos"]) if stab else None
                ),
                "stab_out": (
                    stab.get("mlp_out_feat_cos", stab["mlp_out_mean_cos"]) if stab else None
                ),
                "stab_raw_in": stab["mlp_in_mean_cos"] if stab else None,
                "stab_all": (
                    stab.get("overall_feat_cos", stab["overall_mean_cos"]) if stab else None
                ),
                "runs": grp,
            }
        )
    summary.sort(key=lambda d: (d["n_targets"], d["target_indices"]))
    return summary


def build_report() -> Path:
    rows = _load_results()
    budget = _load_json_if_exists(BUDGET_PATH) or []
    stability_map = _load_json_if_exists(STABILITY_PATH) or {}
    targets_summary = _aggregate_by_target(rows, stability_map)

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_runs": len(rows),
        "n_targets": len(targets_summary),
        "budget": budget,
        "targets": targets_summary,
        "runs": rows,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Footprints — Stage 1 Results (resid_mlp2)</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{
    max-width: 1260px;
    margin: 0 auto;
    padding: 2rem 1.5rem 4rem;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 1.25rem;
    margin-bottom: 1.75rem;
  }}
  h1 {{
    margin: 0;
    font-size: 1.8rem;
    color: #f8fafc;
    letter-spacing: -0.02em;
  }}
  .subtitle {{
    color: var(--muted);
    margin: 0.35rem 0 0;
    font-size: 0.95rem;
  }}
  .recipe-pill {{
    background: #0f172a;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.5rem 0.85rem;
    font-size: 0.82rem;
    color: var(--accent);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 1rem;
    margin-bottom: 2rem;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
  }}
  .kpi-label {{
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }}
  .kpi-val {{
    font-size: 1.7rem;
    font-weight: 700;
    margin-top: 0.25rem;
    color: #f8fafc;
  }}
  .kpi-sub {{
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 0.15rem;
  }}
  .charts-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
    gap: 1.25rem;
    margin-bottom: 2rem;
  }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1.5rem;
  }}
  .panel h2 {{
    margin: 0 0 0.25rem;
    font-size: 1.15rem;
    color: #f8fafc;
  }}
  .panel p.desc {{
    margin: 0 0 1rem;
    font-size: 0.88rem;
    color: var(--muted);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 1rem;
    align-items: center;
  }}
  .btn {{
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.35rem 0.75rem;
    font-size: 0.85rem;
    cursor: pointer;
  }}
  .btn.active {{
    background: #0284c7;
    border-color: #38bdf8;
    color: #fff;
  }}
  .table-wrap {{
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.87rem;
  }}
  th, td {{
    padding: 0.6rem 0.75rem;
    border-bottom: 1px solid #1e293b;
    text-align: left;
    white-space: nowrap;
  }}
  th {{
    color: var(--muted);
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    cursor: pointer;
    user-select: none;
  }}
  tr:hover {{ background: rgba(56, 189, 248, 0.06); }}
  .badge {{
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
  }}
  .pass {{ background: rgba(52, 211, 153, 0.16); color: var(--green); }}
  .warn {{ background: rgba(251, 191, 36, 0.16); color: var(--amber); }}
  .fail {{ background: rgba(248, 113, 113, 0.16); color: var(--red); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  svg text {{ font-family: system-ui, -apple-system, sans-serif; }}
  .legend {{
    display: flex;
    gap: 1.1rem;
    font-size: 0.82rem;
    color: var(--muted);
    margin-top: 0.5rem;
    flex-wrap: wrap;
  }}
  .swatch {{
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 3px;
    margin-right: 0.35rem;
    vertical-align: -1px;
  }}
  footer {{
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 2rem;
    text-align: center;
  }}
</style>
</head>
<body>
<nav style="background:#111827;border-bottom:1px solid #1f2937;padding:10px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;font-size:0.84rem">
  <a href="overview.html" style="color:#38bdf8;text-decoration:none;font-weight:600">← Plain-English Overview</a>
  <a href="index.html" style="color:#e2e8f0;text-decoration:none;font-weight:500">Full Technical Note</a>
  <a href="stage1_report.html" style="color:#34d399;text-decoration:none;font-weight:600">Exp 1 Detail</a>
  <a href="stage2_report.html" style="color:#94a3b8;text-decoration:none">Exp 2 Detail</a>
  <a href="stage3_report.html" style="color:#94a3b8;text-decoration:none">Exp 3 Detail</a>
  <a href="writeup.md" style="color:#94a3b8;text-decoration:none;margin-left:auto">writeup.md</a>
</nav>
<div class="wrap">
  <header>
    <div>
      <h1>Footprints — Stage 1: Automatic Per-Target tPD</h1>
      <p class="subtitle">2-layer ResidualMLP (100 features, d_embed=1000, d_mlp=25×2) &middot; Fixed recipe, zero per-target tuning, 3 seeds per target</p>
    </div>
    <div class="recipe-pill">
      steps=1500 &middot; batch=512 &middot; C=20 &middot; lr=1e-3 &middot; impmin=3e-5 (p=1) &middot; fp32
    </div>
  </header>

  <div class="kpi-grid" id="kpis"></div>

  <div class="charts-grid">
    <div class="panel">
      <h2>Footprint Scaling by Target Set Size (|T| = 1 &rarr; 4)</h2>
      <p class="desc">Mean alive rank-1 components split into target-specific vs. shared machinery, plus parameter footprint % vs. theoretical minimum (4.1% &times; |T|).</p>
      <div id="chart-footprint"></div>
      <div class="legend">
        <span><span class="swatch" style="background:#38bdf8"></span>Specific components (mlp_in)</span>
        <span><span class="swatch" style="background:#a78bfa"></span>Shared components (mlp_out / polysemantic)</span>
        <span><span class="swatch" style="background:#34d399"></span>Theoretical min (4 &times; |T|)</span>
      </div>
    </div>

    <div class="panel">
      <h2>Sufficiency vs. Out-of-Domain Failure (Static Extracted Submodel, &delta;=0)</h2>
      <p class="desc">Every run evaluated as a standalone static submodel (no runtime CI gate). Ideal corner: top-left (high target recovery, ~0% nontarget recovery).</p>
      <div id="chart-scatter"></div>
      <div class="legend">
        <span><span class="swatch" style="background:#38bdf8"></span>|T|=1 (single)</span>
        <span><span class="swatch" style="background:#34d399"></span>|T|=2 (pair)</span>
        <span><span class="swatch" style="background:#fbbf24"></span>|T|=3 (triple)</span>
        <span><span class="swatch" style="background:#f472b6"></span>|T|=4 (quad)</span>
      </div>
    </div>
  </div>

  <div class="panel">
    <h2>Stage 1 Per-Target Sweep Results</h2>
    <p class="desc">Aggregated across seeds (mean &plusmn; std). Pass criteria locked before sweep: Sufficiency &ge; 95% (worst feature &ge; 90%), Minimality nontarget mlp_in L0 &le; 0.05 and alive &le; 2|T| per layer.</p>
    <div class="controls" id="filter-controls">
      <button class="btn active" data-k="all">All</button>
      <button class="btn" data-k="1">Singles (|T|=1)</button>
      <button class="btn" data-k="2">Pairs (|T|=2)</button>
      <button class="btn" data-k="3">Triples (|T|=3)</button>
      <button class="btn" data-k="4">Quads (|T|=4)</button>
    </div>
    <div class="table-wrap">
      <table id="results-table">
        <thead>
          <tr>
            <th>Targets</th>
            <th>|T|</th>
            <th>Seeds</th>
            <th>Pass</th>
            <th>Static Suff (%)</th>
            <th>Worst Feat (%)</th>
            <th>OOD VarExp (%)</th>
            <th>NT mlp_in L0</th>
            <th>Alive (Spec / Shared)</th>
            <th>Param Footprint</th>
            <th>Seed Stability (cos)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="panel" id="budget-panel">
    <h2>Stage 1 Speed Budget (Calibration on [5, 15, 25, 35])</h2>
    <p class="desc">Timed on CPU (fp32, single process) before locking the Stage 1 recipe.</p>
    <div class="table-wrap">
      <table id="budget-table">
        <thead>
          <tr>
            <th>Variant</th>
            <th>Wall Time</th>
            <th>Static Suff</th>
            <th>Worst Feat</th>
            <th>NT mlp_in L0</th>
            <th>OOD VarExp</th>
            <th>Alive (Spec / Shared)</th>
            <th>Param Footprint</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <footer id="footer"></footer>
</div>

<script>
const DATA = {json.dumps(payload)};

function fmtPct(v, d=2) {{ return (v * 100).toFixed(d) + '%'; }}
function fmtNum(v, d=2) {{ return v.toFixed(d); }}

function renderKPIs() {{
  const runs = DATA.runs;
  const targets = DATA.targets;
  const el = document.getElementById('kpis');
  if (!runs.length) {{
    el.innerHTML = '<div class="kpi"><div class="kpi-label">Status</div><div class="kpi-val">Running...</div><div class="kpi-sub">Waiting for first sweep run</div></div>';
    return;
  }}
  const bothPass = runs.filter(r => r.sufficiency_pass && r.minimality_pass).length;
  const suffMean = runs.reduce((a, r) => a + r.target_var_explained_static, 0) / runs.length;
  const oodMean = runs.reduce((a, r) => a + r.nontarget_var_explained_static, 0) / runs.length;
  const stabTargets = targets.filter(t => t.stab_in !== null);
  const stabMean = stabTargets.length
    ? stabTargets.reduce((a, t) => a + t.stab_in, 0) / stabTargets.length
    : null;
  const singleTargets = targets.filter(t => t.n_targets === 1);
  const singleFp = singleTargets.length
    ? singleTargets.reduce((a, t) => a + t.fp_mean, 0) / singleTargets.length
    : null;

  const cards = [
    ['Overall Pass Rate', `${{bothPass}} / ${{runs.length}}`, `${{(100*bothPass/runs.length).toFixed(1)}}% pass both suff & min`],
    ['Targets Completed', `${{targets.length}}`, `${{runs.length}} total seeded runs`],
    ['Mean Static Sufficiency', fmtPct(suffMean, 2), 'Standalone submodel (delta=0)'],
    ['Mean Out-of-Domain', fmtPct(oodMean, 2), 'Static submodel on untargeted features'],
    ['Cross-Seed Stability', stabMean !== null ? stabMean.toFixed(4) : '—', 'Mean mlp_in cosine across seeds'],
    ['Single-Feature Footprint', singleFp !== null ? singleFp.toFixed(2) + '%' : '—', 'Theoretical min = 4.10%'],
  ];
  el.innerHTML = cards.map(([label, val, sub]) => `
    <div class="kpi">
      <div class="kpi-label">${{label}}</div>
      <div class="kpi-val">${{val}}</div>
      <div class="kpi-sub">${{sub}}</div>
    </div>
  `).join('');
}}

function renderFootprintChart() {{
  const el = document.getElementById('chart-footprint');
  const groups = [1, 2, 3, 4].map(k => {{
    const ts = DATA.targets.filter(t => t.n_targets === k);
    if (!ts.length) return null;
    const spec = ts.reduce((a, t) => a + t.spec_mean, 0) / ts.length;
    const shared = ts.reduce((a, t) => a + t.shared_mean, 0) / ts.length;
    const fp = ts.reduce((a, t) => a + t.fp_mean, 0) / ts.length;
    return {{ k, spec, shared, total: spec + shared, fp, n: ts.length }};
  }}).filter(Boolean);

  if (!groups.length) {{
    el.innerHTML = '<p style="color:#94a3b8">No sweep runs completed yet.</p>';
    return;
  }}
  const W = 500, H = 260, padL = 46, padR = 20, padT = 22, padB = 38;
  const maxY = Math.max(20, ...groups.map(g => g.total + 2));
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const yScale = v => padT + plotH * (1 - v / maxY);
  const slotW = plotW / groups.length;
  const barW = Math.min(54, slotW * 0.48);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" style="max-height:270px">`;
  for (let tick = 0; tick <= maxY; tick += 5) {{
    const y = yScale(tick);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#1e293b" stroke-width="1"/>`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#94a3b8" font-size="11" text-anchor="end">${{tick}}</text>`;
  }}
  // Theoretical min dashed line (4 * k)
  const pts = groups.map((g, i) => `${{padL + (i + 0.5) * slotW}},${{yScale(4 * g.k)}}`).join(' ');
  svg += `<polyline points="${{pts}}" fill="none" stroke="#34d399" stroke-width="2" stroke-dasharray="5,4"/>`;

  groups.forEach((g, i) => {{
    const cx = padL + (i + 0.5) * slotW;
    const x = cx - barW / 2;
    const ySpec = yScale(g.spec);
    const hSpec = yScale(0) - ySpec;
    const yTot = yScale(g.total);
    const hShared = ySpec - yTot;
    svg += `<rect x="${{x}}" y="${{ySpec}}" width="${{barW}}" height="${{hSpec}}" fill="#38bdf8" rx="3"/>`;
    svg += `<rect x="${{x}}" y="${{yTot}}" width="${{barW}}" height="${{hShared}}" fill="#a78bfa" rx="3"/>`;
    svg += `<circle cx="${{cx}}" cy="${{yScale(4 * g.k)}}" r="3.5" fill="#34d399"/>`;
    svg += `<text x="${{cx}}" y="${{yTot - 6}}" fill="#f8fafc" font-size="11" font-weight="600" text-anchor="middle">${{g.total.toFixed(1)}} (${{g.fp.toFixed(1)}}%)</text>`;
    svg += `<text x="${{cx}}" y="${{H - 16}}" fill="#cbd5e1" font-size="12" text-anchor="middle">|T|=${{g.k}} (n=${{g.n}})</text>`;
  }});
  svg += `</svg>`;
  el.innerHTML = svg;
}}

function renderScatter() {{
  const el = document.getElementById('chart-scatter');
  const runs = DATA.runs;
  if (!runs.length) {{
    el.innerHTML = '<p style="color:#94a3b8">No sweep runs completed yet.</p>';
    return;
  }}
  const colors = {{ 1: '#38bdf8', 2: '#34d399', 3: '#fbbf24', 4: '#f472b6' }};
  const W = 500, H = 260, padL = 52, padR = 20, padT = 18, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xMin = -0.05, xMax = 0.25;
  const yMin = Math.min(0.85, ...runs.map(r => r.target_var_explained_static - 0.02));
  const yMax = 1.01;
  const xScale = v => padL + plotW * Math.max(0, Math.min(1, (v - xMin) / (xMax - xMin)));
  const yScale = v => padT + plotH * (1 - (v - yMin) / (yMax - yMin));

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" style="max-height:270px">`;
  // Pass threshold line at 95%
  const y95 = yScale(0.95);
  svg += `<line x1="${{padL}}" y1="${{y95}}" x2="${{W - padR}}" y2="${{y95}}" stroke="#34d399" stroke-width="1" stroke-dasharray="4,4"/>`;
  svg += `<text x="${{W - padR - 4}}" y="${{y95 - 5}}" fill="#34d399" font-size="10" text-anchor="end">95% sufficiency threshold</text>`;
  // Zero OOD vertical guide
  const x0 = xScale(0);
  svg += `<line x1="${{x0}}" y1="${{padT}}" x2="${{x0}}" y2="${{H - padB}}" stroke="#475569" stroke-width="1" stroke-dasharray="3,3"/>`;

  [0.85, 0.90, 0.95, 1.00].filter(t => t >= yMin).forEach(t => {{
    const y = yScale(t);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#1e293b" stroke-width="1"/>`;
    svg += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#94a3b8" font-size="11" text-anchor="end">${{(t*100).toFixed(0)}}%</text>`;
  }});
  [0, 0.05, 0.10, 0.15, 0.20].forEach(t => {{
    const x = xScale(t);
    svg += `<text x="${{x}}" y="${{H - 18}}" fill="#94a3b8" font-size="11" text-anchor="middle">${{(t*100).toFixed(0)}}%</text>`;
  }});
  svg += `<text x="${{padL + plotW/2}}" y="${{H - 3}}" fill="#94a3b8" font-size="11" text-anchor="middle">Out-of-Domain Var Explained (Static, &delta;=0)</text>`;

  runs.forEach(r => {{
    const k = r.target_indices.length;
    const cx = xScale(r.nontarget_var_explained_static);
    const cy = yScale(r.target_var_explained_static);
    const col = colors[k] || '#94a3b8';
    const title = `T=[${{r.target_indices.join(',')}}] seed=${{r.seed}} | suff=${{fmtPct(r.target_var_explained_static)}} | ood=${{fmtPct(r.nontarget_var_explained_static)}} | alive=${{r.total_alive_components}}`;
    svg += `<circle cx="${{cx}}" cy="${{cy}}" r="5" fill="${{col}}" fill-opacity="0.82" stroke="#0b1120" stroke-width="1"><title>${{title}}</title></circle>`;
  }});
  svg += `</svg>`;
  el.innerHTML = svg;
}}

let currentFilter = 'all';
function renderTable() {{
  const tbody = document.querySelector('#results-table tbody');
  const rows = DATA.targets.filter(t => currentFilter === 'all' || String(t.n_targets) === currentFilter);
  if (!rows.length) {{
    tbody.innerHTML = '<tr><td colspan="11" style="color:#94a3b8;text-align:center;padding:1.5rem">No matching runs yet.</td></tr>';
    return;
  }}
  tbody.innerHTML = rows.map(t => {{
    const passCls = t.n_both_pass === t.n_seeds ? 'pass' : (t.n_both_pass > 0 ? 'warn' : 'fail');
    const stabStr = t.stab_in !== null
      ? `${{t.stab_in.toFixed(4)}} <span style="color:#94a3b8">(out ${{t.stab_out.toFixed(3)}})</span>`
      : '—';
    return `<tr>
      <td class="mono">[${{t.target_indices.join(', ')}}]</td>
      <td>${{t.n_targets}}</td>
      <td>${{t.n_seeds}}</td>
      <td><span class="badge ${{passCls}}">${{t.n_both_pass}}/${{t.n_seeds}}</span></td>
      <td class="mono">${{(t.suff_mean*100).toFixed(2)}}% &plusmn; ${{(t.suff_std*100).toFixed(2)}}%</td>
      <td class="mono">${{(t.worst_mean*100).toFixed(2)}}%</td>
      <td class="mono">${{(t.ood_mean*100).toFixed(2)}}%</td>
      <td class="mono">${{t.nt_l0_mean.toFixed(4)}}</td>
      <td class="mono">${{t.alive_mean.toFixed(1)}} (${{t.spec_mean.toFixed(1)}} / ${{t.shared_mean.toFixed(1)}})</td>
      <td class="mono">${{t.fp_mean.toFixed(2)}}% &plusmn; ${{t.fp_std.toFixed(2)}}%</td>
      <td class="mono">${{stabStr}}</td>
    </tr>`;
  }}).join('');
}}

function renderBudget() {{
  const tbody = document.querySelector('#budget-table tbody');
  if (!DATA.budget.length) {{
    tbody.innerHTML = '<tr><td colspan="9" style="color:#94a3b8;text-align:center">Speed budget still running...</td></tr>';
    return;
  }}
  tbody.innerHTML = DATA.budget.map(b => {{
    const s = b.score;
    const ok = s.sufficiency_pass && s.minimality_pass;
    return `<tr>
      <td class="mono">${{b.variant}}</td>
      <td class="mono">${{(b.wall_s / 60).toFixed(1)}} min</td>
      <td class="mono">${{fmtPct(s.target_var_explained_static)}}</td>
      <td class="mono">${{fmtPct(s.worst_target_feature_var_explained)}}</td>
      <td class="mono">${{s.mlp_in_mean_l0_nontarget.toFixed(4)}}</td>
      <td class="mono">${{fmtPct(s.nontarget_var_explained_static)}}</td>
      <td class="mono">${{s.total_alive_components}} (${{s.total_specific_components}} / ${{s.total_shared_components}})</td>
      <td class="mono">${{fmtPct(s.total_param_footprint_frac)}}</td>
      <td><span class="badge ${{ok ? 'pass' : 'fail'}}">${{ok ? 'PASS' : 'FAIL'}}</span></td>
    </tr>`;
  }}).join('');
}}

document.querySelectorAll('#filter-controls .btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#filter-controls .btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentFilter = btn.dataset.k;
    renderTable();
  }});
}});

renderKPIs();
renderFootprintChart();
renderScatter();
renderTable();
renderBudget();
document.getElementById('footer').textContent = `Generated ${{DATA.generated_at}} — /home/research/tpd/ali/stage1_report.html`;
</script>
</body>
</html>
"""
    REPORT_PATH.write_text(html, encoding="utf-8")
    return REPORT_PATH


if __name__ == "__main__":
    out = build_report()
    print(f"Wrote interactive report to {out}")
