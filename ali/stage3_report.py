"""Stage 3 interactive HTML report: Completeness / Appendix E Redundancy + Bottleneck-Masking
Audit across all 15 numbers (1..15) x 3 seeds = 45 runs.
"""

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
STAGE3_SWEEP_DIR = HERE / "stage3_sweep"
STAGE3_REPORT_PATH = HERE / "stage3_report.html"


def build_stage3_report() -> Path:
    results_path = STAGE3_SWEEP_DIR / "results.jsonl"
    audit_path = STAGE3_SWEEP_DIR / "bottleneck_audit.json"
    rows = (
        [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
        if results_path.exists()
        else []
    )
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    audit_map = (
        {(int(a["target_token"]), int(a["seed"])): a for a in audit["runs"]}
        if audit and audit.get("runs")
        else {}
    )

    n_runs = len(rows)
    n_suff = sum(1 for r in rows if r["sufficiency_pass"])
    n_retained = sum(1 for r in rows if not r["unlearning_complete"])
    mean_ext_p = sum(r["extracted_target_prob"] for r in rows) / n_runs if n_runs else 0.0
    mean_ca_p = sum(r["catchall_target_prob"] for r in rows) / n_runs if n_runs else 0.0
    mean_ood_acc = sum(r["extracted_nontarget_acc"] for r in rows) / n_runs if n_runs else 0.0
    mean_fp = sum(r["total_param_footprint_frac"] for r in rows) / n_runs if n_runs else 0.0

    n_attn_ret = audit["n_attn_only_catchall_retained"] if audit else None
    n_masked = audit["n_bottleneck_masked"] if audit else None
    mean_attn_p = audit["mean_attn_only_catchall_prob"] if audit else None

    by_tok: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_tok[int(r["target_token"])].append(r)

    per_token = []
    for tok in range(1, 16):
        trows = sorted(by_tok.get(tok, []), key=lambda x: x["seed"])
        n_t = len(trows)
        attn_entries = [audit_map[(tok, int(r["seed"]))] for r in trows if (tok, int(r["seed"])) in audit_map]
        per_token.append(
            {
                "token": tok,
                "n_seeds": n_t,
                "suff_pass": sum(1 for r in trows if r["sufficiency_pass"]),
                "ext_prob": sum(r["extracted_target_prob"] for r in trows) / n_t if n_t else None,
                "ood_acc": sum(r["extracted_nontarget_acc"] for r in trows) / n_t if n_t else None,
                "ca_retained": sum(1 for r in trows if not r["unlearning_complete"]),
                "ca_prob": sum(r["catchall_target_prob"] for r in trows) / n_t if n_t else None,
                "attn_retained": sum(1 for a in attn_entries if a["attn_only_catchall_acc"] == 1.0)
                if attn_entries
                else None,
                "attn_prob": sum(a["attn_only_catchall_prob"] for a in attn_entries) / len(attn_entries)
                if attn_entries
                else None,
                "masked": sum(1 for a in attn_entries if a["bottleneck_masked"]) if attn_entries else None,
                "footprint": sum(r["total_param_footprint_frac"] for r in trows) / n_t if n_t else None,
                "seeds": [
                    {
                        "seed": r["seed"],
                        "layer": r["chosen_layer"],
                        "ext_p": r["extracted_target_prob"],
                        "ca_p": r["catchall_target_prob"],
                        "attn_p": audit_map[(tok, int(r["seed"]))]["attn_only_catchall_prob"]
                        if (tok, int(r["seed"])) in audit_map
                        else None,
                    }
                    for r in trows
                ],
            }
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    attn_kpi_val = f"{n_attn_ret} / {n_runs}" if n_attn_ret is not None else "—"
    attn_kpi_hint = (
        f"Mean P = {mean_attn_p*100:.1f}% · {n_masked}/{n_runs} bottleneck-masked false positives"
        if mean_attn_p is not None
        else "Run ali/stage3_bottleneck_audit.py"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Experiment 3 — Completeness &amp; Bottleneck-Masking Audit</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1f2937;
    --text: #e2e8f0; --muted: #94a3b8;
    --accent: #38bdf8; --green: #34d399; --rose: #fb7185; --purple: #a78bfa; --red: #f87171;
  }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; line-height: 1.5; }}
  nav {{ background: #111827; border-bottom: 1px solid var(--border); padding: 10px 24px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; font-size: 0.84rem; }}
  nav a {{ text-decoration: none; color: var(--muted); }}
  nav a:hover {{ color: var(--accent); }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 1.7rem; color: #f8fafc; }}
  .sub {{ color: var(--muted); margin: 0 0 22px; font-size: 0.94rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .kpi .label {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 1.6rem; font-weight: 700; margin-top: 4px; }}
  .kpi .hint {{ color: var(--muted); font-size: 0.79rem; margin-top: 4px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 12px; font-size: 1.08rem; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; margin-right: 4px; }}
  .layer0 {{ background: rgba(56,189,248,0.2); color: #38bdf8; }}
  .layer1 {{ background: rgba(167,139,250,0.2); color: #a78bfa; }}
  .both {{ background: rgba(148,163,184,0.2); color: #cbd5e1; }}
  .neither {{ background: rgba(248,113,113,0.2); color: #f87171; }}
  .masked-badge {{ background: rgba(251,113,133,0.2); color: var(--rose); padding: 2px 7px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }}
  canvas {{ max-width: 100%; display: block; }}
</style>
</head>
<body>
<nav>
  <a href="overview.html" style="color:#38bdf8;font-weight:600">← Plain-English Overview</a>
  <a href="index.html" style="color:#e2e8f0;font-weight:500">Full Technical Note</a>
  <a href="stage1_report.html">Exp 1 Detail</a>
  <a href="stage2_report.html">Exp 2 Detail</a>
  <a href="stage3_report.html" style="color:#34d399;font-weight:600">Exp 3 Detail</a>
  <a href="writeup.md" style="margin-left:auto">writeup.md</a>
</nav>
<div class="wrap">
  <h1>Experiment 3 — Completeness &amp; Bottleneck-Masking Audit (Appendix E)</h1>
  <p class="sub">RedundantCopyTransformer (2 redundant attention layers + 1 non-redundant linear, vocab=16, d_model=64). One fixed tPD recipe per target token (1..15) × 3 seeds = 45 runs. Updated {now}.</p>

  <div class="kpis">
    <div class="kpi"><div class="label">Extraction Sufficiency (δ=0)</div><div class="val" style="color:var(--green)">{n_suff} / {n_runs}</div><div class="hint">Mean P(target) = {(mean_ext_p*100):.1f}% · OOD acc = {(mean_ood_acc*100):.1f}% · fp = {(mean_fp*100):.2f}%</div></div>
    <div class="kpi"><div class="label">Naive Full Catch-All (all c=0)</div><div class="val" style="color:var(--muted)">{n_retained} / {n_runs}</div><div class="hint">Mean P(target) = {(mean_ca_p*100):.1f}% (looks unlearned!)</div></div>
    <div class="kpi"><div class="label">Attn-Only Catch-All (linear full)</div><div class="val" style="color:var(--rose)">{attn_kpi_val}</div><div class="hint">{attn_kpi_hint}</div></div>
    <div class="kpi"><div class="label">Completed Runs</div><div class="val" style="color:var(--accent)">{n_runs} / 45</div><div class="hint">15 numbers × 3 seeds</div></div>
  </div>

  <div class="card">
    <h2>Extracted (δ=0) vs. Full Catch-All (all c=0) vs. Attention-Only Catch-All (linear full)</h2>
    <canvas id="barChart" width="1100" height="310"></canvas>
  </div>

  <div class="card">
    <h2>Per-Token Results (15 Numbers × 3 Seeds)</h2>
    <table>
      <thead>
        <tr>
          <th>Token X</th><th>Extract Pass</th><th>Extract P(X)</th><th>OOD Acc</th>
          <th>Full Catch-All</th><th>Attn-Only Catch-All</th><th>Attn-Only P(X)</th>
          <th>Masked FP</th><th>Footprint</th><th>Layer Picked (s0 / s1 / s2)</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>
<script>
const ROWS = {json.dumps(per_token)};

function drawBars() {{
  const c = document.getElementById('barChart');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const padL = 55, padB = 38, padT = 30, w = c.width - padL - 20, h = c.height - padT - padB;
  ctx.strokeStyle = '#334155';
  ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + h); ctx.lineTo(padL + w, padT + h); ctx.stroke();

  const groupW = w / 15;
  const barW = Math.min(16, groupW * 0.25);
  ROWS.forEach((r, i) => {{
    const gx = padL + i * groupW + groupW * 0.08;
    if (r.ext_prob !== null) {{
      const eh = r.ext_prob * h;
      ctx.fillStyle = '#34d399';
      ctx.fillRect(gx, padT + h - eh, barW, eh);
    }}
    if (r.ca_prob !== null) {{
      const ch = Math.max(0.01, r.ca_prob) * h;
      ctx.fillStyle = '#64748b';
      ctx.fillRect(gx + barW + 2, padT + h - ch, barW, ch);
    }}
    if (r.attn_prob !== null) {{
      const ah = Math.max(0.01, r.attn_prob) * h;
      ctx.fillStyle = '#fb7185';
      ctx.fillRect(gx + 2 * (barW + 2), padT + h - ah, barW, ah);
    }}
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '12px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText(String(r.token), gx + barW * 1.5 + 2, padT + h + 18);
  }});
  ctx.fillStyle = '#34d399'; ctx.fillRect(padL + 10, 8, 12, 10);
  ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'left'; ctx.fillText('Extracted P(X) [δ=0]', padL + 28, 17);
  ctx.fillStyle = '#64748b'; ctx.fillRect(padL + 185, 8, 12, 10);
  ctx.fillStyle = '#cbd5e1'; ctx.fillText('Full Catch-All P(X) [all c=0, δ=1]', padL + 203, 17);
  ctx.fillStyle = '#fb7185'; ctx.fillRect(padL + 430, 8, 12, 10);
  ctx.fillStyle = '#cbd5e1'; ctx.fillText('Attn-Only Catch-All P(X) [linear full — hidden copy]', padL + 448, 17);
}}

document.getElementById('tbody').innerHTML = ROWS.map(r => `
  <tr>
    <td><strong>${{r.token}}</strong></td>
    <td>${{r.suff_pass}}/${{r.n_seeds}}</td>
    <td>${{r.ext_prob !== null ? (r.ext_prob * 100).toFixed(1) + '%' : '—'}}</td>
    <td>${{r.ood_acc !== null ? (r.ood_acc * 100).toFixed(1) + '%' : '—'}}</td>
    <td>${{r.ca_retained}}/${{r.n_seeds}}</td>
    <td><strong>${{r.attn_retained !== null ? r.attn_retained + '/' + r.n_seeds : '—'}}</strong></td>
    <td>${{r.attn_prob !== null ? (r.attn_prob * 100).toFixed(1) + '%' : '—'}}</td>
    <td>${{r.masked ? `<span class="masked-badge">${{r.masked}} masked</span>` : '0'}}</td>
    <td>${{r.footprint !== null ? (r.footprint * 100).toFixed(2) + '%' : '—'}}</td>
    <td>${{r.seeds.map(s => `<span class="pill ${{s.layer}}">s${{s.seed}}:${{s.layer}}</span>`).join('') || '—'}}</td>
  </tr>
`).join('');

drawBars();
</script>
</body>
</html>
"""
    STAGE3_REPORT_PATH.write_text(html)
    print(f"Wrote Stage 3 report to {STAGE3_REPORT_PATH}", flush=True)
    return STAGE3_REPORT_PATH


if __name__ == "__main__":
    build_stage3_report()
