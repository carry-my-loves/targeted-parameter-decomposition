"""Stage 2 analysis & interactive report: unnamed 12x12 overlap matrix, unsupervised
clustering (average-linkage + Adjusted Rand Index), and unnamed Universal / Family-Shared /
Task-Specific component taxonomy.

Never uses planted family labels during overlap computation, clustering, or role
classification — planted labels are used ONLY afterward to score recovery (ARI & role accuracy).
"""

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from ali.stage1_score import ALIVE_THRESHOLD, _resolve_checkpoint
from ali.stage2_families import (
    SHUFFLED_TASK_ORDER,
    STAGE2_REPORT_PATH,
    STAGE2_SWEEP_DIR,
    TASK_BY_ID,
    TASKS,
    true_feature_role,
)
from spd.experiments.resid_mlp.models import ResidMLP
from spd.models.component_model import ComponentModel, SPDRunInfo

COMPONENT_MATCH_COS_THRESH = 0.80


def _extract_task_subspace(
    run_dir: Path, target_indices: list[int], probe_magnitude: float = 0.75
) -> tuple[dict[str, Tensor], dict[str, list[Tensor]]]:
    """Return (summed_eff_per_layer, list_of_component_mats_per_layer) in feature subspace.

    Only inspects mlp_in layers (where mechanisms are feature-specific); projects
    each rank-1 weight matrix M_c (d_mlp, d_embed) into the functional feature subspace
    P_c = M_c @ W_E.T (d_mlp, n_features) to remove the orthogonal null space.
    """
    ckpt = _resolve_checkpoint(run_dir)
    run_info = SPDRunInfo.from_path(ckpt)
    model = ComponentModel.from_run_info(run_info).eval().to("cpu")
    target_model = model.target_model
    assert isinstance(target_model, ResidMLP)
    n_features = target_model.config.n_features
    w_e = target_model.W_E  # (n_features, d_embed)

    with torch.no_grad():
        eye = torch.eye(n_features) * probe_magnitude
        probe_x = eye[target_indices]
        out = model(probe_x, cache_type="input")
        ci = model.calc_causal_importances(
            pre_weight_acts=out.cache,
            detach_inputs=False,
            sampling=run_info.config.sampling,
        ).lower_leaky

        summed: dict[str, Tensor] = {}
        per_comp: dict[str, list[Tensor]] = {}
        for layer_name in sorted(k for k in ci if k.endswith("mlp_in")):
            comp = model.components[layer_name]
            alive_idx = (ci[layer_name].max(dim=0).values > ALIVE_THRESHOLD).nonzero(as_tuple=True)[0]
            comp_mats: list[Tensor] = []
            for c_idx in alive_idx.tolist():
                # V: (d_embed, C), U: (C, d_mlp) -> rank-1 matrix (d_mlp, d_embed)
                rank1 = torch.outer(comp.U[c_idx], comp.V[:, c_idx])
                proj = rank1 @ w_e.T  # (d_mlp, n_features)
                comp_mats.append(proj)
            per_comp[layer_name] = comp_mats
            if comp_mats:
                summed[layer_name] = torch.stack(comp_mats, dim=0).sum(dim=0)
            else:
                summed[layer_name] = torch.zeros(comp.d_out, n_features)

    return summed, per_comp


def _agglomerative_average(sim_matrix: list[list[float]], k: int) -> tuple[list[int], list[int]]:
    """Pure-Python average-linkage (UPGMA) hierarchical clustering.

    Returns:
      - cluster_labels: length-N cluster IDs in 0..k-1
      - leaf_order: unsupervised dendrogram leaf ordering (length N)
    """
    n = len(sim_matrix)
    dist = [[1.0 - sim_matrix[i][j] for j in range(n)] for i in range(n)]

    # Each active node is (members_list, ordered_leaves_list)
    clusters: list[tuple[list[int], list[int]]] = [([i], [i]) for i in range(n)]
    snapshot_k: list[list[int]] | None = None

    while len(clusters) > 1:
        if len(clusters) == k:
            snapshot_k = [members for members, _ in clusters]
        best_pair = (0, 1)
        best_d = float("inf")
        for a in range(len(clusters)):
            ma = clusters[a][0]
            for b in range(a + 1, len(clusters)):
                mb = clusters[b][0]
                d_ab = sum(dist[i][j] for i in ma for j in mb) / (len(ma) * len(mb))
                if d_ab < best_d:
                    best_d = d_ab
                    best_pair = (a, b)
        a, b = best_pair
        merged_members = clusters[a][0] + clusters[b][0]
        merged_leaves = clusters[a][1] + clusters[b][1]
        clusters = [c for idx, c in enumerate(clusters) if idx not in (a, b)]
        clusters.append((merged_members, merged_leaves))

    if snapshot_k is None:
        snapshot_k = [clusters[0][0]]

    labels = [0] * n
    for cid, members in enumerate(snapshot_k):
        for idx in members:
            labels[idx] = cid
    leaf_order = clusters[0][1]
    return labels, leaf_order


def _adjusted_rand_index(true_labels: list[str], pred_labels: list[int]) -> float:
    """Exact Adjusted Rand Index (Hubert & Arabie 1985)."""
    n = len(true_labels)
    assert n == len(pred_labels)
    contingency: dict[tuple[str, int], int] = defaultdict(int)
    a_counts: dict[str, int] = defaultdict(int)
    b_counts: dict[int, int] = defaultdict(int)
    for t, p in zip(true_labels, pred_labels, strict=True):
        contingency[(t, p)] += 1
        a_counts[t] += 1
        b_counts[p] += 1

    comb2 = lambda x: x * (x - 1) / 2.0
    sum_nij = sum(comb2(v) for v in contingency.values())
    sum_ai = sum(comb2(v) for v in a_counts.values())
    sum_bj = sum(comb2(v) for v in b_counts.values())
    total_pairs = comb2(n)
    expected = (sum_ai * sum_bj) / total_pairs
    max_index = 0.5 * (sum_ai + sum_bj)
    denom = max_index - expected
    return 1.0 if abs(denom) < 1e-12 else (sum_nij - expected) / denom


def _classify_role_from_match_count(match_count: int) -> str:
    if match_count >= 9:
        return "universal"
    if 3 <= match_count <= 5:
        return "family"
    if match_count <= 2:
        return "specific"
    return "other"


def analyze_stage2() -> dict:
    results_path = STAGE2_SWEEP_DIR / "results.jsonl"
    assert results_path.exists(), f"Missing Stage 2 results: {results_path}"
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]

    by_seed: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_seed[int(r["seed"])][r["task_id"]] = r

    task_ids = [t[0] for t in TASKS]
    true_fams = [t[1] for t in TASKS]
    n_tasks = len(task_ids)

    complete_seeds = sorted(s for s, m in by_seed.items() if len(m) == n_tasks)

    seed_overlaps: dict[int, list[list[float]]] = {}
    seed_aris: dict[int, float] = {}
    seed_within_between: dict[int, dict[str, float]] = {}
    seed_taxonomy: dict[int, dict] = {}

    for seed in complete_seeds:
        extracted_sum: dict[str, dict[str, Tensor]] = {}
        extracted_comp: dict[str, dict[str, list[Tensor]]] = {}
        for tid in task_ids:
            row = by_seed[seed][tid]
            s_map, c_map = _extract_task_subspace(Path(row["run_dir"]), row["target_indices"])
            extracted_sum[tid] = s_map
            extracted_comp[tid] = c_map

        layer_names = sorted(extracted_sum[task_ids[0]].keys())

        # 1) 12x12 unnamed overlap matrix (cosine of summed extracted functional matrices)
        mat: list[list[float]] = [[0.0] * n_tasks for _ in range(n_tasks)]
        within_vals: list[float] = []
        between_vals: list[float] = []
        for i in range(n_tasks):
            for j in range(n_tasks):
                if i == j:
                    mat[i][j] = 1.0
                    continue
                layer_cos = [
                    F.cosine_similarity(
                        extracted_sum[task_ids[i]][ln].flatten(),
                        extracted_sum[task_ids[j]][ln].flatten(),
                        dim=0,
                    ).item()
                    for ln in layer_names
                ]
                val = sum(layer_cos) / len(layer_cos)
                mat[i][j] = val
                if j > i:
                    if true_fams[i] == true_fams[j]:
                        within_vals.append(val)
                    else:
                        between_vals.append(val)

        pred_clusters, _ = _agglomerative_average(mat, k=3)
        ari = _adjusted_rand_index(true_fams, pred_clusters)
        seed_overlaps[seed] = mat
        seed_aris[seed] = ari
        seed_within_between[seed] = {
            "within_mean": sum(within_vals) / len(within_vals),
            "between_mean": sum(between_vals) / len(between_vals),
            "gap": sum(within_vals) / len(within_vals) - sum(between_vals) / len(between_vals),
        }

        # 2) Unnamed component taxonomy (Universal / Family-Shared / Task-Specific)
        role_counts = defaultdict(int)
        per_task_roles: dict[str, dict[str, int]] = {
            tid: {"universal": 0, "family": 0, "specific": 0, "other": 0} for tid in task_ids
        }
        gt_correct = 0
        gt_total = 0

        for ln in layer_names:
            for tid in task_ids:
                for comp_mat in extracted_comp[tid][ln]:
                    v_i = comp_mat.flatten()
                    matches = 0
                    for other_tid in task_ids:
                        if other_tid == tid:
                            matches += 1
                            continue
                        others = extracted_comp[other_tid][ln]
                        if others and max(
                            abs(F.cosine_similarity(v_i, o.flatten(), dim=0).item())
                            for o in others
                        ) >= COMPONENT_MATCH_COS_THRESH:
                            matches += 1
                    role = _classify_role_from_match_count(matches)
                    role_counts[role] += 1
                    per_task_roles[tid][role] += 1

                    # Post-hoc verification against planted feature index
                    col_norms = comp_mat.norm(dim=0)
                    best_feat = int(col_norms.argmax().item())
                    if role == true_feature_role(best_feat):
                        gt_correct += 1
                    gt_total += 1

        seed_taxonomy[seed] = {
            "role_counts": dict(role_counts),
            "per_task_roles": per_task_roles,
            "role_accuracy": gt_correct / gt_total if gt_total > 0 else 0.0,
            "total_components_classified": gt_total,
        }

    # Aggregate across complete seeds
    mean_overlap: list[list[float]] = []
    clustered_order_ids: list[str] = list(task_ids)
    mean_ari: float | None = None
    cluster_assignments: dict[str, int] = {}

    if complete_seeds:
        mean_overlap = [
            [
                sum(seed_overlaps[s][i][j] for s in complete_seeds) / len(complete_seeds)
                for j in range(n_tasks)
            ]
            for i in range(n_tasks)
        ]
        pred_mean_clusters, leaf_order = _agglomerative_average(mean_overlap, k=3)
        mean_ari = _adjusted_rand_index(true_fams, pred_mean_clusters)
        clustered_order_ids = [task_ids[i] for i in leaf_order]
        cluster_assignments = {task_ids[i]: pred_mean_clusters[i] for i in range(n_tasks)}

    summary = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_runs": len(rows),
        "complete_seeds": complete_seeds,
        "task_ids": task_ids,
        "shuffled_order": SHUFFLED_TASK_ORDER,
        "clustered_order": clustered_order_ids,
        "cluster_assignments": cluster_assignments,
        "mean_overlap": mean_overlap,
        "mean_ari": mean_ari,
        "seed_aris": {str(k): v for k, v in seed_aris.items()},
        "seed_within_between": {str(k): v for k, v in seed_within_between.items()},
        "seed_taxonomy": {str(k): v for k, v in seed_taxonomy.items()},
        "rows": rows,
    }
    (STAGE2_SWEEP_DIR / "analysis.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_stage2_report(summary: dict | None = None) -> Path:
    if summary is None:
        summary = analyze_stage2()

    rows = summary["rows"]
    n_runs = len(rows)
    n_pass = sum(1 for r in rows if r["sufficiency_pass"] and r["minimality_pass"])
    complete_seeds = summary["complete_seeds"]
    mean_ari = summary["mean_ari"]

    within_vals = [v["within_mean"] for v in summary["seed_within_between"].values()]
    between_vals = [v["between_mean"] for v in summary["seed_within_between"].values()]
    role_accs = [v["role_accuracy"] for v in summary["seed_taxonomy"].values()]

    mean_within = sum(within_vals) / len(within_vals) if within_vals else math.nan
    mean_between = sum(between_vals) / len(between_vals) if between_vals else math.nan
    mean_role_acc = sum(role_accs) / len(role_accs) if role_accs else math.nan

    # Aggregate role counts per task across complete seeds
    per_task_table = []
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)

    for tid, fam, idxs in TASKS:
        trows = by_task.get(tid, [])
        n_t = len(trows)
        n_ok = sum(1 for r in trows if r["sufficiency_pass"] and r["minimality_pass"])
        suff = sum(r["target_var_explained_static"] for r in trows) / n_t if n_t else None
        ood = sum(r["nontarget_var_explained_static"] for r in trows) / n_t if n_t else None
        fp = sum(r["total_param_footprint_frac"] for r in trows) / n_t if n_t else None
        alive = sum(r["total_alive_components"] for r in trows) / n_t if n_t else None

        roles_avg = {"universal": 0.0, "family": 0.0, "specific": 0.0, "other": 0.0}
        if complete_seeds:
            for s in complete_seeds:
                tr = summary["seed_taxonomy"][str(s)]["per_task_roles"][tid]
                for k in roles_avg:
                    roles_avg[k] += tr[k] / len(complete_seeds)

        per_task_table.append(
            {
                "task_id": tid,
                "family": fam,
                "indices": idxs,
                "n_seeds": n_t,
                "n_pass": n_ok,
                "suff": suff,
                "ood": ood,
                "footprint": fp,
                "alive": alive,
                "cluster": summary["cluster_assignments"].get(tid),
                "roles": roles_avg,
            }
        )

    payload = {
        "updated_at": summary["updated_at"],
        "task_ids": summary["task_ids"],
        "shuffled_order": summary["shuffled_order"],
        "clustered_order": summary["clustered_order"],
        "mean_overlap": summary["mean_overlap"],
        "per_task_table": per_task_table,
    }

    ari_str = f"{mean_ari:.3f}" if mean_ari is not None else "—"
    gap_str = (
        f"{mean_within:.3f} vs {mean_between:.3f}"
        if not math.isnan(mean_within)
        else "—"
    )
    role_acc_str = f"{mean_role_acc * 100:.1f}%" if not math.isnan(mean_role_acc) else "—"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Stage 2 — Planted Families & Unnamed Overlap Map</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --border: #1f2937;
    --text: #e2e8f0; --muted: #94a3b8;
    --accent: #38bdf8; --green: #34d399; --amber: #fbbf24; --purple: #a78bfa; --red: #f87171;
  }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 1.75rem; color: #f8fafc; }}
  .sub {{ color: var(--muted); margin: 0 0 22px; font-size: 0.95rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .kpi .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 1.65rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  .kpi .hint {{ color: var(--muted); font-size: 0.8rem; margin-top: 4px; }}
  .grid2 {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; margin-bottom: 22px; }}
  @media (max-width: 900px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 1.1rem; color: #f1f5f9; display: flex; justify-content: space-between; align-items: center; }}
  .btn {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 5px 11px; border-radius: 6px; cursor: pointer; font-size: 0.82rem; }}
  .btn.active {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }}
  .pass {{ background: rgba(52,211,153,0.15); color: var(--green); }}
  .fail {{ background: rgba(248,113,113,0.15); color: var(--red); }}
  .famA {{ color: #38bdf8; font-weight: 600; }}
  .famB {{ color: #fbbf24; font-weight: 600; }}
  .famC {{ color: #a78bfa; font-weight: 600; }}
  canvas {{ max-width: 100%; display: block; }}
  .legend {{ display: flex; gap: 14px; font-size: 0.82rem; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }}
  .dot {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; margin-right: 5px; }}
</style>
</head>
<body>
<nav style="background:#111827;border-bottom:1px solid #1f2937;padding:10px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;font-size:0.84rem;margin:-24px -24px 24px -24px">
  <a href="overview.html" style="color:#38bdf8;text-decoration:none;font-weight:600">← Plain-English Overview</a>
  <a href="index.html" style="color:#e2e8f0;text-decoration:none;font-weight:500">Full Technical Note</a>
  <a href="stage1_report.html" style="color:#94a3b8;text-decoration:none">Exp 1 Detail</a>
  <a href="stage2_report.html" style="color:#34d399;text-decoration:none;font-weight:600">Exp 2 Detail</a>
  <a href="stage3_report.html" style="color:#94a3b8;text-decoration:none">Exp 3 Detail</a>
  <a href="writeup.md" style="color:#94a3b8;text-decoration:none;margin-left:auto">writeup.md</a>
</nav>
<div class="wrap">
  <h1>Stage 2 — Planted Families &amp; Unnamed Overlap Map</h1>
  <p class="sub">12 tasks × 3 planted families (A, B, C) in a 2-layer ResidMLP (32 features, 20 neurons). One fixed tPD recipe per task, 3 seeds each. Updated {summary["updated_at"]}.</p>

  <div class="kpis">
    <div class="kpi"><div class="label">Completed Runs</div><div class="val">{n_runs} / 36</div><div class="hint">{n_pass}/{n_runs} PASS ({len(complete_seeds)}/3 complete seeds)</div></div>
    <div class="kpi"><div class="label">Unsupervised Recovery (ARI)</div><div class="val" style="color:var(--green)">{ari_str}</div><div class="hint">1.000 = exact recovery of 3 families unnamed</div></div>
    <div class="kpi"><div class="label">Within vs. Between Overlap</div><div class="val" style="color:var(--accent)">{gap_str}</div><div class="hint">Theory: 0.667 within vs 0.333 between</div></div>
    <div class="kpi"><div class="label">Unnamed Role Accuracy</div><div class="val" style="color:var(--purple)">{role_acc_str}</div><div class="hint">Universal / Family / Specific match to truth</div></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>
        <span>12×12 Extracted Weight-Space Overlap</span>
        <span>
          <button class="btn" id="btnShuffled" onclick="setOrder('shuffled')">Shuffled (Input)</button>
          <button class="btn active" id="btnClustered" onclick="setOrder('clustered')">Unsupervised Clustered</button>
        </span>
      </h2>
      <canvas id="heatmap" width="520" height="470"></canvas>
      <div class="legend">Cosine similarity of extracted mlp_in submodels in 32-D functional subspace (mean over complete seeds). No family labels given to clustering.</div>
    </div>

    <div class="card">
      <h2><span>Unnamed Component Split per Task (mlp_in)</span></h2>
      <canvas id="roleChart" width="460" height="470"></canvas>
      <div class="legend">
        <span><span class="dot" style="background:#38bdf8"></span>Universal (≥9/12 tasks)</span>
        <span><span class="dot" style="background:#fbbf24"></span>Family-Shared (3–5/12 tasks)</span>
        <span><span class="dot" style="background:#34d399"></span>Task-Specific (1–2/12 tasks)</span>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Per-Task Results (3 Seeds Each)</h2>
    <table>
      <thead>
        <tr>
          <th>Task</th><th>Planted Family</th><th>Target Feats</th><th>Discovered Cluster</th>
          <th>Pass</th><th>Static Suff</th><th>OOD VarExp</th><th>Alive</th><th>Footprint</th>
          <th>Unnamed Split (U / F / S)</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>

<script>
const DATA = {json.dumps(payload)};
let currentOrder = 'clustered';

function setOrder(mode) {{
  currentOrder = mode;
  document.getElementById('btnShuffled').classList.toggle('active', mode === 'shuffled');
  document.getElementById('btnClustered').classList.toggle('active', mode === 'clustered');
  drawHeatmap();
}}

function colorForSim(v) {{
  const t = Math.max(0, Math.min(1, v));
  const r = Math.round(15 + 45 * Math.pow(t, 1.4));
  const g = Math.round(23 + 185 * Math.pow(t, 1.1));
  const b = Math.round(42 + 210 * t);
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function drawHeatmap() {{
  const c = document.getElementById('heatmap');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (!DATA.mean_overlap || DATA.mean_overlap.length === 0) {{
    ctx.fillStyle = '#94a3b8';
    ctx.font = '14px system-ui';
    ctx.fillText('Waiting for at least 1 complete 12-task seed...', 30, 80);
    return;
  }}
  const order = currentOrder === 'shuffled' ? DATA.shuffled_order : DATA.clustered_order;
  const idxMap = Object.fromEntries(DATA.task_ids.map((id, i) => [id, i]));
  const n = order.length;
  const padL = 50, padT = 42, size = 34;

  ctx.font = '12px system-ui';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let r = 0; r < n; r++) {{
    const rid = order[r];
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(rid, padL - 22, padT + r * size + size / 2);
    ctx.fillText(rid, padL + r * size + size / 2, padT - 16);
    for (let col = 0; col < n; col++) {{
      const cid = order[col];
      const v = DATA.mean_overlap[idxMap[rid]][idxMap[cid]];
      ctx.fillStyle = colorForSim(v);
      ctx.fillRect(padL + col * size, padT + r * size, size - 2, size - 2);
      ctx.fillStyle = v > 0.55 ? '#0b1120' : '#e2e8f0';
      ctx.font = '10px system-ui';
      ctx.fillText(v.toFixed(2), padL + col * size + (size - 2) / 2, padT + r * size + (size - 2) / 2);
    }}
  }}
}}

function drawRoleChart() {{
  const c = document.getElementById('roleChart');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const rows = DATA.per_task_table;
  const padL = 44, padT = 18, barH = 24, gap = 12, maxW = 360;
  const maxTotal = Math.max(6, ...rows.map(r => r.roles.universal + r.roles.family + r.roles.specific + r.roles.other));

  rows.forEach((r, i) => {{
    const y = padT + i * (barH + gap);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '12px system-ui';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(r.task_id, padL - 8, y + barH / 2);

    let x = padL;
    const segs = [
      [r.roles.universal, '#38bdf8'],
      [r.roles.family, '#fbbf24'],
      [r.roles.specific, '#34d399'],
      [r.roles.other, '#f87171'],
    ];
    segs.forEach(([val, col]) => {{
      const w = (val / maxTotal) * maxW;
      if (w > 0.5) {{
        ctx.fillStyle = col;
        ctx.fillRect(x, y, w, barH);
        if (w > 24) {{
          ctx.fillStyle = '#0b1120';
          ctx.font = 'bold 11px system-ui';
          ctx.textAlign = 'center';
          ctx.fillText(val.toFixed(1), x + w / 2, y + barH / 2);
        }}
        x += w;
      }}
    }});
  }});
}}

function renderTable() {{
  const tb = document.getElementById('tbody');
  tb.innerHTML = DATA.per_task_table.map(r => `
    <tr>
      <td><strong>${{r.task_id}}</strong></td>
      <td class="fam${{r.family}}">Family ${{r.family}}</td>
      <td><code>[${{r.indices.join(', ')}}]</code></td>
      <td>${{r.cluster !== null && r.cluster !== undefined ? 'Cluster ' + r.cluster : '—'}}</td>
      <td><span class="badge ${{r.n_seeds > 0 && r.n_pass === r.n_seeds ? 'pass' : 'fail'}}">${{r.n_pass}}/${{r.n_seeds}}</span></td>
      <td>${{r.suff !== null ? (r.suff * 100).toFixed(2) + '%' : '—'}}</td>
      <td>${{r.ood !== null ? (r.ood * 100).toFixed(2) + '%' : '—'}}</td>
      <td>${{r.alive !== null ? r.alive.toFixed(1) : '—'}}</td>
      <td>${{r.footprint !== null ? (r.footprint * 100).toFixed(2) + '%' : '—'}}</td>
      <td>${{r.roles.universal.toFixed(1)}} / ${{r.roles.family.toFixed(1)}} / ${{r.roles.specific.toFixed(1)}}</td>
    </tr>
  `).join('');
}}

drawHeatmap();
drawRoleChart();
renderTable();
</script>
</body>
</html>
"""
    STAGE2_REPORT_PATH.write_text(html)
    print(f"Wrote Stage 2 report to {STAGE2_REPORT_PATH}", flush=True)
    return STAGE2_REPORT_PATH


if __name__ == "__main__":
    summary = analyze_stage2()
    build_stage2_report(summary)
    print(
        f"Stage 2 analysis: {summary['n_runs']} runs, complete_seeds={summary['complete_seeds']}, "
        f"mean_ARI={summary['mean_ari']}"
    )
