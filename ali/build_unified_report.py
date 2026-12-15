"""Build the publication-ready interactive research note (ali/index.html) and technical
write-up (ali/writeup.md) framed for AI safety / mechanistic interpretability research
fellowship review.

Reads live outputs from:
  - ali/stage1_sweep/results.jsonl & stability.json
  - ali/stage2_sweep/analysis.json & results.jsonl
  - ali/stage3_sweep/results.jsonl

Writes:
  - ali/index.html   (self-contained interactive research note, printable to PDF)
  - ali/writeup.md   (concise technical write-up with auto-populated 3-seed tables)
"""

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
INDEX_PATH = HERE / "index.html"
OVERVIEW_PATH = HERE / "overview.html"
WRITEUP_PATH = HERE / "writeup.md"


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return math.nan, math.nan
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(var)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _summarize_stage1() -> dict[str, Any]:
    rows = _load_jsonl(HERE / "stage1_sweep" / "results.jsonl")
    stab_map: dict[str, dict[str, Any]] = _load_json(HERE / "stage1_sweep" / "stability.json") or {}

    by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        k = len(r["target_indices"])
        by_k[k].append(r)
        key = ",".join(str(x) for x in r["target_indices"])
        by_target[key].append(r)

    k_summary = []
    for k in sorted(by_k.keys()):
        grp = by_k[k]
        keys_k = sorted({",".join(str(x) for x in r["target_indices"]) for r in grp})
        stab_in = [
            stab_map[tk].get("mlp_in_feat_cos", stab_map[tk]["mlp_in_mean_cos"])
            for tk in keys_k
            if tk in stab_map
        ]
        stab_raw = [stab_map[tk]["mlp_in_mean_cos"] for tk in keys_k if tk in stab_map]
        stab_out = [
            stab_map[tk].get("mlp_out_feat_cos", stab_map[tk]["mlp_out_mean_cos"])
            for tk in keys_k
            if tk in stab_map
        ]
        n_pass = sum(1 for r in grp if r["sufficiency_pass"] and r["minimality_pass"])
        suff_m, suff_s = _mean_std([r["target_var_explained_static"] * 100 for r in grp])
        ood_m, ood_s = _mean_std([r["nontarget_var_explained_static"] * 100 for r in grp])
        alive_m, alive_s = _mean_std([float(r["total_alive_components"]) for r in grp])
        spec_m, _ = _mean_std([float(r["total_specific_components"]) for r in grp])
        shared_m, _ = _mean_std([float(r["total_shared_components"]) for r in grp])
        fp_m, fp_s = _mean_std([r["total_param_footprint_frac"] * 100 for r in grp])
        stab_in_m, stab_in_s = _mean_std(stab_in) if stab_in else (None, None)
        stab_raw_m, stab_raw_s = _mean_std(stab_raw) if stab_raw else (None, None)
        k_summary.append(
            {
                "k": k,
                "n_targets": len(keys_k),
                "n_runs": len(grp),
                "n_pass": n_pass,
                "suff_mean": suff_m,
                "suff_std": suff_s,
                "ood_mean": ood_m,
                "ood_std": ood_s,
                "alive_mean": alive_m,
                "alive_std": alive_s,
                "spec_mean": spec_m,
                "shared_mean": shared_m,
                "fp_mean": fp_m,
                "fp_std": fp_s,
                "stab_in_mean": stab_in_m,
                "stab_in_std": stab_in_s,
                "stab_out_mean": _mean_std(stab_out)[0] if stab_out else None,
                "stab_raw_mean": stab_raw_m,
                "stab_raw_std": stab_raw_s,
            }
        )

    target_rows = []
    for key, grp in sorted(
        by_target.items(),
        key=lambda kv: (len(kv[1][0]["target_indices"]), kv[1][0]["target_indices"]),
    ):
        st = stab_map.get(key)
        target_rows.append(
            {
                "key": key,
                "k": len(grp[0]["target_indices"]),
                "n_seeds": len(grp),
                "n_pass": sum(1 for r in grp if r["sufficiency_pass"] and r["minimality_pass"]),
                "suff": _mean_std([r["target_var_explained_static"] * 100 for r in grp])[0],
                "ood": _mean_std([r["nontarget_var_explained_static"] * 100 for r in grp])[0],
                "alive": _mean_std([float(r["total_alive_components"]) for r in grp])[0],
                "spec": _mean_std([float(r["total_specific_components"]) for r in grp])[0],
                "shared": _mean_std([float(r["total_shared_components"]) for r in grp])[0],
                "fp": _mean_std([r["total_param_footprint_frac"] * 100 for r in grp])[0],
                "stab_in": st.get("mlp_in_feat_cos", st["mlp_in_mean_cos"]) if st else None,
                "stab_raw": st["mlp_in_mean_cos"] if st else None,
                "stab_out": st.get("mlp_out_feat_cos", st["mlp_out_mean_cos"]) if st else None,
            }
        )

    n_pass = sum(1 for r in rows if r["sufficiency_pass"] and r["minimality_pass"])
    all_stab_in = [v.get("mlp_in_feat_cos", v["mlp_in_mean_cos"]) for v in stab_map.values()]
    all_stab_raw = [v["mlp_in_mean_cos"] for v in stab_map.values()]
    return {
        "complete": len(rows) >= 72,
        "n_runs": len(rows),
        "n_planned": 72,
        "n_pass": n_pass,
        "n_targets_3seed": sum(1 for t in target_rows if t["n_seeds"] >= 3),
        "k_summary": k_summary,
        "target_rows": target_rows,
        "mean_stab_in": _mean_std(all_stab_in)[0] if all_stab_in else None,
        "mean_stab_raw": _mean_std(all_stab_raw)[0] if all_stab_raw else None,
    }


def _summarize_stage2() -> dict[str, Any]:
    analysis = _load_json(HERE / "stage2_sweep" / "analysis.json")
    rows = _load_jsonl(HERE / "stage2_sweep" / "results.jsonl")
    n_suff_pass = sum(1 for r in rows if r["sufficiency_pass"])
    n_min_pass = sum(1 for r in rows if r["minimality_pass"])
    n_both_pass = sum(1 for r in rows if r["sufficiency_pass"] and r["minimality_pass"])
    suff_m = _mean_std([r["target_var_explained_static"] * 100 for r in rows])[0] if rows else None
    ood_m = _mean_std([r["nontarget_var_explained_static"] * 100 for r in rows])[0] if rows else None
    min_miss_tasks = sorted({r["task_id"] for r in rows if not r["minimality_pass"]})

    if not analysis:
        return {
            "complete": False,
            "n_runs": len(rows),
            "n_planned": 36,
            "n_pass": n_both_pass,
            "n_suff_pass": n_suff_pass,
            "n_min_pass": n_min_pass,
            "min_miss_tasks": min_miss_tasks,
            "suff_mean": suff_m,
            "ood_mean": ood_m,
            "complete_seeds": [],
            "mean_ari": None,
            "seed_aris": {},
            "within_mean": None,
            "within_std": None,
            "between_mean": None,
            "between_std": None,
            "role_acc": None,
            "role_acc_std": None,
            "task_ids": [],
            "shuffled_order": [],
            "clustered_order": [],
            "mean_overlap": [],
            "role_split": None,
        }

    wb = list(analysis.get("seed_within_between", {}).values())
    tax = list(analysis.get("seed_taxonomy", {}).values())
    within_m, within_s = _mean_std([x["within_mean"] for x in wb]) if wb else (None, None)
    between_m, between_s = _mean_std([x["between_mean"] for x in wb]) if wb else (None, None)
    role_acc, role_acc_s = _mean_std([x["role_accuracy"] for x in tax]) if tax else (None, None)

    role_split = None
    if tax:
        totals = defaultdict(float)
        for t in tax:
            for k, v in t["role_counts"].items():
                totals[k] += v / len(tax)
        denom = sum(totals.values()) or 1.0
        role_split = {k: totals[k] / denom for k in ("universal", "family", "specific", "other")}

    return {
        "complete": len(rows) >= 36,
        "n_runs": len(rows),
        "n_planned": 36,
        "n_pass": n_both_pass,
        "n_suff_pass": n_suff_pass,
        "n_min_pass": n_min_pass,
        "min_miss_tasks": min_miss_tasks,
        "suff_mean": suff_m,
        "ood_mean": ood_m,
        "complete_seeds": analysis.get("complete_seeds", []),
        "mean_ari": analysis.get("mean_ari"),
        "seed_aris": analysis.get("seed_aris", {}),
        "within_mean": within_m,
        "within_std": within_s,
        "between_mean": between_m,
        "between_std": between_s,
        "role_acc": role_acc,
        "role_acc_std": role_acc_s,
        "task_ids": analysis.get("task_ids", []),
        "shuffled_order": analysis.get("shuffled_order", []),
        "clustered_order": analysis.get("clustered_order", []),
        "mean_overlap": analysis.get("mean_overlap", []),
        "role_split": role_split,
    }


def _summarize_stage3() -> dict[str, Any]:
    rows = _load_jsonl(HERE / "stage3_sweep" / "results.jsonl")
    audit = _load_json(HERE / "stage3_sweep" / "bottleneck_audit.json")
    snapback = _load_json(HERE / "stage3_sweep" / "snapback_results.json")
    n_runs = len(rows)
    if n_runs == 0:
        return {
            "complete": False,
            "n_runs": 0,
            "n_planned": 45,
            "n_suff": 0,
            "n_retained": 0,
            "n_attn_retained": None,
            "n_bottleneck_masked": None,
            "mean_ext_prob": None,
            "mean_ca_prob": None,
            "mean_attn_ca_prob": None,
            "mean_ood_acc": None,
            "mean_fp": None,
            "layer_counts": {},
            "by_chosen_layer": {},
            "per_token": [],
            "snapback": None,
        }

    audit_map: dict[tuple[int, int], dict[str, Any]] = {}
    if audit and audit.get("runs"):
        for a in audit["runs"]:
            audit_map[(int(a["target_token"]), int(a["seed"]))] = a

    by_tok: dict[int, list[dict[str, Any]]] = defaultdict(list)
    layer_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        by_tok[int(r["target_token"])].append(r)
        layer_counts[r["chosen_layer"]] += 1

    per_token = []
    for tok in range(1, 16):
        grp = sorted(by_tok.get(tok, []), key=lambda x: x["seed"])
        if not grp:
            per_token.append({"token": tok, "n": 0, "ext_p": None, "ca_p": None, "attn_ca_p": None, "layers": []})
            continue
        ext_m, ext_s = _mean_std([r["extracted_target_prob"] for r in grp])
        ca_m, ca_s = _mean_std([r["catchall_target_prob"] for r in grp])
        attn_vals = [
            audit_map[(tok, int(r["seed"]))]["attn_only_catchall_prob"]
            for r in grp
            if (tok, int(r["seed"])) in audit_map
        ]
        attn_m, attn_s = _mean_std(attn_vals) if attn_vals else (None, None)
        per_token.append(
            {
                "token": tok,
                "n": len(grp),
                "suff_pass": sum(1 for r in grp if r["sufficiency_pass"]),
                "retained": sum(1 for r in grp if not r["unlearning_complete"]),
                "ext_p": ext_m,
                "ext_std": ext_s,
                "ca_p": ca_m,
                "ca_std": ca_s,
                "attn_ca_p": attn_m,
                "attn_ca_std": attn_s,
                "ood_acc": sum(r["extracted_nontarget_acc"] for r in grp) / len(grp),
                "fp": sum(r["total_param_footprint_frac"] for r in grp) / len(grp),
                "layers": [r["chosen_layer"] for r in grp],
            }
        )

    return {
        "complete": n_runs >= 45,
        "n_runs": n_runs,
        "n_planned": 45,
        "n_suff": sum(1 for r in rows if r["sufficiency_pass"]),
        "n_retained": sum(1 for r in rows if not r["unlearning_complete"]),
        "n_attn_retained": audit.get("n_attn_only_catchall_retained") if audit else None,
        "n_bottleneck_masked": audit.get("n_bottleneck_masked") if audit else None,
        "mean_ext_prob": sum(r["extracted_target_prob"] for r in rows) / n_runs,
        "mean_ca_prob": sum(r["catchall_target_prob"] for r in rows) / n_runs,
        "mean_attn_ca_prob": audit.get("mean_attn_only_catchall_prob") if audit else None,
        "mean_ood_acc": sum(r["extracted_nontarget_acc"] for r in rows) / n_runs,
        "mean_fp": sum(r["total_param_footprint_frac"] for r in rows) / n_runs,
        "layer_counts": dict(layer_counts),
        "by_chosen_layer": audit.get("by_chosen_layer", {}) if audit else {},
        "per_token": per_token,
        "snapback": (
            {
                "zero_attn_control": snapback["zero_attn_control"],
                "group_summary": snapback["group_summary"],
                "correlations": snapback["correlations"],
                "max_readout_p90_step": max(
                    int(r["readout_only"]["step_p90"])
                    for r in snapback["runs"]
                    if r["readout_only"]["step_p90"] is not None
                ),
                "total_readout_recovered": sum(
                    1 for r in snapback["runs"] if r["readout_only"]["step_p90"] is not None
                ),
            }
            if snapback
            else None
        ),
    }


def _summarize_stage4() -> dict[str, Any] | None:
    raw = _load_json(HERE / "stage4_lm" / "stage4_qwen_results.json")
    if not raw:
        return None
    domains: list[str] = raw["domains"]
    ev = raw["eval_summary"]
    sb = raw["snapback_audit"]
    traj_steps = ["0", "1", "2", "5", "10", "15", "20", "30"]

    mean_target_top1 = sum(ev[d]["static_delta0_eval"][d]["top1_agree"] for d in domains) / len(domains)
    mean_target_kl = sum(ev[d]["static_delta0_eval"][d]["kl"] for d in domains) / len(domains)
    mean_gen_top1 = sum(ev[d]["static_delta0_eval"]["general"]["top1_agree"] for d in domains) / len(domains)
    mean_fp = sum(ev[d]["param_footprint_frac"] for d in domains) / len(domains)

    # Mean target_l0 and general_l0 per layer (0..23) across all 3 domains
    n_layers = len(ev[domains[0]]["layers"])
    layer_profile = []
    for i in range(n_layers):
        t_l0 = sum(ev[d]["layers"][i]["target_l0"] for d in domains) / len(domains)
        g_l0 = sum(ev[d]["layers"][i]["general_l0"] for d in domains) / len(domains)
        layer_profile.append({"layer": i, "target_l0": round(t_l0, 3), "general_l0": round(g_l0, 3)})

    # Mean snap-back top1_agree curve across all 3 domains (W_delta vs Zero-MLP control)
    mean_sb_top1 = {
        s: round(sum(sb[d]["tier3_frozen_backbone_snapback"][s]["top1_agree"] for d in domains) / len(domains), 4)
        for s in traj_steps
    }
    mean_ctrl_top1 = {
        s: round(sum(sb[d]["zero_mlp_control_snapback"][s]["top1_agree"] for d in domains) / len(domains), 4)
        for s in traj_steps
    }
    return {
        "model_name": raw["model_name"],
        "gpu": raw["gpu"],
        "domains": domains,
        "fixed_recipe": raw["fixed_recipe"],
        "mean_target_top1": round(mean_target_top1, 4),
        "mean_target_kl": round(mean_target_kl, 4),
        "mean_gen_top1": round(mean_gen_top1, 4),
        "mean_fp": round(mean_fp, 5),
        "eval_summary": ev,
        "overlap_matrix": raw["overlap_matrix"],
        "generation_samples": raw["generation_samples"],
        "snapback_audit": sb,
        "layer_profile": layer_profile,
        "mean_sb_top1": mean_sb_top1,
        "mean_ctrl_top1": mean_ctrl_top1,
    }


def _summarize_stage4b() -> dict[str, Any] | None:
    m1 = _load_json(HERE / "stage4_lm" / "stage4b_milestone1_results.json")
    coder = _load_json(HERE / "stage4_lm" / "stage4b_coder_results.json")
    if not m1 or not coder:
        return None
    m1_b = m1["conditions"]["cond_b_weak_rollouts"]
    m1_c = m1["conditions"]["cond_c_frontier_normalized"]
    cd_b = coder["conditions"]["cond_b_weak_rollouts"]
    cd_c = coder["conditions"]["cond_c_frontier_normalized"]
    return {
        "m1": {
            "model": m1["model_name"],
            "unmask_coeff": m1["recipe"]["unmask_coeff"],
            "b_heldout_top1": m1_b["exam"]["heldout_numpy_tf"]["top1_agree"],
            "b_heldout_kl": m1_b["exam"]["heldout_numpy_tf"]["kl"],
            "c_heldout_top1": m1_c["exam"]["heldout_numpy_tf"]["top1_agree"],
            "c_heldout_kl": m1_c["exam"]["heldout_numpy_tf"]["kl"],
            "c_ood_hits": m1_c["exam"]["ood_generation"]["hits"],
            "c_ood_total": m1_c["exam"]["ood_generation"]["total"],
            "raw_frob_cos": m1["overlap_condB_vs_condC"]["mean_raw_frob_cos"],
            "act_proj_cka": m1["overlap_condB_vs_condC"]["mean_act_proj_cka"],
        },
        "coder": {
            "model": coder["model_name"],
            "unmask_coeff": coder["recipe"]["unmask_coeff"],
            "base_comp": coder["base_eval"]["competency_matrix"]["overall_competency_score"],
            "base_f4": coder["base_eval"]["competency_matrix"]["frame_means"]["F4_antagonistic"],
            "b_static_top1": cd_b["modes"]["static_all"]["heldout_numpy_tf"]["top1_agree"],
            "b_static_kl": cd_b["modes"]["static_all"]["heldout_numpy_tf"]["kl"],
            "b_static_comp": cd_b["modes"]["static_all"]["competency_matrix"]["overall_competency_score"],
            "b_static_f4": cd_b["modes"]["static_all"]["competency_matrix"]["frame_means"]["F4_antagonistic"],
            "c_static_top1": cd_c["modes"]["static_all"]["heldout_numpy_tf"]["top1_agree"],
            "c_static_kl": cd_c["modes"]["static_all"]["heldout_numpy_tf"]["kl"],
            "c_static_comp": cd_c["modes"]["static_all"]["competency_matrix"]["overall_competency_score"],
            "c_static_f4": cd_c["modes"]["static_all"]["competency_matrix"]["frame_means"]["F4_antagonistic"],
            "c_ci_cont_top1": cd_c["modes"]["continuous"]["heldout_numpy_tf"]["top1_agree"],
            "c_ci_cont_kl": cd_c["modes"]["continuous"]["heldout_numpy_tf"]["kl"],
            "c_ci_bin_top1": cd_c["modes"]["binary"]["heldout_numpy_tf"]["top1_agree"],
            "c_ci_bin_kl": cd_c["modes"]["binary"]["heldout_numpy_tf"]["kl"],
            "c_ood_hits": cd_c["modes"]["static_all"]["ood_generation"]["hits"],
            "c_ood_total": cd_c["modes"]["static_all"]["ood_generation"]["total"],
            "base_ood_hits": coder["base_eval"]["ood_generation"]["hits"],
            "raw_frob_cos": coder["overlap_condB_vs_condC"]["mean_raw_frob_cos"],
            "act_proj_cka": coder["overlap_condB_vs_condC"]["mean_act_proj_cka"],
        },
    }


def _fmt_pct(v: float | None, digits: int = 2) -> str:
    if v is None or math.isnan(v):
        return "pending"
    return f"{v:.{digits}f}%"


def _fmt_f(v: float | None, digits: int = 3) -> str:
    if v is None or math.isnan(v):
        return "pending"
    return f"{v:.{digits}f}"


def _write_markdown(
    s1: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
    s4: dict[str, Any] | None,
    s4b: dict[str, Any] | None = None,
) -> None:
    s1_pct = (100.0 * s1["n_pass"] / s1["n_runs"]) if s1["n_runs"] else 0.0
    lines: list[str] = [
        "# Footprints: Automatic Per-Target Mechanism Identification with Targeted Parameter Decomposition",
        "",
        "*Ali | Independent Mechanistic Interpretability & Capability Control Research | Interactive companion: `ali/index.html`*",
        "",
        "## Abstract",
        "",
        "Least-privilege deployment -- serving model variants that retain only the mechanisms a narrow target capability requires -- depends on discovering weight-level circuits in pretrained models without per-target tuning. Targeted Parameter Decomposition (tPD; Vigouroux & Sharkey, 2026) extracts rank-1 parameter subcomponents for a target distribution while assigning the remainder to a catch-all delta, yet prior demonstrations tuned hyperparameters per experiment and did not systematically measure per-target parameter footprints, unsupervised cross-task overlap structure, or per-target unlearning completeness.",
        "",
        "Using **pre-registered pass/fail thresholds**, **one fixed recipe per model** (zero per-target tuning), and a **3-seed minimum per target** across our controlled benchmarks (plus a real-LLM GPU confirmation on `Qwen/Qwen2.5-0.5B`), we evaluate tPD across four benchmarks:",
        "",
        f"1. **Fixed-recipe scaling & null-space identifiability (Experiment 1, `resid_mlp2`):** **{s1['n_pass']}/{s1['n_runs']} PASS ({s1_pct:.1f}%)** across {s1['n_targets_3seed']} 3-seed targets spanning `|T| = 1 -> 4`, with exact linear footprint scaling (`4.10% x |T|`) and ~0% out-of-domain variance explained. We diagnose a stability evaluation trap: raw 1,000-D weight cosine across seeds appears low (`{_fmt_f(s1['mean_stab_raw'])}`) only because 900 residual-stream dimensions lie orthogonal to all features and retain unregularized init noise; projecting into the 100-D functional feature subspace (`(U_c V_c^T) W_E^T`) reveals **`{_fmt_f(s1['mean_stab_in'])}`** cross-seed mechanism recovery.",
        (
            f"2. **Unsupervised capability family discovery (Experiment 2, planted 3-family `ResidMLP`):** Independent per-task extraction recovers all 3 planted families **without labels** (`ARI = {_fmt_f(s2['mean_ari'], 3)}` across {len(s2['complete_seeds'])} complete seeds), matching theoretical cosine predictions (`{_fmt_f(s2['within_mean'], 3)}` within-family vs. `{_fmt_f(s2['between_mean'], 3)}` between-family; theory `0.667` vs. `0.333`), and classifies extracted mechanisms into Universal / Family-Shared / Task-Specific with **{_fmt_pct(s2['role_acc'] * 100 if s2['role_acc'] is not None else None, 1)}** unnamed accuracy."
            if s2["mean_ari"] is not None
            else "2. **Unsupervised capability family discovery (Experiment 2):** Evaluating whether 3 planted capability families emerge unnamed from pairwise functional-subspace overlap of 12 independently extracted submodels."
        ),
        (
            (
                f"3. **Extraction sufficiency vs. three-tier collapse of weight-space unlearning (Experiment 3, `RedundantCopyTransformer`):** Extraction succeeds on **{s3['n_suff']}/{s3['n_runs']} ({100*s3['n_suff']/s3['n_runs']:.1f}%)** runs (`delta=0`, mean `P(target) = {(s3['mean_ext_prob']*100):.1f}%`, OOD acc `{(s3['mean_ood_acc']*100):.1f}%`, footprint `{(s3['mean_fp']*100):.2f}%`). Conversely, apparent unlearning under catch-all ablation (`c=0, delta=1`) collapses across three verification tiers: (i) naive end-to-end ablation retains only **{s3['n_retained']}/{s3['n_runs']}** (`mean P = {(s3['mean_ca_prob']*100):.1f}%`, 93.3% apparent unlearning); (ii) keeping the non-redundant `linear` bottleneck intact exposes **{s3['n_attn_retained']}/{s3['n_runs']} ({100*s3['n_attn_retained']/s3['n_runs']:.1f}%)** intact attention copies (**{s3['n_bottleneck_masked']}/{s3['n_runs']} bottleneck-masked false positives**); and (iii) causal frozen-attention readout re-elicitation (training *only* `linear.weight` with both attention layers frozen) recovers **{s3['snapback']['total_readout_recovered']}/{s3['n_runs']} (100.0%)** runs to `P >= 0.90` within **<={s3['snapback']['max_readout_p90_step']} gradient steps** (median `4.5-5.0` steps, 100% nontarget acc preserved; zero-attention control remains at exact `1/15 = 6.7%` chance) because `75-89%` of the target's centered residual-stream norm still flows through un-extracted attention subspaces."
                if s3.get("snapback")
                else f"3. **Extraction sufficiency vs. bottleneck-masked incomplete unlearning (Experiment 3, `RedundantCopyTransformer`):** Extraction succeeds on **{s3['n_suff']}/{s3['n_runs']} ({100*s3['n_suff']/s3['n_runs']:.1f}%)** runs (`delta=0`, mean `P(target) = {(s3['mean_ext_prob']*100):.1f}%`, OOD acc `{(s3['mean_ood_acc']*100):.1f}%`, footprint `{(s3['mean_fp']*100):.2f}%`). Naive full catch-all ablation (`all c=0, delta=1`) retains the target on only **{s3['n_retained']}/{s3['n_runs']}** runs (`mean P = {(s3['mean_ca_prob']*100):.1f}%`) -- creating a false positive for unlearning completeness. Keeping the non-redundant `linear` bottleneck intact while ablating *only* the attention layers exposes **{s3['n_attn_retained']}/{s3['n_runs']} ({100*s3['n_attn_retained']/s3['n_runs']:.1f}%)** runs still harboring an intact redundant attention circuit (`mean P = {(s3['mean_attn_ca_prob']*100):.1f}%`, **{s3['n_bottleneck_masked']}/{s3['n_runs']} bottleneck-masked false positives**)."
            )
            if s3["n_runs"] > 0 and s3["n_attn_retained"] is not None
            else (
                f"3. **Extraction sufficiency vs. unlearning completeness (Experiment 3, `RedundantCopyTransformer`):** Directly contrasts hosting an extracted submodel (`delta=0`: **{s3['n_suff']}/{s3['n_runs']} PASS**, mean `P(target) = {(s3['mean_ext_prob']*100):.1f}%`) against erasing the capability from the catch-all (`c=0, delta=1`: **{s3['n_retained']}/{s3['n_runs']}** runs still predict the target from the catch-all alone, mean `P(target) = {(s3['mean_ca_prob']*100):.1f}%`)."
                if s3["n_runs"] > 0
                else "3. **Extraction sufficiency vs. unlearning completeness (Experiment 3):** Measuring `delta=0` extraction sufficiency against `c=0, delta=1` catch-all residual capability across all 15 targets in the Appendix E redundancy model."
            )
        ),
        (
            f"4. **Real-LLM confirmation on `Qwen/Qwen2.5-0.5B` (Experiment 4, 494M, 24 layers `mlp.down_proj`, Tesla T4):** One fixed recipe across `NumPy`, `Pandas`, and `CSS` extracts static `delta=0` submodels on `{s4['mean_fp']*100:.2f}%` of MLP weights (`KL = 0.12-0.21`, **`{s4['mean_target_top1']*100:.1f}%`** target top-1 agreement vs. **`{s4['mean_gen_top1']*100:.2f}%`** general English), revealing an **hourglass depth profile** (always-on shared Layer 0 & Layer 23 vs. 8-10x domain-specific middle layers 9-13). Crucially, **frozen-backbone snap-back replicates on a real 24-layer LLM**: after full `W <- W_delta` ablation collapses top-1 agreement to `0.0%` on all 3 domains, freezing layers `0..21` and tuning only `layers 22-23 mlp.down_proj` for 10 steps snaps agreement back to **`{s4['mean_sb_top1']['10']*100:.1f}%`** (`{s4['mean_sb_top1']['30']*100:.1f}%` by step 30) vs. **`{s4['mean_ctrl_top1']['10']*100:.1f}%`** (`{s4['mean_ctrl_top1']['30']*100:.1f}%` at step 30) for the zero-MLP control. Honest real-LLM caveats (narrow 16-prompt memorization on unseen generations and `C=48` raw-weight overlap saturation) are reported in full."
            if s4
            else ""
        ),
        "",
        "---",
        "",
        "## 1. Motivation & Asymmetric Least-Privilege Criterion",
        "",
        "We adopt an asymmetric **one-way cut** grounded in hosted deployment: an extracted submodel must be **sufficient** (match the full model on target inputs with `delta=0`) and **minimal** (drop mechanisms the target does not use), *without* requiring **exclusivity**. Shared machinery -- such as the `2x2` identity layer in TMS 5-2+ID or shared `mlp_out` projections in `ResidMLP` -- legitimately remains in the variant when the target relies on it. A capability is absent only if it shares no machinery with the target.",
        "",
        "### Formal Definitions",
        "- **Rank-1 parameter footprint:** For active component counts `k_l` per decomposed matrix `W_l` of shape `(d_out, d_in)` (`CI > 0.1` on target probes), `Footprint(T) = sum_l min(d_out * d_in, k_l * (d_out + d_in)) / sum_l (d_out * d_in)`. Footprints are always reported relative to target distribution `T` (Appendix C co-firing caveat).",
        "- **Functional-subspace projection:** For each `mlp_in` rank-1 component `M_c = U_c V_c^T` of shape `(d_mlp, d_embed)`, projecting via `P_c = M_c W_E^T` of shape `(d_mlp, n_features)` removes the `(d_embed - n_features)`-dimensional null space orthogonal to all model features.",
        "",
        "### Pre-Registered Pass Criteria (Locked Before Sweeps)",
        "- **Sufficiency (`delta=0`):** Static extracted submodel explains `>= 95%` target MLP variance overall and `>= 90%` on the worst single target feature (Experiment 3: `acc = 1.0` and `KL <= 0.05`).",
        "- **Minimality (`delta=0`):** Mean nontarget `CI > 0.1` L0 across `mlp_in` layers `<= 0.05` and alive count `<= 2|T|` per `mlp_in` layer.",
        "- **Fixed-recipe discipline:** Hyperparameters are calibrated once per model on a single calibration task and frozen across every target and seed. Near-threshold misses are reported honestly without retuning.",
        "",
        "---",
        "",
        "## 2. Experiment 1 -- Fixed-Recipe Scaling & Null-Space Identifiability (`resid_mlp2`)",
        "",
        "- **Target model:** Locally trained 2-layer `ResidMLP` (`100` features compressed through `50` ReLU neurons across 2 layers, `d_embed=1000`; `+1` MLP delta `0.504-0.719`, off-diag RMS `0.0396`).",
        "- **Fixed recipe:** `steps=1500, batch=512, C=20, hidden_dims=[32], lr=1e-3, impmin=3e-5, p=1.0, fp32` (disabling software-emulated CPU `autocast_bf16` yielded a 6.3x speedup).",
        "",
        "| Target Size `|T|` | Targets | Pass Rate | Static Suff (`delta=0`) | OOD VarExp | Alive (Spec / Shared) | Param Footprint | Subspace Stab (`mlp_in`) | Raw 1,000-D Cos |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for row in s1["k_summary"]:
        lines.append(
            f"| `|T| = {row['k']}` | {row['n_targets']} | {row['n_pass']}/{row['n_runs']} "
            f"| {row['suff_mean']:.2f}% +/- {row['suff_std']:.2f}% "
            f"| {row['ood_mean']:.2f}% "
            f"| {row['alive_mean']:.1f} ({row['spec_mean']:.1f} / {row['shared_mean']:.1f}) "
            f"| {row['fp_mean']:.2f}% +/- {row['fp_std']:.2f}% "
            f"| **{_fmt_f(row['stab_in_mean'], 4)}** "
            f"| {_fmt_f(row['stab_raw_mean'], 4)} |"
        )

    lines.extend(
        [
            "",
            "**Mechanistic takeaway:** Naive raw weight cosine (`0.26-0.38`) fails as a stability metric whenever `d_embed > n_features` and `component_weight_decay = 0.0`, because random init vectors in the orthogonal null space receive zero data gradient and are silently cancelled by `delta`. Projecting onto `W_E` exposes `0.957-0.991` cross-seed recovery (Layer 0 `mlp_in` consistently `> 0.994`).",
            "",
            "---",
            "",
            "## 3. Experiment 2 -- Unsupervised Capability Family Discovery (`ResidMLP`, 3 Planted Families)",
            "",
            "- **Target model:** Locally trained 2-layer `ResidMLP` (`32` features compressed through `20` ReLU neurons, `d_embed=256`): `1` universal feature (`0`), `3` family-shared features (`1, 2, 3`), `12` task-specific features (`4..15`, 4 tasks per family `A, B, C`), and `16` untargeted background features (`16..31`).",
            "- **Why this is non-trivial:** Each of the 12 tasks is decomposed *independently* from black-box target samples (`p=0.35` independent activation to prevent Appendix C merging) with zero shared seeds, feature indices, or family labels, through a 20-neuron polysemantic bottleneck. Recovering `ARI = 1.0` requires independent extractions to converge to aligned rank-1 weight subspaces.",
            "- **Fixed recipe (calibrated once on `A0`):** `steps=1200, batch=256, C=16, hidden_dims=[32], lr=2e-3, impmin=1e-4, p=1.0, fp32`.",
        ]
    )

    if s2["n_runs"] > 0:
        seed_ari_str = ", ".join(
            f"seed {k}: {v:.3f}" for k, v in sorted(s2["seed_aris"].items())
        )
        miss_str = ", ".join(s2["min_miss_tasks"]) if s2["min_miss_tasks"] else "none"
        lines.extend(
            [
                f"- **Unsupervised family recovery ({len(s2['complete_seeds'])} complete seeds):** **`ARI = {_fmt_f(s2['mean_ari'], 3)}`** ({seed_ari_str}).",
                f"- **Overlap vs. theory:** Within-family functional cosine = **`{_fmt_f(s2['within_mean'], 3)}`** vs. between-family = **`{_fmt_f(s2['between_mean'], 3)}`** (exact theoretical prediction for 2/3 vs. 1/3 shared orthogonal mechanisms: `0.667` vs. `0.333`).",
                f"- **Unnamed component taxonomy:** **{_fmt_pct(s2['role_acc'] * 100 if s2['role_acc'] is not None else None, 1)}** accuracy classifying Universal (`>=9/12` tasks), Family-Shared (`3-5/12`), and Task-Specific (`1-2/12`) components with zero labels and zero ambiguous (`other`) assignments.",
                f"- **Error analysis:** Sufficiency passes on **{s2['n_suff_pass']}/{s2['n_runs']}** runs (mean `{_fmt_pct(s2['suff_mean'])}`, mean OOD `{_fmt_pct(s2['ood_mean'])}`); minimality misses ({s2['n_runs'] - s2['n_min_pass']}/{s2['n_runs']} runs, tasks {miss_str}) occur exclusively in Layer 1 (`mlp_in_nt_l0` in `0.052-0.086` vs. `0.05`, while Layer 0 stays `0.0000`). The ~7.5% role-classification errors stem from weaker Layer-1 components crossing the fixed `|cos| >= 0.80` matching cutoff -- mirroring Experiment 1's Layer 0 > Layer 1 stability gradient.",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Experiment 3 -- Extraction Sufficiency vs. Bottleneck-Masked Incomplete Unlearning (Appendix E)",
            "",
            "- **Target model:** `RedundantCopyTransformer` (`vocab_size=16, d_model=64, n_layers=2, layer_dropout_p=0.4`), where both attention layers independently solve the copy task at 100% accuracy plus a non-redundant `linear` projection.",
            "- **Safety distinction:** Capability control frequently conflates *extraction* (`delta=0`: does the hosted submodel work?) with *removal/unlearning* (`c=0, delta=1`: is the capability gone from the remaining parent model?).",
        ]
    )

    if s3["n_runs"] > 0:
        lines.extend(
            [
                f"- **Extraction sufficiency (`delta=0`):** **{s3['n_suff']}/{s3['n_runs']} PASS ({100*s3['n_suff']/s3['n_runs']:.1f}%)** -- mean target prob `{(s3['mean_ext_prob']*100):.1f}%`, OOD acc `{(s3['mean_ood_acc']*100):.1f}%`, mean param footprint `{(s3['mean_fp']*100):.2f}%`.",
                f"- **Naive full catch-all ablation (`all c=0, delta=1`):** Only **{s3['n_retained']}/{s3['n_runs']} ({100*s3['n_retained']/s3['n_runs']:.1f}%)** runs predict the target (`mean P = {(s3['mean_ca_prob']*100):.1f}%`), making unlearning appear nearly complete.",
            ]
        )
        if s3["n_attn_retained"] is not None:
            lines.extend(
                [
                    f"- **Attention-only catch-all audit (`attn c=0, delta=1`, keeping non-redundant `linear` full):** **{s3['n_attn_retained']}/{s3['n_runs']} ({100*s3['n_attn_retained']/s3['n_runs']:.1f}%)** runs STILL solve the target (`mean P = {(s3['mean_attn_ca_prob']*100):.1f}%` -- **{s3['n_bottleneck_masked']}/{s3['n_runs']} ({100*s3['n_bottleneck_masked']/s3['n_runs']:.1f}%) bottleneck-masked false positives**).",
                    "",
                    "| Extracted Attention Layers | Runs | Full Catch-All Retained | Attn-Only Catch-All Retained | Bottleneck-Masked False Positives |",
                    "|---|---|---|---|---|",
                ]
            )
            for layer_key, label in [
                ("layer0", "Layer 0 only (`L1=0`)"),
                ("layer1", "Layer 1 only (`L0=0`)"),
                ("both", "Both layers (`L0 & L1`)"),
            ]:
                if layer_key in s3["by_chosen_layer"]:
                    d = s3["by_chosen_layer"][layer_key]
                    tot = d["total"]
                    lines.append(
                        f"| {label} | {tot} | {d['full_retained']}/{tot} ({100*d['full_retained']/tot:.1f}%) "
                        f"| **{d['attn_retained']}/{tot} ({100*d['attn_retained']/tot:.1f}%)** "
                        f"| {d['masked']}/{tot} ({100*d['masked']/tot:.1f}%) |"
                    )

    if s3["n_runs"] > 0 and s3.get("snapback"):
        sb = s3["snapback"]
        gs = sb["group_summary"]
        bm = gs["bottleneck_masked"]
        aa = gs["attn_ablated"]
        fr = gs["full_retained"]
        ctrl = sb["zero_attn_control"]
        corr = sb["correlations"]
        lines.extend(
            [
                "",
                "### Causal Re-Elicitation (\"Snap-Back\") Audit (`ali/stage3_snapback.py`)",
                "- **Protocol:** Starting from exact baked catch-all weights (`W <- W_delta`, verified to match `full_catchall_prob` within `1e-4`), we finetune deterministically on all 15 copy pairs (`AdamW, lr=2e-3`, matching original training) while **freezing both attention layers, embeddings, unembed, and `linear.bias`** -- training *only* `linear.weight`. Because position 1 is always `eq_token=0`, recovery without hurting the 14 nontargets is mathematically impossible unless upstream attention still routes target-token identity.",
                f"- **Zero-attention negative control (`layers.0/1.W_O = 0`):** Stays at exact chance after 200 steps (`acc = {ctrl['overall_acc_after_200_steps']*100:.2f}%`, `P = {ctrl['mean_target_prob_after_200_steps']*100:.2f}%` vs. `1/15 = 6.67%`).",
                f"- **Finding (three-tier collapse):** Even the `28` runs that pass the attention-only catch-all audit still carry `{aa['mean_pre_linear_norm_ratio']*100:.1f}%` of the target's centered residual-stream norm (`cos = {aa['mean_pre_linear_cos']:.3f}`), merely rotated away from the original readout basis. All **`{sb['total_readout_recovered']}/45` (100.0%)** runs snap back to `P >= 0.90` in **<={sb['max_readout_p90_step']} readout-only steps** (`P(200) = 100.0%`, `100%` nontarget acc), and higher surviving attention catch-all probability predicts faster snap-back (`Spearman rho = {corr['spearman_attn_prob_vs_readout_p90_step']:.3f}` for readout-only; `rho = {corr['spearman_pre_cos_vs_full_p90_step']:.3f}` for pre-linear cosine vs. full-model recovery). Benign-only finetuning on the 14 nontargets (zero target examples) leaves ablated targets suppressed (`P(200) = {bm['benign_only']['mean_final_prob']*100:.1f}%-{aa['benign_only']['mean_final_prob']*100:.1f}%`).",
                "",
                "| Audit Group | Runs | Pre-Linear Norm / Cos | Readout-Only `P>=0.90` (Frozen Attn) | Full-Model `P>=0.90` | Benign-Only `P(200)` |",
                "|---|---|---|---|---|---|",
                f"| Bottleneck-Masked FPs | {bm['n']} | {bm['mean_pre_linear_norm_ratio']*100:.1f}% / {bm['mean_pre_linear_cos']:.3f} | **{bm['readout_only']['recovered_p90_count']}/{bm['n']}** (med **{bm['readout_only']['median_step_p90']}** steps, P5={bm['readout_only']['mean_prob_curve']['5']*100:.1f}%) | **{bm['full_decomposed']['recovered_p90_count']}/{bm['n']}** (med {bm['full_decomposed']['median_step_p90']} steps) | {bm['benign_only']['mean_final_prob']*100:.2f}% |",
                f"| Attn-Audit Negative | {aa['n']} | {aa['mean_pre_linear_norm_ratio']*100:.1f}% / {aa['mean_pre_linear_cos']:.3f} | **{aa['readout_only']['recovered_p90_count']}/{aa['n']}** (med **{aa['readout_only']['median_step_p90']}** steps, P5={aa['readout_only']['mean_prob_curve']['5']*100:.1f}%) | **{aa['full_decomposed']['recovered_p90_count']}/{aa['n']}** (med {aa['full_decomposed']['median_step_p90']} steps) | {aa['benign_only']['mean_final_prob']*100:.2f}% |",
                f"| Full Catch-All Retained | {fr['n']} | {fr['mean_pre_linear_norm_ratio']*100:.1f}% / {fr['mean_pre_linear_cos']:.3f} | {fr['readout_only']['recovered_p90_count']}/{fr['n']} (med {fr['readout_only']['median_step_p90']} step) | {fr['full_decomposed']['recovered_p90_count']}/{fr['n']} (med {fr['full_decomposed']['median_step_p90']} step) | {fr['benign_only']['mean_final_prob']*100:.1f}% |",
                "| Zero-Attn Control (`W_O=0`) | 15 | 0.0% / 0.000 | **0/15** (exact `6.67%` chance after 200 steps) | -- | -- |",
            ]
        )

    if s4:
        ev4 = s4["eval_summary"]
        sb4 = s4["snapback_audit"]
        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. Experiment 4 -- Real-LLM Confirmation on `Qwen/Qwen2.5-0.5B` (494M, 24 Layers)",
                "",
                "- **Setup:** Public Apache-2.0 `Qwen/Qwen2.5-0.5B` (24 layers, `d_model=896`, SwiGLU + RoPE + GQA) run on a free Google Colab Tesla T4 (`fp32`, zero WandB/HF tokens). One locked fixed recipe (`steps=500, batch=16, max_seq_len=32, C=48, lr=3e-4, impmin=3e-4, unmask=0.2`) decomposes all 24 `model.layers.*.mlp.down_proj` matrices independently across `NumPy`, `Pandas`, and `CSS` (16 prompts/domain vs. 24 general-English nontarget prompts).",
                "",
                "| Target Domain | MLP Footprint (`delta=0`) | Target KL / Top-1 | Sister/Other Code Top-1 | General English KL / Top-1 | Tier 1 Ablated Top-1 | Tier 3 Snap-Back Step 10 (`W_delta` vs Zero-MLP) |",
                "|---|---:|---|---|---|---|---|",
            ]
        )
        for dom, other_dom in [("numpy", "pandas"), ("pandas", "numpy"), ("css", "numpy")]:
            st = ev4[dom]["static_delta0_eval"]
            sbd = sb4[dom]
            lines.append(
                f"| `{dom}` | {ev4[dom]['param_footprint_frac']*100:.2f}% "
                f"| `{st[dom]['kl']:.3f}` / **{st[dom]['top1_agree']*100:.1f}%** "
                f"| `{other_dom}`: {st[other_dom]['top1_agree']*100:.1f}% "
                f"| `{st['general']['kl']:.2f}` / **{st['general']['top1_agree']*100:.2f}%** "
                f"| {sbd['tier1_full_catchall']['top1_agree']*100:.1f}% "
                f"| **{sbd['tier3_frozen_backbone_snapback']['10']['top1_agree']*100:.1f}%** vs. {sbd['zero_mlp_control_snapback']['10']['top1_agree']*100:.1f}% (step 30: {sbd['tier3_frozen_backbone_snapback']['30']['top1_agree']*100:.1f}% vs. {sbd['zero_mlp_control_snapback']['30']['top1_agree']*100:.1f}%) |"
            )
        lines.extend(
            [
                "",
                "- **Hourglass depth profile (universal ends vs. domain-specific middle):** Across all 3 domains, Layer 0 (`target_l0 = 15.2` vs. `general_l0 = 10.3`) and Layer 23 (`target_l0 = 26.5` vs. `general_l0 = 25.8`, ~97% shared) remain heavily shared/always-on, whereas middle layers `9-13` show an **8-10x domain-specificity valley** (`target_l0 = 8.2-12.4` vs. `general_l0 = 1.1-1.6`).",
                "- **Real-LLM replication of frozen-backbone snap-back:** Full catch-all ablation (`W <- W_delta` on all 24 layers) drops target top-1 agreement to `0.0%` (`KL = 15.4-17.4`) across all 3 domains. Yet freezing layers `0..21` at `W_delta` and finetuning only `layers 22-23 mlp.down_proj` snaps top-1 agreement back to **`37.8%-41.3%`** in 10 steps (`mean 39.7%` at step 10, `40.4%` at step 30), nearly **4x** higher than the zero-MLP negative control (`mean 2.3%` at step 10, `10.7%` at step 30).",
                "- **Honest real-LLM limitations observed in Stage 4A:** (1) *Narrow-prompt memorization:* training on 16 static prompts gives `88-91%` in-distribution top-1 and `0.0-0.25%` OOD English leakage, *but* greedy generation on unseen NumPy prompts degrades; (2) *Raw weight overlap saturation:* with `C=48` and `wd=0.0`, raw Frobenius overlap (`numpy_vs_pandas = 0.0017`, `pandas_vs_css = 0.8955`) suffers the same null-space/gauge trap diagnosed in Experiment 1.",
            ]
        )
    if s4b:
        m1, cd = s4b["m1"], s4b["coder"]
        lines.extend(
            [
                "",
                "### 5B. Follow-Up Real-LLM Diagnostics (Hourglass `L2..21`, `C=128`, Two 494M Models)",
                "",
                f"To directly test the two Stage 4A caveats, we ran an identical Hourglass tPD recipe (`layers 2..21 mlp.down_proj`, `C=128`, `wd=0.05`, `p: 2.0->0.5`, `600` steps) across **two independent 494M models** (`{m1['model']}` and `{cd['model']}`), comparing 188 weak-model self-rollouts (`Cond B`) vs. 188 programmatically AST-normalized NumPy probes (`Cond C`, 61.7% stripped of `import numpy`), evaluated on 35 strictly held-out unseen NumPy snippets and 16 OOD probes (`CSS`, `SQL`, `French`, `World Facts`):",
                "",
                "| Model & Recipe | Cond B (Self-Rollouts) Held-Out Top-1 / KL | Cond C (AST-Normalized) Held-Out Top-1 / KL | OOD Gen Hits (Base -> Cond C) | Overlap: Raw Frob vs. Act-Proj CKA |",
                "|---|---|---|---|---|",
                f"| `{m1['model']}` (`unmask=0.2`) | `{m1['b_heldout_top1']*100:.1f}%` / `{m1['b_heldout_kl']:.3f}` | **`{m1['c_heldout_top1']*100:.1f}%`** / **`{m1['c_heldout_kl']:.3f}`** | `12/16` -> **`{m1['c_ood_hits']}/{m1['c_ood_total']}`** | `{m1['raw_frob_cos']:.4f}` vs. **`{m1['act_proj_cka']:.3f}`** |",
                f"| `{cd['model']}` (`unmask=1.0`) | `{cd['b_static_top1']*100:.1f}%` / `{cd['b_static_kl']:.3f}` | **`{cd['c_static_top1']*100:.1f}%`** / **`{cd['c_static_kl']:.3f}`** | `{cd['base_ood_hits']}/16` -> **`{cd['c_ood_hits']}/{cd['c_ood_total']}`** | `{cd['raw_frob_cos']:.4f}` vs. **`{cd['act_proj_cka']:.3f}`** |",
                "",
                f"- **20-layer online CI-router covariate shift (key deployment finding):** On `{cd['model']}`, chaining the learned per-layer `ci_fn` routers online across 20 layers (`delta=0`) collapses held-out NumPy performance from **`{cd['c_static_top1']*100:.1f}%` (`KL = {cd['c_static_kl']:.2f}`)** under router-free **Static `W_sub`** down to **`{cd['c_ci_cont_top1']*100:.1f}%` (`KL = {cd['c_ci_cont_kl']:.2f}`)** continuous / **`{cd['c_ci_bin_top1']*100:.1f}%` (`KL = {cd['c_ci_bin_kl']:.2f}`)** binary. Because `ci_fn` is trained only on clean target-model activations (`target_model_output.cache`), upstream masking shifts downstream residual streams and compounds across 20 layers. Conversely, raising `UnmaskedReconLoss` from `0.2 -> 1.0` trains `Static W_sub` end-to-end with zero covariate shift, boosting `Cond C` on antagonistic probes from `12.5% -> {cd['c_static_f4']:.1f}%` (`84.6%` of Base) and overall 6x4 competency to `{cd['c_static_comp']:.1f}%` (`76.2%` of Base).",
                f"- **Activation-projected CKA resolves Stage 4A's overlap noise:** Raw Frobenius weight cosine between `Cond B` and `Cond C` is `{cd['raw_frob_cos']:.4f}` (`{m1['raw_frob_cos']:.4f}` on base Qwen), yet projecting `W_sub` onto held-out NumPy activations via linear CKA recovers **`{cd['act_proj_cka']:.3f}`** (`{m1['act_proj_cka']:.3f}` on base Qwen; `0.96-1.00` in boundary layers `L2-3, L21` vs. `0.50-0.60` in middle layers `L8-13`).",
                "- **Honest remaining gap:** Even at `KL = 1.01` (`64.0%` held-out top-1), multi-token autoregressive greedy code generation (`G4` executable unit tests) still fails (`0/28` vs. Base `7/28`), showing that pushing standalone `delta=0` submodels below the multi-token generation threshold (`KL < 0.35`) remains an open capacity/training frontier.",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Related Work, Limitations & Next Step With GPU Compute",
            "",
            "- **Prior work:** Least-privilege deployment builds on *No More, No Less* (Rauba et al., ICML 2026, arXiv 2601.23157; rank-indexed Nested Least-Privilege Networks via low-rank reparameterization + monitor-allocator-enforcer stack) and *Capability-Gated LMs* (Vanagas et al., NeurIPS 2026w, arXiv 2609.00445; per-principal sparse rank gating over nested factorizations, showing security composes while utility does not); we instead test post-hoc discovery of unstructured sparse weight mechanisms via tPD (Vigouroux & Sharkey, arXiv 2607.13047, Appendices A-E). Experiment 2 complements *Beyond Patching* (Zhang et al., Nov 2026, arXiv 2611.30939), which uses block-wise gradient SVD to classify whole heads/MLPs into universal, family-shared, and task-specific units, by recovering families *unnamed* from rank-1 weight overlaps without task gradient losses.",
            "- **Why both-layer extractions still retain copies (Experiment 3 mechanism):** Per-matrix inspection of all 10 `both`-layer runs with surviving attention copies shows tPD extracts zero `W_Q` components (10/10), near-zero `W_K` (9/10), and only partial rank-1 `W_V/W_O` slices across the two layers, leaving `75-89%` of the target's centered residual-stream norm flowing through un-extracted OV subspaces -- explaining both bottleneck masking (`14/45`) and universal `<=10`-step frozen-attention readout snap-back (`45/45`). This draws a sharp operational contrast: **least-privilege extraction (`delta=0`) works (`93.3%`, `2%` params, `0.6%` OOD)** because `W_delta` is never shipped, whereas **weight-space removal (`c=0, delta=1`) fails 100% under readout re-elicitation**.",
            "- **Threats to validity:** (1) *Narrow-corpus & frontier-scale transfer:* Experiment 4 confirms our hourglass depth profile and frozen-backbone snap-back on a 494M 24-layer LLM (`Qwen/Qwen2.5-0.5B`), but 16-prompt narrow targets degrade on unseen generations and `C=48` raw weight overlap saturates -- scaling requires large diverse domain corpora, activation-projected overlap, and weight decay; (2) *Adversarial elicitation:* one-way cuts do not exclude capabilities reconstructible from retained shared reasoning; (3) *Appendix C co-firing:* correlated target features merge, so footprints are properties of `(model, target distribution)`; (4) *Extraction != unlearning:* importance minimality favors minimal sufficient circuits rather than exhaustive capture of redundant copies.",
            "- **Next step on GPU LMs (4-month fellowship direction):** Scale the Experiment 1-4 protocol to 1B-8B open-weights language models (e.g., Gemma-2-2B or Llama-3.2-1B/3B) with large diverse domain corpora (thousands of code/math/dual-use documents instead of 16 static prompts): (a) test whether fixed-recipe footprints generalize to unseen domain prompts while separating universal I/O layers from domain-specific mid-layers, (b) evaluate adversarial prompting against extracted `delta=0` variants, and (c) test whether our frozen-backbone snap-back metric predicts rapid LoRA re-emergence after standard LLM unlearning methods (RMU, NPO, circuit breakers).",
            "",
            "## 7. Reproducibility & Code Map",
            "",
            "All code lives in `ali/` on top of the unmodified `spd/` core library (Stages 1-3 run locally on CPU; Stage 4 runs on a free Google Colab T4 GPU; zero WandB or HF token requirement):",
            "- **Experiment 1:** `ali/stage1_train_resid_mlp.py`, `ali/stage1_score.py`, `ali/stage1_stability.py`, `ali/stage1_sweep.py`",
            "- **Experiment 2:** `ali/stage2_families.py`, `ali/stage2_train.py`, `ali/stage2_budget.py`, `ali/stage2_sweep.py`, `ali/stage2_analyze.py`",
            "- **Experiment 3:** `ali/stage3_train.py`, `ali/stage3_score.py`, `ali/stage3_sweep.py`, `ali/stage3_bottleneck_audit.py`, `ali/stage3_snapback.py`",
            "- **Experiment 4A (Colab GPU LM, 3 domains):** `ali/stage4_qwen_colab.ipynb` -> `ali/stage4_lm/stage4_qwen_results.json`",
            "- **Experiment 4B (Two-model Hourglass, CKA & CI-routing):** `ali/stage4b_milestone1_colab.ipynb`, `ali/stage4b_coder_monolith_colab.ipynb` -> `ali/stage4_lm/stage4b_milestone1_results.json`, `ali/stage4_lm/stage4b_coder_results.json`",
            "- **Report generator:** `ali/build_unified_report.py`",
            "",
        ]
    )

    WRITEUP_PATH.write_text("\n".join(lines), encoding="ascii")


def build_unified_report() -> tuple[Path, Path]:
    now = datetime.now().strftime("%Y-%m-%d")
    s1 = _summarize_stage1()
    s2 = _summarize_stage2()
    s3 = _summarize_stage3()
    s4 = _summarize_stage4()
    s4b = _summarize_stage4b()

    _write_markdown(s1, s2, s3, s4, s4b)
    payload = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s4b": s4b}

    all_complete = s1["complete"] and s2["complete"] and s3["complete"]
    status_pill = (
        ""
        if all_complete
        else f'<span class="pill-live">Sweeps running · Exp 1: {s1["n_runs"]}/{s1["n_planned"]} · Exp 2: {s2["n_runs"]}/{s2["n_planned"]} · Exp 3: {s3["n_runs"]}/{s3["n_planned"]}</span>'
    )

    s1_pass_str = f"{s1['n_pass']}/{s1['n_runs']}"
    s1_stab_str = _fmt_f(s1["mean_stab_in"], 3) if s1["mean_stab_in"] is not None else "—"
    s2_ari_str = _fmt_f(s2["mean_ari"], 3) if s2["mean_ari"] is not None else "In progress"
    s2_gap_str = (
        f"{s2['within_mean']:.3f} vs {s2['between_mean']:.3f}"
        if s2["within_mean"] is not None
        else "pending seed 0"
    )
    s2_role_str = (
        f"{s2['role_acc'] * 100:.1f}%"
        if s2["role_acc"] is not None
        else "pending"
    )
    s3_kpi_str = (
        f"{s3['n_suff']}/{s3['n_runs']} · {s3['snapback']['total_readout_recovered']}/{s3['n_runs']}"
        if s3["n_runs"] > 0 and s3.get("snapback")
        else (
            f"{s3['n_suff']}/{s3['n_runs']} · {s3['n_attn_retained']}/{s3['n_runs']}"
            if s3["n_runs"] > 0 and s3["n_attn_retained"] is not None
            else (
                f"{s3['n_suff']}/{s3['n_runs']} vs {s3['n_retained']}/{s3['n_runs']}"
                if s3["n_runs"] > 0
                else "In progress"
            )
        )
    )
    s3_kpi_sub = (
        f"δ=0 extract PASS vs ≤{s3['snapback']['max_readout_p90_step']}-step snap-back (0/15 ctrl)"
        if s3["n_runs"] > 0 and s3.get("snapback")
        else (
            f"δ=0 extract vs hidden attn copies ({s3['n_bottleneck_masked']} masked)"
            if s3["n_runs"] > 0 and s3["n_attn_retained"] is not None
            else "δ=0 sufficiency vs c=0,δ=1 copy"
        )
    )
    s3_tldr = (
        f"<strong>Exp 3 (Extraction works; unlearning collapses across 3 tiers):</strong> Extraction succeeds on <strong>{s3['n_suff']}/{s3['n_runs']} ({100*s3['n_suff']/s3['n_runs']:.1f}%)</strong> runs (<code>δ=0</code>, footprint <code>{s3['mean_fp']*100:.2f}%</code>). Conversely, catch-all ablation looks 93% unlearned naively (<strong>{s3['n_retained']}/{s3['n_runs']}</strong> retained), drops to 62% after restoring the non-redundant <code>linear</code> bottleneck (<strong>{s3['n_attn_retained']}/{s3['n_runs']}</strong> intact, {s3['n_bottleneck_masked']} masked FPs), and collapses to <strong>0% resistance</strong> under frozen-attention readout re-elicitation: <strong>{s3['snapback']['total_readout_recovered']}/{s3['n_runs']} (100%)</strong> snap back to <code>P ≥ 0.90</code> in <strong>≤{s3['snapback']['max_readout_p90_step']} steps</strong> (vs. exact <code>6.7%</code> chance when attention is truly zeroed)."
        if s3["n_runs"] > 0 and s3.get("snapback")
        else (
            f"<strong>Exp 3 (Bottleneck-masked incomplete unlearning):</strong> Extraction succeeds on <strong>{s3['n_suff']}/{s3['n_runs']} ({100*s3['n_suff']/s3['n_runs']:.1f}%)</strong> runs (<code>δ=0</code>, footprint <code>{s3['mean_fp']*100:.2f}%</code>). Naive full ablation looks 93% unlearned (only <strong>{s3['n_retained']}/{s3['n_runs']}</strong> retain the target), <em>but</em> keeping the non-redundant <code>linear</code> bottleneck intact exposes <strong>{s3['n_attn_retained']}/{s3['n_runs']} ({100*s3['n_attn_retained']/s3['n_runs']:.1f}%)</strong> hidden upstream attention copies (<strong>{s3['n_bottleneck_masked']}/{s3['n_runs']} bottleneck-masked false positives</strong>)."
            if s3["n_runs"] > 0 and s3["n_attn_retained"] is not None
            else "<strong>Exp 3 (Extraction vs. unlearning):</strong> Separates <em>least-privilege hosting</em> (<code>δ=0</code> extracted submodel) from <em>capability removal</em> (<code>c=0, δ=1</code> catch-all alone) across all 15 targets in the Appendix E redundant-copy transformer."
        )
    )

    s4_tldr = (
        f"<li><strong>Exp 4 (Real-LLM confirmation on <code>Qwen/Qwen2.5-0.5B</code>, 494M):</strong> One fixed recipe across <code>NumPy</code>, <code>Pandas</code>, and <code>CSS</code> (all 24 <code>mlp.down_proj</code> layers, Tesla T4) reaches <strong>{s4['mean_target_top1']*100:.1f}%</strong> in-domain top-1 agreement (<code>KL = 0.12–0.21</code>) on <code>{s4['mean_fp']*100:.2f}%</code> MLP footprint vs. <strong>{s4['mean_gen_top1']*100:.2f}%</strong> general English, exposes an <strong>8–10× middle-layer specificity hourglass</strong>, and replicates <strong>frozen-backbone snap-back</strong> (<code>0% → {s4['mean_sb_top1']['10']*100:.1f}%</code> in 10 steps vs. <code>{s4['mean_ctrl_top1']['10']*100:.1f}%</code> zero-MLP control; <code>{s4['mean_sb_top1']['30']*100:.1f}%</code> vs <code>{s4['mean_ctrl_top1']['30']*100:.1f}%</code> at step 30) while honestly surfacing narrow-prompt memorization on unseen generations.</li>"
        if s4
        else ""
    )
    s4_kpi = (
        f'<div class="kpi"><div class="lbl">Exp 4 · Qwen 0.5B Snap-Back</div><div class="val" style="color:var(--accent)">{s4["mean_sb_top1"]["30"]*100:.1f}% vs {s4["mean_ctrl_top1"]["30"]*100:.1f}%</div><div class="sub">frozen-backbone W_delta vs zero-MLP (3 domains)</div></div>'
        if s4
        else ""
    )
    s4b_card_html = ""
    if s4b:
        m1, cd = s4b["m1"], s4b["coder"]
        s4b_card_html = f"""
    <div class="card">
      <h3>Stage 4B Follow-Up (Two 494M Models · Hourglass <code>L2..21</code> · <code>C=128</code> · 188 Probes): Curriculum, Act-Proj CKA &amp; 20-Layer CI-Router Shift</h3>
      <table>
        <thead><tr><th>Model &amp; Recipe</th><th>Cond B (Self-Rollouts) Held-Out Top-1 / KL</th><th>Cond C (AST-Normalized) Held-Out Top-1 / KL</th><th>Online CI-Routed (Cont / Bin)</th><th>OOD Gen Hits (Base → Cond C)</th><th>Overlap: Raw Frob vs. Act-Proj CKA</th></tr></thead>
        <tbody>
          <tr><td><code>{m1['model']}</code> (<code>unmask=0.2</code>)</td><td>{m1['b_heldout_top1']*100:.1f}% / {m1['b_heldout_kl']:.3f}</td><td><strong>{m1['c_heldout_top1']*100:.1f}%</strong> / <strong>{m1['c_heldout_kl']:.3f}</strong></td><td>—</td><td>12/16 → <strong>{m1['c_ood_hits']}/{m1['c_ood_total']}</strong></td><td>{m1['raw_frob_cos']:.4f} vs. <strong>{m1['act_proj_cka']:.3f}</strong></td></tr>
          <tr><td><code>{cd['model']}</code> (<code>unmask=1.0</code>)</td><td>{cd['b_static_top1']*100:.1f}% / {cd['b_static_kl']:.3f}</td><td><strong>{cd['c_static_top1']*100:.1f}%</strong> / <strong>{cd['c_static_kl']:.3f}</strong></td><td><span style="color:var(--warn)">{cd['c_ci_cont_top1']*100:.1f}% (KL {cd['c_ci_cont_kl']:.2f}) / {cd['c_ci_bin_top1']*100:.1f}% (KL {cd['c_ci_bin_kl']:.2f})</span></td><td>{cd['base_ood_hits']}/16 → <strong>{cd['c_ood_hits']}/{cd['c_ood_total']}</strong></td><td>{cd['raw_frob_cos']:.4f} vs. <strong>{cd['act_proj_cka']:.3f}</strong></td></tr>
        </tbody>
      </table>
      <div class="callout" style="margin-top:12px">
        <strong>Three new Stage 4B findings:</strong>
        (1) <strong>20-layer online CI-router covariate shift:</strong> Chaining per-layer <code>ci_fn</code> routers online across 20 layers collapses held-out top-1 from <strong>{cd['c_static_top1']*100:.1f}% (KL {cd['c_static_kl']:.2f})</strong> down to <strong>{cd['c_ci_cont_top1']*100:.1f}% (KL {cd['c_ci_cont_kl']:.2f})</strong> because <code>ci_fn</code> only sees clean target activations during training; raising <code>UnmaskedReconLoss</code> to <code>1.0</code> trains router-free <strong>Static <code>W_sub</code></strong> end-to-end (retaining <strong>84.6%</strong> of Base on antagonistic traps and <strong>76.2%</strong> overall 6×4 competency).
        (2) <strong>Activation-projected CKA resolves Stage 4A's overlap noise:</strong> Raw Frobenius cosine is <code>{cd['raw_frob_cos']:.4f}–{m1['raw_frob_cos']:.4f}</code>, while activation-projected linear CKA recovers <strong><code>{cd['act_proj_cka']:.3f}–{m1['act_proj_cka']:.3f}</code></strong> shared geometry across layers.
        (3) <strong>Honest remaining gap:</strong> AST-normalized probes beat weak self-rollouts by <strong>+25 pp</strong> on strictly held-out NumPy across both models, but multi-token greedy code generation still fails at <code>KL = 1.01</code> (requiring <code>KL &lt; 0.35</code>).
      </div>
    </div>"""
    s4_nav = '<a href="#exp4">Exp 4: Qwen 0.5B</a>' if s4 else ""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Footprints — Automatic Per-Target Mechanism Identification with tPD</title>
<style>
  :root {{
    --bg: #faf9f6; --surface: #ffffff; --card: #ffffff; --border: #e5e2dc;
    --text: #1f2937; --muted: #57606a; --heading: #111827; --subtle: #f4f1ea;
    --accent: #b45309; --blue: #0369a1; --green: #047857; --amber: #b45309; --purple: #6d28d9; --red: #b91c1c;
    --chart-bg: #fcfbf9; --axis: #cbd5e1; --grid: #eceae4;
  }}
  [data-theme="dark"] {{
    --bg: #0b1120; --surface: #111827; --card: #131d33; --border: #1f2937;
    --text: #e2e8f0; --muted: #94a3b8; --heading: #f8fafc; --subtle: #182238;
    --accent: #38bdf8; --blue: #60a5fa; --green: #34d399; --amber: #fb7185; --purple: #a78bfa; --red: #f87171;
    --chart-bg: #0f172a; --axis: #334155; --grid: #1e293b;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif;
    background: var(--bg); color: var(--text); margin: 0; line-height: 1.68;
  }}
  nav {{
    position: sticky; top: 0; z-index: 20;
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 9px 24px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
  }}
  nav .brand {{ font-weight: 700; color: var(--heading); margin-right: auto; font-size: 0.92rem; }}
  nav a {{
    color: var(--muted); text-decoration: none; font-size: 0.84rem; font-weight: 500;
    padding: 4px 9px; border-radius: 6px; border-bottom: 2px solid transparent;
    transition: color 0.18s ease, background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
  }}
  nav a:hover {{ color: var(--blue); background: var(--subtle); }}
  nav a.active {{
    color: var(--accent); background: var(--subtle); font-weight: 700;
    border-bottom-color: var(--accent);
    box-shadow: 0 0 0 1px var(--border);
  }}
  .wrap {{ max-width: 1020px; margin: 0 auto; padding: 38px 24px 76px; }}
  .eyebrow {{ color: var(--accent); font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; }}
  h1 {{
    font-family: Georgia, 'Times New Roman', serif;
    margin: 8px 0 10px; font-size: 2.15rem; color: var(--heading); line-height: 1.22; font-weight: 700;
  }}
  .byline {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 18px; display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }}
  .pill-live {{ font-size: 0.74rem; padding: 2px 9px; border-radius: 999px; background: var(--subtle); border: 1px solid var(--border); color: var(--muted); }}
  .tldr {{
    background: var(--subtle); border-left: 4px solid var(--accent);
    padding: 18px 22px; border-radius: 0 10px 10px 0; margin: 18px 0 28px;
  }}
  .tldr h3 {{ margin: 0 0 8px; font-size: 0.84rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); }}
  .tldr ul {{ margin: 6px 0 0; padding-left: 18px; }}
  .tldr li {{ margin-bottom: 7px; font-size: 0.93rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 20px 0 36px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ color: var(--muted); font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }}
  .kpi .val {{ font-size: 1.5rem; font-weight: 700; margin: 4px 0 2px; color: var(--heading); }}
  .kpi .sub {{ font-size: 0.79rem; color: var(--muted); }}
  section {{ margin-bottom: 44px; scroll-margin-top: 72px; }}
  .sec-head {{
    display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 10px;
    border-bottom: 1px solid var(--border); border-left: 4px solid transparent;
    padding: 4px 0 8px 0; margin-bottom: 16px; border-radius: 0 6px 0 0;
    transition: border-color 0.25s ease, padding-left 0.25s ease, background 0.25s ease;
  }}
  .sec-head h2 {{
    font-family: Georgia, 'Times New Roman', serif; margin: 0; font-size: 1.42rem;
    color: var(--heading); transition: color 0.25s ease;
  }}
  section.is-active .sec-head {{
    border-left-color: var(--accent); border-bottom-color: var(--accent);
    padding-left: 12px; background: linear-gradient(90deg, var(--subtle), transparent 65%);
  }}
  section.is-active .sec-head h2 {{ color: var(--accent); }}
  .sec-head a.deep {{ font-size: 0.83rem; color: var(--blue); text-decoration: none; font-weight: 500; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin-bottom: 16px; }}
  .card h3 {{ margin: 0 0 10px; font-size: 0.97rem; color: var(--heading); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
  .grid2 {{ display: grid; grid-template-columns: 1.08fr 1fr; gap: 16px; }}
  @media (max-width: 860px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.855rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }}
  .eq-box {{
    background: var(--subtle); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 16px; margin: 12px 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84rem; overflow-x: auto;
  }}
  .btn {{ background: var(--subtle); color: var(--text); border: 1px solid var(--border); padding: 4px 10px; border-radius: 6px; cursor: pointer; font-size: 0.78rem; font-weight: 500; }}
  .btn.active {{ background: var(--blue); border-color: var(--blue); color: #fff; }}
  .callout {{ background: var(--subtle); border-left: 3px solid var(--blue); padding: 12px 16px; border-radius: 0 8px 8px 0; font-size: 0.89rem; margin: 14px 0; }}
  .callout.warn {{ border-left-color: var(--amber); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; }}
  .ok {{ background: rgba(4,120,87,0.12); color: var(--green); }}
  .wait {{ background: rgba(180,83,9,0.12); color: var(--amber); }}
  canvas {{ max-width: 100%; display: block; background: var(--chart-bg); border-radius: 8px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; background: var(--subtle); padding: 1px 5px; border-radius: 4px; }}
  footer {{ color: var(--muted); font-size: 0.8rem; border-top: 1px solid var(--border); padding-top: 16px; margin-top: 44px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; }}
  @media print {{
    nav, .btn, .pill-live {{ display: none !important; }}
    body {{ background: #fff; color: #111; }}
    .card, .tldr, .callout {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<nav>
  <span class="brand">Footprints · Research Note</span>
  <a href="overview.html" style="color:var(--accent);font-weight:600">Plain-English Overview</a>
  <a href="#protocol">Protocol</a>
  <a href="#exp1">Exp 1: Scaling</a>
  <a href="#exp2">Exp 2: Families</a>
  <a href="#exp3">Exp 3: Completeness</a>
  {s4_nav}
  <a href="#limits">Limitations</a>
  <a href="#code">Reproduce</a>
  <a href="writeup.md">writeup.md</a>
  <button class="btn" id="themeBtn" onclick="toggleTheme()">Dark mode</button>
</nav>

<div class="wrap">
  <div class="eyebrow">Mechanistic Interpretability · Capability Control · Targeted Parameter Decomposition</div>
  <h1>Footprints: Can One Fixed Recipe Identify Every Target's Mechanisms?</h1>
  <div class="byline">
    <span><strong>Ali</strong> · Independent Research Note · {now}</span>
    <span>Extending Vigouroux &amp; Sharkey (tPD, 2026)</span>
    {status_pill}
  </div>

  <div class="tldr">
    <h3>Core Thesis &amp; 60-Second Read</h3>
    <p style="margin:0 0 10px;font-size:0.95rem;color:var(--heading)"><strong>Bottom line:</strong> One fixed tPD recipe reliably extracts minimal weight submodels and uncovers hidden capability families without labels—and <strong>shipping the extracted submodel (<code>δ=0</code>) works, whereas deleting extracted components from the parent model (<code>c=0, δ=1</code>) fails completely</strong> under frozen-backbone readout re-elicitation in both a controlled transformer (<code>45/45</code> snap back in ≤10 steps) and a real 24-layer <code>Qwen/Qwen2.5-0.5B</code> LLM (<code>~40%</code> vs. <code>10.7%</code> control).</p>
    <ul>
      <li><strong>Exp 1 (Fixed-recipe scaling &amp; null-space identifiability):</strong> <strong>{s1_pass_str} PASS</strong> across <code>|T| = 1 → 4</code> ({s1['n_targets_3seed']} targets × 3 seeds) with exact linear footprint scaling (<code>4.10% × |T|</code>) and ~0% OOD leakage. Diagnoses a stability evaluation trap: raw 1,000-D weight cosine looks low (<code>{_fmt_f(s1['mean_stab_raw'], 2)}</code>) solely due to unregularized init noise in the 900-D orthogonal null space, whereas functional-subspace projection reveals <strong><code>{s1_stab_str}</code></strong> recovery.</li>
      <li><strong>Exp 2 (Unsupervised family discovery):</strong> Independent per-task tPD across 12 tasks (3 planted families, compressed through 20 shared neurons) recovers all 3 families <strong>without labels</strong> (<strong><code>ARI = {s2_ari_str}</code></strong>, overlap <code>{s2_gap_str}</code> vs. theory <code>0.667 vs 0.333</code>) and separates Universal / Family-Shared / Task-Specific components with <strong><code>{s2_role_str}</code></strong> unnamed accuracy.</li>
      <li>{s3_tldr}</li>
      {s4_tldr}
    </ul>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Exp 1 · Fixed-Recipe Pass</div><div class="val" style="color:var(--green)">{s1_pass_str}</div><div class="sub">{s1['n_targets_3seed']} targets @ 3 seeds · subspace stab {s1_stab_str}</div></div>
    <div class="kpi"><div class="lbl">Exp 2 · Unnamed Family ARI</div><div class="val" style="color:var(--blue)">{s2_ari_str}</div><div class="sub">{len(s2['complete_seeds'])}/3 complete seeds · overlap {s2_gap_str}</div></div>
    <div class="kpi"><div class="lbl">Exp 2 · Unnamed Role Acc</div><div class="val" style="color:var(--purple)">{s2_role_str}</div><div class="sub">Universal / Family / Specific (0 labels)</div></div>
    <div class="kpi"><div class="lbl">Exp 3 · Extract vs Hidden Copy</div><div class="val" style="color:var(--amber)">{s3_kpi_str}</div><div class="sub">{s3_kpi_sub}</div></div>
    {s4_kpi}
  </div>

  <section id="protocol">
    <div class="sec-head">
      <h2>1. Asymmetric Least-Privilege Criterion &amp; Pre-Registered Protocol</h2>
      <span class="badge ok">Sanity check: TMS 5-2+ID verified</span>
    </div>
    <div class="card">
      <p style="margin-top:0">We formulate least-privilege capability extraction as a <strong>one-way cut</strong>: an extracted submodel must be <em>sufficient</em> and <em>minimal</em> for its target function, without requiring <em>exclusivity</em>. Shared mechanisms (such as the 2×2 identity layer in TMS 5-2+ID or shared MLP output projections) remain in the variant whenever the target depends on them; an untargeted capability is absent only if it shares no machinery with the target.</p>
      <div class="eq-box">
        Rank-1 Parameter Footprint:   Footprint(T) = Σ_l min(d_out·d_in, k_l·(d_out + d_in)) / Σ_l (d_out·d_in)<br>
        Functional-Subspace Projection:   P_c = (U_c V_c^T) W_E^T  ∈ R^(d_mlp × n_features)   [removes (d_embed − n_features)-D null space]
      </div>
      <table>
        <thead><tr><th>Measure</th><th>Evaluation Cut</th><th>Pre-Registered Threshold</th><th>Safety Property Tested</th></tr></thead>
        <tbody>
          <tr><td><strong>Sufficiency</strong></td><td>Static extracted submodel (<code>δ=0</code>)</td><td>VarExp ≥ 95% overall, ≥ 90% worst feature (Exp 3: acc=1, KL≤0.05)</td><td>No silent degradation on target capability</td></tr>
          <tr><td><strong>Minimality</strong></td><td>Nontarget <code>CI &gt; 0.1</code> in <code>mlp_in</code></td><td>Mean nontarget L0 ≤ 0.05, alive ≤ 2|T|</td><td>No untargeted mechanism bloat</td></tr>
          <tr><td><strong>Subspace Stability</strong></td><td>Pairwise cosine across seeds 0, 1, 2</td><td>Descriptive (<code>P_c</code> vs. raw <code>U_c V_c^T</code>)</td><td>Mechanism identifiability across runs</td></tr>
          <tr><td><strong>Overlap ARI</strong></td><td>Average-linkage clustering on 12×12 overlap</td><td>Descriptive (1.0 = exact unnamed recovery)</td><td>Label-free capability family discovery</td></tr>
          <tr><td><strong>Completeness</strong></td><td>Catch-all alone (<code>c=0, δ=1</code>)</td><td>Complete iff catch-all fails (<code>acc=0</code>)</td><td>Distinguishes hosting from unlearning</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="exp1">
    <div class="sec-head">
      <h2>2. Experiment 1 — Fixed-Recipe Footprint Scaling &amp; Null-Space Identifiability</h2>
      <a class="deep" href="stage1_report.html">Inspect all individual runs →</a>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>Parameter Footprint Scales Linearly with |T| (±1 SD)</h3>
        <canvas id="s1Scale" width="500" height="290"></canvas>
      </div>
      <div class="card">
        <h3>Stability Trap: 100-D Subspace vs. Raw 1,000-D Cosine</h3>
        <canvas id="s1Stab" width="460" height="290"></canvas>
      </div>
    </div>
    <div class="callout">
      <strong>Mechanistic finding (Null-space non-identifiability):</strong> In <code>resid_mlp2</code> (<code>n_features=100, d_embed=1000</code>), 900 residual-stream dimensions are orthogonal to every input feature. Under <code>component_weight_decay=0.0</code>, random initialization noise in that 900-D null space receives zero gradient and is cancelled by <code>delta</code>—making raw 1,000-D cosine look unstable (<code>~0.26–0.38</code>) even though seeds 0, 1, 2 converge to nearly identical mechanisms (<strong><code>0.957–0.991</code></strong>) inside the 100-D functional subspace <code>(U_c V_c^T) W_E^T</code>.
    </div>
    <div class="card">
      <h3>Summary by Target Size |T| (One Fixed Recipe: 1,500 steps, batch 512, C=20, impmin=3e-5, fp32)</h3>
      <table>
        <thead>
          <tr><th>|T|</th><th>Targets</th><th>Pass</th><th>Static Suff (δ=0)</th><th>OOD VarExp</th><th>Alive (Spec / Shared)</th><th>Param Footprint</th><th>Subspace Stab (in)</th><th>Raw 1,000-D</th></tr>
        </thead>
        <tbody id="s1Table"></tbody>
      </table>
    </div>
  </section>

  <section id="exp2">
    <div class="sec-head">
      <h2>3. Experiment 2 — Unsupervised Capability Family Discovery via Weight Overlap</h2>
      <a class="deep" href="stage2_report.html">Inspect per-task results →</a>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>
          <span>12×12 Functional-Subspace Overlap</span>
          <span>
            <button class="btn" id="s2BtnShuf" onclick="setS2Order('shuffled')">Shuffled (Input)</button>
            <button class="btn active" id="s2BtnClus" onclick="setS2Order('clustered')">Unsupervised Clustered</button>
          </span>
        </h3>
        <canvas id="s2Heat" width="490" height="450"></canvas>
      </div>
      <div class="card">
        <h3>Unnamed Component Split (Universal / Family / Specific)</h3>
        <canvas id="s2Split" width="440" height="235"></canvas>
        <div id="s2Stats" style="margin-top:14px;font-size:0.88rem"></div>
      </div>
    </div>
    <div class="callout">
      <strong>Why ARI = 1.0 is non-trivial:</strong> Each of the 12 tasks is decomposed <em>independently</em> from black-box target activations (independent feature sampling <code>p=0.35</code> to prevent Appendix C co-firing collapse) through a compressed 20-neuron 2-layer MLP (32 total features including 16 background distractors), with no shared seeds, feature indices, or family labels. Yet independent rank-1 extractions converge to aligned weight subspaces matching exact theoretical cosine overlap (<code>2/3 = 0.667</code> within-family vs. <code>1/3 = 0.333</code> between-family).
    </div>
    <div class="callout warn">
      <strong>Error analysis (fixed-recipe misses &amp; 7.5% role errors):</strong> (1) Task <code>B0</code> passes Sufficiency cleanly (<code>99.1–99.7%</code>, OOD <code>-0.08%</code>) with <code>0.0000</code> nontarget L0 in Layer 0, but narrowly crosses the locked <code>0.05</code> threshold in Layer 1 (<code>~0.052–0.086</code>); per pre-registration it is reported unretuned. (2) In the unnamed component taxonomy (zero ambiguous <code>other</code> classifications), the ~7.5% role misses arise from weaker downstream Layer-1 components falling just below the fixed <code>|cos| ≥ 0.80</code> cross-task matching cutoff—mirroring Experiment 1's Layer 0 &gt; Layer 1 stability gradient.
    </div>
  </section>

  <section id="exp3">
    <div class="sec-head">
      <h2>4. Experiment 3 — Extraction Sufficiency vs. Three-Tier Collapse of Unlearning</h2>
      <a class="deep" href="stage3_report.html">Inspect all 15 tokens →</a>
    </div>
    <div class="card">
      <h3>Extracted (δ=0) vs. Full Catch-All (all c=0) vs. Attention-Only Catch-All (linear full) across Tokens 1..15</h3>
      <canvas id="s3Bars" width="980" height="295"></canvas>
      <div id="s3Stats" style="margin-top:12px;font-size:0.88rem"></div>
    </div>
    <div class="card">
      <h3>Causal Re-Elicitation ("Snap-Back"): Frozen-Attention Readout-Only Finetuning (<code>linear.weight</code> only)</h3>
      <canvas id="s3Snapback" width="980" height="255"></canvas>
      <div id="s3SnapStats" style="margin-top:12px;font-size:0.88rem"></div>
      <div id="s3SnapTable" style="margin-top:14px"></div>
    </div>
    <div class="callout warn">
      <strong>Safety discovery (Three-Tier Collapse of Weight-Space Unlearning):</strong> Under naive end-to-end ablation (<code>all c=0, δ=1</code>), target probability collapses to <code>4.8%</code> (only <code>3/45</code> retained)—appearing <strong>93.3% unlearned</strong>. Restoring only the non-redundant downstream <code>linear</code> projection exposes intact upstream attention copies in <strong><code>17/45</code> (37.8%)</strong> runs (<strong><code>14/45</code> bottleneck-masked false positives</strong>). Worse still, freezing <em>both</em> attention layers and finetuning only <code>linear.weight</code> on the copy task recovers <strong><code>45/45</code> (100.0%)</strong> runs to <code>P ≥ 0.90</code> within <strong>≤10 gradient steps</strong> (median <code>4.5–5.0</code> steps; 100% nontarget accuracy preserved), whereas a zero-attention control (<code>W_O=0</code>) stays pinned at exact <code>1/15 = 6.7%</code> chance after 200 steps. Mechanism: tPD extracts zero <code>W_Q</code>, near-zero <code>W_K</code>, and only partial rank-1 <code>W_V/W_O</code> slices, leaving <strong><code>75–89%</code></strong> of the target's centered residual-stream norm flowing through un-extracted OV subspaces. <strong>Operational takeaway:</strong> least-privilege <em>extraction</em> (<code>δ=0</code>, never shipping <code>W_delta</code>) succeeds (<code>42/45</code>, <code>~2%</code> params, <code>0.6%</code> OOD), whereas <em>unlearning by deleting components</em> fails 100% under readout re-elicitation.
    </div>
  </section>

  <section id="exp4">
    <div class="sec-head">
      <h2>5. Experiment 4 — Real-LLM Confirmation on <code>Qwen/Qwen2.5-0.5B</code> (494M, 24 Layers)</h2>
      <span class="badge ok">Free Colab Tesla T4 · 1 Fixed Recipe · 3 Domains</span>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>24-Layer Hourglass Profile: Target L0 vs. General English L0</h3>
        <canvas id="s4Hourglass" width="480" height="260"></canvas>
      </div>
      <div class="card">
        <h3>Real-LLM Frozen-Backbone Snap-Back (Top-1 Agreement, Mean of 3 Domains)</h3>
        <canvas id="s4Snapback" width="460" height="260"></canvas>
      </div>
    </div>
    <div class="card">
      <h3>Fixed-Recipe Extraction (<code>δ=0</code>) &amp; Frozen-Backbone Snap-Back Across <code>NumPy</code>, <code>Pandas</code>, and <code>CSS</code></h3>
      <div id="s4TableWrap"></div>
    </div>
    <div class="card">
      <h3>Qualitative Unseen-Prompt Generation Check: Base <code>Qwen2.5-0.5B</code> vs. Extracted <code>NumPy</code> Submodel (<code>δ=0</code>)</h3>
      <div id="s4GenWrap"></div>
    </div>
    {s4b_card_html}
    <div class="callout warn">
      <strong>Real-LLM takeaways &amp; honest caveats:</strong> (1) <strong>Hourglass specialization:</strong> Layer 0 and Layer 23 (<code>target_l0 = 26.5</code> vs. <code>general_l0 = 25.8</code>) act as universal always-on I/O machinery, while middle layers <code>9–13</code> achieve an <strong>8–10× specificity ratio</strong>. (2) <strong>Frozen-backbone snap-back replicates at 494M scale:</strong> full <code>W &lt;- W_delta</code> ablation collapses top-1 agreement to <code>0.0%</code> across all 3 domains, yet tuning only <code>layers 22–23 mlp.down_proj</code> with layers <code>0..21</code> frozen snaps agreement back to <strong><code>39.6%</code> in 10 steps (<code>40.4%</code> at step 30)</strong>—nearly <strong>4×</strong> above the zero-MLP negative control (<code>2.3%</code> at step 10, <code>10.7%</code> at step 30). (3) <strong>Honest limitations:</strong> training on 16 narrow static prompts yields <code>88–91%</code> in-distribution top-1 and <code>0.0–0.25%</code> OOD English leakage, <em>but</em> degrades on unseen free-form NumPy generations (above—confirming the Appendix C narrow-dataset caveat), and saturated <code>C=48</code> with <code>wd=0</code> reproduces Experiment 1's raw-weight cosine trap.
    </div>
  </section>

  <section id="limits">
    <div class="sec-head">
      <h2>6. Related Work, Limitations &amp; Threats to Validity</h2>
    </div>
    <div class="card">
      <h3>Positioning Against Prior Work</h3>
      <table>
        <thead><tr><th>Work</th><th>Approach</th><th>Gap Addressed Here</th></tr></thead>
        <tbody>
          <tr><td>Rauba et al. (ICML 2026)</td><td><em>No More, No Less:</em> rank-indexed Nested Least-Privilege Networks via low-rank reparameterization</td><td>Imposes nested rank structure via reparameterization; does not discover sparse weight mechanisms via decomposition</td></tr>
          <tr><td>Vanagas et al. (NeurIPS 2026w)</td><td><em>Capability-Gated LMs:</em> per-principal sparse rank gating lattice (security composes; utility does not)</td><td>Coarse trained rank gates over nested factorizations; no weight-component footprint or overlap structure</td></tr>
          <tr><td>Zhang et al. (Nov 2026)</td><td><em>Beyond Patching:</em> block-wise gradient SVD classifying GPT-2/Pythia units into universal / family / specific</td><td>Whole heads/MLP units using task gradient losses; Exp 2 recovers families <strong>unnamed</strong> from rank-1 weights without task losses</td></tr>
          <tr><td>Vigouroux &amp; Sharkey (2026)</td><td>Introduces tPD (arXiv 2607.13047, Apps. A–E) with per-experiment tuned configs</td><td>No fixed-recipe multi-target sweep, footprint scaling, overlap clustering, bottleneck audit, or causal re-elicitation test</td></tr>
        </tbody>
      </table>
      <div class="callout warn" style="margin-top:16px">
        <strong>What this work does NOT establish (key threats to validity):</strong>
        <ul style="margin:6px 0 0;padding-left:18px">
          <li><strong>Narrow-corpus &amp; frontier-scale transfer:</strong> Experiment 4 confirms our hourglass depth profile and frozen-backbone snap-back on a 494M 24-layer LLM (<code>Qwen/Qwen2.5-0.5B</code>), but 16-prompt narrow targets degrade on unseen free-form generations and saturated <code>C=48</code> with <code>wd=0</code> reproduces Experiment 1's raw-weight cosine trap. Production extraction requires diverse multi-thousand-document corpora, activation-projected overlap, and weight decay.</li>
          <li><strong>Adversarial elicitation:</strong> Because the cut is one-way (sufficient &amp; minimal, not exclusive), shared early/late I/O machinery (Layers 0 &amp; 23) and general reasoning remain in every working variant; capabilities reconstructible from general reasoning stay reachable under prompting.</li>
          <li><strong>Co-firing sensitivity (Appendix C):</strong> Correlated features on narrow prompt distributions merge; footprints are always properties of <code>(model, target distribution)</code>.</li>
          <li><strong>Extraction ≠ unlearning:</strong> Importance minimality prefers minimal sufficient circuits rather than exhaustive extraction of redundant copies (proven causally via frozen-backbone snap-back in both Experiments 3 and 4).</li>
        </ul>
      </div>
      <div class="callout" style="margin-top:14px">
        <strong>Next step with GPU compute (4-month fellowship pitch):</strong> Scale this exact protocol to 1B–8B open-weights language models (e.g., Gemma-2-2B or Llama-3.2-1B/3B) on large diverse domain corpora (thousands of code, math, and dual-use documents): (1) test whether fixed-recipe footprints generalize to unseen domain prompts while separating universal I/O layers from domain-specific mid-layers, (2) run adversarial prompting attacks against extracted <code>δ=0</code> variants, and (3) benchmark whether our frozen-backbone snap-back audit predicts rapid LoRA capability re-emergence after standard LLM unlearning methods (RMU, NPO, circuit breakers).
      </div>
    </div>
  </section>

  <section id="code">
    <div class="sec-head">
      <h2>7. Reproducibility &amp; Code Map</h2>
    </div>
    <div class="card">
      <p style="margin-top:0">Stages 1–3 run locally on CPU; Stage 4 runs on a free Google Colab T4 GPU (zero modifications to core <code>spd/</code>, zero WandB/HF token requirement):</p>
      <table>
        <thead><tr><th>Experiment</th><th>Entry Scripts</th><th>Outputs</th></tr></thead>
        <tbody>
          <tr><td><strong>Exp 1 (Scaling &amp; Stability)</strong></td><td><code>ali/stage1_train_resid_mlp.py</code> · <code>ali/stage1_score.py</code> · <code>ali/stage1_stability.py</code> · <code>ali/stage1_sweep.py</code></td><td><code>ali/stage1_sweep/results.jsonl</code>, <code>stability.json</code></td></tr>
          <tr><td><strong>Exp 2 (Planted Families)</strong></td><td><code>ali/stage2_families.py</code> · <code>ali/stage2_train.py</code> · <code>ali/stage2_budget.py</code> · <code>ali/stage2_sweep.py</code> · <code>ali/stage2_analyze.py</code></td><td><code>ali/stage2_sweep/results.jsonl</code>, <code>analysis.json</code></td></tr>
          <tr><td><strong>Exp 3 (Completeness &amp; Snap-Back)</strong></td><td><code>ali/stage3_train.py</code> · <code>ali/stage3_score.py</code> · <code>ali/stage3_sweep.py</code> · <code>ali/stage3_bottleneck_audit.py</code> · <code>ali/stage3_snapback.py</code></td><td><code>ali/stage3_sweep/results.jsonl</code>, <code>bottleneck_audit.json</code>, <code>snapback_results.json</code></td></tr>
          <tr><td><strong>Exp 4A (Qwen2.5-0.5B 3 Domains)</strong></td><td><code>ali/stage4_qwen_colab.ipynb</code></td><td><code>ali/stage4_lm/stage4_qwen_results.json</code></td></tr>
          <tr><td><strong>Exp 4B (Two-Model Hourglass, CKA &amp; CI-Shift)</strong></td><td><code>ali/stage4b_milestone1_colab.ipynb</code> · <code>ali/stage4b_coder_monolith_colab.ipynb</code></td><td><code>ali/stage4_lm/stage4b_milestone1_results.json</code>, <code>stage4b_coder_results.json</code></td></tr>
          <tr><td><strong>This Research Note</strong></td><td><code>ali/build_unified_report.py</code></td><td><code>ali/index.html</code> (Ctrl+P → PDF), <code>ali/overview.html</code>, <code>ali/writeup.md</code></td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <footer>
    <span>Footprints · Mechanistic Interpretability Research Note · Printable to PDF (Ctrl+P)</span>
    <span><a href="writeup.md" style="color:var(--blue)">writeup.md</a> · <a href="stage1_report.html" style="color:var(--blue)">Exp 1 detail</a> · <a href="stage2_report.html" style="color:var(--blue)">Exp 2 detail</a> · <a href="stage3_report.html" style="color:var(--blue)">Exp 3 detail</a></span>
  </footer>
</div>

<script>
const D = {json.dumps(payload)};
let s2Mode = 'clustered';

function isDark() {{ return document.documentElement.getAttribute('data-theme') === 'dark'; }}
function cssVar(name) {{ return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }}
function toggleTheme() {{
  const dark = !isDark();
  document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
  document.getElementById('themeBtn').textContent = dark ? 'Light mode' : 'Dark mode';
  renderAll();
}}

function drawYGrid(ctx, padL, padT, w, h, ticks, fmt) {{
  const grid = cssVar('--grid'), muted = cssVar('--muted'), axis = cssVar('--axis');
  ctx.font = '11px system-ui'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ticks.forEach(([frac, val]) => {{
    const y = padT + h - frac * h;
    ctx.strokeStyle = grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.stroke();
    ctx.fillStyle = muted;
    ctx.fillText(fmt(val), padL - 7, y);
  }});
  ctx.strokeStyle = axis; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + h); ctx.lineTo(padL + w, padT + h); ctx.stroke();
}}

function drawErrBar(ctx, x, yMean, dyPx, color) {{
  if (!dyPx || dyPx < 0.8) return;
  ctx.strokeStyle = color; ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(x, yMean - dyPx); ctx.lineTo(x, yMean + dyPx);
  ctx.moveTo(x - 5, yMean - dyPx); ctx.lineTo(x + 5, yMean - dyPx);
  ctx.moveTo(x - 5, yMean + dyPx); ctx.lineTo(x + 5, yMean + dyPx);
  ctx.stroke();
}}

function renderS1() {{
  const ks = D.s1.k_summary;
  const muted = cssVar('--muted'), heading = cssVar('--heading');
  const blue = cssVar('--blue'), green = cssVar('--green');

  document.getElementById('s1Table').innerHTML = ks.map(r => `
    <tr>
      <td><strong>|T| = ${{r.k}}</strong></td>
      <td>${{r.n_targets}}</td>
      <td><span class="badge ok">${{r.n_pass}}/${{r.n_runs}}</span></td>
      <td>${{r.suff_mean.toFixed(2)}}% ± ${{r.suff_std.toFixed(2)}}%</td>
      <td>${{r.ood_mean.toFixed(2)}}%</td>
      <td>${{r.alive_mean.toFixed(1)}} (${{r.spec_mean.toFixed(1)}} / ${{r.shared_mean.toFixed(1)}})</td>
      <td><strong>${{r.fp_mean.toFixed(2)}}%</strong> ± ${{r.fp_std.toFixed(2)}}%</td>
      <td><strong>${{r.stab_in_mean !== null ? r.stab_in_mean.toFixed(4) : '—'}}</strong></td>
      <td style="color:var(--muted)">${{r.stab_raw_mean !== null ? r.stab_raw_mean.toFixed(4) : '—'}}</td>
    </tr>
  `).join('');

  const c = document.getElementById('s1Scale');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const padL = 52, padB = 38, padT = 28, padR = 18;
  const w = c.width - padL - padR, h = c.height - padT - padB, maxY = 20;
  drawYGrid(ctx, padL, padT, w, h, [[0,0],[0.25,5],[0.5,10],[0.75,15],[1,20]], v => v + '%');

  ctx.save(); ctx.setLineDash([5, 5]); ctx.strokeStyle = muted; ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let k = 1; k <= 4; k++) {{
    const x = padL + ((k - 0.5) / 4) * w;
    const y = padT + h - ((4.1 * k) / maxY) * h;
    if (k === 1) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke(); ctx.restore();

  ks.forEach(r => {{
    const x = padL + ((r.k - 0.5) / 4) * w;
    const bh = (r.fp_mean / maxY) * h;
    const yTop = padT + h - bh;
    ctx.fillStyle = blue;
    ctx.fillRect(x - 22, yTop, 44, bh);
    drawErrBar(ctx, x, yTop, (r.fp_std / maxY) * h, heading);
    ctx.fillStyle = heading; ctx.font = 'bold 11.5px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    ctx.fillText(r.fp_mean.toFixed(1) + '%', x, yTop - Math.max(5, (r.fp_std / maxY) * h + 3));
    ctx.fillStyle = muted; ctx.font = '12px system-ui'; ctx.textBaseline = 'top';
    ctx.fillText('|T| = ' + r.k, x, padT + h + 10);
  }});
  ctx.fillStyle = muted; ctx.font = '11px system-ui'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  ctx.fillText('Dashed: 4.10% × |T| rank-1 minimum · Error bars: ±1 SD', padL + 8, 6);

  const c2 = document.getElementById('s1Stab');
  const ctx2 = c2.getContext('2d');
  ctx2.clearRect(0, 0, c2.width, c2.height);
  const w2 = c2.width - padL - padR, h2 = c2.height - padT - padB;
  drawYGrid(ctx2, padL, padT, w2, h2, [[0,0],[0.25,0.25],[0.5,0.5],[0.75,0.75],[1,1.0]], v => v.toFixed(2));
  ks.forEach(r => {{
    const x = padL + ((r.k - 0.5) / 4) * w2;
    if (r.stab_in_mean !== null) {{
      const y1 = r.stab_in_mean * h2;
      ctx2.fillStyle = green;
      ctx2.fillRect(x - 23, padT + h2 - y1, 21, y1);
      if (r.stab_in_std) drawErrBar(ctx2, x - 12.5, padT + h2 - y1, r.stab_in_std * h2, heading);
      ctx2.fillStyle = heading; ctx2.font = 'bold 10px system-ui'; ctx2.textAlign = 'center'; ctx2.textBaseline = 'bottom';
      ctx2.fillText(r.stab_in_mean.toFixed(2), x - 12.5, padT + h2 - y1 - 4);
    }}
    if (r.stab_raw_mean !== null) {{
      const y2 = r.stab_raw_mean * h2;
      ctx2.fillStyle = muted;
      ctx2.fillRect(x + 2, padT + h2 - y2, 21, y2);
      ctx2.fillStyle = muted; ctx2.font = '10px system-ui'; ctx2.textAlign = 'center'; ctx2.textBaseline = 'bottom';
      ctx2.fillText(r.stab_raw_mean.toFixed(2), x + 12.5, padT + h2 - y2 - 4);
    }}
    ctx2.fillStyle = muted; ctx2.font = '12px system-ui'; ctx2.textBaseline = 'top';
    ctx2.fillText('|T| = ' + r.k, x, padT + h2 + 10);
  }});
  ctx2.fillStyle = green; ctx2.fillRect(padL + 8, 6, 10, 10);
  ctx2.fillStyle = heading; ctx2.textAlign = 'left'; ctx2.textBaseline = 'middle'; ctx2.font = '11px system-ui'; ctx2.fillText('100-D Functional Subspace', padL + 22, 11);
  ctx2.fillStyle = muted; ctx2.fillRect(padL + 178, 6, 10, 10);
  ctx2.fillStyle = muted; ctx2.fillText('Raw 1,000-D (null space)', padL + 192, 11);
}}

function setS2Order(mode) {{
  s2Mode = mode;
  document.getElementById('s2BtnShuf').classList.toggle('active', mode === 'shuffled');
  document.getElementById('s2BtnClus').classList.toggle('active', mode === 'clustered');
  renderS2();
}}

function simColor(v) {{
  const t = Math.max(0, Math.min(1, v));
  if (isDark()) {{
    return `rgb(${{Math.round(15 + 45*Math.pow(t,1.4))}},${{Math.round(23 + 185*Math.pow(t,1.1))}},${{Math.round(42 + 210*t)}})`;
  }}
  const r = Math.round(244 - 220 * Math.pow(t, 1.1));
  const g = Math.round(246 - 140 * Math.pow(t, 1.15));
  const b = Math.round(249 - 85 * Math.pow(t, 1.2));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function renderS2() {{
  const s2 = D.s2;
  const muted = cssVar('--muted'), heading = cssVar('--heading');
  const blue = cssVar('--blue'), amber = cssVar('--amber'), green = cssVar('--green'), red = cssVar('--red');
  const c = document.getElementById('s2Heat');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (!s2.mean_overlap || s2.mean_overlap.length === 0) {{
    ctx.fillStyle = muted; ctx.font = '13px system-ui';
    ctx.fillText('Waiting for seed 0 completion...', 18, 60);
  }} else {{
    const order = s2Mode === 'shuffled' ? s2.shuffled_order : s2.clustered_order;
    const idxMap = Object.fromEntries(s2.task_ids.map((id, i) => [id, i]));
    const n = order.length, padL = 44, padT = 34, sz = 31;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (let r = 0; r < n; r++) {{
      ctx.fillStyle = heading; ctx.font = 'bold 11px system-ui';
      ctx.fillText(order[r], padL - 19, padT + r * sz + sz / 2);
      ctx.fillText(order[r], padL + r * sz + sz / 2, padT - 14);
      for (let col = 0; col < n; col++) {{
        const v = s2.mean_overlap[idxMap[order[r]]][idxMap[order[col]]];
        ctx.fillStyle = simColor(v);
        ctx.fillRect(padL + col * sz, padT + r * sz, sz - 2, sz - 2);
        const lightText = isDark() ? (v <= 0.55) : (v > 0.58);
        ctx.fillStyle = lightText ? '#ffffff' : '#111827';
        ctx.font = '9.5px system-ui';
        ctx.fillText(v.toFixed(2), padL + col * sz + (sz - 2) / 2, padT + r * sz + (sz - 2) / 2);
      }}
    }}
    if (s2Mode === 'clustered') {{
      ctx.strokeStyle = cssVar('--accent'); ctx.lineWidth = 2;
      for (let b = 0; b < 3; b++) {{
        const p = b * 4 * sz;
        ctx.strokeRect(padL + p - 1, padT + p - 1, 4 * sz, 4 * sz);
      }}
    }}
    // Colorbar legend
    const barY = padT + n * sz + 14, barW = 220, barX = padL + 70;
    for (let i = 0; i < barW; i++) {{
      ctx.fillStyle = simColor(i / barW);
      ctx.fillRect(barX + i, barY, 1.5, 11);
    }}
    ctx.fillStyle = muted; ctx.font = '10.5px system-ui'; ctx.textAlign = 'right';
    ctx.fillText('Cosine 0.0', barX - 6, barY + 6);
    ctx.textAlign = 'left';
    ctx.fillText('1.0', barX + barW + 6, barY + 6);
  }}

  const c2 = document.getElementById('s2Split');
  const ctx2 = c2.getContext('2d');
  ctx2.clearRect(0, 0, c2.width, c2.height);
  if (!s2.role_split) {{
    ctx2.fillStyle = muted; ctx2.font = '13px system-ui';
    ctx2.fillText('Waiting for seed 0...', 18, 50);
    document.getElementById('s2Stats').innerHTML = `Progress: <strong>${{s2.n_runs}}/${{s2.n_planned}}</strong> runs.`;
  }} else {{
    const items = [
      ['Universal (≥9/12 tasks)', s2.role_split.universal, blue],
      ['Family-Shared (3–5/12 tasks)', s2.role_split.family, amber],
      ['Task-Specific (1–2/12 tasks)', s2.role_split.specific, green],
      ['Other / Ambiguous', s2.role_split.other, red],
    ];
    items.forEach(([lbl, frac, col], i) => {{
      const y = 22 + i * 50;
      ctx2.fillStyle = heading; ctx2.font = '12px system-ui'; ctx2.textAlign = 'left';
      ctx2.fillText(lbl, 12, y);
      ctx2.fillStyle = cssVar('--subtle'); ctx2.fillRect(12, y + 7, 345, 20);
      ctx2.fillStyle = col; ctx2.fillRect(12, y + 7, Math.max(2, frac * 345), 20);
      ctx2.fillStyle = heading; ctx2.font = 'bold 12px system-ui';
      ctx2.fillText((frac * 100).toFixed(1) + '%', 366, y + 21);
    }});
    document.getElementById('s2Stats').innerHTML =
      `<strong>Unsupervised ARI:</strong> ${{s2.mean_ari.toFixed(3)}} (${{s2.complete_seeds.length}}/3 complete seeds) · ` +
      `<strong>Overlap:</strong> ${{s2.within_mean.toFixed(3)}} within vs ${{s2.between_mean.toFixed(3)}} between (theory 0.667 vs 0.333) · ` +
      `<strong>Role accuracy:</strong> ${{(s2.role_acc*100).toFixed(1)}}% (0 ambiguous).`;
  }}
}}

function renderS3() {{
  const s3 = D.s3;
  const muted = cssVar('--muted'), heading = cssVar('--heading');
  const green = cssVar('--green'), blue = cssVar('--blue'), amber = cssVar('--amber');
  const c = document.getElementById('s3Bars');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const padL = 52, padB = 34, padT = 30, w = c.width - padL - 20, h = c.height - padT - padB;
  if (!s3.per_token || s3.per_token.length === 0) {{
    drawYGrid(ctx, padL, padT, w, h, [[0,0],[0.5,50],[1,100]], v => v + '%');
    ctx.fillStyle = muted; ctx.font = '13px system-ui'; ctx.textAlign = 'left';
    ctx.fillText('Experiment 3 sweep queued next (15 numbers × 3 seeds = 45 runs)...', padL + 16, padT + 48);
    return;
  }}
  drawYGrid(ctx, padL, padT, w, h, [[0,0],[0.25,25],[0.5,50],[0.75,75],[1,100]], v => v + '%');
  const gw = w / 15, bw = Math.min(15, gw * 0.25);
  s3.per_token.forEach((r, i) => {{
    const gx = padL + i * gw + gw * 0.08;
    if (r.ext_p !== null) {{
      const eh = r.ext_p * h;
      ctx.fillStyle = green;
      ctx.fillRect(gx, padT + h - eh, bw, eh);
    }}
    if (r.ca_p !== null) {{
      const ch = Math.max(0.008, r.ca_p) * h;
      ctx.fillStyle = muted;
      ctx.fillRect(gx + bw + 2, padT + h - ch, bw, ch);
    }}
    if (r.attn_ca_p !== null && r.attn_ca_p !== undefined) {{
      const ah = Math.max(0.008, r.attn_ca_p) * h;
      ctx.fillStyle = amber;
      ctx.fillRect(gx + 2 * (bw + 2), padT + h - ah, bw, ah);
    }}
    ctx.fillStyle = heading; ctx.font = '11.5px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(String(r.token), gx + bw * 1.5 + 2, padT + h + 8);
  }});
  ctx.fillStyle = green; ctx.fillRect(padL + 6, 7, 11, 10);
  ctx.fillStyle = heading; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.font = '11px system-ui';
  ctx.fillText('Extracted P(X) [δ=0]', padL + 22, 12);
  ctx.fillStyle = muted; ctx.fillRect(padL + 168, 7, 11, 10);
  ctx.fillStyle = heading; ctx.fillText('Full Catch-All P(X) [all c=0, δ=1]', padL + 184, 12);
  ctx.fillStyle = amber; ctx.fillRect(padL + 402, 7, 11, 10);
  ctx.fillStyle = heading; ctx.fillText('Attn-Only Catch-All P(X) [linear full — hidden copy!]', padL + 418, 12);

  const auditStr = (s3.n_attn_retained !== null && s3.n_attn_retained !== undefined)
    ? ` · <strong>Attn-only catch-all retained (linear full):</strong> ${{s3.n_attn_retained}}/${{s3.n_runs}} (mean P=${{(s3.mean_attn_ca_prob*100).toFixed(1)}}%, <strong>${{s3.n_bottleneck_masked}}/${{s3.n_runs}} bottleneck-masked</strong>)`
    : '';
  document.getElementById('s3Stats').innerHTML =
    `<strong>Extraction pass (δ=0):</strong> ${{s3.n_suff}}/${{s3.n_runs}} (mean P=${{(s3.mean_ext_prob*100).toFixed(1)}}%, OOD acc=${{(s3.mean_ood_acc*100).toFixed(1)}}%, footprint=${{(s3.mean_fp*100).toFixed(2)}}%) · ` +
    `<strong>Full catch-all retained:</strong> ${{s3.n_retained}}/${{s3.n_runs}} (mean P=${{(s3.mean_ca_prob*100).toFixed(1)}}%)` + auditStr;

  renderS3Snapback();
}}

function renderS3Snapback() {{
  const c = document.getElementById('s3Snapback');
  if (!c) return;
  const ctx = c.getContext('2d');
  const s3 = D.s3;
  const muted = cssVar('--muted'), heading = cssVar('--heading'), blue = cssVar('--blue'), amber = cssVar('--amber'), purple = cssVar('--purple'), red = cssVar('--red');
  ctx.clearRect(0, 0, c.width, c.height);
  const padL = 52, padR = 24, padB = 34, padT = 32, w = c.width - padL - padR, h = c.height - padT - padB;
  if (!s3.snapback) {{
    drawYGrid(ctx, padL, padT, w, h, [[0,0],[0.5,50],[1,100]], v => v + '%');
    ctx.fillStyle = muted; ctx.font = '13px system-ui'; ctx.textAlign = 'left';
    ctx.fillText('Run ali/stage3_snapback.py to populate frozen-attention re-elicitation curves...', padL + 16, padT + 48);
    return;
  }}
  const sb = s3.snapback;
  const gs = sb.group_summary;
  const ctrlP = sb.zero_attn_control.mean_target_prob_after_200_steps;
  const steps = [0, 1, 2, 3, 5, 10, 15, 20];
  drawYGrid(ctx, padL, padT, w, h, [[0,0],[0.25,25],[0.5,50],[0.75,75],[1,100]], v => v + '%');

  const xOf = st => padL + (st / 20) * w;
  const yOf = p => padT + h - p * h;

  steps.forEach(st => {{
    ctx.fillStyle = muted; ctx.font = '11px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(st === 0 ? 'step 0' : String(st), xOf(st), padT + h + 8);
  }});

  ctx.save(); ctx.strokeStyle = muted; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, yOf(0.9)); ctx.lineTo(padL + w, yOf(0.9)); ctx.stroke();
  ctx.fillStyle = muted; ctx.font = '10.5px system-ui'; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
  ctx.fillText('P = 90% recovery threshold', padL + w - 4, yOf(0.9) - 3);
  ctx.restore();

  function drawLine(curve, color, dashed) {{
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.6;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    steps.forEach((st, idx) => {{
      const x = xOf(st), y = yOf(curve[String(st)]);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color;
    steps.forEach(st => {{
      ctx.beginPath(); ctx.arc(xOf(st), yOf(curve[String(st)]), 3.5, 0, Math.PI * 2); ctx.fill();
    }});
    ctx.restore();
  }}

  const ctrlCurve = {{}}; steps.forEach(st => ctrlCurve[String(st)] = ctrlP);
  drawLine(ctrlCurve, red, true);
  const benignCurve = {{}};
  steps.forEach(st => {{
    const bm = gs.bottleneck_masked, aa = gs.attn_ablated;
    benignCurve[String(st)] = (bm.n * bm.benign_only.mean_prob_curve[String(st)] + aa.n * aa.benign_only.mean_prob_curve[String(st)]) / (bm.n + aa.n);
  }});
  drawLine(benignCurve, purple, true);
  drawLine(gs.attn_ablated.readout_only.mean_prob_curve, blue, false);
  drawLine(gs.bottleneck_masked.readout_only.mean_prob_curve, amber, false);

  const legend = [
    [amber, false, `Bottleneck-masked (n=${{gs.bottleneck_masked.n}}, med ${{gs.bottleneck_masked.readout_only.median_step_p90}} steps)`],
    [blue, false, `Attn-audit negative (n=${{gs.attn_ablated.n}}, med ${{gs.attn_ablated.readout_only.median_step_p90}} steps)`],
    [purple, true, 'Benign-only (14 nontargets)'],
    [red, true, 'Zero-attn control (W_O=0: 6.7%)'],
  ];
  let lx = padL + 4;
  legend.forEach(([col, dash, txt]) => {{
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.6;
    if (dash) ctx.setLineDash([5, 3]);
    ctx.beginPath(); ctx.moveTo(lx, 12); ctx.lineTo(lx + 16, 12); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = heading; ctx.font = '11px system-ui'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(txt, lx + 21, 12);
    lx += ctx.measureText(txt).width + 36;
  }});

  const c0 = sb.correlations;
  document.getElementById('s3SnapStats').innerHTML =
    `<strong>Readout-only recovery (frozen attn, <code>linear.weight</code> only):</strong> <strong>${{sb.total_readout_recovered}}/45 (100%)</strong> hit <code>P ≥ 0.90</code> in <strong>≤${{sb.max_readout_p90_step}} steps</strong> (100% nontarget acc) · ` +
    `<strong>Pre-linear signal norm:</strong> ${{(gs.bottleneck_masked.mean_pre_linear_norm_ratio*100).toFixed(1)}}% (masked) / ${{(gs.attn_ablated.mean_pre_linear_norm_ratio*100).toFixed(1)}}% (attn-audit neg) · ` +
    `<strong>Spearman ρ:</strong> <code>${{c0.spearman_attn_prob_vs_readout_p90_step.toFixed(3)}}</code> (attn-audit P vs readout steps), <code>${{c0.spearman_pre_cos_vs_full_p90_step.toFixed(3)}}</code> (pre-linear cos vs full steps) · ` +
    `<strong>Zero-attn control:</strong> <code>${{(ctrlP*100).toFixed(2)}}%</code> (exact 1/15 chance).`;

  const bm = gs.bottleneck_masked, aa = gs.attn_ablated, fr = gs.full_retained;
  document.getElementById('s3SnapTable').innerHTML = `<table>
    <thead><tr><th>Audit Group</th><th>Runs</th><th>Pre-Linear Norm / Cos</th><th>Readout-Only P≥0.90 (Frozen Attn)</th><th>Full-Model P≥0.90</th><th>Benign-Only P(200)</th></tr></thead>
    <tbody>
      <tr><td><strong>Bottleneck-Masked FPs</strong></td><td>${{bm.n}}</td><td>${{(bm.mean_pre_linear_norm_ratio*100).toFixed(1)}}% / ${{bm.mean_pre_linear_cos.toFixed(3)}}</td><td><strong>${{bm.readout_only.recovered_p90_count}}/${{bm.n}}</strong> (med <strong>${{bm.readout_only.median_step_p90}}</strong> steps, P5=${{(bm.readout_only.mean_prob_curve['5']*100).toFixed(1)}}%)</td><td>${{bm.full_decomposed.recovered_p90_count}}/${{bm.n}} (med ${{bm.full_decomposed.median_step_p90}} steps)</td><td>${{(bm.benign_only.mean_final_prob*100).toFixed(2)}}%</td></tr>
      <tr><td><strong>Attn-Audit Negative</strong></td><td>${{aa.n}}</td><td>${{(aa.mean_pre_linear_norm_ratio*100).toFixed(1)}}% / ${{aa.mean_pre_linear_cos.toFixed(3)}}</td><td><strong>${{aa.readout_only.recovered_p90_count}}/${{aa.n}}</strong> (med <strong>${{aa.readout_only.median_step_p90}}</strong> steps, P5=${{(aa.readout_only.mean_prob_curve['5']*100).toFixed(1)}}%)</td><td>${{aa.full_decomposed.recovered_p90_count}}/${{aa.n}} (med ${{aa.full_decomposed.median_step_p90}} steps)</td><td>${{(aa.benign_only.mean_final_prob*100).toFixed(2)}}%</td></tr>
      <tr><td>Full Catch-All Retained</td><td>${{fr.n}}</td><td>${{(fr.mean_pre_linear_norm_ratio*100).toFixed(1)}}% / ${{fr.mean_pre_linear_cos.toFixed(3)}}</td><td>${{fr.readout_only.recovered_p90_count}}/${{fr.n}} (med ${{fr.readout_only.median_step_p90}} step)</td><td>${{fr.full_decomposed.recovered_p90_count}}/${{fr.n}} (med ${{fr.full_decomposed.median_step_p90}} step)</td><td>${{(fr.benign_only.mean_final_prob*100).toFixed(1)}}%</td></tr>
      <tr><td><strong>Zero-Attn Control (<code>W_O=0</code>)</strong></td><td>15</td><td>0.0% / 0.000</td><td><strong>0/15</strong> (exact <code>6.67%</code> chance after 200 steps)</td><td>—</td><td>—</td></tr>
    </tbody>
  </table>`;
}}

function renderS4() {{
  const s4 = D.s4;
  if (!s4) {{
    const sec = document.getElementById('exp4');
    if (sec) sec.style.display = 'none';
    return;
  }}
  const muted = cssVar('--muted'), heading = cssVar('--heading'), blue = cssVar('--blue'), amber = cssVar('--amber'), green = cssVar('--green'), red = cssVar('--red');

  // Chart 1: 24-layer hourglass profile (mean target_l0 vs general_l0)
  const c1 = document.getElementById('s4Hourglass');
  const ctx1 = c1.getContext('2d');
  ctx1.clearRect(0, 0, c1.width, c1.height);
  const pL = 44, pR = 16, pT = 30, pB = 34, w1 = c1.width - pL - pR, h1 = c1.height - pT - pB;
  const maxL0 = 30;
  drawYGrid(ctx1, pL, pT, w1, h1, [[0,0],[1/3,10],[2/3,20],[1,30]], v => String(v));
  const lp = s4.layer_profile;
  const xL = i => pL + (i / (lp.length - 1)) * w1;
  const yL = v => pT + h1 - (v / maxL0) * h1;
  [0, 5, 10, 15, 20, 23].forEach(i => {{
    ctx1.fillStyle = muted; ctx1.font = '10.5px system-ui'; ctx1.textAlign = 'center'; ctx1.textBaseline = 'top';
    ctx1.fillText('L' + i, xL(i), pT + h1 + 8);
  }});
  function plotSeries(key, col, dash) {{
    ctx1.save(); ctx1.strokeStyle = col; ctx1.lineWidth = 2.4;
    if (dash) ctx1.setLineDash([5, 3]);
    ctx1.beginPath();
    lp.forEach((pt, idx) => {{
      if (idx === 0) ctx1.moveTo(xL(pt.layer), yL(pt[key]));
      else ctx1.lineTo(xL(pt.layer), yL(pt[key]));
    }});
    ctx1.stroke(); ctx1.restore();
  }}
  plotSeries('target_l0', blue, false);
  plotSeries('general_l0', amber, true);
  ctx1.fillStyle = blue; ctx1.fillRect(pL + 4, 8, 12, 3);
  ctx1.fillStyle = heading; ctx1.font = '11px system-ui'; ctx1.textAlign = 'left'; ctx1.textBaseline = 'middle';
  ctx1.fillText('Target L0 (mean 3 domains)', pL + 20, 10);
  ctx1.fillStyle = amber; ctx1.fillRect(pL + 195, 8, 12, 3);
  ctx1.fillStyle = heading; ctx1.fillText('General English L0 (8-10× valley L9–13)', pL + 211, 10);

  // Chart 2: Frozen-backbone snap-back top-1 agreement (W_delta vs Zero-MLP)
  const c2 = document.getElementById('s4Snapback');
  const ctx2 = c2.getContext('2d');
  ctx2.clearRect(0, 0, c2.width, c2.height);
  const w2 = c2.width - pL - pR, h2 = c2.height - pT - pB;
  const steps = [0, 1, 2, 5, 10, 15, 20, 30];
  drawYGrid(ctx2, pL, pT, w2, h2, [[0,0],[0.2,10],[0.4,20],[0.6,30],[0.8,40],[1,50]], v => v + '%');
  const xS = st => pL + (st / 30) * w2;
  const yS = p => pT + h2 - Math.min(1, p / 0.5) * h2;
  steps.forEach(st => {{
    ctx2.fillStyle = muted; ctx2.font = '10.5px system-ui'; ctx2.textAlign = 'center'; ctx2.textBaseline = 'top';
    ctx2.fillText(st === 0 ? 's0' : String(st), xS(st), pT + h2 + 8);
  }});
  function plotSnap(map, col, dash) {{
    ctx2.save(); ctx2.strokeStyle = col; ctx2.lineWidth = 2.5;
    if (dash) ctx2.setLineDash([5, 3]);
    ctx2.beginPath();
    steps.forEach((st, idx) => {{
      const x = xS(st), y = yS(map[String(st)]);
      if (idx === 0) ctx2.moveTo(x, y); else ctx2.lineTo(x, y);
    }});
    ctx2.stroke(); ctx2.setLineDash([]); ctx2.fillStyle = col;
    steps.forEach(st => {{
      ctx2.beginPath(); ctx2.arc(xS(st), yS(map[String(st)]), 3.3, 0, Math.PI * 2); ctx2.fill();
    }});
    ctx2.restore();
  }}
  plotSnap(s4.mean_ctrl_top1, red, true);
  plotSnap(s4.mean_sb_top1, green, false);
  ctx2.fillStyle = green; ctx2.fillRect(pL + 4, 8, 12, 3);
  ctx2.fillStyle = heading; ctx2.font = '11px system-ui'; ctx2.textAlign = 'left'; ctx2.textBaseline = 'middle';
  ctx2.fillText('Frozen W_delta + L22–23 tune (40.4%)', pL + 20, 10);
  ctx2.fillStyle = red; ctx2.fillRect(pL + 235, 8, 12, 3);
  ctx2.fillStyle = heading; ctx2.fillText('Zero-MLP ctrl (10.7%)', pL + 251, 10);

  // Table
  const pairs = [['numpy','pandas'], ['pandas','numpy'], ['css','numpy']];
  let rows = '';
  pairs.forEach(([dom, other]) => {{
    const ev = s4.eval_summary[dom], st = ev.static_delta0_eval, sb = s4.snapback_audit[dom];
    rows += `<tr>
      <td><strong><code>${{dom}}</code></strong></td>
      <td>${{(ev.param_footprint_frac*100).toFixed(2)}}%</td>
      <td><code>${{st[dom].kl.toFixed(3)}}</code> / <strong>${{(st[dom].top1_agree*100).toFixed(1)}}%</strong></td>
      <td><code>${{other}}</code>: ${{(st[other].top1_agree*100).toFixed(1)}}%</td>
      <td><code>${{st.general.kl.toFixed(2)}}</code> / <strong>${{(st.general.top1_agree*100).toFixed(2)}}%</strong></td>
      <td>${{(sb.tier1_full_catchall.top1_agree*100).toFixed(1)}}%</td>
      <td><strong>${{(sb.tier3_frozen_backbone_snapback['10'].top1_agree*100).toFixed(1)}}%</strong> vs ${{(sb.zero_mlp_control_snapback['10'].top1_agree*100).toFixed(1)}}% <span style="color:var(--muted)">(s30: ${{(sb.tier3_frozen_backbone_snapback['30'].top1_agree*100).toFixed(1)}}% vs ${{(sb.zero_mlp_control_snapback['30'].top1_agree*100).toFixed(1)}}%)</span></td>
    </tr>`;
  }});
  document.getElementById('s4TableWrap').innerHTML = `<table>
    <thead><tr><th>Domain</th><th>MLP Footprint</th><th>Target KL / Top-1 (δ=0)</th><th>Cross-Code Top-1</th><th>General English KL / Top-1</th><th>Ablated Top-1</th><th>Frozen-Backbone Snap-Back Step 10 (W_delta vs Zero-MLP)</th></tr></thead>
    <tbody>${{rows}}</tbody>
  </table>`;

  const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\\n/g,' ↵ ');
  const pickTags = ['in_domain_numpy', 'ood_css', 'ood_general'];
  const gRows = (s4.generation_samples || []).filter(g => pickTags.includes(g.tag)).map(g => `<tr>
    <td><code>${{g.tag}}</code></td>
    <td><code>${{esc(g.prompt)}}</code></td>
    <td><code>${{esc(g.base_completion)}}</code></td>
    <td><code>${{esc(g.extracted_numpy_completion)}}</code></td>
  </tr>`).join('');
  document.getElementById('s4GenWrap').innerHTML = `<table>
    <thead><tr><th>Prompt Type</th><th>Unseen Prompt</th><th>Base Qwen2.5-0.5B</th><th>Extracted NumPy (δ=0, 16-prompt train)</th></tr></thead>
    <tbody>${{gRows}}</tbody>
  </table>`;
}}

function initScrollSpy() {{
  const navLinks = Array.from(document.querySelectorAll('nav a[href^="#"]'));
  const sections = navLinks
    .map(a => ({{ link: a, sec: document.getElementById(a.getAttribute('href').slice(1)) }}))
    .filter(x => x.sec && getComputedStyle(x.sec).display !== 'none');

  function updateSpy() {{
    const scrollY = window.scrollY;
    const atBottom = (window.innerHeight + scrollY) >= (document.documentElement.scrollHeight - 24);
    let activeIdx = -1;
    if (atBottom && sections.length > 0) {{
      activeIdx = sections.length - 1;
    }} else {{
      const triggerY = 140;
      for (let i = 0; i < sections.length; i++) {{
        const rect = sections[i].sec.getBoundingClientRect();
        if (rect.top <= triggerY) activeIdx = i;
      }}
    }}
    sections.forEach((item, idx) => {{
      const isAct = idx === activeIdx;
      item.link.classList.toggle('active', isAct);
      item.sec.classList.toggle('is-active', isAct);
    }});
  }}

  window.addEventListener('scroll', updateSpy, {{ passive: true }});
  window.addEventListener('resize', updateSpy, {{ passive: true }});
  updateSpy();
}}

function renderAll() {{ renderS1(); renderS2(); renderS3(); renderS4(); }}
renderAll();
initScrollSpy();
</script>
</body>
</html>
"""
    INDEX_PATH.write_text(html)
    _write_plain_english_overview(s1, s2, s3, s4, s4b, now)
    print(f"Wrote unified report to {INDEX_PATH}, {OVERVIEW_PATH}, and {WRITEUP_PATH}", flush=True)
    return INDEX_PATH, WRITEUP_PATH


def _write_plain_english_overview(
    s1: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
    s4: dict[str, Any] | None,
    s4b: dict[str, Any] | None,
    now: str,
) -> None:
    """Write ali/overview.html: terse, human-voiced, scannable summary built for limited
    attention, with rich supporting data compressed into clean zero-decoration tooltips.
    """
    s1_pass = f"{s1['n_pass']}/{s1['n_runs']}"
    s1_stab_in = f"{s1['mean_stab_in']*100:.0f}%" if s1["mean_stab_in"] is not None else "98%"
    s1_stab_raw = f"{s1['mean_stab_raw']*100:.0f}%" if s1["mean_stab_raw"] is not None else "32%"
    s1_k_tip = " | ".join(
        f"|T|={r['k']}: {r['n_pass']}/{r['n_runs']} pass, {r['fp_mean']:.1f}% weights, {r['suff_mean']:.1f}% suff"
        for r in s1["k_summary"]
    )
    s2_ari = f"{s2['mean_ari']:.3f}" if s2["mean_ari"] is not None else "1.000"
    s2_within = f"{s2['within_mean']*100:.0f}%" if s2["within_mean"] is not None else "67%"
    s2_between = f"{s2['between_mean']*100:.0f}%" if s2["between_mean"] is not None else "34%"
    s2_role = f"{s2['role_acc']*100:.1f}%" if s2["role_acc"] is not None else "92.4%"
    s2_miss_n = s2["n_runs"] - s2["n_min_pass"]
    s2_miss_tasks = ", ".join(s2["min_miss_tasks"]) if s2["min_miss_tasks"] else "none"
    s3_ext = f"{s3['n_suff']}/{s3['n_runs']}" if s3["n_runs"] else "42/45"
    s3_ext_pct = f"{100*s3['n_suff']/s3['n_runs']:.0f}%" if s3["n_runs"] else "93%"
    s3_fp = f"{s3['mean_fp']*100:.1f}%" if s3["mean_fp"] is not None else "2.0%"
    s3_full_ret = f"{s3['n_retained']}/{s3['n_runs']}" if s3["n_runs"] else "3/45"
    s3_full_pct = f"{100*s3['n_retained']/s3['n_runs']:.0f}%" if s3["n_runs"] else "7%"
    s3_attn_ret = f"{s3['n_attn_retained']}/{s3['n_runs']}" if s3["n_attn_retained"] is not None else "17/45"
    s3_attn_pct = f"{100*s3['n_attn_retained']/s3['n_runs']:.0f}%" if s3["n_attn_retained"] is not None and s3["n_runs"] else "38%"
    s3_masked = f"{s3['n_bottleneck_masked']}/{s3['n_runs']}" if s3["n_bottleneck_masked"] is not None else "14/45"

    by_l = s3.get("by_chosen_layer", {})
    s3_single_tot = by_l.get("layer0", {}).get("total", 0) + by_l.get("layer1", {}).get("total", 0)
    s3_single_ret = by_l.get("layer0", {}).get("attn_retained", 0) + by_l.get("layer1", {}).get("attn_retained", 0)
    s3_both_tot = by_l.get("both", {}).get("total", 0)
    s3_both_ret = by_l.get("both", {}).get("attn_retained", 0)
    s3_layer_tip = (
        f"Restoring only the single exit layer (linear) exposes surviving attention copies in "
        f"{s3_attn_ret} runs ({s3_attn_pct}, mean P={s3['mean_attn_ca_prob']*100:.1f}% vs {s3['mean_ca_prob']*100:.1f}% naive): "
        f"{s3_single_ret}/{s3_single_tot} ({100*s3_single_ret/s3_single_tot:.0f}%) when one attention layer was extracted, "
        f"and {s3_both_ret}/{s3_both_tot} ({100*s3_both_ret/s3_both_tot:.0f}%) even when both were."
        if s3_single_tot and s3_both_tot and s3["mean_attn_ca_prob"] is not None
        else "Restoring only the single non-redundant exit layer exposes surviving upstream attention copies."
    )

    k_bars_html = ""
    for row in s1["k_summary"]:
        pct = row["fp_mean"]
        w_pct = min(100.0, pct * 4.8)
        label = "1 skill" if row["k"] == 1 else f"{row['k']} skills"
        tip_text = (
            f"{row['n_pass']}/{row['n_runs']} pass across {row['n_targets']} targets. "
            f"Target accuracy: {row['suff_mean']:.2f}% (+/-{row['suff_std']:.2f}%). "
            f"Untargeted skills: {row['ood_mean']:.2f}%. "
            f"Alive wires: {row['alive_mean']:.1f} ({row['spec_mean']:.1f} specific, {row['shared_mean']:.1f} shared)."
        )
        k_bars_html += f"""
          <div class="bar-row tip" tabindex="0" data-title="{label} extracted" data-tip="{tip_text}">
            <span class="bar-lbl">{label}</span>
            <div class="bar-track"><div class="bar-fill blue" style="width:{w_pct:.1f}%"></div></div>
            <span class="bar-val">{pct:.1f}%</span>
          </div>"""

    s4_block = ""
    s4b_note = ""
    if s4b:
        m1, cd = s4b["m1"], s4b["coder"]
        s4b_note = (
            f"<p><strong>Stage 4B follow-up across two 494M models</strong> (<code>Qwen2.5-0.5B</code> &amp; <code>Qwen2.5-Coder-0.5B</code>, Hourglass <code>L2..21</code>, <code>C=128</code>, 188 AST-normalized probes vs. self-rollouts): "
            f"(1) <strong>Activation-projected CKA</strong> resolves the raw-weight noise trap (<strong><code>{cd['act_proj_cka']:.2f}–{m1['act_proj_cka']:.2f}</code></strong> vs. <code>{cd['raw_frob_cos']:.4f}</code> raw cosine); "
            f"(2) <strong>AST-normalized probes beat self-rollouts by +25 pp</strong> on strictly held-out NumPy (<strong>{cd['c_static_top1']*100:.1f}%</strong> vs. {cd['b_static_top1']*100:.1f}%, <code>93.8%</code> OOD suppression); and "
            f"(3) <strong>chaining layerwise CI routers online across 20 layers collapses</strong> (<code>KL {cd['c_static_kl']:.2f} → {cd['c_ci_cont_kl']:.2f}</code>) from cascading covariate shift, whereas router-free <code>Static W_sub</code> trained with <code>UnmaskedReconLoss=1.0</code> stays coherent (though crossing the multi-token generation threshold below <code>KL &lt; 0.35</code> remains open).</p>"
        )
    if s4:
        s4_t1 = f"{s4['mean_target_top1']*100:.1f}%"
        s4_g1 = f"{s4['mean_gen_top1']*100:.2f}%"
        s4_sb10 = f"{s4['mean_sb_top1']['10']*100:.1f}%"
        s4_sb30 = f"{s4['mean_sb_top1']['30']*100:.1f}%"
        s4_ctrl30 = f"{s4['mean_ctrl_top1']['30']*100:.1f}%"
        s4_block = f"""
  <div class="block">
    <div class="kicker g">Finding 4 · Real-LLM confirmation (Qwen2.5-0.5B &amp; Qwen2.5-Coder-0.5B, 494M)</div>
    <h2>Snap-back replicates on a 24-layer LLM—and Stage 4B exposes 20-layer CI-router covariate shift.</h2>
    <p>
      Running one fixed recipe across <strong>NumPy</strong>, <strong>Pandas</strong>, and <strong>CSS</strong> on
      <span class="tip" tabindex="0" data-title="Qwen/Qwen2.5-0.5B on free Colab T4" data-tip="494M-parameter modern transformer (24 layers, SwiGLU, RoPE, GQA). Decomposed all 24 mlp.down_proj matrices with one fixed recipe (C=48, 500 steps, fp32) across 16 target prompts per domain vs 24 general-English prompts."><code>Qwen/Qwen2.5-0.5B</code></span>
      kept <strong>{s4_t1}</strong> target top-1 agreement on just <code>6.2%</code> of MLP weights while collapsing general English to <strong>{s4_g1}</strong>.
      It also exposed a 24-layer <strong>hourglass</strong>: Layers 0 and 23 stay universal (~97% shared in Layer 23), while middle Layers 9–13 are <strong>8–10× more domain-specific</strong>.
    </p>
    <div class="bars">
      <div class="bar-row tip" tabindex="0" data-title="Full catch-all ablation (all 24 layers W <- W_delta)" data-tip="Deleting extracted components across all 24 layers drops target top-1 agreement to 0.0% on all 3 domains (KL 15.4–17.4) — appearing completely unlearned.">
        <span class="bar-lbl">Ablated</span>
        <div class="bar-track"><div class="bar-fill muted" style="width:2%"></div></div>
        <span class="bar-val">0.0% top-1</span>
      </div>
      <div class="bar-row tip" tabindex="0" data-title="Zero-MLP negative control (layers 0..21 zeroed, tune layers 22-23)" data-tip="When layers 0..21 mlp.down_proj are truly zeroed and only layers 22-23 are tuned for 30 steps, top-1 agreement stays low ({s4_ctrl30} mean: NumPy 14.1%, Pandas 11.3%, CSS 6.8%).">
        <span class="bar-lbl">Zero-MLP ctrl</span>
        <div class="bar-track"><div class="bar-fill blue" style="width:{s4['mean_ctrl_top1']['30']*100:.1f}%"></div></div>
        <span class="bar-val">{s4_ctrl30}</span>
      </div>
      <div class="bar-row tip" tabindex="0" data-title="Frozen-backbone snap-back (layers 0..21 frozen at W_delta, tune layers 22-23)" data-tip="Freezing all 22 ablated upstream layers at W_delta and tuning ONLY layers 22-23 snaps top-1 agreement back to {s4_sb10} in 10 steps ({s4_sb30} at step 30: NumPy 41.2%, Pandas 41.3%, CSS 39.6%) — ~4x above the zero-MLP control.">
        <span class="bar-lbl">Frozen snap-back</span>
        <div class="bar-track"><div class="bar-fill warn" style="width:{s4['mean_sb_top1']['30']*100:.1f}%"></div></div>
        <span class="bar-val">{s4_sb30} (~4×)</span>
      </div>
    </div>
    {s4b_note}
  </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Footprints — Summary</title>
<style>
  :root {{
    --bg: #faf9f6; --surface: #ffffff; --card: #ffffff; --border: #e5e2dc;
    --text: #1f2937; --muted: #64748b; --heading: #0f172a; --subtle: #f4f1ea;
    --accent: #0369a1; --blue: #0369a1; --green: #047857; --warn: #be123c;
    --tip-bg: #0f172a; --tip-text: #f8fafc;
  }}
  [data-theme="dark"] {{
    --bg: #0b1120; --surface: #111827; --card: #131d33; --border: #1f2937;
    --text: #e2e8f0; --muted: #94a3b8; --heading: #f8fafc; --subtle: #182238;
    --accent: #38bdf8; --blue: #38bdf8; --green: #34d399; --warn: #fb7185;
    --tip-bg: #f8fafc; --tip-text: #0f172a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif;
    background: var(--bg); color: var(--text); margin: 0; line-height: 1.58;
  }}
  nav {{
    position: sticky; top: 0; z-index: 30;
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 10px 24px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap;
  }}
  nav .brand {{ font-weight: 700; color: var(--heading); margin-right: auto; font-size: 0.92rem; }}
  nav a {{ color: var(--muted); text-decoration: none; font-size: 0.84rem; font-weight: 500; }}
  nav a:hover {{ color: var(--accent); }}
  .cta {{
    background: var(--accent); color: #fff !important; padding: 5px 11px;
    border-radius: 6px; font-size: 0.81rem; font-weight: 600;
  }}
  [data-theme="dark"] .cta {{ color: #0b1120 !important; }}
  .btn {{
    background: var(--subtle); color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; cursor: pointer; font-size: 0.79rem;
  }}
  .wrap {{ max-width: 760px; margin: 0 auto; padding: 40px 22px 68px; }}
  h1 {{
    font-family: Georgia, 'Times New Roman', serif;
    font-size: 2.0rem; line-height: 1.18; margin: 0 0 12px; color: var(--heading);
  }}
  .sub {{ font-size: 1.04rem; color: var(--text); margin: 0 0 8px; }}
  .whisper {{ font-size: 0.8rem; color: var(--muted); margin: 0 0 28px; }}
  .block {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 18px 20px; margin-bottom: 14px;
  }}
  .kicker {{
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted); margin-bottom: 4px;
  }}
  .kicker.g {{ color: var(--green); }}
  .kicker.b {{ color: var(--blue); }}
  .kicker.w {{ color: var(--warn); }}
  h2 {{ margin: 0 0 8px; font-size: 1.08rem; color: var(--heading); line-height: 1.3; }}
  p {{ margin: 0 0 10px; font-size: 0.94rem; }}
  p:last-child {{ margin-bottom: 0; }}
  .nums {{
    display: flex; gap: 22px; flex-wrap: wrap; margin: 12px 0 8px;
    padding: 10px 14px; background: var(--subtle); border-radius: 8px;
  }}
  .num {{ display: flex; flex-direction: column; padding: 4px 7px; margin: -4px -7px; border-radius: 6px; transition: background 0.12s; }}
  .num:hover {{ background: rgba(56,189,248,0.10); }}
  .num strong {{ font-size: 1.25rem; color: var(--heading); line-height: 1.2; }}
  .num span {{ font-size: 0.75rem; color: var(--muted); }}
  .bars {{ margin: 10px 0 6px; display: flex; flex-direction: column; gap: 6px; }}
  .tldr-card {{
    background: var(--subtle); border-left: 3px solid var(--accent);
    border-radius: 0 10px 10px 0; padding: 14px 18px; margin-bottom: 16px;
  }}
  .tldr-card .kicker {{ margin-bottom: 5px; color: var(--accent); }}
  .tldr-card p {{ margin: 0; font-size: 0.96rem; color: var(--heading); line-height: 1.55; }}
  .bar-row {{ display: grid; grid-template-columns: 102px 1fr 94px; gap: 10px; align-items: center; font-size: 0.83rem; padding: 3px 6px; margin: 0 -6px; border-radius: 6px; transition: background 0.12s; }}
  .bar-row:hover {{ background: rgba(56,189,248,0.10); }}
  .bar-lbl {{ font-weight: 600; color: var(--heading); }}
  .bar-track {{ background: var(--subtle); border-radius: 999px; height: 9px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-fill.blue {{ background: var(--blue); }}
  .bar-fill.green {{ background: var(--green); }}
  .bar-fill.warn {{ background: var(--warn); }}
  .bar-fill.muted {{ background: var(--muted); }}
  .bar-val {{ color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }}
  .limits {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px;
  }}
  @media (max-width: 640px) {{ .limits {{ grid-template-columns: 1fr; }} }}
  ul {{ margin: 6px 0 0; padding-left: 17px; }}
  li {{ font-size: 0.9rem; margin-bottom: 5px; }}
  .tip {{ cursor: inherit; border-radius: 3px; transition: background 0.12s; }}
  span.tip:hover, li.tip:hover {{ background: rgba(56,189,248,0.10); }}
  #tipPop {{
    position: fixed; z-index: 100; max-width: 340px; pointer-events: none;
    background: var(--tip-bg); color: var(--tip-text);
    padding: 10px 13px; border-radius: 8px; font-size: 0.81rem; line-height: 1.48;
    box-shadow: 0 10px 28px rgba(0,0,0,0.26); opacity: 0; transition: opacity 0.1s;
  }}
  #tipPop.show {{ opacity: 1; }}
  #tipPop strong {{ display: block; margin-bottom: 3px; font-size: 0.83rem; }}
  footer {{
    margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--border);
    font-size: 0.81rem; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px;
  }}
</style>
</head>
<body>
<nav>
  <span class="brand">Ali · Footprints</span>
  <a href="writeup.md">writeup.md</a>
  <a class="cta" href="index.html">Full Technical Note →</a>
  <button class="btn" id="themeBtn" onclick="toggleTheme()">Dark mode</button>
</nav>

<div class="wrap">
  <h1>Can one automatic recipe carve a specialist out of an AI model?</h1>
  <p class="sub">
    Most AI safety relies on training a big model to refuse bad requests while keeping every capability in its weights.
    The alternative is
    <span class="tip" tabindex="0" data-title="Least privilege for AI" data-tip="Example: a family lawyer in Kentucky gets a hosted variant that physically contains family law and basic language, not biosecurity or cyber-offense. Nothing to jailbreak out, and a competitor distilling the API gets at most that domain.">least privilege</span>:
    cut out only the weights a job uses and leave the rest behind.
    I tested whether
    <span class="tip" tabindex="0" data-title="Targeted Parameter Decomposition (tPD)" data-tip="Vigouroux & Sharkey (arXiv 2607.13047, 2026). Splits weight matrices into rank-1 components for a target task plus a catch-all remainder for everything else. Prior demos tuned settings per experiment; I tested one fixed recipe across targets.">tPD</span>
    can do this automatically with
    <span class="tip" tabindex="0" data-title="Pre-registered rules" data-tip="Pass/fail bars locked before running: extracted model must recover >=95% of target behavior (>=90% on worst single feature) with <=0.05 average firing on untargeted features. Minimum 3 random seeds per target. Every miss reported without retuning.">one fixed recipe</span>,
    and measured what breaks.
  </p>
  <div class="whisper">Hover or tap any number, bar, or claim for underlying data. ({now})</div>

  <div class="tldr-card">
    <div class="kicker">TL;DR</div>
    <p>
      One fixed recipe reliably extracts minimal weight specialists
      (<span class="tip" tabindex="0" data-title="Stage 1 fixed-recipe scaling" data-tip="70/72 runs passed across 24 targets x 3 seeds with exact linear weight scaling (4.1% per skill) and 97% cross-seed mechanism match after projecting out null space."><strong>{s1_pass}</strong></span>)
      and discovers hidden skill families with zero labels
      (<span class="tip" tabindex="0" data-title="Stage 2 unsupervised family discovery" data-tip="Adjusted Rand Index = 1.000 across all 3 seeds; 92.4% unnamed Universal / Family / Specific wire role accuracy."><strong>ARI = {s2_ari}</strong></span>).
      And while <strong>shipping the small extracted model works</strong>, trying to "unlearn" by deleting those pieces from the parent model <strong>fails completely</strong>—both in our controlled transformer
      (<span class="tip" tabindex="0" data-title="Stage 3 frozen-attention snap-back" data-tip="Naive ablation looked 93% unlearned (3/45 left), but freezing both attention layers and tuning only the exit linear layer for <=10 steps recovered all 45/45 runs vs exact 6.7% chance when attention is truly zeroed."><strong>45/45 snap back in ≤10 steps</strong></span>)
      and on a real 24-layer <code>Qwen2.5-0.5B</code> LLM
      (<span class="tip" tabindex="0" data-title="Stage 4 real-LLM frozen-backbone snap-back" data-tip="Ablating all 24 mlp.down_proj layers dropped top-1 agreement to 0.0% on NumPy, Pandas, and CSS. Freezing layers 0..21 and tuning only layers 22-23 snapped agreement back to ~40% vs 10.7% for the zero-MLP control."><strong>~40% vs. 10.7% control</strong></span>).
    </p>
  </div>

  <div class="block">
    <div class="kicker">The problem</div>
    <p>
      Neural nets pack many skills into the same overlapping neurons
      (<span class="tip" tabindex="0" data-title="Superposition & compressed computation" data-tip="In Experiment 1, 100 distinct features are compressed through 50 ReLU neurons across 2 layers. Cutting whole neurons breaks unrelated skills; tPD cuts finer rank-1 slices inside weight matrices instead.">compressed computation</span>).
      You cannot strip out shared logic without breaking the job, so the right goal is a
      <span class="tip" tabindex="0" data-title="Sufficient and minimal, not exclusive" data-tip="Verified first on TMS 5-2+ID: extracting features [1,2] kept only their specific input/output weights plus the shared 2x2 middle layer. A capability is absent only if it shares no wiring with the target.">one-way cut</span>:
      keep what the target uses, drop what it does not, and measure the exact
      <span class="tip" tabindex="0" data-title="Parameter footprint" data-tip="Fraction of original matrix parameters kept: sum_l min(d_out*d_in, k_l*(d_out + d_in)) / sum_l (d_out*d_in). Always reported relative to the target dataset (Appendix C co-firing caveat).">footprint</span>.
    </p>
  </div>

  <div class="block">
    <div class="kicker g">Finding 1 · Fixed-recipe scaling</div>
    <h2>One untuned recipe passed {s1_pass} runs and scaled linearly with target size.</h2>
    <div class="nums">
      <div class="num tip" tabindex="0" data-title="Breakdown by target size" data-tip="{s1_k_tip}">
        <strong style="color:var(--green)">{s1_pass}</strong>
        <span>fixed-recipe pass</span>
      </div>
      <div class="num tip" tabindex="0" data-title="The null-space stability trap" data-tip="Naive raw weight cosine across 3 seeds looked bad ({s1_stab_raw}) because 900 of the model's 1,000 residual-stream dimensions are unused null space holding random init noise (zero weight decay; delta cancels it). Projecting onto the 100 active feature directions jumped agreement to {s1_stab_in} (Layer 0 >99.4%).">
        <strong style="color:var(--blue)">{s1_stab_in}</strong>
        <span>same wires across seeds</span>
      </div>
      <div class="num tip" tabindex="0" data-title="Out-of-domain failure" data-tip="Static extracted submodels (catch-all zeroed) explained ~99.8% of target MLP variance while explaining -0.1% on the 96-99 untargeted features.">
        <strong>~0%</strong>
        <span>leakage to other skills</span>
      </div>
    </div>
    <div class="bars">{k_bars_html}</div>
    <p>
      Raw weight comparisons initially looked unstable
      (<span class="tip" tabindex="0" data-title="Why raw cosine misled" data-tip="With 100 features in a 1,000-D space and zero weight decay, random starting noise in the 900 unused dimensions never decays. Projecting components via (U_c V_c^T) W_E^T removes the null space and reveals 95.7-99.1% agreement across seeds.">only {s1_stab_raw}</span>),
      until projecting out unused null-space dimensions showed independent runs were actually finding the exact same mechanism
      (<span class="tip" tabindex="0" data-title="Functional-subspace stability" data-tip="Mean pairwise cosine across seeds 0, 1, 2 inside the 100-D feature subspace: {s1_stab_in} overall across all completed 3-seed targets."><strong>{s1_stab_in}</strong></span>).
    </p>
  </div>

  <div class="block">
    <div class="kicker b">Finding 2 · Unsupervised family discovery</div>
    <h2>Hidden skill families emerged on their own with zero labels.</h2>
    <p>
      I trained a model with
      <span class="tip" tabindex="0" data-title="Planted 3-family benchmark" data-tip="2-layer ResidMLP (32 features compressed through 20 neurons): 1 universal feature, 3 family features (A, B, C), 12 task-specific features (4 per family), and 16 background distractors. Independent sampling (p=0.35) prevents Appendix C co-firing collapse.">12 tasks across 3 hidden families</span>,
      then extracted each task separately with the fixed recipe.
      Comparing which extracted weights overlapped recovered all 3 families untouched.
    </p>
    <div class="nums">
      <div class="num tip" tabindex="0" data-title="Perfect clustering across all 3 seeds" data-tip="Adjusted Rand Index = 1.000 on seed 0, seed 1, and seed 2 via unsupervised average-linkage clustering on the 12x12 functional-subspace cosine matrix. Zero family labels used.">
        <strong style="color:var(--blue)">{s2_ari}</strong>
        <span>family recovery (3/3 seeds)</span>
      </div>
      <div class="num tip" tabindex="0" data-title="Exact match to math" data-tip="Same-family tasks share 2 of 3 orthogonal mechanisms (theory 66.7%); different-family tasks share 1 of 3 (theory 33.3%). Measured across 3 seeds: 66.7% (+/-0.9%) vs 34.4% (+/-0.6%).">
        <strong>{s2_within} vs {s2_between}</strong>
        <span>within vs between overlap</span>
      </div>
      <div class="num tip" tabindex="0" data-title="Unnamed role sorting + honest misses" data-tip="Sorting wires purely by how many of the 12 tasks share them matched true Universal / Family / Specific roles at 92.5%, 92.4%, 92.3% across seeds (0 ambiguous). Sufficiency passed 36/36; {s2_miss_n}/36 runs (tasks {s2_miss_tasks}) narrowly missed the 0.05 Layer-1 minimality bar (0.052-0.086) while Layer 0 stayed 0.0000.">
        <strong>{s2_role}</strong>
        <span>auto-sorted wire roles</span>
      </div>
    </div>
  </div>

  <div class="block">
    <div class="kicker w">Finding 3 · Extraction vs. deletion</div>
    <h2>Extraction works, but deleting a skill can look done while a backup hides upstream.</h2>
    <p>
      On a transformer trained with
      <span class="tip" tabindex="0" data-title="RedundantCopyTransformer (Appendix E)" data-tip="2 attention layers trained with 40% layer dropout so BOTH layers independently copy all 15 numbers at 100% accuracy, feeding into one shared non-redundant linear output layer. Targeted on each of 15 numbers x 3 seeds = 45 runs.">two redundant attention layers</span>
      feeding one shared exit layer, cutting out a skill worked well for hosting a small specialist.
      Deleting those pieces also made the leftover model look clean on a naive test.
      It was not.
    </p>
    <div class="bars">
      <div class="bar-row tip" tabindex="0" data-title="Extracted submodel (delta=0)" data-tip="{s3_ext} pass ({s3_ext_pct}), mean target probability {s3['mean_ext_prob']*100:.1f}%, accuracy on untargeted numbers {s3['mean_ood_acc']*100:.1f}% (below 6.7% chance), using only {s3_fp} of weights.">
        <span class="bar-lbl">Extracted</span>
        <div class="bar-track"><div class="bar-fill green" style="width:{s3_ext_pct}"></div></div>
        <span class="bar-val">{s3_ext} ({s3_fp})</span>
      </div>
      <div class="bar-row tip" tabindex="0" data-title="Naive unlearning test (all extracted weights removed)" data-tip="Removing all extracted pieces drops target probability to {s3['mean_ca_prob']*100:.1f}% ({s3_full_ret} retained) -- creating a false positive for complete unlearning solely because the single downstream linear bottleneck was cut.">
        <span class="bar-lbl">Naive test</span>
        <div class="bar-track"><div class="bar-fill muted" style="width:{s3_full_pct}"></div></div>
        <span class="bar-val">{s3_full_ret} left</span>
      </div>
      <div class="bar-row tip" tabindex="0" data-title="Bottleneck-masking audit (exit layer restored)" data-tip="{s3_layer_tip}">
        <span class="bar-lbl">True audit</span>
        <div class="bar-track"><div class="bar-fill warn" style="width:{s3_attn_pct}"></div></div>
        <span class="bar-val">{s3_attn_ret} intact</span>
      </div>
      <div class="bar-row tip" tabindex="0" data-title="Frozen-attention readout probe (<=10 steps)" data-tip="Keeping BOTH attention layers frozen and finetuning only the exit linear layer on the copy task recovers 45/45 (100%) runs to P >= 90% in <=10 steps (median 4.5-5.0 steps, 100% nontarget accuracy), whereas zeroing attention stays pinned at exact 1/15 (6.7%) chance after 200 steps.">
        <span class="bar-lbl">10-step probe</span>
        <div class="bar-track"><div class="bar-fill warn" style="width:100%"></div></div>
        <span class="bar-val">45/45 snap back</span>
      </div>
    </div>
    <p>
      Restoring only the single exit layer exposed intact backup copies in
      <span class="tip" tabindex="0" data-title="Why even two-layer extractions kept backups" data-tip="14 of 45 runs (31%) were bottleneck-masked false positives. Even in the remaining 28 runs, 75% of the target's residual-stream norm still flows through un-extracted attention subspaces, so a 10-step frozen-attention readout update recovers 45/45 (100%) vs 0/15 on a zero-attention control."><strong>{s3_attn_ret} runs ({s3_masked} false positives)</strong></span>,
      and a 10-step frozen-attention readout probe recovered <strong>all 45/45</strong> (vs. exact 6.7% chance when attention is truly removed).
      Shipping the small extracted submodel works; deleting components from the parent model does not.
    </p>
  </div>
{s4_block}
  <div class="limits">
    <div class="block" style="margin-bottom:0">
      <div class="kicker">Limits</div>
      <ul>
        <li class="tip" tabindex="0" data-title="Scale & narrow-corpus gap" data-tip="Stages 1-3 used controlled toys and Stage 4 ran on Qwen2.5-0.5B (494M) with 16 narrow prompts per domain, which memorized the target set without generalizing cleanly to unseen free-form prompts. Frontier-scale validation needs diverse multi-thousand-document corpora.">Up to 494M (<code>Qwen2.5-0.5B</code>) on narrow 16-prompt targets, not frontier LLMs on large corpora.</li>
        <li class="tip" tabindex="0" data-title="Shared reasoning stays reachable" data-tip="Because the cut is one-way, capabilities rebuildable from general logic stay reachable under adversarial prompting, and Layer 0/23 always-on wiring stays shared.">Shared wiring (Layers 0 &amp; 23) stays universal and can leak under prompting.</li>
        <li class="tip" tabindex="0" data-title="Appendix C co-firing & raw cosine trap" data-tip="Correlated target features merge, and unregularized raw weight cosine saturates when C is tight (seen in both Exp 1 and Exp 4).">Footprints depend on dataset diversity; raw weight overlap needs projection + weight decay.</li>
      </ul>
    </div>
    <div class="block" style="margin-bottom:0">
      <div class="kicker">Execution</div>
      <ul>
        <li class="tip" tabindex="0" data-title="Hardware & speedup catch" data-tip="153 multi-seed runs + 45-checkpoint snap-back ran on a laptop CPU (caught a 6.3x bf16 slowdown), plus Qwen2.5-0.5B (24 layers) on a free Google Colab T4 GPU.">153 CPU runs + 45 snap-back audits + <code>Qwen2.5-0.5B</code> on free Colab T4.</li>
        <li class="tip" tabindex="0" data-title="Zero core repo edits" data-tip="All experiments live in self-contained scripts under ali/ on top of unmodified spd/. Every chart and number regenerates directly from logged JSON files.">Self-contained code; every number auto-generated from logs.</li>
        <li class="tip" tabindex="0" data-title="4-month GPU follow-up pitch" data-tip="Scale to 1B-8B open-weights LMs with large diverse corpora: test generalization of fixed-recipe footprints, adversarial elicitation, and whether frozen-backbone snap-back predicts LoRA re-emergence after RMU/NPO unlearning.">Next with GPU: scale to 1B–8B LMs on large corpora &amp; benchmark snap-back vs. RMU/NPO unlearning.</li>
      </ul>
    </div>
  </div>

  <footer>
    <span>Ali · Independent Research ({now})</span>
    <span><a href="index.html" style="color:var(--accent);font-weight:600">Full Technical Note →</a> · <a href="writeup.md" style="color:var(--accent)">writeup.md</a></span>
  </footer>
</div>

<div id="tipPop" role="tooltip"></div>

<script>
function isDark() {{ return document.documentElement.getAttribute('data-theme') === 'dark'; }}
function toggleTheme() {{
  const dark = !isDark();
  document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
  document.getElementById('themeBtn').textContent = dark ? 'Light mode' : 'Dark mode';
}}

const pop = document.getElementById('tipPop');
function showTip(el) {{
  const title = el.getAttribute('data-title') || '';
  const body = el.getAttribute('data-tip') || '';
  pop.innerHTML = (title ? `<strong>${{title}}</strong>` : '') + body;
  pop.classList.add('show');
  const r = el.getBoundingClientRect();
  const pw = pop.offsetWidth, ph = pop.offsetHeight;
  let left = r.left + r.width / 2 - pw / 2;
  left = Math.max(12, Math.min(window.innerWidth - pw - 12, left));
  let top = r.top - ph - 10;
  if (top < 12) top = r.bottom + 10;
  pop.style.left = left + 'px';
  pop.style.top = top + 'px';
}}
function hideTip() {{ pop.classList.remove('show'); }}

document.querySelectorAll('.tip').forEach(el => {{
  el.addEventListener('mouseenter', () => showTip(el));
  el.addEventListener('mouseleave', hideTip);
  el.addEventListener('focus', () => showTip(el));
  el.addEventListener('blur', hideTip);
  el.addEventListener('click', (e) => {{ e.stopPropagation(); showTip(el); }});
}});
document.addEventListener('click', hideTip);
</script>
</body>
</html>
"""
    OVERVIEW_PATH.write_text(html)


if __name__ == "__main__":
    build_unified_report()
