"""Cross-seed stability measurement for Stage 1 targeted decompositions.

For a given target set T and a list of saved run directories (typically seeds 0, 1, 2),
computes the effective extracted rank-1 sum for each target feature i in T in each layer:
    M_{layer, seed}(i) = sum_c (CI_{layer, seed}(i, c) > thresh) * U_c @ V_c^T
and measures pairwise cosine similarity across all seed pairs in BOTH:
  1) Feature subspace (eff @ W_E.T for mlp_in; W_U.T @ eff for mlp_out) — removes the
     900-D null-space orthogonal to all 100 features (which has zero functional effect
     and never decays when component_weight_decay=0.0).
  2) Raw 1,000-D weight space (eff flattened) — reported alongside for transparency.

Can also be run standalone to recompute stability for all completed 3-seed targets:
    PYTHONPATH=/home/research/tpd SPD_OUT_DIR=/home/research/tpd/ali/spd_out .venv/bin/python ali/stage1_stability.py
"""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from ali.stage1_score import ALIVE_THRESHOLD, _resolve_checkpoint
from spd.experiments.resid_mlp.models import ResidMLP
from spd.models.component_model import ComponentModel, SPDRunInfo


@dataclass
class StabilityScore:
    target_indices: list[int]
    seeds: list[int]
    n_pairs: int
    # Feature-subspace stability (100-D functional subspace spanned by W_E / W_U)
    mlp_in_feat_cos: float
    mlp_in_feat_min_cos: float
    mlp_out_feat_cos: float
    mlp_out_feat_min_cos: float
    overall_feat_cos: float
    per_layer_feat_cos: dict[str, float]
    # Raw 1,000-D weight-space stability (includes 900-D null space)
    mlp_in_mean_cos: float
    mlp_in_min_cos: float
    mlp_out_mean_cos: float
    mlp_out_min_cos: float
    overall_mean_cos: float
    per_layer_mean_cos: dict[str, float]


def _extract_feature_matrices(
    run_dir: Path,
    target_indices: list[int],
    probe_magnitude: float = 0.75,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Return (raw_mats, feat_subspace_mats) per layer, each shape (len(T), D)."""
    run_info = SPDRunInfo.from_path(_resolve_checkpoint(run_dir))
    model = ComponentModel.from_run_info(run_info)
    model.eval()
    target_model = model.target_model
    assert isinstance(target_model, ResidMLP)
    n_features = target_model.config.n_features
    w_e = target_model.W_E  # (n_features, d_embed)
    w_u = target_model.W_U  # (d_embed, n_features)

    with torch.no_grad():
        eye = torch.eye(n_features) * probe_magnitude
        target_x = eye[target_indices]
        out = model(target_x, cache_type="input")
        ci = model.calc_causal_importances(
            pre_weight_acts=out.cache,
            detach_inputs=False,
            sampling=run_info.config.sampling,
        ).lower_leaky

        raw_mats: dict[str, Tensor] = {}
        feat_mats: dict[str, Tensor] = {}
        for layer_name in sorted(ci.keys()):
            comp = model.components[layer_name]
            v_mat = comp.V  # (d_in, C)
            u_mat = comp.U  # (C, d_out)
            mask = (ci[layer_name] > ALIVE_THRESHOLD).float()  # (n_targets, C)
            eff = torch.einsum("tc,ic,co->toi", mask, v_mat, u_mat)  # (n_targets, d_out, d_in)
            raw_mats[layer_name] = eff.reshape(len(target_indices), -1)
            if layer_name.endswith("mlp_in"):
                proj = torch.einsum("toi,fi->tof", eff, w_e)  # (n_targets, d_mlp, n_features)
            else:
                proj = torch.einsum("of,toi->tfi", w_u, eff)  # (n_targets, n_features, d_mlp)
            feat_mats[layer_name] = proj.reshape(len(target_indices), -1)
    return raw_mats, feat_mats


def _pairwise_summary(
    per_seed: list[dict[str, Tensor]],
    pairs: list[tuple[int, int]],
) -> tuple[float, float, float, float, float, dict[str, float]]:
    layer_names = sorted(per_seed[0].keys())
    per_layer_cos: dict[str, list[float]] = {name: [] for name in layer_names}
    for i, j in pairs:
        for name in layer_names:
            cos = F.cosine_similarity(per_seed[i][name], per_seed[j][name], dim=-1, eps=1e-12)
            per_layer_cos[name].extend(cos.tolist())
    per_layer_mean = {k: sum(v) / len(v) for k, v in per_layer_cos.items()}
    in_vals = [x for k, v in per_layer_cos.items() if k.endswith("mlp_in") for x in v]
    out_vals = [x for k, v in per_layer_cos.items() if k.endswith("mlp_out") for x in v]
    all_vals = in_vals + out_vals
    return (
        sum(in_vals) / len(in_vals),
        min(in_vals),
        sum(out_vals) / len(out_vals),
        min(out_vals),
        sum(all_vals) / len(all_vals),
        per_layer_mean,
    )


def compute_seed_stability(
    run_dirs: list[Path],
    target_indices: list[int],
    seeds: list[int],
) -> StabilityScore:
    assert len(run_dirs) >= 2, "Need at least 2 seeds to measure stability"
    extracted = [_extract_feature_matrices(rd, target_indices) for rd in run_dirs]
    raw_list = [x[0] for x in extracted]
    feat_list = [x[1] for x in extracted]
    pairs = list(combinations(range(len(run_dirs)), 2))

    f_in, f_in_min, f_out, f_out_min, f_all, f_per = _pairwise_summary(feat_list, pairs)
    r_in, r_in_min, r_out, r_out_min, r_all, r_per = _pairwise_summary(raw_list, pairs)

    return StabilityScore(
        target_indices=target_indices,
        seeds=seeds,
        n_pairs=len(pairs),
        mlp_in_feat_cos=f_in,
        mlp_in_feat_min_cos=f_in_min,
        mlp_out_feat_cos=f_out,
        mlp_out_feat_min_cos=f_out_min,
        overall_feat_cos=f_all,
        per_layer_feat_cos=f_per,
        mlp_in_mean_cos=r_in,
        mlp_in_min_cos=r_in_min,
        mlp_out_mean_cos=r_out,
        mlp_out_min_cos=r_out_min,
        overall_mean_cos=r_all,
        per_layer_mean_cos=r_per,
    )


if __name__ == "__main__":
    sweep_dir = Path(__file__).parent / "stage1_sweep"
    results_path = sweep_dir / "results.jsonl"
    stab_path = sweep_dir / "stability.json"
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = ",".join(str(x) for x in row["target_indices"])
        grouped[key].append(row)

    out_map: dict[str, dict] = {}
    for key, grp in sorted(grouped.items()):
        if len(grp) < 2:
            continue
        grp.sort(key=lambda r: r["seed"])
        stab = compute_seed_stability(
            run_dirs=[Path(r["run_dir"]) for r in grp],
            target_indices=grp[0]["target_indices"],
            seeds=[int(r["seed"]) for r in grp],
        )
        out_map[key] = asdict(stab)
        print(
            f"[{key:14s}] feat_subspace: mlp_in={stab.mlp_in_feat_cos:.4f}, "
            f"mlp_out={stab.mlp_out_feat_cos:.4f}  |  raw_1000d: mlp_in={stab.mlp_in_mean_cos:.4f}"
        )
    stab_path.write_text(json.dumps(out_map, indent=2))
    print(f"Updated {stab_path}")
