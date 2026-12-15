"""Stage 1 scoring script: fixed, objective evaluation of any targeted resid_mlp2 run.

Measures the exact criteria locked in ali/tpd-research-plan.md:
  - Sufficiency (pass/fail): does the kept set (delta=0) recover the target model's MLP
    computation on the target features alone?
  - Minimality (pass/fail): do kept components stay quiet on untargeted features, without
    unnecessary component bloat?
  - Footprint: alive component count per layer, specific vs. shared split, and parameter
    footprint fraction (rank-1 factor params / original matrix params).

Can be imported by sweep scripts or run from the CLI:
    SPD_OUT_DIR=/home/research/tpd/ali/spd_out .venv/bin/python ali/stage1_score.py <run_dir>
"""

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from spd.experiments.resid_mlp.models import ResidMLP
from spd.models.component_model import ComponentModel, SPDRunInfo
from spd.models.components import WeightDeltaAndMask, make_mask_infos

ALIVE_THRESHOLD = 0.1
SUFFICIENCY_VAR_EXPLAINED_MIN = 0.95
SUFFICIENCY_WORST_FEATURE_MIN = 0.90
MINIMALITY_NONTARGET_L0_MAX = 0.05


@dataclass
class LayerStats:
    layer: str
    c_total: int
    d_out: int
    d_in: int
    alive_on_target: int
    specific_count: int
    shared_count: int
    mean_l0_target: float
    mean_l0_nontarget: float
    max_ci_nontarget: float
    param_footprint_frac: float


@dataclass
class RunScore:
    run_dir: str
    target_indices: list[int]
    seed: int
    steps: int
    # Sufficiency (delta=0)
    target_mse_ci_masked: float
    target_mse_rounded: float
    target_mse_static_submodel: float
    target_mse_zero_mlp: float
    target_var_explained_rounded: float
    target_var_explained_static: float
    worst_target_feature_var_explained: float
    sufficiency_pass: bool
    # Minimality & out-of-domain failure
    mlp_in_mean_l0_nontarget: float
    mlp_in_max_ci_nontarget: float
    mlp_in_alive_total: int
    nontarget_var_explained_static: float
    minimality_pass: bool
    # Footprint
    total_alive_components: int
    total_specific_components: int
    total_shared_components: int
    total_param_footprint_frac: float
    layers: list[LayerStats]


def _make_delta_masks(
    weight_deltas: dict[str, Tensor],
    batch_size: int,
    delta_val: float,
    device: torch.device,
) -> dict[str, WeightDeltaAndMask]:
    return {
        layer: (weight_deltas[layer], torch.full((batch_size,), delta_val, device=device))
        for layer in weight_deltas
    }


def _var_explained(pred: Tensor, target: Tensor, baseline: Tensor) -> float:
    mse = (pred - target).pow(2).mean().item()
    base_mse = (baseline - target).pow(2).mean().item()
    assert base_mse > 0.0, "Baseline MSE is zero; target model has no MLP effect on these inputs"
    return 1.0 - mse / base_mse


def _resolve_checkpoint(path: Path) -> Path:
    if path.is_file():
        return path
    assert path.is_dir(), f"Run path not found: {path}"
    ckpts = sorted(path.glob("model_*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
    assert ckpts, f"No model_*.pth checkpoint found in {path}"
    return ckpts[-1]


def score_run(run_dir: Path, probe_magnitude: float = 0.75) -> RunScore:
    """Score a saved SPD/tPD run directory (or checkpoint) on deterministic one-hot probes."""
    ckpt_path = _resolve_checkpoint(run_dir)
    run_info = SPDRunInfo.from_path(ckpt_path)
    model = ComponentModel.from_run_info(run_info)
    model.eval()
    device = torch.device("cpu")
    model.to(device)

    target_model = model.target_model
    assert isinstance(target_model, ResidMLP)
    n_features = target_model.config.n_features

    target_indices = list(run_info.config.task_config.active_indices or [])
    assert len(target_indices) > 0, "Expected targeted run with non-empty active_indices"
    target_set = set(target_indices)
    nontarget_indices = [i for i in range(n_features) if i not in target_set]

    with torch.no_grad():
        # Deterministic positive one-hot probes (where ReLU(x) > 0 and MLP acts)
        eye = torch.eye(n_features, device=device) * probe_magnitude
        target_x = eye[target_indices]
        nontarget_x = eye[nontarget_indices]

        # Full target model outputs + cached pre-weight activations
        full_all = model(eye, cache_type="input")
        ci_all = model.calc_causal_importances(
            pre_weight_acts=full_all.cache,
            detach_inputs=False,
            sampling=run_info.config.sampling,
        ).lower_leaky

        target_y = full_all.output[target_indices]
        nontarget_y = full_all.output[nontarget_indices]

        # Zero-MLP baseline (pure residual stream: W_E @ W_U)
        zero_masks = {k: torch.zeros_like(v) for k, v in ci_all.items()}
        weight_deltas = model.calc_weight_deltas()
        zero_mask_infos = make_mask_infos(
            zero_masks,
            weight_deltas_and_masks=_make_delta_masks(weight_deltas, n_features, 0.0, device),
        )
        zero_all_out = model(eye, mask_infos=zero_mask_infos)
        zero_target_y = zero_all_out[target_indices]
        zero_nontarget_y = zero_all_out[nontarget_indices]

        # Per-layer alive sets on target vs nontarget
        alive_on_target_mask: dict[str, Tensor] = {}
        layer_stats: list[LayerStats] = []
        total_kept_params = 0
        total_orig_params = 0

        for layer_name in sorted(ci_all.keys()):
            ci_layer = ci_all[layer_name]  # (n_features, C)
            ci_t = ci_layer[target_indices]
            ci_nt = ci_layer[nontarget_indices]

            alive_t = (ci_t.max(dim=0).values > ALIVE_THRESHOLD)  # (C,)
            alive_nt = (ci_nt.max(dim=0).values > ALIVE_THRESHOLD)  # (C,)
            alive_on_target_mask[layer_name] = alive_t

            n_alive_t = int(alive_t.sum().item())
            n_shared = int((alive_t & alive_nt).sum().item())
            n_specific = n_alive_t - n_shared

            comp = model.components[layer_name]
            d_out, d_in = int(comp.d_out), int(comp.d_in)
            orig_params = d_out * d_in
            kept_params = min(orig_params, n_alive_t * (d_out + d_in))
            total_kept_params += kept_params
            total_orig_params += orig_params

            layer_stats.append(
                LayerStats(
                    layer=layer_name,
                    c_total=int(ci_layer.shape[1]),
                    d_out=d_out,
                    d_in=d_in,
                    alive_on_target=n_alive_t,
                    specific_count=n_specific,
                    shared_count=n_shared,
                    mean_l0_target=float((ci_t > ALIVE_THRESHOLD).float().sum(dim=1).mean().item()),
                    mean_l0_nontarget=float(
                        (ci_nt > ALIVE_THRESHOLD).float().sum(dim=1).mean().item()
                    ),
                    max_ci_nontarget=float(ci_nt.max().item()),
                    param_footprint_frac=kept_params / orig_params,
                )
            )

        # Forward passes with delta=0 under three extraction modes:
        # 1) CI-masked on target
        ci_target_masks = {k: v[target_indices] for k, v in ci_all.items()}
        out_ci_target = model(
            target_x,
            mask_infos=make_mask_infos(
                ci_target_masks,
                weight_deltas_and_masks=_make_delta_masks(
                    weight_deltas, len(target_indices), 0.0, device
                ),
            ),
        )
        # 2) Rounded (binary CI > threshold) on target
        rounded_target_masks = {
            k: (v[target_indices] > ALIVE_THRESHOLD).float() for k, v in ci_all.items()
        }
        out_rounded_target = model(
            target_x,
            mask_infos=make_mask_infos(
                rounded_target_masks,
                weight_deltas_and_masks=_make_delta_masks(
                    weight_deltas, len(target_indices), 0.0, device
                ),
            ),
        )
        # 3) Static extracted submodel: union of target-alive components always ON, delta=0
        static_all_masks = {
            k: alive_on_target_mask[k].float().unsqueeze(0).expand(n_features, -1)
            for k in ci_all
        }
        out_static_all = model(
            eye,
            mask_infos=make_mask_infos(
                static_all_masks,
                weight_deltas_and_masks=_make_delta_masks(weight_deltas, n_features, 0.0, device),
            ),
        )
        out_static_target = out_static_all[target_indices]
        out_static_nontarget = out_static_all[nontarget_indices]

        target_mse_ci = float((out_ci_target - target_y).pow(2).mean().item())
        target_mse_rounded = float((out_rounded_target - target_y).pow(2).mean().item())
        target_mse_static = float((out_static_target - target_y).pow(2).mean().item())
        target_mse_zero = float((zero_target_y - target_y).pow(2).mean().item())

        var_exp_rounded = _var_explained(out_rounded_target, target_y, zero_target_y)
        var_exp_static = _var_explained(out_static_target, target_y, zero_target_y)
        nontarget_var_exp_static = _var_explained(
            out_static_nontarget, nontarget_y, zero_nontarget_y
        )

        # Worst single target feature under rounded extraction
        per_feat_var_exp = [
            _var_explained(out_rounded_target[idx : idx + 1], target_y[idx : idx + 1], zero_target_y[idx : idx + 1])
            for idx in range(len(target_indices))
        ]
        worst_feat_var_exp = min(per_feat_var_exp)

        mlp_in_layers = [s for s in layer_stats if s.layer.endswith("mlp_in")]
        mlp_in_mean_l0_nt = sum(s.mean_l0_nontarget for s in mlp_in_layers) / len(mlp_in_layers)
        mlp_in_max_ci_nt = max(s.max_ci_nontarget for s in mlp_in_layers)
        mlp_in_alive_total = sum(s.alive_on_target for s in mlp_in_layers)

        sufficiency_pass = (
            var_exp_rounded >= SUFFICIENCY_VAR_EXPLAINED_MIN
            and worst_feat_var_exp >= SUFFICIENCY_WORST_FEATURE_MIN
        )
        minimality_pass = (
            mlp_in_mean_l0_nt <= MINIMALITY_NONTARGET_L0_MAX
            and all(s.alive_on_target <= 2 * len(target_indices) for s in mlp_in_layers)
        )

        return RunScore(
            run_dir=str(run_dir),
            target_indices=target_indices,
            seed=run_info.config.seed,
            steps=run_info.config.steps,
            target_mse_ci_masked=target_mse_ci,
            target_mse_rounded=target_mse_rounded,
            target_mse_static_submodel=target_mse_static,
            target_mse_zero_mlp=target_mse_zero,
            target_var_explained_rounded=var_exp_rounded,
            target_var_explained_static=var_exp_static,
            worst_target_feature_var_explained=worst_feat_var_exp,
            sufficiency_pass=sufficiency_pass,
            mlp_in_mean_l0_nontarget=mlp_in_mean_l0_nt,
            mlp_in_max_ci_nontarget=mlp_in_max_ci_nt,
            mlp_in_alive_total=mlp_in_alive_total,
            nontarget_var_explained_static=nontarget_var_exp_static,
            minimality_pass=minimality_pass,
            total_alive_components=sum(s.alive_on_target for s in layer_stats),
            total_specific_components=sum(s.specific_count for s in layer_stats),
            total_shared_components=sum(s.shared_count for s in layer_stats),
            total_param_footprint_frac=total_kept_params / total_orig_params,
            layers=layer_stats,
        )


def format_score_summary(score: RunScore) -> str:
    lines = [
        f"Targets={score.target_indices}  seed={score.seed}  steps={score.steps}",
        f"  Sufficiency: {'PASS' if score.sufficiency_pass else 'FAIL'}  "
        f"var_exp(rounded)={score.target_var_explained_rounded:.4f}  "
        f"var_exp(static)={score.target_var_explained_static:.4f}  "
        f"worst_feat={score.worst_target_feature_var_explained:.4f}",
        f"  Minimality:  {'PASS' if score.minimality_pass else 'FAIL'}  "
        f"mlp_in_nt_l0={score.mlp_in_mean_l0_nontarget:.4f}  "
        f"mlp_in_nt_max_ci={score.mlp_in_max_ci_nontarget:.4f}  "
        f"nontarget_var_exp(static)={score.nontarget_var_explained_static:.4f}",
        f"  Footprint:   alive={score.total_alive_components} "
        f"(specific={score.total_specific_components}, shared={score.total_shared_components})  "
        f"param_frac={score.total_param_footprint_frac:.3%}",
    ]
    for ls in score.layers:
        lines.append(
            f"    {ls.layer:16s}: alive={ls.alive_on_target:2d}/{ls.c_total} "
            f"(spec={ls.specific_count:2d}, shared={ls.shared_count:2d})  "
            f"t_l0={ls.mean_l0_target:.2f}  nt_l0={ls.mean_l0_nontarget:.4f}  "
            f"param_frac={ls.param_footprint_frac:.3%}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    assert len(sys.argv) == 2, "Usage: python ali/stage1_score.py <run_dir>"
    result = score_run(Path(sys.argv[1]))
    print(format_score_summary(result))
    print("\nJSON:", json.dumps(asdict(result), indent=2))
