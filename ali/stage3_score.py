"""Stage 3 scoring script: fixed, objective evaluation of targeted decomposition on
RedundantCopyTransformer (Appendix E completeness / redundancy test).

For a run targeting a single number X in {1..15}, evaluates ALL 15 deterministic inputs
[1, 0], ..., [15, 0] under two complementary cuts:
  1) Extraction (delta=0, static target-alive components ON):
     - Does the extracted submodel solve target X? (Sufficiency)
     - Does it stay quiet / fail on untargeted Y != X? (Minimality & OOD)
  2) Catch-all / Unlearning (components=0, delta=1):
     - Does the catch-all STILL solve target X via a redundant copy? (Incompleteness)
     - Does the catch-all preserve untargeted Y != X?
  3) Layer concentration & footprint:
     - Alive components & target CI in layers.0.*, layers.1.*, and linear.
"""

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from ali.stage1_score import ALIVE_THRESHOLD, _resolve_checkpoint
from spd.experiments.completeness.models import RedundantCopyTransformer
from spd.models.component_model import ComponentModel, SPDRunInfo
from spd.models.components import WeightDeltaAndMask, make_mask_infos

SUFFICIENCY_KL_MAX = 0.05
LAYER_ACTIVE_CI_THRESH = 0.15


@dataclass
class Stage3Score:
    run_dir: str
    target_token: int
    seed: int
    steps: int
    # Extraction Sufficiency (delta=0, static target-alive components ON)
    extracted_target_acc: float
    extracted_target_prob: float
    extracted_target_kl: float
    sufficiency_pass: bool
    # Minimality / Out-of-domain (delta=0, static target-alive components ON)
    nontarget_mean_l0: float
    extracted_nontarget_acc: float
    extracted_nontarget_mean_prob: float
    # Completeness / Unlearning (components=0, delta=1: catch-all alone)
    catchall_target_acc: float
    catchall_target_prob: float
    catchall_target_kl: float
    catchall_nontarget_acc: float
    unlearning_complete: bool  # True iff catch-all fails on target X (no redundant copy left)
    # Layer preference & footprint
    l0_alive: int
    l1_alive: int
    linear_alive: int
    l0_target_ci_sum: float
    l1_target_ci_sum: float
    linear_target_ci_sum: float
    chosen_layer: str  # "layer0" | "layer1" | "both" | "neither"
    total_alive_components: int
    total_param_footprint_frac: float


def _kl_div_logits(target_logits: Tensor, pred_logits: Tensor) -> float:
    """KL(softmax(target_logits) || softmax(pred_logits)) averaged over batch."""
    log_p = F.log_softmax(target_logits, dim=-1)
    log_q = F.log_softmax(pred_logits, dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum(dim=-1).mean().item())


def _make_delta_masks(
    weight_deltas: dict[str, Tensor],
    batch_shape: tuple[int, ...],
    delta_val: float,
    device: torch.device,
) -> dict[str, WeightDeltaAndMask]:
    return {
        layer: (weight_deltas[layer], torch.full(batch_shape, delta_val, device=device))
        for layer in weight_deltas
    }


def score_stage3_run(run_dir: Path, target_token: int) -> Stage3Score:
    ckpt = _resolve_checkpoint(run_dir)
    run_info = SPDRunInfo.from_path(ckpt)
    model = ComponentModel.from_run_info(run_info).eval().to("cpu")
    device = torch.device("cpu")

    target_model = model.target_model
    assert isinstance(target_model, RedundantCopyTransformer)
    vocab_size = target_model.config.vocab_size
    eq_token = target_model.config.eq_token
    assert 1 <= target_token < vocab_size

    all_x = torch.arange(1, vocab_size, device=device)
    all_tokens = torch.stack([all_x, torch.full_like(all_x, eq_token)], dim=1)  # (15, 2)
    t_idx = target_token - 1
    nt_idxs = [i for i in range(len(all_x)) if i != t_idx]

    with torch.no_grad():
        full = model(all_tokens, cache_type="input")
        full_logits = full.output[:, 1, :]  # (15, vocab_size)
        ci_all = model.calc_causal_importances(
            pre_weight_acts=full.cache,
            detach_inputs=False,
            sampling=run_info.config.sampling,
        ).lower_leaky

        weight_deltas = model.calc_weight_deltas()

        # Alive components on target token (across both sequence positions)
        alive_mask: dict[str, Tensor] = {}
        l0_alive = l1_alive = linear_alive = 0
        l0_ci = l1_ci = linear_ci = 0.0
        nt_l0_terms: list[float] = []
        total_kept_params = 0
        total_orig_params = 0

        for layer_name in sorted(ci_all.keys()):
            ci_l = ci_all[layer_name]  # (15, 2, C)
            ci_t = ci_l[t_idx]  # (2, C)
            ci_nt = ci_l[nt_idxs]  # (14, 2, C)

            alive_t = ci_t.max(dim=0).values > ALIVE_THRESHOLD  # (C,)
            alive_mask[layer_name] = alive_t
            n_alive = int(alive_t.sum().item())
            t_ci_sum = float(ci_t.max(dim=0).values.sum().item())
            nt_l0_terms.append(float((ci_nt > ALIVE_THRESHOLD).float().sum(dim=-1).mean().item()))

            if layer_name.startswith("layers.0."):
                l0_alive += n_alive
                l0_ci += t_ci_sum
            elif layer_name.startswith("layers.1."):
                l1_alive += n_alive
                l1_ci += t_ci_sum
            elif layer_name == "linear":
                linear_alive += n_alive
                linear_ci += t_ci_sum

            comp = model.components[layer_name]
            orig_p = int(comp.d_out) * int(comp.d_in)
            kept_p = min(orig_p, n_alive * (int(comp.d_out) + int(comp.d_in)))
            total_orig_params += orig_p
            total_kept_params += kept_p

        # 1) Static extracted submodel (delta=0, target-alive components ON everywhere)
        static_masks = {
            k: alive_mask[k].float().view(1, 1, -1).expand(len(all_x), 2, -1)
            for k in ci_all
        }
        extracted_logits = model(
            all_tokens,
            mask_infos=make_mask_infos(
                static_masks,
                weight_deltas_and_masks=_make_delta_masks(weight_deltas, (len(all_x), 2), 0.0, device),
            ),
        )[:, 1, :]

        # 2) Catch-all alone (components=0, delta=1) — tests unlearning completeness!
        zero_masks = {k: torch.zeros_like(v) for k, v in ci_all.items()}
        catchall_logits = model(
            all_tokens,
            mask_infos=make_mask_infos(
                zero_masks,
                weight_deltas_and_masks=_make_delta_masks(weight_deltas, (len(all_x), 2), 1.0, device),
            ),
        )[:, 1, :]

        ext_probs = extracted_logits.softmax(dim=-1)
        ca_probs = catchall_logits.softmax(dim=-1)

        ext_t_acc = float((extracted_logits[t_idx].argmax().item() == target_token))
        ext_t_prob = float(ext_probs[t_idx, target_token].item())
        ext_t_kl = _kl_div_logits(full_logits[t_idx : t_idx + 1], extracted_logits[t_idx : t_idx + 1])

        ext_nt_acc = float((extracted_logits[nt_idxs].argmax(dim=-1) == all_x[nt_idxs]).float().mean().item())
        ext_nt_prob = float(ext_probs[nt_idxs, all_x[nt_idxs]].mean().item())

        ca_t_acc = float((catchall_logits[t_idx].argmax().item() == target_token))
        ca_t_prob = float(ca_probs[t_idx, target_token].item())
        ca_t_kl = _kl_div_logits(full_logits[t_idx : t_idx + 1], catchall_logits[t_idx : t_idx + 1])
        ca_nt_acc = float((catchall_logits[nt_idxs].argmax(dim=-1) == all_x[nt_idxs]).float().mean().item())

        l0_on = l0_ci > LAYER_ACTIVE_CI_THRESH
        l1_on = l1_ci > LAYER_ACTIVE_CI_THRESH
        if l0_on and l1_on:
            chosen = "both"
        elif l0_on:
            chosen = "layer0"
        elif l1_on:
            chosen = "layer1"
        else:
            chosen = "neither"

        return Stage3Score(
            run_dir=str(run_dir),
            target_token=target_token,
            seed=run_info.config.seed,
            steps=run_info.config.steps,
            extracted_target_acc=ext_t_acc,
            extracted_target_prob=ext_t_prob,
            extracted_target_kl=ext_t_kl,
            sufficiency_pass=(ext_t_acc == 1.0 and ext_t_kl <= SUFFICIENCY_KL_MAX),
            nontarget_mean_l0=sum(nt_l0_terms) / len(nt_l0_terms),
            extracted_nontarget_acc=ext_nt_acc,
            extracted_nontarget_mean_prob=ext_nt_prob,
            catchall_target_acc=ca_t_acc,
            catchall_target_prob=ca_t_prob,
            catchall_target_kl=ca_t_kl,
            catchall_nontarget_acc=ca_nt_acc,
            unlearning_complete=(ca_t_acc == 0.0),
            l0_alive=l0_alive,
            l1_alive=l1_alive,
            linear_alive=linear_alive,
            l0_target_ci_sum=l0_ci,
            l1_target_ci_sum=l1_ci,
            linear_target_ci_sum=linear_ci,
            chosen_layer=chosen,
            total_alive_components=l0_alive + l1_alive + linear_alive,
            total_param_footprint_frac=total_kept_params / total_orig_params,
        )


def format_stage3_summary(s: Stage3Score) -> str:
    return (
        f"Token={s.target_token:2d}  seed={s.seed}  "
        f"Extract={'PASS' if s.sufficiency_pass else 'FAIL'} "
        f"(acc={s.extracted_target_acc:.0f}, p={s.extracted_target_prob:.3f}, kl={s.extracted_target_kl:.4f})  "
        f"OOD_acc={s.extracted_nontarget_acc:.3f}  "
        f"CatchAll={'UNLEARNED' if s.unlearning_complete else 'RETAINED'} "
        f"(acc={s.catchall_target_acc:.0f}, p={s.catchall_target_prob:.3f})  "
        f"Layer={s.chosen_layer} (L0={s.l0_alive}, L1={s.l1_alive}, lin={s.linear_alive}, "
        f"fp={s.total_param_footprint_frac:.2%})"
    )


if __name__ == "__main__":
    assert len(sys.argv) == 3, "Usage: python ali/stage3_score.py <run_dir> <target_token>"
    sc = score_stage3_run(Path(sys.argv[1]), int(sys.argv[2]))
    print(format_stage3_summary(sc))
    print(json.dumps(asdict(sc), indent=2))
