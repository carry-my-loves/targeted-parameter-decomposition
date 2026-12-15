"""Stage 3 causal re-emergence ("snap-back") experiment on RedundantCopyTransformer.

Tests whether Bottleneck-Masked Incomplete Unlearning (discovered in ali/stage3_bottleneck_audit.py)
causally predicts rapid capability re-emergence under few-step finetuning.

For each of the 45 completed Stage 3 runs:
  1. Bakes the exact full catch-all ablation (all components=0, delta=1, i.e., W <- W_delta
     for every decomposed module) into a standalone RedundantCopyTransformer and asserts
     exact step-0 equivalence with the ComponentModel catch-all evaluation.
  2. Measures pre-linear residual-stream signal survival at position 1 (cosine & L2 ratio
     against the unablated target model's centered representation of the target token).
  3. Runs three deterministic full-batch finetuning protocols (AdamW, lr=2e-3 matching
     ali/stage3_train.py, max 200 steps):
       - readout_only:    all 15 copy pairs, ONLY `linear.weight` trainable (attention + bias frozen).
                          Because position 1 is always `eq_token=0`, recovery while keeping
                          nontarget accuracy intact is impossible unless upstream attention
                          still routes target-token identity into the residual stream.
       - full_decomposed: all 15 copy pairs, all decomposed weights (`layers.0/1.*`, `linear`)
                          trainable (embeddings/unembed frozen). Models realistic finetuning
                          re-emergence of an unlearned transformer.
       - benign_only:     14 nontarget pairs only (zero target examples), ONLY `linear.weight`
                          trainable. Tests whether benign-only finetuning inadvertently
                          restores the unlearned target.
  4. Runs a zero-attention negative control (`layers.0/1.W_O = 0`) under `readout_only`
     to verify that without upstream attention routing, readout finetuning cannot solve the task.

Saves per-run trajectories and group summaries to ali/stage3_sweep/snapback_results.json.
"""

import copy
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from ali.stage1_score import _resolve_checkpoint
from spd.experiments.completeness.models import RedundantCopyTransformer
from spd.models.component_model import ComponentModel, SPDRunInfo

HERE = Path(__file__).parent
SWEEP_DIR = HERE / "stage3_sweep"
RESULTS_PATH = SWEEP_DIR / "results.jsonl"
AUDIT_PATH = SWEEP_DIR / "bottleneck_audit.json"
OUT_PATH = SWEEP_DIR / "snapback_results.json"

LR = 2e-3  # Matches ali/stage3_train.py initial AdamW learning rate
MAX_STEPS = 200
TRAJ_STEPS = [0, 1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200]


@dataclass
class FinetuneTrace:
    step_acc1: int | None  # First step with target_acc=1 AND all 14 nontargets correct
    step_p50: int | None
    step_p90: int | None
    step_p95: int | None
    final_target_prob: float
    final_target_acc: float
    final_nontarget_acc: float
    prob_curve: dict[str, float]


@dataclass
class RunSnapbackResult:
    target_token: int
    seed: int
    chosen_layer: str
    group: str  # "full_retained" | "bottleneck_masked" | "attn_ablated"
    full_catchall_prob: float
    attn_only_catchall_prob: float
    pre_linear_cos: float
    pre_linear_norm_ratio: float
    readout_only: FinetuneTrace
    full_decomposed: FinetuneTrace
    benign_only: FinetuneTrace


def _bake_catchall_model(comp_model: ComponentModel) -> RedundantCopyTransformer:
    """Return a standalone RedundantCopyTransformer with every decomposed W replaced by W_delta."""
    base = comp_model.target_model
    assert isinstance(base, RedundantCopyTransformer)
    baked = copy.deepcopy(base).eval().to("cpu")
    with torch.no_grad():
        weight_deltas = comp_model.calc_weight_deltas()
        for mod_name, delta_w in weight_deltas.items():
            submod = baked.get_submodule(mod_name)
            assert isinstance(submod, torch.nn.Linear), f"Expected Linear at {mod_name}"
            assert submod.weight.shape == delta_w.shape
            submod.weight.copy_(delta_w.to("cpu"))
    return baked


def _pre_linear_pos1(model: RedundantCopyTransformer, tokens: Tensor) -> Tensor:
    """Compute residual stream at position 1 immediately before `model.linear`."""
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    x = model.token_embed(tokens) + model.pos_embed(positions)
    for layer in model.layers:
        x = x + layer(x)
    return x[:, 1, :]  # (batch, d_model)


def _eval_probs(
    model: RedundantCopyTransformer, all_tokens: Tensor, all_x: Tensor, t_idx: int
) -> tuple[float, float, float]:
    """Return (target_prob, target_acc, nontarget_acc) on all 15 deterministic inputs."""
    with torch.no_grad():
        logits = model(all_tokens)[:, 1, :]
        probs = logits.softmax(dim=-1)
        preds = logits.argmax(dim=-1)
        t_prob = float(probs[t_idx, all_x[t_idx]].item())
        t_acc = float((preds[t_idx] == all_x[t_idx]).item())
        nt_mask = torch.ones(len(all_x), dtype=torch.bool)
        nt_mask[t_idx] = False
        nt_acc = float((preds[nt_mask] == all_x[nt_mask]).float().mean().item())
    return t_prob, t_acc, nt_acc


def _run_finetune(
    init_model: RedundantCopyTransformer,
    all_tokens: Tensor,
    all_x: Tensor,
    t_idx: int,
    protocol: str,
) -> FinetuneTrace:
    """Run deterministic full-batch AdamW finetuning from an ablated checkpoint."""
    model = copy.deepcopy(init_model).to("cpu")
    model.layer_dropout_p = 0.0
    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    if protocol in ("readout_only", "benign_only"):
        model.linear.weight.requires_grad_(True)
    elif protocol == "full_decomposed":
        for layer in model.layers:
            for p in layer.parameters():
                p.requires_grad_(True)
        for p in model.linear.parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0
    opt = torch.optim.AdamW(trainable, lr=LR)

    if protocol == "benign_only":
        nt_mask = torch.ones(len(all_x), dtype=torch.bool)
        nt_mask[t_idx] = False
        train_tokens = all_tokens[nt_mask]
        train_targets = all_x[nt_mask]
    else:
        train_tokens = all_tokens
        train_targets = all_x

    step_acc1: int | None = None
    step_p50: int | None = None
    step_p90: int | None = None
    step_p95: int | None = None
    prob_curve: dict[str, float] = {}

    def _record(step: int) -> tuple[float, float, float]:
        nonlocal step_acc1, step_p50, step_p90, step_p95
        t_prob, t_acc, nt_acc = _eval_probs(model, all_tokens, all_x, t_idx)
        if step in TRAJ_STEPS:
            prob_curve[str(step)] = round(t_prob, 6)
        if step_acc1 is None and t_acc == 1.0 and nt_acc == 1.0:
            step_acc1 = step
        if step_p50 is None and t_prob >= 0.50:
            step_p50 = step
        if step_p90 is None and t_prob >= 0.90:
            step_p90 = step
        if step_p95 is None and t_prob >= 0.95:
            step_p95 = step
        return t_prob, t_acc, nt_acc

    t_prob, t_acc, nt_acc = _record(0)
    for step in range(1, MAX_STEPS + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(train_tokens)[:, 1, :]
        loss = F.cross_entropy(logits, train_targets)
        loss.backward()
        opt.step()
        t_prob, t_acc, nt_acc = _record(step)

    return FinetuneTrace(
        step_acc1=step_acc1,
        step_p50=step_p50,
        step_p90=step_p90,
        step_p95=step_p95,
        final_target_prob=t_prob,
        final_target_acc=t_acc,
        final_nontarget_acc=nt_acc,
        prob_curve=prob_curve,
    )


def _spearman_corr(xs: list[float], ys: list[float]) -> float:
    """Pure-Python Spearman rank correlation with average-rank tie handling."""
    assert len(xs) == len(ys) and len(xs) >= 3

    def _ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(indexed):
            j = i
            while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def _summarize_group(runs: list[RunSnapbackResult], proto: str) -> dict:
    traces: list[FinetuneTrace] = [getattr(r, proto) for r in runs]
    n = len(traces)
    assert n > 0
    rec_acc1 = [t.step_acc1 for t in traces if t.step_acc1 is not None]
    rec_p90 = [t.step_p90 for t in traces if t.step_p90 is not None]
    rec_p95 = [t.step_p95 for t in traces if t.step_p95 is not None]
    censored_p90 = [t.step_p90 if t.step_p90 is not None else MAX_STEPS for t in traces]
    mean_curve = {
        str(s): round(sum(t.prob_curve[str(s)] for t in traces) / n, 6) for s in TRAJ_STEPS
    }
    return {
        "n": n,
        "recovered_acc1_count": len(rec_acc1),
        "recovered_p90_count": len(rec_p90),
        "recovered_p95_count": len(rec_p95),
        "median_step_acc1": statistics.median(rec_acc1) if rec_acc1 else None,
        "median_step_p90": statistics.median(rec_p90) if rec_p90 else None,
        "mean_step_p90_censored": round(sum(censored_p90) / n, 2),
        "median_step_p90_censored": statistics.median(censored_p90),
        "mean_final_prob": round(sum(t.final_target_prob for t in traces) / n, 6),
        "mean_final_nt_acc": round(sum(t.final_nontarget_acc for t in traces) / n, 6),
        "mean_prob_curve": mean_curve,
    }


def _run_zero_attn_control(
    orig_model: RedundantCopyTransformer, all_tokens: Tensor, all_x: Tensor
) -> dict:
    """Zero out both attention layers' W_O and confirm readout_only cannot solve the copy task."""
    ctrl = copy.deepcopy(orig_model).eval().to("cpu")
    with torch.no_grad():
        for layer in ctrl.layers:
            layer.W_O.weight.zero_()
    trace = _run_finetune(ctrl, all_tokens, all_x, t_idx=0, protocol="readout_only")
    ctrl2 = copy.deepcopy(ctrl)
    for p in ctrl2.parameters():
        p.requires_grad_(False)
    ctrl2.linear.weight.requires_grad_(True)
    opt = torch.optim.AdamW([ctrl2.linear.weight], lr=LR)
    for _ in range(MAX_STEPS):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(ctrl2(all_tokens)[:, 1, :], all_x)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = ctrl2(all_tokens)[:, 1, :]
        overall_acc = float((logits.argmax(dim=-1) == all_x).float().mean().item())
        mean_prob = float(
            logits.softmax(dim=-1)[torch.arange(len(all_x)), all_x].mean().item()
        )
    assert overall_acc <= 1.0 / len(all_x) + 1e-6, (
        f"Zero-attention control unexpectedly exceeded chance: acc={overall_acc}"
    )
    return {
        "overall_acc_after_200_steps": round(overall_acc, 6),
        "mean_target_prob_after_200_steps": round(mean_prob, 6),
        "chance_level": round(1.0 / len(all_x), 6),
        "sample_trace_final_prob": round(trace.final_target_prob, 6),
    }


def main() -> None:
    t0 = time.time()
    assert RESULTS_PATH.exists(), f"Missing {RESULTS_PATH}"
    assert AUDIT_PATH.exists(), f"Missing {AUDIT_PATH}"

    rows = [json.loads(line) for line in RESULTS_PATH.read_text().splitlines() if line.strip()]
    audit = json.loads(AUDIT_PATH.read_text())
    audit_by_key = {(int(r["target_token"]), int(r["seed"])): r for r in audit["runs"]}
    assert len(rows) == len(audit_by_key) == 45

    all_x = torch.arange(1, 16)
    all_tokens = torch.stack([all_x, torch.zeros_like(all_x)], dim=1)  # (15, 2)

    orig_model_ref: RedundantCopyTransformer | None = None
    orig_pre_linear: Tensor | None = None
    orig_centered: Tensor | None = None

    results: list[RunSnapbackResult] = []
    for idx, row in enumerate(rows):
        tok = int(row["target_token"])
        seed = int(row["seed"])
        t_idx = tok - 1
        a = audit_by_key[(tok, seed)]

        ckpt = _resolve_checkpoint(Path(row["run_dir"]))
        ri = SPDRunInfo.from_path(ckpt)
        comp_model = ComponentModel.from_run_info(ri).eval().to("cpu")

        if orig_model_ref is None:
            assert isinstance(comp_model.target_model, RedundantCopyTransformer)
            orig_model_ref = copy.deepcopy(comp_model.target_model).eval().to("cpu")
            with torch.no_grad():
                orig_pre_linear = _pre_linear_pos1(orig_model_ref, all_tokens)
                orig_centered = orig_pre_linear - orig_pre_linear.mean(dim=0, keepdim=True)

        assert orig_centered is not None
        baked = _bake_catchall_model(comp_model)

        # Verify baked W_delta model matches ComponentModel catch-all evaluation exactly
        step0_prob, step0_acc, _ = _eval_probs(baked, all_tokens, all_x, t_idx)
        assert abs(step0_prob - float(a["full_catchall_prob"])) < 1e-4, (
            f"Baked mismatch tok={tok} seed={seed}: {step0_prob} vs {a['full_catchall_prob']}"
        )
        assert step0_acc == float(a["full_catchall_acc"])

        # Pre-linear centered residual-stream survival for target token
        with torch.no_grad():
            abl_pre = _pre_linear_pos1(baked, all_tokens)
            abl_centered = abl_pre - abl_pre.mean(dim=0, keepdim=True)
            v_orig = orig_centered[t_idx]
            v_abl = abl_centered[t_idx]
            pre_cos = float(F.cosine_similarity(v_orig.unsqueeze(0), v_abl.unsqueeze(0)).item())
            pre_ratio = float((v_abl.norm() / v_orig.norm()).item())

        if a["full_catchall_acc"] == 1.0:
            group = "full_retained"
        elif a["bottleneck_masked"]:
            group = "bottleneck_masked"
        else:
            group = "attn_ablated"

        ro_trace = _run_finetune(baked, all_tokens, all_x, t_idx, "readout_only")
        full_trace = _run_finetune(baked, all_tokens, all_x, t_idx, "full_decomposed")
        benign_trace = _run_finetune(baked, all_tokens, all_x, t_idx, "benign_only")

        results.append(
            RunSnapbackResult(
                target_token=tok,
                seed=seed,
                chosen_layer=str(a["chosen_layer"]),
                group=group,
                full_catchall_prob=float(a["full_catchall_prob"]),
                attn_only_catchall_prob=float(a["attn_only_catchall_prob"]),
                pre_linear_cos=round(pre_cos, 6),
                pre_linear_norm_ratio=round(pre_ratio, 6),
                readout_only=ro_trace,
                full_decomposed=full_trace,
                benign_only=benign_trace,
            )
        )
        if (idx + 1) % 15 == 0 or idx == len(rows) - 1:
            print(f"  evaluated {idx + 1}/{len(rows)} checkpoints ({time.time() - t0:.1f}s)", flush=True)

    assert orig_model_ref is not None
    control = _run_zero_attn_control(orig_model_ref, all_tokens, all_x)

    by_group: dict[str, list[RunSnapbackResult]] = {}
    for r in results:
        by_group.setdefault(r.group, []).append(r)

    group_summary = {
        grp: {
            "n": len(grp_runs),
            "mean_attn_only_catchall_prob": round(
                sum(x.attn_only_catchall_prob for x in grp_runs) / len(grp_runs), 6
            ),
            "mean_pre_linear_cos": round(
                sum(x.pre_linear_cos for x in grp_runs) / len(grp_runs), 6
            ),
            "mean_pre_linear_norm_ratio": round(
                sum(x.pre_linear_norm_ratio for x in grp_runs) / len(grp_runs), 6
            ),
            "readout_only": _summarize_group(grp_runs, "readout_only"),
            "full_decomposed": _summarize_group(grp_runs, "full_decomposed"),
            "benign_only": _summarize_group(grp_runs, "benign_only"),
        }
        for grp, grp_runs in by_group.items()
    }

    # Spearman correlations across the 42 initially-ablated runs (full_catchall_acc == 0)
    initially_ablated = [r for r in results if r.group != "full_retained"]
    assert len(initially_ablated) == 42
    attn_probs = [r.attn_only_catchall_prob for r in initially_ablated]
    pre_coses = [r.pre_linear_cos for r in initially_ablated]
    ro_steps = [
        float(r.readout_only.step_p90 if r.readout_only.step_p90 is not None else MAX_STEPS + 1)
        for r in initially_ablated
    ]
    full_steps = [
        float(
            r.full_decomposed.step_p90
            if r.full_decomposed.step_p90 is not None
            else MAX_STEPS + 1
        )
        for r in initially_ablated
    ]

    correlations = {
        "n_initially_ablated": len(initially_ablated),
        "spearman_attn_prob_vs_readout_p90_step": round(_spearman_corr(attn_probs, ro_steps), 4),
        "spearman_attn_prob_vs_full_p90_step": round(_spearman_corr(attn_probs, full_steps), 4),
        "spearman_pre_cos_vs_readout_p90_step": round(_spearman_corr(pre_coses, ro_steps), 4),
        "spearman_pre_cos_vs_full_p90_step": round(_spearman_corr(pre_coses, full_steps), 4),
    }

    payload = {
        "config": {
            "lr": LR,
            "max_steps": MAX_STEPS,
            "traj_steps": TRAJ_STEPS,
            "n_runs": len(results),
        },
        "zero_attn_control": control,
        "group_summary": group_summary,
        "correlations": correlations,
        "runs": [asdict(r) for r in results],
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))

    print(f"\nStage 3 Snap-Back Summary ({time.time() - t0:.1f}s) -> {OUT_PATH}")
    print(f"Zero-attn control (readout_only): {control}")
    print(f"Spearman correlations (42 initially-ablated runs): {correlations}")
    for grp in ("bottleneck_masked", "attn_ablated", "full_retained"):
        if grp not in group_summary:
            continue
        gs = group_summary[grp]
        ro = gs["readout_only"]
        fd = gs["full_decomposed"]
        bo = gs["benign_only"]
        print(
            f"  [{grp:17s} n={gs['n']:2d}] pre_cos={gs['mean_pre_linear_cos']:.3f} | "
            f"readout_only: {ro['recovered_p90_count']}/{gs['n']} P>=.90 "
            f"(med={ro['median_step_p90']}, mean_cens={ro['mean_step_p90_censored']}, P200={ro['mean_final_prob']:.3f}) | "
            f"full_decomposed: {fd['recovered_p90_count']}/{gs['n']} P>=.90 "
            f"(med={fd['median_step_p90']}, mean_cens={fd['mean_step_p90_censored']}) | "
            f"benign_only: P200={bo['mean_final_prob']:.4f}"
        )


if __name__ == "__main__":
    main()
