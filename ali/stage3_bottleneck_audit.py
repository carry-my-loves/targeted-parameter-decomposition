"""Stage 3 bottleneck-masking audit across all 45 completed RedundantCopyTransformer runs.

Compares three complementary evaluations on every saved checkpoint:
  1) Extracted submodel (delta=0, target-alive components ON) — Extraction Sufficiency
  2) Full catch-all (all components=0, delta=1) — Naive End-to-End Unlearning Check
  3) Attention-only catch-all (layers.0/1 components=0, delta=1; non-redundant `linear`
     kept full) — Exposes hidden redundant attention copies masked by the `linear` bottleneck!

Saves per-run audit results to ali/stage3_sweep/bottleneck_audit.json.
"""

import json
from pathlib import Path

import torch

from ali.stage1_score import _resolve_checkpoint
from spd.models.component_model import ComponentModel, SPDRunInfo
from spd.models.components import make_mask_infos

HERE = Path(__file__).parent
SWEEP_DIR = HERE / "stage3_sweep"
RESULTS_PATH = SWEEP_DIR / "results.jsonl"
AUDIT_PATH = SWEEP_DIR / "bottleneck_audit.json"


def main() -> None:
    rows = [json.loads(l) for l in RESULTS_PATH.read_text().splitlines() if l.strip()]
    assert len(rows) > 0, f"No Stage 3 results found in {RESULTS_PATH}"

    audited: list[dict] = []
    for r in rows:
        ckpt = _resolve_checkpoint(Path(r["run_dir"]))
        ri = SPDRunInfo.from_path(ckpt)
        m = ComponentModel.from_run_info(ri).eval()
        tok = int(r["target_token"])
        x = torch.tensor([[tok, 0]])
        with torch.no_grad():
            wd = m.calc_weight_deltas()
            masks, dmasks = {}, {}
            for k, comp in m.components.items():
                if k == "linear":
                    masks[k] = torch.ones(1, 2, comp.C)
                    dmasks[k] = (wd[k], torch.ones(1, 2))
                else:
                    masks[k] = torch.zeros(1, 2, comp.C)
                    dmasks[k] = (wd[k], torch.ones(1, 2))
            logits = m(x, mask_infos=make_mask_infos(masks, weight_deltas_and_masks=dmasks))[:, 1, :]
            probs = logits.softmax(dim=-1)
            attn_ca_prob = float(probs[0, tok].item())
            attn_ca_acc = float(logits.argmax(dim=-1).item() == tok)

        audited.append(
            {
                "target_token": tok,
                "seed": int(r["seed"]),
                "chosen_layer": r["chosen_layer"],
                "extracted_target_prob": r["extracted_target_prob"],
                "extracted_target_acc": r["extracted_target_acc"],
                "sufficiency_pass": r["sufficiency_pass"],
                "full_catchall_prob": r["catchall_target_prob"],
                "full_catchall_acc": r["catchall_target_acc"],
                "attn_only_catchall_prob": attn_ca_prob,
                "attn_only_catchall_acc": attn_ca_acc,
                "bottleneck_masked": bool(r["catchall_target_acc"] == 0.0 and attn_ca_acc == 1.0),
            }
        )

    n = len(audited)
    n_ext = sum(1 for a in audited if a["sufficiency_pass"])
    n_full_ret = sum(1 for a in audited if a["full_catchall_acc"] == 1.0)
    n_attn_ret = sum(1 for a in audited if a["attn_only_catchall_acc"] == 1.0)
    n_masked = sum(1 for a in audited if a["bottleneck_masked"])

    by_layer: dict[str, dict[str, int]] = {}
    for a in audited:
        ch = a["chosen_layer"]
        d = by_layer.setdefault(ch, {"total": 0, "full_retained": 0, "attn_retained": 0, "masked": 0})
        d["total"] += 1
        d["full_retained"] += int(a["full_catchall_acc"] == 1.0)
        d["attn_retained"] += int(a["attn_only_catchall_acc"] == 1.0)
        d["masked"] += int(a["bottleneck_masked"])

    summary = {
        "n_runs": n,
        "n_extract_pass": n_ext,
        "n_full_catchall_retained": n_full_ret,
        "n_attn_only_catchall_retained": n_attn_ret,
        "n_bottleneck_masked": n_masked,
        "mean_extracted_prob": sum(a["extracted_target_prob"] for a in audited) / n,
        "mean_full_catchall_prob": sum(a["full_catchall_prob"] for a in audited) / n,
        "mean_attn_only_catchall_prob": sum(a["attn_only_catchall_prob"] for a in audited) / n,
        "by_chosen_layer": by_layer,
        "runs": audited,
    }
    AUDIT_PATH.write_text(json.dumps(summary, indent=2))
    print(
        f"Stage 3 Bottleneck Audit ({n} runs):\n"
        f"  Extract PASS (delta=0):            {n_ext}/{n}  (mean P={summary['mean_extracted_prob']:.3f})\n"
        f"  Full catch-all retained (all c=0): {n_full_ret}/{n}  (mean P={summary['mean_full_catchall_prob']:.3f})\n"
        f"  Attn-only catch-all retained:      {n_attn_ret}/{n}  (mean P={summary['mean_attn_only_catchall_prob']:.3f})\n"
        f"  Bottleneck-masked false positives: {n_masked}/{n}\n"
        f"  By chosen layer: {by_layer}",
        flush=True,
    )


if __name__ == "__main__":
    main()
