"""Stage 1 speed budget: time targeted decomposition variants on resid_mlp2_seed0
targeting [5, 15, 25, 35] (the repo's default 4-feature target set) and score every
variant with the locked ali/stage1_score.py metrics.

Runs one variant at a time (CPU-safe). Evaluation happens once at the final step.
"""

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from ali.stage1_score import format_score_summary, score_run

HERE = Path(__file__).parent
BASE_CONFIG_PATH = HERE.parent / "spd/experiments/resid_mlp/resid_mlp2-targeted_config.yaml"
MODEL_PATH = HERE / "models/resid_mlp2_seed0/resid_mlp.pth"
SPD_OUT_DIR = HERE / "spd_out"

# Variants: name -> (steps, batch_size, C, hidden_dim, lr)
VARIANTS = {
    "s1_1000steps_b256_C20": (1000, 256, 20, 32, 1e-3),
    "s2_1500steps_b512_C20": (1500, 512, 20, 32, 1e-3),
    "s3_2500steps_b512_C30": (2500, 512, 30, 48, 5e-4),
}


def make_config(steps: int, batch_size: int, c_val: int, hidden_dim: int, lr: float) -> dict:
    cfg = yaml.safe_load(BASE_CONFIG_PATH.read_text())
    cfg["wandb_project"] = None
    cfg["autocast_bf16"] = False
    cfg["pretrained_model_path"] = str(MODEL_PATH)
    cfg["seed"] = 0
    cfg["steps"] = steps
    cfg["batch_size"] = batch_size
    cfg["eval_batch_size"] = batch_size
    cfg["nontarget_batch_size"] = batch_size
    cfg["nontarget_eval_batch_size"] = batch_size
    cfg["ci_config"]["hidden_dims"] = [hidden_dim]
    for mod in cfg["module_info"]:
        mod["C"] = c_val
    cfg["lr_schedule"]["start_val"] = lr
    cfg["train_log_freq"] = steps
    cfg["eval_freq"] = steps
    cfg["slow_eval_freq"] = steps
    cfg["slow_eval_on_first_step"] = False
    cfg["n_eval_steps"] = 10
    # Add TargetReconLoss & NontargetReconLoss for extra logging visibility
    cfg["eval_metric_configs"] = [
        {"classname": "CI_L0", "groups": None},
        {"classname": "TargetedCIHeatmap", "n_nontarget_examples": 100},
        {"classname": "TargetReconLoss", "rounding_threshold": 0.1},
        {"classname": "NontargetReconLoss", "rounding_threshold": 0.1, "n_nontarget_batches": 5},
    ]
    return cfg


def main() -> None:
    env = dict(os.environ)
    env["SPD_OUT_DIR"] = str(SPD_OUT_DIR)
    env["PYTHONPATH"] = str(HERE.parent)
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"

    results = []
    out_dir_prefix = HERE / "stage1_budget"
    out_dir_prefix.mkdir(parents=True, exist_ok=True)

    for name, (steps, batch_size, c_val, hidden_dim, lr) in VARIANTS.items():
        cfg_path = out_dir_prefix / f"{name}.yaml"
        log_path = out_dir_prefix / f"{name}.log"
        cfg = make_config(steps, batch_size, c_val, hidden_dim, lr)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

        print(f"\n=== Running {name} (steps={steps}, batch={batch_size}, C={c_val}, lr={lr}) ===", flush=True)
        t0 = time.time()
        with log_path.open("w") as f:
            proc = subprocess.run(
                [sys.executable, "spd/experiments/resid_mlp/resid_mlp_decomposition.py", str(cfg_path)],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )
        wall = time.time() - t0
        assert proc.returncode == 0, f"{name} failed (exit {proc.returncode}); see {log_path}"

        log_text = log_path.read_text(errors="replace")
        matches = re.findall(r"(/\S*spd_out/spd/s-[0-9a-f]+)", log_text)
        assert matches, f"Could not find output run dir in {log_path}"
        run_dir = Path(matches[-1])

        score = score_run(run_dir)
        print(f"Wall time: {wall:.1f}s  ({steps / wall:.1f} steps/s)  out: {run_dir}", flush=True)
        print(format_score_summary(score), flush=True)
        results.append({"variant": name, "wall_s": round(wall, 1), "score": asdict(score)})

    summary_path = out_dir_prefix / "budget_results.json"
    summary_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved budget summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
