"""Stage 2 recipe calibration (before locking the single fixed Stage 2 recipe).

Tests impmin_coeff values scaled to the 32-feature MSE scale (vs Stage 1's 100-feature
scale) on task A0 = [0, 1, 4], seed 0, with batch_size=256 and steps=1200.
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

from ali.stage1_score import format_score_summary, score_run
from ali.stage2_families import HERE, SPD_OUT_DIR, STAGE2_MODEL_PATH

BASE_CONFIG_PATH = HERE.parent / "spd/experiments/resid_mlp/resid_mlp2-targeted_config.yaml"
OUT_DIR = HERE / "stage2_budget"

# name -> (steps, batch_size, C, lr, impmin_coeff, nontarget_impmin_ratio)
VARIANTS = {
    "c4_imp1e-4": (1200, 256, 16, 2e-3, 1e-4, 1.0),
    "c5_imp1.5e-4": (1200, 256, 16, 2e-3, 1.5e-4, 1.0),
}


def make_cfg(steps: int, bs: int, c_val: int, lr: float, imp: float, nt_ratio: float) -> dict:
    cfg = yaml.safe_load(BASE_CONFIG_PATH.read_text())
    cfg["wandb_project"] = None
    cfg["autocast_bf16"] = False
    cfg["pretrained_model_path"] = str(STAGE2_MODEL_PATH)
    cfg["seed"] = 0
    cfg["steps"] = steps
    cfg["batch_size"] = bs
    cfg["eval_batch_size"] = bs
    cfg["nontarget_batch_size"] = bs
    cfg["nontarget_eval_batch_size"] = bs
    cfg["nontarget_impmin_coeff_ratio"] = nt_ratio
    cfg["ci_config"]["hidden_dims"] = [32]
    for mod in cfg["module_info"]:
        mod["C"] = c_val
    for loss_cfg in cfg["loss_metric_configs"]:
        if loss_cfg["classname"] == "ImportanceMinimalityLoss":
            loss_cfg["coeff"] = imp
    cfg["lr_schedule"]["start_val"] = lr
    cfg["train_log_freq"] = steps
    cfg["eval_freq"] = steps
    cfg["slow_eval_freq"] = steps
    cfg["slow_eval_on_first_step"] = False
    cfg["n_eval_steps"] = 1
    cfg["eval_metric_configs"] = []
    cfg["task_config"]["active_indices"] = [0, 1, 4]
    cfg["task_config"]["feature_probability"] = 0.35
    cfg["nontarget_task_config"]["feature_probability"] = 0.05
    return cfg


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["SPD_OUT_DIR"] = str(SPD_OUT_DIR)
    env["PYTHONPATH"] = str(HERE.parent)
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"

    for name, params in VARIANTS.items():
        cfg_path = OUT_DIR / f"{name}.yaml"
        log_path = OUT_DIR / f"{name}.log"
        cfg_path.write_text(yaml.safe_dump(make_cfg(*params), sort_keys=False))
        print(f"\n=== {name} {params} ===", flush=True)
        t0 = time.time()
        with log_path.open("w") as f:
            proc = subprocess.run(
                [sys.executable, "spd/experiments/resid_mlp/resid_mlp_decomposition.py", str(cfg_path)],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )
        wall = time.time() - t0
        assert proc.returncode == 0, f"{name} failed; see {log_path}"
        matches = re.findall(r"(/\S*spd_out/spd/s-[0-9a-f]+)", log_path.read_text(errors="replace"))
        run_dir = Path(matches[-1])
        score = score_run(run_dir)
        print(f"  wall={wall:.1f}s -> {run_dir.name}", flush=True)
        print(format_score_summary(score), flush=True)


if __name__ == "__main__":
    main()
