"""Stage 1 fixed-recipe sweep on resid_mlp2_seed0 (100 features, 2 layers).

One fixed recipe across EVERY target, zero per-target tuning, 3 seeds (0, 1, 2) per target:
  - steps=1500, batch_size=512, C=20, hidden_dims=[32], lr=1e-3 (constant)
  - ImportanceMinimalityLoss(coeff=3e-5, pnorm=1.0), StochasticReconSubsetLoss(coeff=2.0)
  - autocast_bf16=False (fp32 for 6x CPU speed + exactness)
  - eval_metric_configs=[] (scored deterministically with ali/stage1_score.py after each run)

Resumable: appends each run to ali/stage1_sweep/results.jsonl, computes cross-seed stability
after each target completes all 3 seeds, and regenerates ali/stage1_report.html live.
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

from ali.stage1_report import build_report
from ali.stage1_score import format_score_summary, score_run
from ali.stage1_stability import compute_seed_stability

HERE = Path(__file__).parent
BASE_CONFIG_PATH = HERE.parent / "spd/experiments/resid_mlp/resid_mlp2-targeted_config.yaml"
MODEL_PATH = HERE / "models/resid_mlp2_seed0/resid_mlp.pth"
SPD_OUT_DIR = HERE / "spd_out"
SWEEP_DIR = HERE / "stage1_sweep"
RESULTS_PATH = SWEEP_DIR / "results.jsonl"
STABILITY_PATH = SWEEP_DIR / "stability.json"

SEEDS = [0, 1, 2]

# Fixed recipe locked from the Stage 1 speed budget (never tuned per target)
FIXED_RECIPE = {
    "steps": 1500,
    "batch_size": 512,
    "C": 20,
    "hidden_dim": 32,
    "lr": 1e-3,
    "autocast_bf16": False,
}

# Interleaved target list: first 7 targets give an immediate multi-scale read (|T|=1,2,3,4),
# followed by the remaining singles, pairs, triples, and quads (24 targets x 3 seeds = 72 runs).
TARGET_SETS: list[list[int]] = [
    # Wave 1: quick multi-scale coverage (7 targets = 21 runs)
    [5],
    [42],
    [5, 15],
    [23, 68],
    [5, 15, 25],
    [10, 40, 70],
    [5, 15, 25, 35],
    # Wave 2: broad single-feature sweep + more pairs, triples, quads (17 targets = 51 runs)
    [0],
    [17],
    [25],
    [33],
    [50],
    [58],
    [67],
    [75],
    [84],
    [92],
    [12, 47],
    [34, 81],
    [55, 92],
    [18, 52, 87],
    [21, 59, 95],
    [11, 31, 51, 71],
    [2, 27, 64, 89],
]


def _target_key(indices: list[int]) -> str:
    return ",".join(str(x) for x in indices)


def _load_existing() -> dict[tuple[str, int], dict]:
    existing: dict[tuple[str, int], dict] = {}
    if not RESULTS_PATH.exists():
        return existing
    for line in RESULTS_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        existing[(_target_key(row["target_indices"]), int(row["seed"]))] = row
    return existing


def _make_config(target_indices: list[int], seed: int) -> dict:
    cfg = yaml.safe_load(BASE_CONFIG_PATH.read_text())
    cfg["wandb_project"] = None
    cfg["autocast_bf16"] = FIXED_RECIPE["autocast_bf16"]
    cfg["pretrained_model_path"] = str(MODEL_PATH)
    cfg["seed"] = seed
    cfg["steps"] = FIXED_RECIPE["steps"]
    bs = FIXED_RECIPE["batch_size"]
    cfg["batch_size"] = bs
    cfg["eval_batch_size"] = bs
    cfg["nontarget_batch_size"] = bs
    cfg["nontarget_eval_batch_size"] = bs
    cfg["ci_config"]["hidden_dims"] = [FIXED_RECIPE["hidden_dim"]]
    for mod in cfg["module_info"]:
        mod["C"] = FIXED_RECIPE["C"]
    cfg["lr_schedule"]["start_val"] = FIXED_RECIPE["lr"]
    cfg["train_log_freq"] = FIXED_RECIPE["steps"]
    cfg["eval_freq"] = FIXED_RECIPE["steps"]
    cfg["slow_eval_freq"] = FIXED_RECIPE["steps"]
    cfg["slow_eval_on_first_step"] = False
    cfg["n_eval_steps"] = 1
    cfg["eval_metric_configs"] = []
    cfg["task_config"]["active_indices"] = target_indices
    return cfg


def main() -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    cfg_dir = SWEEP_DIR / "configs"
    log_dir = SWEEP_DIR / "logs"
    cfg_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    env = dict(os.environ)
    env["SPD_OUT_DIR"] = str(SPD_OUT_DIR)
    env["PYTHONPATH"] = str(HERE.parent)
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"

    existing = _load_existing()
    stability_map: dict[str, dict] = (
        json.loads(STABILITY_PATH.read_text()) if STABILITY_PATH.exists() else {}
    )

    total_runs = len(TARGET_SETS) * len(SEEDS)
    done_count = len(existing)
    print(f"Stage 1 sweep: {len(TARGET_SETS)} targets x {len(SEEDS)} seeds = {total_runs} runs ({done_count} already done)", flush=True)

    for target_indices in TARGET_SETS:
        tkey = _target_key(target_indices)
        slug = "t" + "_".join(str(x) for x in target_indices)

        for seed in SEEDS:
            if (tkey, seed) in existing:
                continue

            cfg_path = cfg_dir / f"{slug}_s{seed}.yaml"
            log_path = log_dir / f"{slug}_s{seed}.log"
            cfg_path.write_text(yaml.safe_dump(_make_config(target_indices, seed), sort_keys=False))

            print(f"\n[{done_count + 1}/{total_runs}] targets={target_indices} seed={seed}", flush=True)
            t0 = time.time()
            with log_path.open("w") as f:
                proc = subprocess.run(
                    [sys.executable, "spd/experiments/resid_mlp/resid_mlp_decomposition.py", str(cfg_path)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            wall = time.time() - t0
            assert proc.returncode == 0, f"Run failed for {target_indices} seed {seed}; see {log_path}"

            log_text = log_path.read_text(errors="replace")
            matches = re.findall(r"(/\S*spd_out/spd/s-[0-9a-f]+)", log_text)
            assert matches, f"No output run dir found in {log_path}"
            run_dir = Path(matches[-1])

            score = score_run(run_dir)
            row = asdict(score)
            row["wall_s"] = round(wall, 1)

            with RESULTS_PATH.open("a") as f:
                f.write(json.dumps(row) + "\n")
            existing[(tkey, seed)] = row
            done_count += 1

            print(f"  done in {wall:.1f}s -> {run_dir.name}", flush=True)
            print(format_score_summary(score), flush=True)

        # Once all seeds for this target are present, compute cross-seed stability + update report
        seed_rows = [existing[(tkey, s)] for s in SEEDS if (tkey, s) in existing]
        if len(seed_rows) == len(SEEDS) and tkey not in stability_map:
            stab = compute_seed_stability(
                run_dirs=[Path(r["run_dir"]) for r in seed_rows],
                target_indices=target_indices,
                seeds=SEEDS,
            )
            stability_map[tkey] = asdict(stab)
            STABILITY_PATH.write_text(json.dumps(stability_map, indent=2))
            print(
                f"  >>> Stability [{tkey}]: feat_mlp_in={stab.mlp_in_feat_cos:.4f} "
                f"(min={stab.mlp_in_feat_min_cos:.4f}), feat_mlp_out={stab.mlp_out_feat_cos:.4f} "
                f"| raw_mlp_in={stab.mlp_in_mean_cos:.4f}",
                flush=True,
            )

        build_report()

    print(f"\nStage 1 sweep COMPLETE ({done_count}/{total_runs} runs). Report: {HERE / 'stage1_report.html'}", flush=True)


if __name__ == "__main__":
    main()
