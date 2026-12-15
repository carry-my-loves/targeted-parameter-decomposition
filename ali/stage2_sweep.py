"""Stage 2 fixed-recipe sweep: run one fixed tPD recipe independently on each of the
12 planted-family tasks x 3 seeds = 36 runs.

Resumable (checkpoints every run to ali/stage2_sweep/results.jsonl), scores each run
with the locked ali/stage1_score.py metrics, and updates ali/stage2_report.html after
each seed completes all 12 tasks.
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

from ali.build_unified_report import build_unified_report
from ali.stage1_score import format_score_summary, score_run
from ali.stage2_analyze import analyze_stage2, build_stage2_report
from ali.stage2_families import (
    HERE,
    SPD_OUT_DIR,
    STAGE2_MODEL_PATH,
    STAGE2_SWEEP_DIR,
    TASKS,
)

BASE_CONFIG_PATH = HERE.parent / "spd/experiments/resid_mlp/resid_mlp2-targeted_config.yaml"
RESULTS_PATH = STAGE2_SWEEP_DIR / "results.jsonl"
SEEDS = [0, 1, 2]

# Fixed recipe across all 12 tasks (calibrated on A0 in stage2_budget.py; never tuned per task)
FIXED_RECIPE = {
    "steps": 1200,
    "batch_size": 256,
    "C": 16,
    "hidden_dim": 32,
    "lr": 2e-3,
    "impmin_coeff": 1e-4,
    "target_feature_probability": 0.35,
    "nontarget_feature_probability": 0.05,
    "autocast_bf16": False,
}


def _load_existing() -> dict[tuple[str, int], dict]:
    existing: dict[tuple[str, int], dict] = {}
    if not RESULTS_PATH.exists():
        return existing
    for line in RESULTS_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        existing[(row["task_id"], int(row["seed"]))] = row
    return existing


def _make_config(active_indices: list[int], seed: int) -> dict:
    cfg = yaml.safe_load(BASE_CONFIG_PATH.read_text())
    cfg["wandb_project"] = None
    cfg["autocast_bf16"] = FIXED_RECIPE["autocast_bf16"]
    cfg["pretrained_model_path"] = str(STAGE2_MODEL_PATH)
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
    for loss_cfg in cfg["loss_metric_configs"]:
        if loss_cfg["classname"] == "ImportanceMinimalityLoss":
            loss_cfg["coeff"] = FIXED_RECIPE["impmin_coeff"]
    cfg["lr_schedule"]["start_val"] = FIXED_RECIPE["lr"]
    cfg["train_log_freq"] = FIXED_RECIPE["steps"]
    cfg["eval_freq"] = FIXED_RECIPE["steps"]
    cfg["slow_eval_freq"] = FIXED_RECIPE["steps"]
    cfg["slow_eval_on_first_step"] = False
    cfg["n_eval_steps"] = 1
    cfg["eval_metric_configs"] = []
    cfg["task_config"]["active_indices"] = active_indices
    cfg["task_config"]["feature_probability"] = FIXED_RECIPE["target_feature_probability"]
    cfg["nontarget_task_config"]["feature_probability"] = FIXED_RECIPE[
        "nontarget_feature_probability"
    ]
    return cfg


def main() -> None:
    assert STAGE2_MODEL_PATH.exists(), (
        f"Stage 2 target model missing: {STAGE2_MODEL_PATH}. Run ali/stage2_train.py first."
    )
    STAGE2_SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    cfg_dir = STAGE2_SWEEP_DIR / "configs"
    log_dir = STAGE2_SWEEP_DIR / "logs"
    cfg_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    env = dict(os.environ)
    env["SPD_OUT_DIR"] = str(SPD_OUT_DIR)
    env["PYTHONPATH"] = str(HERE.parent)
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"

    existing = _load_existing()
    total_runs = len(TASKS) * len(SEEDS)
    done_count = len(existing)
    print(
        f"Stage 2 sweep: {len(TASKS)} tasks x {len(SEEDS)} seeds = {total_runs} runs "
        f"({done_count} already done)",
        flush=True,
    )

    # Seed-outer ordering so seed 0 yields a complete 12x12 overlap matrix + ARI first
    for seed in SEEDS:
        for task_id, family, active_indices in TASKS:
            if (task_id, seed) in existing:
                continue

            cfg_path = cfg_dir / f"{task_id}_s{seed}.yaml"
            log_path = log_dir / f"{task_id}_s{seed}.log"
            cfg_path.write_text(
                yaml.safe_dump(_make_config(active_indices, seed), sort_keys=False)
            )

            print(
                f"\n[{done_count + 1}/{total_runs}] task={task_id} (fam {family}) "
                f"targets={active_indices} seed={seed}",
                flush=True,
            )
            t0 = time.time()
            with log_path.open("w") as f:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "spd/experiments/resid_mlp/resid_mlp_decomposition.py",
                        str(cfg_path),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            wall = time.time() - t0
            assert proc.returncode == 0, f"Run failed for {task_id} seed {seed}; see {log_path}"

            log_text = log_path.read_text(errors="replace")
            matches = re.findall(r"(/\S*spd_out/spd/s-[0-9a-f]+)", log_text)
            assert matches, f"No output run dir found in {log_path}"
            run_dir = Path(matches[-1])

            score = score_run(run_dir)
            row = asdict(score)
            row["task_id"] = task_id
            row["true_family"] = family
            row["wall_s"] = round(wall, 1)

            with RESULTS_PATH.open("a") as f:
                f.write(json.dumps(row) + "\n")
            existing[(task_id, seed)] = row
            done_count += 1

            print(f"  done in {wall:.1f}s -> {run_dir.name}", flush=True)
            print(format_score_summary(score), flush=True)

        # After completing all 12 tasks for this seed, recompute overlap + clustering + report
        summary = analyze_stage2()
        build_stage2_report(summary)
        build_unified_report()
        print(
            f"\n>>> Seed {seed} complete! ARI={summary['seed_aris'].get(str(seed))}  "
            f"mean_ARI={summary['mean_ari']}",
            flush=True,
        )

    print(f"\nStage 2 sweep COMPLETE ({done_count}/{total_runs} runs).", flush=True)


if __name__ == "__main__":
    main()
