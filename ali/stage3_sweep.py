"""Stage 3 fixed-recipe sweep: run one fixed targeted tPD recipe on each of the 15
numbers (1..15) in RedundantCopyTransformer x 3 seeds = 45 runs.

Uses spd.run_spd.run_experiment directly with TargetedCopyDataset (emitting only [X, 0])
for target batches and full CopyTaskDataset (all [1..15, 0]) for nontarget batches
(force_delta=True), with zero modifications to core spd/.
"""

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ali.build_unified_report import build_unified_report
from ali.stage3_report import STAGE3_SWEEP_DIR, build_stage3_report
from ali.stage3_score import format_stage3_summary, score_stage3_run
from ali.stage3_train import STAGE3_MODEL_PATH
from spd.configs import (
    CompletenessTaskConfig,
    Config,
    GlobalCiConfig,
    ImportanceMinimalityLossConfig,
    ModulePatternInfoConfig,
    ScheduleConfig,
    StochasticReconSubsetLossConfig,
)
from spd.experiments.completeness.models import (
    CompletenessTargetRunInfo,
    CopyTaskDataset,
    RedundantCopyTransformer,
)
from spd.run_spd import run_experiment
from spd.settings import SPD_OUT_DIR
from spd.utils.data_utils import DatasetGeneratedDataLoader
from spd.utils.general_utils import set_seed
from spd.utils.run_utils import generate_run_id

RESULTS_PATH = STAGE3_SWEEP_DIR / "results.jsonl"
TOKENS = list(range(1, 16))
SEEDS = [0, 1, 2]

# Fixed recipe across all 15 numbers (never tuned per number)
FIXED_RECIPE = {
    "steps": 1500,
    "batch_size": 256,
    "C": 8,
    "hidden_dims": [64],
    "lr": 2e-3,
    "impmin_coeff": 3e-4,
    "nontarget_impmin_coeff_ratio": 1.0,
    "autocast_bf16": False,
}


class TargetedCopyDataset(Dataset[tuple[Tensor, Tensor]]):
    """CopyTaskDataset restricted to a single target token X."""

    def __init__(self, target_token: int, eq_token: int, device: str | torch.device):
        self.target_token = target_token
        self.eq_token = eq_token
        self.device = device

    def __len__(self) -> int:
        return 2**31

    def generate_batch(self, batch_size: int) -> tuple[Tensor, Tensor]:
        x = torch.full((batch_size,), self.target_token, dtype=torch.long, device=self.device)
        tokens = torch.stack([x, torch.full_like(x, self.eq_token)], dim=1)
        return tokens, x


def _load_existing() -> dict[tuple[int, int], dict]:
    existing: dict[tuple[int, int], dict] = {}
    if not RESULTS_PATH.exists():
        return existing
    for line in RESULTS_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        existing[(int(row["target_token"]), int(row["seed"]))] = row
    return existing


def _make_config(target_token: int, seed: int) -> Config:
    bs = FIXED_RECIPE["batch_size"]
    steps = FIXED_RECIPE["steps"]
    c_val = FIXED_RECIPE["C"]
    return Config(
        wandb_project=None,
        seed=seed,
        autocast_bf16=FIXED_RECIPE["autocast_bf16"],
        n_mask_samples=1,
        label=f"stage3_completeness_tok{target_token}_s{seed}",
        ci_config=GlobalCiConfig(
            mode="global",
            fn_type="global_shared_mlp",
            hidden_dims=FIXED_RECIPE["hidden_dims"],
        ),
        module_info=[
            ModulePatternInfoConfig(module_pattern="layers.*.W_Q", C=c_val),
            ModulePatternInfoConfig(module_pattern="layers.*.W_K", C=c_val),
            ModulePatternInfoConfig(module_pattern="layers.*.W_V", C=c_val),
            ModulePatternInfoConfig(module_pattern="layers.*.W_O", C=c_val),
            ModulePatternInfoConfig(module_pattern="linear", C=c_val),
        ],
        use_delta_component=True,
        loss_metric_configs=[
            ImportanceMinimalityLossConfig(
                coeff=FIXED_RECIPE["impmin_coeff"],
                pnorm=1.0,
                beta=0.0,
            ),
            StochasticReconSubsetLossConfig(coeff=1.0),
        ],
        output_loss_type="kl",
        batch_size=bs,
        eval_batch_size=bs,
        nontarget_batch_size=bs,
        nontarget_eval_batch_size=bs,
        nontarget_impmin_coeff_ratio=FIXED_RECIPE["nontarget_impmin_coeff_ratio"],
        steps=steps,
        train_log_freq=steps,
        eval_freq=steps,
        slow_eval_freq=steps,
        slow_eval_on_first_step=False,
        n_eval_steps=1,
        lr_schedule=ScheduleConfig(
            start_val=FIXED_RECIPE["lr"], fn_type="cosine", final_val_frac=0.0
        ),
        eval_metric_configs=[],
        pretrained_model_class="spd.experiments.completeness.models.RedundantCopyTransformer",
        pretrained_model_path=str(STAGE3_MODEL_PATH),
        task_config=CompletenessTaskConfig(task_name="completeness"),
        nontarget_task_config=CompletenessTaskConfig(task_name="completeness"),
    )


def main() -> None:
    assert STAGE3_MODEL_PATH.exists(), (
        f"Stage 3 target model missing: {STAGE3_MODEL_PATH}. Run ali/stage3_train.py first."
    )
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
    STAGE3_SWEEP_DIR.mkdir(parents=True, exist_ok=True)

    device = "cpu"
    target_run_info = CompletenessTargetRunInfo.from_path(STAGE3_MODEL_PATH)
    mc = target_run_info.config.completeness_model_config

    existing = _load_existing()
    total_runs = len(TOKENS) * len(SEEDS)
    done_count = len(existing)
    print(
        f"Stage 3 sweep: {len(TOKENS)} tokens x {len(SEEDS)} seeds = {total_runs} runs "
        f"({done_count} already done)",
        flush=True,
    )

    nontarget_dataset = CopyTaskDataset(vocab_size=mc.vocab_size, eq_token=mc.eq_token, device=device)
    nontarget_train_loader = DatasetGeneratedDataLoader(
        nontarget_dataset, batch_size=FIXED_RECIPE["batch_size"], shuffle=False
    )
    nontarget_eval_loader = DatasetGeneratedDataLoader(
        nontarget_dataset, batch_size=FIXED_RECIPE["batch_size"], shuffle=False
    )

    # Seed-outer ordering so seed 0 gives a full 15-number read first
    for seed in SEEDS:
        for tok in TOKENS:
            if (tok, seed) in existing:
                continue

            config = _make_config(tok, seed)
            set_seed(seed)
            target_model = RedundantCopyTransformer.from_run_info(target_run_info).to(device).eval()

            target_dataset = TargetedCopyDataset(
                target_token=tok, eq_token=mc.eq_token, device=device
            )
            train_loader = DatasetGeneratedDataLoader(
                target_dataset, batch_size=config.batch_size, shuffle=False
            )
            eval_loader = DatasetGeneratedDataLoader(
                target_dataset, batch_size=config.eval_batch_size, shuffle=False
            )

            run_id = generate_run_id("spd")
            run_dir = SPD_OUT_DIR / "spd" / run_id
            print(f"\n[{done_count + 1}/{total_runs}] token={tok} seed={seed} -> {run_id}", flush=True)
            t0 = time.time()
            run_experiment(
                target_model=target_model,
                config=config,
                device=device,
                train_loader=train_loader,
                eval_loader=eval_loader,
                experiment_tag="stage3_completeness",
                run_id=run_id,
                target_model_train_config=target_run_info.config,
                nontarget_train_loader=nontarget_train_loader,
                nontarget_eval_loader=nontarget_eval_loader,
            )
            wall = time.time() - t0

            score = score_stage3_run(run_dir, target_token=tok)
            row = asdict(score)
            row["wall_s"] = round(wall, 1)
            with RESULTS_PATH.open("a") as f:
                f.write(json.dumps(row) + "\n")
            existing[(tok, seed)] = row
            done_count += 1

            print(f"  done in {wall:.1f}s | {format_stage3_summary(score)}", flush=True)
            build_stage3_report()
            build_unified_report()

    print(f"\nStage 3 sweep COMPLETE ({done_count}/{total_runs} runs).", flush=True)


if __name__ == "__main__":
    main()
