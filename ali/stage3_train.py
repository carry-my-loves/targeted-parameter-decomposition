"""Stage 3a: train the RedundantCopyTransformer (Appendix E completeness toy) locally on
CPU with no WandB account, verify BOTH attention layers independently achieve ~100%
accuracy on all 15 numbers (while zero-layer ablation fails), and save to
ali/models/completeness_seed0/completeness.pth.
"""

import time
from pathlib import Path

import torch

from spd.configs import ScheduleConfig
from spd.experiments.completeness.configs import CompletenessModelConfig, CompletenessTrainConfig
from spd.experiments.completeness.models import CopyTaskDataset, RedundantCopyTransformer
from spd.experiments.completeness.train_model import _forward_with_active_layers
from spd.utils.data_utils import DatasetGeneratedDataLoader
from spd.utils.general_utils import get_scheduled_value, set_seed
from spd.utils.run_utils import save_file

HERE = Path(__file__).parent
STAGE3_MODEL_DIR = HERE / "models" / "completeness_seed0"
STAGE3_MODEL_PATH = STAGE3_MODEL_DIR / "completeness.pth"


def main() -> None:
    device = "cpu"
    config = CompletenessTrainConfig(
        wandb_project=None,
        completeness_model_config=CompletenessModelConfig(
            vocab_size=16,
            d_model=64,
            n_layers=2,
            seq_len=2,
            eq_token=0,
        ),
        layer_dropout_p=0.4,
        batch_size=512,
        steps=2500,
        seed=0,
        lr_schedule=ScheduleConfig(start_val=2e-3, fn_type="cosine", final_val_frac=0.0),
    )

    set_seed(config.seed)
    mc = config.completeness_model_config
    model = RedundantCopyTransformer(mc).to(device)
    model.layer_dropout_p = config.layer_dropout_p
    model.train()

    dataset = CopyTaskDataset(vocab_size=mc.vocab_size, eq_token=mc.eq_token, device=device)
    dataloader = DatasetGeneratedDataLoader(dataset, batch_size=config.batch_size)
    data_iter = iter(dataloader)

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr_schedule.start_val)
    loss_fn = torch.nn.CrossEntropyLoss()

    t0 = time.time()
    for step in range(config.steps):
        lr = get_scheduled_value(step, config.steps, config.lr_schedule)
        for group in opt.param_groups:
            group["lr"] = lr

        opt.zero_grad(set_to_none=True)
        tokens, targets = next(data_iter)
        logits = model(tokens)[:, 1, :]
        loss = loss_fn(logits, targets)
        loss.backward()
        opt.step()

        if step % 500 == 0 or step == config.steps - 1:
            print(
                f"step {step:4d}/{config.steps}: loss={loss.item():.4f}  lr={lr:.2e}  "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    # Exact deterministic verification across all 15 numbers (1..15)
    model.eval()
    all_x = torch.arange(1, mc.vocab_size, device=device)
    all_tokens = torch.stack([all_x, torch.full_like(all_x, mc.eq_token)], dim=1)

    with torch.no_grad():
        for label, mask in [
            ("all active", [True, True]),
            ("only layer 0", [True, False]),
            ("only layer 1", [False, True]),
            ("none active", [False, False]),
        ]:
            logits = _forward_with_active_layers(model, all_tokens, mask)
            probs = logits.softmax(dim=-1)
            correct = (logits.argmax(dim=-1) == all_x).float()
            target_probs = probs[torch.arange(len(all_x)), all_x]
            print(
                f"  {label:14s}: acc={correct.mean().item():.4f} ({int(correct.sum())}/15)  "
                f"min_prob={target_probs.min().item():.4f}  mean_prob={target_probs.mean().item():.4f}",
                flush=True,
            )
            if label in ("all active", "only layer 0", "only layer 1"):
                assert correct.mean().item() == 1.0, f"{label} did not reach 100% accuracy!"

    STAGE3_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_file(config.model_dump(mode="json"), STAGE3_MODEL_DIR / "completeness_train_config.yaml")
    save_file(model.state_dict(), STAGE3_MODEL_PATH)
    print(f"Saved model to {STAGE3_MODEL_PATH} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
