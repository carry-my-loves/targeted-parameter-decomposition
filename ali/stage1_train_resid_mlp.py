"""Stage 1a: train the 2-layer ResidualMLP toy (100 features, d_embed=1000, d_mlp=25)
locally on CPU with no WandB account, verify all 100 features are learned accurately,
and save it where resid_mlp_decomposition.py can load it.

Matches the 2-layer config in spd/experiments/resid_mlp/train_resid_mlp.py.
"""

import time
from pathlib import Path

import torch

from spd.configs import ScheduleConfig
from spd.experiments.resid_mlp.configs import ResidMLPModelConfig, ResidMLPTrainConfig
from spd.experiments.resid_mlp.models import ResidMLP
from spd.experiments.resid_mlp.resid_mlp_dataset import ResidMLPDataset
from spd.utils.data_utils import DatasetGeneratedDataLoader
from spd.utils.general_utils import get_scheduled_value, set_seed
from spd.utils.run_utils import save_file

OUT_DIR = Path(__file__).parent / "models" / "resid_mlp2_seed0"


def evaluate_per_feature(model: ResidMLP, n_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Check one-hot inputs at +1 (expected output +2) and -1 (expected output -1)."""
    model.eval()
    with torch.no_grad():
        eye = torch.eye(n_features)
        pos_diag = model(eye).diag()
        neg_diag = model(-eye).diag()
    return pos_diag, neg_diag


def main() -> None:
    device = "cpu"
    seed = 0
    config = ResidMLPTrainConfig(
        wandb_project=None,
        seed=seed,
        resid_mlp_model_config=ResidMLPModelConfig(
            n_features=100,
            d_embed=1000,
            d_mlp=25,
            n_layers=2,
            act_fn_name="relu",
            in_bias=False,
            out_bias=False,
        ),
        label_fn_seed=0,
        label_type="act_plus_resid",
        loss_type="readoff",
        use_trivial_label_coeffs=True,
        feature_probability=0.01,
        importance_val=1.0,
        data_generation_type="at_least_zero_active",
        batch_size=2048,
        steps=1000,
        print_freq=200,
        lr_schedule=ScheduleConfig(start_val=3e-3, fn_type="cosine", final_val_frac=0.0),
        fixed_random_embedding=True,
        fixed_identity_embedding=False,
        n_batches_final_losses=10,
    )

    set_seed(seed)
    model_cfg = config.resid_mlp_model_config
    model = ResidMLP(config=model_cfg).to(device)

    # Fixed random unit-norm embedding, tied unembedding W_U = W_E^T
    model.W_E.requires_grad = False
    model.W_U.requires_grad = False
    model.W_E.data[:, :] = torch.randn(model_cfg.n_features, model_cfg.d_embed, device=device)
    model.W_E.data /= model.W_E.data.norm(dim=-1, keepdim=True)
    model.W_U.data = model.W_E.data.T
    assert torch.allclose(model.W_U.data, model.W_E.data.T)

    label_coeffs = torch.ones(model_cfg.n_features, device=device)
    dataset = ResidMLPDataset(
        n_features=model_cfg.n_features,
        feature_probability=config.feature_probability,
        device=device,
        calc_labels=True,
        label_type=config.label_type,
        act_fn_name=model_cfg.act_fn_name,
        label_fn_seed=config.label_fn_seed,
        label_coeffs=label_coeffs,
        data_generation_type=config.data_generation_type,
        synced_inputs=config.synced_inputs,
    )
    dataloader = DatasetGeneratedDataLoader(dataset, batch_size=config.batch_size, shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=config.lr_schedule.start_val, weight_decay=0.01
    )

    start = time.time()
    for step, (batch, labels) in zip(range(config.steps), dataloader, strict=False):
        lr = get_scheduled_value(step, config.steps, config.lr_schedule)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad()
        out = model(batch)
        loss = ((out - labels) ** 2).mean()
        loss.backward()
        optimizer.step()

        if step % config.print_freq == 0 or step == config.steps - 1:
            print(
                f"step {step:4d}/{config.steps}: loss={loss.item():.3e}  lr={lr:.2e}  "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )

    pos_diag, neg_diag = evaluate_per_feature(model, model_cfg.n_features)
    pos_err = (pos_diag - 2.0).abs()
    neg_err = (neg_diag - (-1.0)).abs()
    n_learned = int(((pos_err < 0.15) & (neg_err < 0.15)).sum())
    print(
        f"\nPer-feature check ({model_cfg.n_features} features):\n"
        f"  +1 -> +2: min={pos_diag.min():.3f}, mean={pos_diag.mean():.3f}, "
        f"max={pos_diag.max():.3f}, max_err={pos_err.max():.3f}\n"
        f"  -1 -> -1: min={neg_diag.min():.3f}, mean={neg_diag.mean():.3f}, "
        f"max={neg_diag.max():.3f}, max_err={neg_err.max():.3f}\n"
        f"  learned (both errs < 0.15): {n_learned}/{model_cfg.n_features}",
        flush=True,
    )

    # Check how each feature's MLP contribution splits across layer 0 vs layer 1
    with torch.no_grad():
        eye = torch.eye(model_cfg.n_features)
        h = eye @ model.W_E
        l0 = model.layers[0](h)
        l1 = model.layers[1](h + l0)
        l0_contrib = (l0 @ model.W_U).diag()
        l1_contrib = (l1 @ model.W_U).diag()
    only_l0 = int(((l0_contrib > 0.7) & (l1_contrib < 0.3)).sum())
    only_l1 = int(((l1_contrib > 0.7) & (l0_contrib < 0.3)).sum())
    split = model_cfg.n_features - only_l0 - only_l1
    print(
        f"  layer split on +1: layer0-dominant={only_l0}, layer1-dominant={only_l1}, split={split}",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_file(config.model_dump(mode="json"), OUT_DIR / "resid_mlp_train_config.yaml")
    save_file(label_coeffs.tolist(), OUT_DIR / "label_coeffs.json")
    save_file(model.state_dict(), OUT_DIR / "resid_mlp.pth")
    print(f"Saved model to {OUT_DIR / 'resid_mlp.pth'} (total {time.time() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
