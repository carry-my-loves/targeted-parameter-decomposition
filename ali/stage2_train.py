"""Stage 2a: train the compact 2-layer ResidualMLP with 32 features (12 planted-family
tasks + 16 background features) compressed through 20 MLP neurons (2 layers x 10).

Saves checkpoint and config to ali/models/stage2_families_seed0/resid_mlp.pth so standard
resid_mlp_decomposition.py loads it directly with no changes to core spd/.
"""

import time

import torch

from ali.stage2_families import D_EMBED, D_MLP, N_FEATURES, N_LAYERS, STAGE2_MODEL_DIR
from spd.configs import ScheduleConfig
from spd.experiments.resid_mlp.configs import ResidMLPModelConfig, ResidMLPTrainConfig
from spd.experiments.resid_mlp.models import ResidMLP
from spd.experiments.resid_mlp.resid_mlp_dataset import ResidMLPDataset
from spd.utils.data_utils import DatasetGeneratedDataLoader
from spd.utils.general_utils import get_scheduled_value, set_seed
from spd.utils.run_utils import save_file


def main() -> None:
    device = "cpu"
    seed = 0
    config = ResidMLPTrainConfig(
        wandb_project=None,
        seed=seed,
        resid_mlp_model_config=ResidMLPModelConfig(
            n_features=N_FEATURES,
            d_embed=D_EMBED,
            d_mlp=D_MLP,
            n_layers=N_LAYERS,
            act_fn_name="relu",
            in_bias=False,
            out_bias=False,
        ),
        label_fn_seed=0,
        label_type="act_plus_resid",
        loss_type="readoff",
        use_trivial_label_coeffs=True,
        feature_probability=0.05,
        importance_val=1.0,
        data_generation_type="at_least_zero_active",
        batch_size=2048,
        steps=1500,
        print_freq=300,
        lr_schedule=ScheduleConfig(start_val=3e-3, fn_type="cosine", final_val_frac=0.0),
        fixed_random_embedding=True,
        fixed_identity_embedding=False,
        n_batches_final_losses=10,
    )

    set_seed(seed)
    model_cfg = config.resid_mlp_model_config
    model = ResidMLP(config=model_cfg).to(device)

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

    model.eval()
    with torch.no_grad():
        eye = torch.eye(N_FEATURES)
        delta_pos = model(eye) - eye
        delta_neg = model(-eye) - (-eye)
        diag_pos = delta_pos.diag()
        off_pos = delta_pos - torch.diag(diag_pos)
        print(
            f"\nPer-feature check ({N_FEATURES} features, {N_LAYERS}x{D_MLP} neurons):\n"
            f"  MLP delta on +1: diag min={diag_pos.min():.3f}, mean={diag_pos.mean():.3f}, "
            f"max={diag_pos.max():.3f}, off-diag rms={off_pos.pow(2).mean().sqrt():.4f}\n"
            f"  MLP delta on -1: diag mean={delta_neg.diag().mean():.3f}, "
            f"rms={delta_neg.pow(2).mean().sqrt():.4f}",
            flush=True,
        )
        assert diag_pos.min().item() > 0.4, f"Some features under-learned: min={diag_pos.min():.3f}"

        h = eye @ model.W_E
        l0 = model.layers[0](h)
        l1 = model.layers[1](h + l0)
        l0_c = (l0 @ model.W_U).diag()
        l1_c = (l1 @ model.W_U).diag()
        print(
            f"  Layer 0 contrib mean={l0_c.mean():.3f} (min={l0_c.min():.3f})\n"
            f"  Layer 1 contrib mean={l1_c.mean():.3f} (min={l1_c.min():.3f})",
            flush=True,
        )

    STAGE2_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_file(config.model_dump(mode="json"), STAGE2_MODEL_DIR / "resid_mlp_train_config.yaml")
    save_file(label_coeffs.tolist(), STAGE2_MODEL_DIR / "label_coeffs.json")
    save_file(model.state_dict(), STAGE2_MODEL_DIR / "resid_mlp.pth")
    print(f"Saved model to {STAGE2_MODEL_DIR / 'resid_mlp.pth'} (total {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
