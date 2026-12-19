"""Train a single ensemble member on in-focus images only."""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Iterable, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import CellCountDataset
from src.model import CountRegressor


def parse_img_size(value: str) -> Tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WxH format (e.g. 384x288), got: {value}")
    return int(parts[0]), int(parts[1])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def gaussian_nll(mu_z: torch.Tensor, log_var_z: torch.Tensor, y_z: torch.Tensor) -> torch.Tensor:
    clamped = log_var_z.clamp(CountRegressor.LOG_VAR_MIN, CountRegressor.LOG_VAR_MAX)
    return (0.5 * (clamped + ((y_z - mu_z) ** 2) / clamped.exp())).mean()


def evaluate_epoch(
    model: CountRegressor,
    loader: DataLoader,
    device: torch.device,
    loss_mode: str,
    use_nll: bool,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_nll = 0.0
    total_abs_err = 0.0
    n_samples = 0

    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.squeeze(1).to(device, non_blocking=True)
            y_z = (targets - model.target_mean) / model.target_std

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                mu_z, log_var_z = model(images)

            mu_z_f = mu_z.float()
            log_var_z_f = log_var_z.float()
            nll = gaussian_nll(mu_z_f, log_var_z_f, y_z)
            l1 = F.l1_loss(mu_z_f, y_z)
            loss = nll if (loss_mode == "nll" and use_nll) else l1

            mu_cells, _ = model.denormalise(mu_z_f, log_var_z_f)
            abs_err = torch.abs(mu_cells - targets).sum().item()

            bs = targets.size(0)
            total_loss += loss.item() * bs
            total_nll += nll.item() * bs
            total_abs_err += abs_err
            n_samples += bs

    return total_loss / n_samples, total_nll / n_samples, total_abs_err / n_samples


def train_member(
    seed: int = 0,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    eta_min: float = 1e-5,
    weight_decay: float = 1e-4,
    img_size: Tuple[int, int] = (384, 288),
    loss_mode: str = "nll",
    warmup_epochs: int = 5,
    patience: int = 8,
    noise_sigma: float = 0.01,
    num_workers: int = 2,
    splits_path: str = "results/splits.csv",
    out_dir: str | None = None,
) -> Path:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if out_dir is None:
        out_dir = f"runs/member_{seed}"
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    splits_df = pd.read_csv(splits_path)
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError(f"Empty train ({len(train_df)}) or val ({len(val_df)}) split in {splits_path}")

    # Guardrail 1: only in-focus images may enter training or validation.
    assert train_df["blur"].nunique() == 1 and int(train_df["blur"].iloc[0]) == 1, (
        f"Blurred images detected in train split: {train_df['blur'].unique()}"
    )
    assert val_df["blur"].nunique() == 1 and int(val_df["blur"].iloc[0]) == 1, (
        f"Blurred images detected in val split: {val_df['blur'].unique()}"
    )

    target_mean = float(train_df["cells"].mean())
    target_std = float(train_df["cells"].std(ddof=0))
    if target_std <= 0:
        raise ValueError("Target std must be positive.")

    train_ds = CellCountDataset(
        train_df,
        img_size=img_size,
        augment=True,
        noise_sigma=noise_sigma,
        seed=seed,
    )
    val_ds = CellCountDataset(
        val_df,
        img_size=img_size,
        augment=False,
        noise_sigma=0.0,
        seed=seed,
    )

    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=dl_gen,
        worker_init_fn=_worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = CountRegressor(target_mean=target_mean, target_std=target_std, pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_metric = float("inf")
    best_epoch = -1
    no_improve = 0
    history = []
    t0 = time.perf_counter()

    effective_warmup = warmup_epochs if loss_mode == "nll" else 0

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        use_nll = (loss_mode == "nll") and (epoch > effective_warmup)
        phase = "nll" if use_nll else "l1_warmup" if loss_mode == "nll" else "l1"

        model.train()
        train_loss_sum = 0.0
        train_abs_err = 0.0
        n_train = 0

        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.squeeze(1).to(device, non_blocking=True)
            y_z = (targets - model.target_mean) / model.target_std

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                mu_z, log_var_z = model(images)

            mu_z_f = mu_z.float()
            log_var_z_f = log_var_z.float()
            if use_nll:
                loss = gaussian_nll(mu_z_f, log_var_z_f, y_z)
            else:
                # Variance head is excluded from L1 loss during warm-up.
                loss = F.l1_loss(mu_z_f, y_z)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                mu_cells, _ = model.denormalise(mu_z_f, log_var_z_f)
                train_abs_err += torch.abs(mu_cells - targets).sum().item()
            bs = targets.size(0)
            train_loss_sum += loss.item() * bs
            n_train += bs

        scheduler.step()
        train_loss = train_loss_sum / n_train
        train_mae = train_abs_err / n_train

        val_loss, val_nll, val_mae = evaluate_epoch(model, val_loader, device, loss_mode, use_nll)
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "phase": phase,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_mae": train_mae,
                "val_loss": val_loss,
                "val_nll": val_nll,
                "val_mae": val_mae,
                "elapsed_sec": ep_sec,
            }
        )

        # Checkpoint selection and early stopping only begin once the target loss phase is active.
        track_selection = (loss_mode == "l1") or (epoch > effective_warmup)
        if track_selection:
            monitor = val_nll if loss_mode == "nll" else val_mae
            if monitor < best_metric:
                best_metric = monitor
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "seed": seed,
                        "epoch": best_epoch,
                        "best_val_metric": best_metric,
                        "val_nll": val_nll,
                        "val_mae": val_mae,
                        "target_mean": target_mean,
                        "target_std": target_std,
                        "img_size": list(img_size),
                        "loss": loss_mode,
                        "lr": lr,
                        "epochs": epochs,
                        "device": str(device),
                    },
                    out_path / "best.pt",
                )
            else:
                no_improve += 1

        print(
            f"[seed={seed}] Epoch {epoch:02d}/{epochs} ({phase}) "
            f"train_loss={train_loss:.4f} train_mae={train_mae:.2f} "
            f"val_nll={val_nll:.4f} val_mae={val_mae:.2f} ({ep_sec:.1f}s)"
        )

        if track_selection and no_improve >= patience:
            print(f"[seed={seed}] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    total_minutes = (time.perf_counter() - t0) / 60.0
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_path / "history.csv", index=False)

    # Update checkpoint with total training duration.
    ckpt_path = out_path / "best.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ckpt["train_minutes"] = total_minutes
        torch.save(ckpt, ckpt_path)

    const_mean_mae = float(np.mean(np.abs(val_df["cells"].to_numpy() - target_mean)))
    print(
        f"[seed={seed}] Finished in {total_minutes:.2f} min | "
        f"best_epoch={best_epoch} | best_metric={best_metric:.4f} | "
        f"constant_mean_val_mae={const_mean_mae:.2f}"
    )
    return ckpt_path


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a single CountRegressor ensemble member.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eta-min", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--img-size", type=parse_img_size, default=(384, 288))
    parser.add_argument("--loss", choices=["nll", "l1"], default="nll")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--noise-sigma", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--splits", default="results/splits.csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    train_member(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eta_min=args.eta_min,
        weight_decay=args.weight_decay,
        img_size=args.img_size,
        loss_mode=args.loss,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        noise_sigma=args.noise_sigma,
        num_workers=args.num_workers,
        splits_path=args.splits,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
