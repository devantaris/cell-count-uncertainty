"""Train/load N ensemble members and combine predictions via Law of Total Variance."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import CellCountDataset
from src.model import CountRegressor
from src.train import parse_img_size, train_member


def combine(mus: np.ndarray, var_s: np.ndarray) -> Dict[str, np.ndarray]:
    """mus, var_s have shape (n_members, n_samples), in cell units.

    Law of total variance:
        mu_ens        = mus.mean(0)
        var_aleatoric = var_s.mean(0)
        var_epistemic = mus.var(0)                  # ensemble disagreement
        var_total     = var_aleatoric + var_epistemic
    Returns all four arrays.
    """
    mu_ens = mus.mean(axis=0)
    var_aleatoric = var_s.mean(axis=0)
    var_epistemic = mus.var(axis=0)
    var_total = var_aleatoric + var_epistemic
    return {
        "mu_ens": mu_ens,
        "var_aleatoric": var_aleatoric,
        "var_epistemic": var_epistemic,
        "var_total": var_total,
    }


def predict_member(
    ckpt_path: Path,
    eval_df: pd.DataFrame,
    batch_size: int = 64,
    num_workers: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    img_size = tuple(ckpt.get("img_size", [384, 288]))

    model = CountRegressor(
        target_mean=float(ckpt["target_mean"]),
        target_std=float(ckpt["target_std"]),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    ds = CellCountDataset(eval_df, img_size=(int(img_size[0]), int(img_size[1])), augment=False, noise_sigma=0.0)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    mus: List[np.ndarray] = []
    vars_: List[np.ndarray] = []
    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc=f"Infer {ckpt_path.parent.name}", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                mu_z, log_var_z = model(images)
            mu_cells, var_cells = model.denormalise(mu_z.float(), log_var_z.float())
            mus.append(mu_cells.cpu().numpy())
            vars_.append(var_cells.cpu().numpy())

    return (
        np.concatenate(mus, axis=0),
        np.concatenate(vars_, axis=0),
        float(ckpt.get("train_minutes", 0.0)),
        str(ckpt.get("device", device.type)),
    )


def run_ensemble(
    seeds: List[int],
    runs_dir: str = "runs",
    splits_path: str = "results/splits.csv",
    out_path: str = "results/predictions.parquet",
    train_if_missing: bool = True,
    epochs: int = 30,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    lr: float = 1e-3,
    img_size: Tuple[int, int] = (384, 288),
    loss_mode: str = "nll",
    num_workers: int = 2,
) -> pd.DataFrame:
    splits_df = pd.read_csv(splits_path)
    eval_df = splits_df[splits_df["split"].isin(["val", "test_infocus", "test_ood"])].reset_index(drop=True)
    if eval_df.empty:
        raise ValueError(f"No evaluation rows found in {splits_path}")

    member_mus = []
    member_vars = []

    for seed in seeds:
        member_dir = Path(runs_dir) / f"member_{seed}"
        ckpt_path = member_dir / "best.pt"
        if not ckpt_path.exists():
            if not train_if_missing:
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            train_member(
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                img_size=img_size,
                loss_mode=loss_mode,
                num_workers=num_workers,
                splits_path=splits_path,
                out_dir=str(member_dir),
            )
        mu_m, var_m, _, _ = predict_member(ckpt_path, eval_df, batch_size=eval_batch_size, num_workers=num_workers)
        member_mus.append(mu_m)
        member_vars.append(var_m)

    mus_arr = np.stack(member_mus, axis=0)
    vars_arr = np.stack(member_vars, axis=0)
    combined = combine(mus_arr, vars_arr)

    out_df = eval_df[["path", "well", "cells", "blur", "sample", "split"]].copy()
    out_df["mu_ens"] = combined["mu_ens"]
    out_df["var_aleatoric"] = combined["var_aleatoric"]
    out_df["var_epistemic"] = combined["var_epistemic"]
    out_df["var_total"] = combined["var_total"]
    # Store first member predictions as the single-member baseline.
    out_df["mu_single"] = mus_arr[0]
    out_df["var_single"] = vars_arr[0]

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_file, index=False)
    print(f"Saved ensemble predictions ({len(out_df)} rows) to {out_file}")
    return out_df


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run ensemble training/inference and save predictions.parquet.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--splits", default="results/splits.csv")
    parser.add_argument("--out", default="results/predictions.parquet")
    parser.add_argument("--no-train", action="store_true", help="Fail instead of training missing checkpoints.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=parse_img_size, default=(384, 288))
    parser.add_argument("--loss", choices=["nll", "l1"], default="nll")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(list(argv) if argv is not None else None)

    run_ensemble(
        seeds=args.seeds,
        runs_dir=args.runs_dir,
        splits_path=args.splits,
        out_path=args.out,
        train_if_missing=not args.no_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        img_size=args.img_size,
        loss_mode=args.loss,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
