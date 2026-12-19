"""Task 4: Count extrapolation experiment holding out the 4 highest counts (87, 91, 96, 100)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.calibrate import fit_variance_scale
from src.ensemble import combine, predict_member
from src.evaluate import (
    accuracy_metrics,
    calibration_curve_and_error,
    empirical_coverage,
    evaluate_selective,
    gaussian_nll_cells,
)
from src.figures import PALETTE, _style_ax
from src.train import train_member

HOLDOUT_COUNTS = [87, 91, 96, 100]


def make_extrapolation_splits(
    base_splits_path: str = "results/splits.csv",
    out_path: str = "results_extrapolation/splits.csv",
    holdout_counts: List[int] = HOLDOUT_COUNTS,
) -> pd.DataFrame:
    """Derive count-extrapolation splits from results/splits.csv without modifying the original."""
    df = pd.read_csv(base_splits_path)
    holdout_set = {int(c) for c in holdout_counts}

    is_holdout = df["cells"].astype(int).isin(holdout_set)
    is_infocus = df["blur"].astype(int) == 1
    df.loc[is_infocus & is_holdout, "split"] = "test_extrap"

    # Guardrail verification: held-out counts must never appear in train or val.
    assert not df.loc[df["split"].isin(["train", "val"]), "cells"].isin(holdout_set).any()
    assert set(df.loc[df["split"].isin(["train", "val"]), "blur"].unique()) == {1}

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    print("Extrapolation split counts:", df["split"].value_counts().to_dict())
    return df


def _eval_group(grp: pd.DataFrame, s: float) -> Dict[str, Any]:
    y = grp["cells"].to_numpy(dtype=np.float64)
    mu = grp["mu_ens"].to_numpy(dtype=np.float64)
    v_raw = grp["var_total"].to_numpy(dtype=np.float64)
    v_cal = (s ** 2) * v_raw
    cov = empirical_coverage(y, mu, v_cal, [0.50, 0.80, 0.90, 0.95])
    _, _, cerr = calibration_curve_and_error(y, mu, v_cal)
    return {
        **accuracy_metrics(y, mu),
        "nll_cal": gaussian_nll_cells(y, mu, v_cal),
        "coverage_cal": cov,
        "calibration_error_cal": cerr,
        "mean_std_aleatoric": float(np.mean(np.sqrt(np.maximum(grp["var_aleatoric"].to_numpy(), 0.0)))),
        "mean_std_epistemic": float(np.mean(np.sqrt(np.maximum(grp["var_epistemic"].to_numpy(), 0.0)))),
        "mean_std_total": float(np.mean(np.sqrt(np.maximum(v_raw, 0.0)))),
        "mean_std_total_cal": float(np.mean(np.sqrt(np.maximum(v_cal, 0.0)))),
        "mean_pred": float(np.mean(mu)),
        "mean_true": float(np.mean(y)),
    }


def _plot_extrapolation_figures(pred_df: pd.DataFrame, metrics: Dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    inf_df = pred_df[pred_df["blur"] == 1].copy()
    inrange = inf_df[inf_df["split"] == "test_infocus"]
    extrap = inf_df[inf_df["split"] == "test_extrap"]

    # 1. Predicted vs true count (F1 only, highlighting held-out counts)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.axvspan(85, 102, color=PALETTE["vermillion"], alpha=0.08, label="Held-out counts (87–100)")
    ax.scatter(inrange["cells"], inrange["mu_ens"], color=PALETTE["blue"], s=28, alpha=0.75, label=f"In-range test (n={len(inrange)})")
    ax.scatter(extrap["cells"], extrap["mu_ens"], color=PALETTE["vermillion"], s=28, alpha=0.75, marker="^", label=f"Extrapolation test (n={len(extrap)})")
    ax.plot([0, 102], [0, 102], linestyle="--", color=PALETTE["black"], linewidth=1.4, label="Identity (y = x)")
    ax.axhline(83, color=PALETTE["grey"], linestyle=":", linewidth=1.2, label="Max training count (83)")
    ax.set_xlim(0, 103)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Ground-truth count (cells)")
    ax.set_ylabel("Ensemble predicted count (cells)")
    ax.set_title("Count Extrapolation (In-Focus F1): Predicted vs. True")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_extrapolation_pred_vs_true.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Uncertainty vs true count + selective prediction risk-coverage (F1 test_infocus U test_extrap)
    by_cnt = metrics["by_count_f1"]
    counts = sorted(int(k) for k in by_cnt.keys())
    maes = [by_cnt[str(c)]["mae"] for c in counts]
    ale = [by_cnt[str(c)]["mean_std_aleatoric"] for c in counts]
    epi = [by_cnt[str(c)]["mean_std_epistemic"] for c in counts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    ax1.axvspan(85, 102, color=PALETTE["vermillion"], alpha=0.08, label="Held-out (87–100)")
    ax1.plot(counts, maes, marker="o", color=PALETTE["black"], linewidth=1.8, markersize=4.5, label="MAE (cells)")
    ax1.plot(counts, epi, marker="s", color=PALETTE["vermillion"], linewidth=1.8, markersize=4.5, label=r"$\sqrt{\mathrm{var}_{\mathrm{epistemic}}}$")
    ax1.plot(counts, ale, marker="^", color=PALETTE["blue"], linewidth=1.8, markersize=4.5, label=r"$\sqrt{\mathrm{var}_{\mathrm{aleatoric}}}$")
    ax1.set_xlabel("Ground-truth count (cells)")
    ax1.set_ylabel("Cells")
    ax1.set_title("Error & Uncertainty vs. Cell Count (F1)")
    ax1.legend(frameon=False, fontsize=8.5)
    _style_ax(ax1)

    sel = metrics["selective_f1_s21_25"]
    aurc = sel["aurc"]
    for key, label, color, ls in [
        ("var_total", "Total variance", PALETTE["blue"], "-"),
        ("var_epistemic", "Epistemic variance", PALETTE["vermillion"], "-."),
        ("single_member", "Single-member variance", PALETTE["green"], ":"),
        ("random", "Random rejection", PALETTE["grey"], "--"),
    ]:
        c = sel["curves"][key]
        ax2.plot(np.asarray(c["coverage"]) * 100.0, c["risk"], color=color, linestyle=ls, linewidth=2.0, label=f"{label} (AURC={aurc[key]:.2f})")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Coverage (% images retained)")
    ax2.set_ylabel("Mean absolute error (cells)")
    ax2.set_title("Selective Prediction on F1 (In-Range + Held-Out)")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(fig_dir / "02_extrapolation_uncertainty_and_rc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_extrapolation(
    config_path: str = "configs/default.yaml",
    base_splits: str = "results/splits.csv",
    out_dir: str = "results_extrapolation",
    runs_dir: str = "runs_extrapolation",
    eval_ood_blur: bool = False,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    splits_path = str(out_root / "splits.csv")
    splits_df = make_extrapolation_splits(base_splits, splits_path, HOLDOUT_COUNTS)

    seeds = [int(x) for x in cfg["ensemble"]["seeds"]]
    img_size = tuple(int(x) for x in cfg["data"]["img_size"])
    epochs = int(cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    lr = float(cfg["training"]["lr"])
    eta_min = float(cfg["training"]["eta_min"])
    weight_decay = float(cfg["training"]["weight_decay"])
    warmup_epochs = int(cfg["training"]["warmup_epochs"])
    patience = int(cfg["training"]["patience"])
    noise_sigma = float(cfg["training"]["noise_sigma"])
    num_workers = int(cfg["training"]["num_workers"])

    target_splits = ["val", "test_infocus", "test_extrap"]
    if eval_ood_blur:
        target_splits.append("test_ood")
    eval_df = splits_df[splits_df["split"].isin(target_splits)].reset_index(drop=True)

    member_mus = []
    member_vars = []
    train_mins = []
    devices = []
    for seed in seeds:
        m_dir = Path(runs_dir) / f"member_{seed}"
        ckpt_path = m_dir / "best.pt"
        if not ckpt_path.exists():
            train_member(
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                eta_min=eta_min,
                weight_decay=weight_decay,
                img_size=img_size,
                loss_mode=str(cfg["training"]["loss"]),
                warmup_epochs=warmup_epochs,
                patience=patience,
                noise_sigma=noise_sigma,
                num_workers=num_workers,
                splits_path=splits_path,
                out_dir=str(m_dir),
            )
        mu_m, var_m, mins_m, dev_m = predict_member(ckpt_path, eval_df, batch_size=64, num_workers=num_workers)
        member_mus.append(mu_m)
        member_vars.append(var_m)
        train_mins.append(mins_m)
        devices.append(dev_m)

    mus_arr = np.stack(member_mus, axis=0)
    vars_arr = np.stack(member_vars, axis=0)
    combined = combine(mus_arr, vars_arr)

    pred_df = eval_df[["path", "well", "cells", "blur", "sample", "split"]].copy()
    pred_df["mu_ens"] = combined["mu_ens"]
    pred_df["var_aleatoric"] = combined["var_aleatoric"]
    pred_df["var_epistemic"] = combined["var_epistemic"]
    pred_df["var_total"] = combined["var_total"]
    pred_df["mu_single"] = mus_arr[0]
    pred_df["var_single"] = vars_arr[0]

    val_df = pred_df[pred_df["split"] == "val"]
    s = fit_variance_scale(val_df["cells"].to_numpy(), val_df["mu_ens"].to_numpy(), val_df["var_total"].to_numpy())
    pred_df["var_total_cal"] = (s ** 2) * pred_df["var_total"]

    pred_path = out_root / "predictions.parquet"
    pred_df.to_parquet(pred_path, index=False)

    inrange_df = pred_df[pred_df["split"] == "test_infocus"]
    extrap_all_df = pred_df[pred_df["split"] == "test_extrap"]
    extrap_s21_25_df = extrap_all_df[extrap_all_df["sample"].between(21, 25)]
    f1_s21_25_df = pred_df[(pred_df["blur"] == 1) & (pred_df["sample"].between(21, 25))]
    f1_inrange_plus_extrap_df = pred_df[pred_df["split"].isin(["test_infocus", "test_extrap"])]

    by_count_f1 = {}
    for cnt, grp in f1_inrange_plus_extrap_df.groupby("cells"):
        by_count_f1[str(int(cnt))] = _eval_group(grp, s)

    selective_s21_25 = evaluate_selective(f1_s21_25_df, s=s, seed=int(cfg.get("seed", 0)))
    selective_all_f1 = evaluate_selective(f1_inrange_plus_extrap_df, s=s, seed=int(cfg.get("seed", 0)))

    metrics: Dict[str, Any] = {
        "holdout_counts": HOLDOUT_COUNTS,
        "train_max_count": int(splits_df.loc[splits_df["split"] == "train", "cells"].max()),
        "n_train": int((splits_df["split"] == "train").sum()),
        "n_val": int((splits_df["split"] == "val").sum()),
        "variance_scale_s": s,
        "inrange_test_f1": _eval_group(inrange_df, s),
        "extrapolation_f1_all": _eval_group(extrap_all_df, s),
        "extrapolation_f1_s21_25": _eval_group(extrap_s21_25_df, s),
        "selective_f1_s21_25": selective_s21_25,
        "selective_f1_inrange_plus_all_extrap": selective_all_f1,
        "by_count_f1": by_count_f1,
        "runtime": {
            "train_minutes_per_member": float(np.mean(train_mins)) if train_mins else 0.0,
            "total_train_minutes": float(np.sum(train_mins)) if train_mins else 0.0,
            "device": devices[0] if devices else "",
        },
    }

    metrics_path = out_root / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _plot_extrapolation_figures(pred_df, metrics, out_root / "figures")
    print(
        f"Extrapolation summary: in-range MAE={metrics['inrange_test_f1']['mae']:.2f} "
        f"(std_epi={metrics['inrange_test_f1']['mean_std_epistemic']:.2f}, 80% cov={metrics['inrange_test_f1']['coverage_cal']['80']*100:.1f}%) | "
        f"held-out (87-100) MAE={metrics['extrapolation_f1_all']['mae']:.2f} "
        f"(bias={metrics['extrapolation_f1_all']['bias']:.2f}, std_epi={metrics['extrapolation_f1_all']['mean_std_epistemic']:.2f}, "
        f"80% cov={metrics['extrapolation_f1_all']['coverage_cal']['80']*100:.1f}%) | "
        f"F1(s21-25) 80%-cov reduction={selective_s21_25['error_reduction_at_80_vs_random_pct']:.1f}%"
    )
    return metrics


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Task 4 count-extrapolation experiment.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--base-splits", default="results/splits.csv")
    parser.add_argument("--out-dir", default="results_extrapolation")
    parser.add_argument("--runs-dir", default="runs_extrapolation")
    parser.add_argument("--eval-ood-blur", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_extrapolation(
        config_path=args.config,
        base_splits=args.base_splits,
        out_dir=args.out_dir,
        runs_dir=args.runs_dir,
        eval_ood_blur=args.eval_ood_blur,
    )


if __name__ == "__main__":
    main()
