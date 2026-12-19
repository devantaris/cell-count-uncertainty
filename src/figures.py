"""Generate the six publication figures from results/predictions.parquet and results/metrics.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito colourblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "grey": "#666666",
    "black": "#111111",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)


def plot_mae_vs_blur(metrics: Dict[str, Any], out_dir: Path) -> None:
    by_blur = metrics["accuracy"]["by_blur"]
    blurs = sorted(int(k) for k in by_blur.keys())
    maes = [by_blur[str(b)]["mae"] for b in blurs]

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(blurs, maes, marker="o", color=PALETTE["blue"], linewidth=2.0, markersize=6, label="Ensemble MAE")

    if blurs:
        f1_mae = by_blur[str(blurs[0])]["mae"]
        ax.scatter(
            [blurs[0]],
            [f1_mae],
            s=140,
            color=PALETTE["vermillion"],
            zorder=5,
            edgecolors=PALETTE["black"],
            linewidths=1.0,
            label=f"Training domain (F{blurs[0]}, in-focus)",
        )
        ax.axvline(blurs[0], color=PALETTE["vermillion"], linestyle=":", alpha=0.6)

    ax.set_xlabel("Blur filter diameter (pixels)")
    ax.set_ylabel("Mean absolute error (cells)")
    ax.set_title("Counting Error vs. Defocus Blur")
    ax.legend(frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "01_mae_vs_blur.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_vs_blur(metrics: Dict[str, Any], out_dir: Path) -> None:
    by_blur = metrics["accuracy"]["by_blur"]
    blurs = sorted(int(k) for k in by_blur.keys())
    ale = [by_blur[str(b)]["mean_std_aleatoric"] for b in blurs]
    epi = [by_blur[str(b)]["mean_std_epistemic"] for b in blurs]
    tot = [by_blur[str(b)]["mean_std_total"] for b in blurs]

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(blurs, tot, marker="o", color=PALETTE["black"], linewidth=2.2, label=r"$\sqrt{\mathrm{var}_{\mathrm{total}}}$")
    ax.plot(blurs, epi, marker="s", color=PALETTE["vermillion"], linewidth=2.0, label=r"$\sqrt{\mathrm{var}_{\mathrm{epistemic}}}$ (ensemble)")
    ax.plot(blurs, ale, marker="^", color=PALETTE["blue"], linewidth=2.0, label=r"$\sqrt{\mathrm{var}_{\mathrm{aleatoric}}}$")

    if blurs:
        ax.axvline(blurs[0], color=PALETTE["grey"], linestyle=":", alpha=0.7, label=f"Training domain (F{blurs[0]})")

    ax.set_xlabel("Blur filter diameter (pixels)")
    ax.set_ylabel("Predictive standard deviation (cells)")
    ax.set_title("Uncertainty Decomposition vs. Defocus Blur")
    ax.legend(frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "02_uncertainty_vs_blur.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(metrics: Dict[str, Any], out_dir: Path) -> None:
    cal = metrics["calibration"]
    curve = cal["curve"]
    nom = curve["nominal"]
    before = curve["empirical_before"]
    after = curve["empirical_after"]
    s_val = cal["variance_scale_s"]

    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["grey"], linewidth=1.3, label="Ideal calibration")
    ax.plot(
        nom,
        before,
        marker="o",
        color=PALETTE["orange"],
        linewidth=2.0,
        markersize=5,
        label=f"Before (CE={cal['calibration_error_before']:.3f})",
    )
    ax.plot(
        nom,
        after,
        marker="s",
        color=PALETTE["blue"],
        linewidth=2.0,
        markersize=5,
        label=f"After, s={s_val:.2f} (CE={cal['calibration_error_after']:.3f})",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Nominal interval coverage")
    ax.set_ylabel("Empirical interval coverage (in-focus test)")
    ax.set_title("Gaussian Interval Calibration")
    ax.legend(frameon=False, loc="upper left")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "03_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_risk_coverage(metrics: Dict[str, Any], out_dir: Path) -> None:
    sel = metrics["selective"]
    aurc = sel["aurc"]
    curves = sel["curves"]

    specs = [
        ("var_total", "Total variance", PALETTE["blue"], "-"),
        ("var_epistemic", "Epistemic variance", PALETTE["vermillion"], "-."),
        ("single_member", "Single-member variance", PALETTE["green"], ":"),
        ("random", "Random rejection", PALETTE["grey"], "--"),
    ]

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for key, label, color, ls in specs:
        c = curves[key]
        ax.plot(
            np.asarray(c["coverage"]) * 100.0,
            c["risk"],
            color=color,
            linestyle=ls,
            linewidth=2.2,
            label=f"{label} (AURC = {aurc[key]:.2f})",
        )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Coverage (% images retained)")
    ax.set_ylabel("Mean absolute error on retained set (cells)")
    ax.set_title("Selective Prediction Risk-Coverage (In-Focus + Out-of-Focus Test)")
    ax.legend(frameon=False, loc="upper left")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "04_risk_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pred_vs_true(pred_df: pd.DataFrame, out_dir: Path) -> None:
    test_df = pred_df[pred_df["split"].isin(["test_infocus", "test_ood"])].copy()

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    sc = ax.scatter(
        test_df["cells"],
        test_df["mu_ens"],
        c=test_df["blur"],
        cmap="viridis",
        s=10,
        alpha=0.45,
        edgecolors="none",
        rasterized=True,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Blur filter diameter (pixels)")

    lo = min(float(test_df["cells"].min()), float(test_df["mu_ens"].min()), 0.0)
    hi = max(float(test_df["cells"].max()), float(test_df["mu_ens"].max()), 100.0)
    ax.plot([lo, hi], [lo, hi], linestyle="--", color=PALETTE["vermillion"], linewidth=1.6, label="Identity (y = x)")

    ax.set_xlabel("Ground-truth count (cells)")
    ax.set_ylabel("Ensemble predicted count (cells)")
    ax.set_title("Predicted vs. True Cell Count by Blur Level")
    ax.legend(frameon=False, loc="upper left")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "05_pred_vs_true.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_vs_blur(metrics: Dict[str, Any], out_dir: Path) -> None:
    cov_by_blur = metrics["coverage_by_blur"]
    blurs = sorted(int(k) for k in cov_by_blur.keys())

    levels = [
        ("50", 50, PALETTE["orange"], "^"),
        ("80", 80, PALETTE["blue"], "o"),
        ("90", 90, PALETTE["green"], "s"),
        ("95", 95, PALETTE["purple"], "D"),
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for key, nom_pct, color, marker in levels:
        vals = [cov_by_blur[str(b)]["coverage"][key] * 100.0 for b in blurs]
        ax.axhline(nom_pct, color=color, linestyle="--", linewidth=1.1, alpha=0.45)
        ax.plot(
            blurs,
            vals,
            marker=marker,
            color=color,
            linewidth=2.0,
            markersize=5.5,
            label=f"Nominal {nom_pct}%",
        )

    if blurs:
        ax.axvline(blurs[0], color=PALETTE["vermillion"], linestyle=":", linewidth=1.5, alpha=0.8, label=f"Training domain (F{blurs[0]})")

    ax.set_ylim(26, 102)
    ax.set_xlabel("Blur filter diameter (pixels)")
    ax.set_ylabel("Empirical interval coverage (%)")
    ax.set_title("Calibrated Interval Coverage Under Defocus Shift")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "06_coverage_vs_blur.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_figures(
    predictions_path: str = "results/predictions.parquet",
    metrics_path: str = "results/metrics.json",
    out_dir: str = "results/figures",
) -> None:
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    pred_df = pd.read_parquet(predictions_path)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plot_mae_vs_blur(metrics, out_path)
    plot_uncertainty_vs_blur(metrics, out_path)
    plot_calibration(metrics, out_path)
    plot_risk_coverage(metrics, out_path)
    plot_pred_vs_true(pred_df, out_path)
    plot_coverage_vs_blur(metrics, out_path)
    print(f"Saved 6 figures to {out_path}")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render Section 14 figures from predictions and metrics.")
    parser.add_argument("--predictions", default="results/predictions.parquet")
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args(list(argv) if argv is not None else None)

    generate_figures(
        predictions_path=args.predictions,
        metrics_path=args.metrics,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
