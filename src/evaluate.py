"""Compute accuracy, calibration, and selective-prediction metrics into results/metrics.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import yaml

from src.calibrate import fit_variance_scale


def risk_coverage(errors: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """errors: per-sample absolute error. scores: uncertainty, higher = reject first.
    Returns (coverage, risk) where risk[i] is the mean error over the
    i+1 most-confident samples. AURC is the mean of risk.
    """
    order = np.argsort(scores, kind="mergesort")
    e = np.asarray(errors, dtype=np.float64)[order]
    n = np.arange(1, len(e) + 1)
    return n / len(e), np.cumsum(e) / n


def accuracy_metrics(y: np.ndarray, mu: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    err = mu - y
    abs_err = np.abs(err)
    nonzero = y != 0
    mape = float(np.mean(abs_err[nonzero] / np.abs(y[nonzero])) * 100.0) if np.any(nonzero) else float("nan")
    return {
        "n": int(len(y)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "mape": mape,
    }


def gaussian_nll_cells(y: np.ndarray, mu: np.ndarray, var: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 1e-12)
    return float(0.5 * np.mean(np.log(2.0 * np.pi * var) + ((y - mu) ** 2) / var))


def empirical_coverage(y: np.ndarray, mu: np.ndarray, var: np.ndarray, levels: Iterable[float]) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    std = np.sqrt(np.maximum(np.asarray(var, dtype=np.float64), 1e-12))
    out: Dict[str, float] = {}
    for lvl in levels:
        z = float(stats.norm.ppf(0.5 + lvl / 2.0))
        inside = np.abs(y - mu) <= z * std
        out[f"{int(round(lvl * 100))}"] = float(np.mean(inside))
    return out


def calibration_curve_and_error(
    y: np.ndarray,
    mu: np.ndarray,
    var: np.ndarray,
) -> Tuple[List[float], List[float], float]:
    levels = [round(0.05 * i, 2) for i in range(1, 20)]
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    std = np.sqrt(np.maximum(np.asarray(var, dtype=np.float64), 1e-12))
    emp = []
    for lvl in levels:
        z = float(stats.norm.ppf(0.5 + lvl / 2.0))
        emp.append(float(np.mean(np.abs(y - mu) <= z * std)))
    cal_err = float(np.mean(np.abs(np.asarray(emp) - np.asarray(levels))))
    return levels, emp, cal_err


def _mae_at_coverages(cov: np.ndarray, risk: np.ndarray, targets: List[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for c in targets:
        idx = int(np.searchsorted(cov, c, side="left"))
        idx = min(max(idx, 0), len(risk) - 1)
        out[f"{c:.1f}"] = float(risk[idx])
    return out


def _downsample_curve(cov: np.ndarray, risk: np.ndarray, n_points: int = 201) -> Dict[str, List[float]]:
    if len(cov) <= n_points:
        return {"coverage": cov.tolist(), "risk": risk.tolist()}
    indices = np.linspace(0, len(cov) - 1, n_points, dtype=int)
    return {"coverage": cov[indices].tolist(), "risk": risk[indices].tolist()}


def evaluate_selective(
    df: pd.DataFrame,
    s: float,
    n_random: int = 20,
    seed: int = 0,
) -> Dict[str, Any]:
    y = df["cells"].to_numpy(dtype=np.float64)
    mu = df["mu_ens"].to_numpy(dtype=np.float64)
    errors = np.abs(y - mu)

    var_total_cal = (s ** 2) * df["var_total"].to_numpy(dtype=np.float64)
    var_epistemic = df["var_epistemic"].to_numpy(dtype=np.float64)
    var_single = df["var_single"].to_numpy(dtype=np.float64)

    spearman_res = stats.spearmanr(np.sqrt(np.maximum(var_total_cal, 1e-12)), errors)
    coverages_to_report = [1.0, 0.9, 0.8, 0.7, 0.5]

    score_map = {
        "var_total": var_total_cal,
        "var_epistemic": var_epistemic,
        "single_member": var_single,
    }

    aurc: Dict[str, float] = {}
    mae_at_cov: Dict[str, Dict[str, float]] = {}
    curves: Dict[str, Dict[str, List[float]]] = {}

    for name, scores in score_map.items():
        cov, risk = risk_coverage(errors, scores)
        aurc[name] = float(np.mean(risk))
        mae_at_cov[name] = _mae_at_coverages(cov, risk, coverages_to_report)
        curves[name] = _downsample_curve(cov, risk)

    # Random rejection baseline: mean of 20 random orderings.
    rng = np.random.default_rng(seed)
    rand_risks = []
    cov_ref = None
    for _ in range(n_random):
        rand_scores = rng.random(len(errors))
        cov_r, risk_r = risk_coverage(errors, rand_scores)
        cov_ref = cov_r
        rand_risks.append(risk_r)
    mean_rand_risk = np.mean(np.stack(rand_risks, axis=0), axis=0)
    assert cov_ref is not None
    aurc["random"] = float(np.mean(mean_rand_risk))
    mae_at_cov["random"] = _mae_at_coverages(cov_ref, mean_rand_risk, coverages_to_report)
    curves["random"] = _downsample_curve(cov_ref, mean_rand_risk)

    mae_tot_80 = mae_at_cov["var_total"]["0.8"]
    mae_rand_80 = mae_at_cov["random"]["0.8"]
    reduction_80_pct = float(((mae_rand_80 - mae_tot_80) / mae_rand_80) * 100.0) if mae_rand_80 > 0 else 0.0

    return {
        "spearman_unc_vs_error": float(spearman_res.statistic),
        "spearman_p_value": float(spearman_res.pvalue),
        "aurc": aurc,
        "mae_at_coverage": mae_at_cov,
        "error_reduction_at_80_vs_random_pct": reduction_80_pct,
        "curves": curves,
    }


def evaluate_bray_baseline(pred_df: pd.DataFrame, bray_csv_path: str) -> Dict[str, Any] | None:
    p = Path(bray_csv_path)
    if not p.exists():
        return None
    bray = pd.read_csv(p)
    cols_lower = {c.lower(): c for c in bray.columns}
    fname_col = (
        cols_lower.get("image_filename_nuclei")
        or cols_lower.get("image_filename")
        or cols_lower.get("filename")
        or cols_lower.get("file")
    )
    if fname_col is not None:
        bray["_name"] = bray[fname_col].astype(str).map(lambda s: Path(s.strip('"')).name)
    elif {"well", "blur", "sample"}.issubset(cols_lower.keys()):
        bray["_key"] = list(
            zip(
                bray[cols_lower["well"]].astype(str).str.upper(),
                bray[cols_lower["blur"]].astype(int),
                bray[cols_lower["sample"]].astype(int),
            )
        )
    else:
        return {"note": f"Unrecognized columns in {bray_csv_path}: {list(bray.columns)}"}

    count_col = None
    for candidate in [
        "image_count_detectednuclei",
        "count_cellprofiler",
        "cellprofiler_count",
        "predicted_count",
        "estimated_count",
        "count",
        "cells",
        "nuclei_count",
    ]:
        if candidate in cols_lower:
            count_col = cols_lower[candidate]
            break
    if count_col is None:
        numeric_cols = [c for c in bray.select_dtypes(include=[np.number]).columns]
        return {"note": f"No count column matched in {bray_csv_path}; numeric columns: {numeric_cols}"}

    work = pred_df.copy()
    work["_name"] = work["path"].map(lambda s: Path(s).name)
    if "_name" in bray.columns:
        merged = work.merge(bray[["_name", count_col]], on="_name", how="inner")
    else:
        work["_key"] = list(zip(work["well"].str.upper(), work["blur"].astype(int), work["sample"].astype(int)))
        merged = work.merge(bray[["_key", count_col]], on="_key", how="inner")

    if merged.empty:
        return {"note": f"0 overlapping fields with {bray_csv_path}"}

    f1_df = merged[merged["blur"] == 1]
    f1_bray_mae = float(
        np.mean(np.abs(f1_df[count_col].to_numpy(dtype=np.float64) - f1_df["cells"].to_numpy(dtype=np.float64)))
    )
    f1_ens_mae = float(
        np.mean(np.abs(f1_df["mu_ens"].to_numpy(dtype=np.float64) - f1_df["cells"].to_numpy(dtype=np.float64)))
    )
    return {
        "f1_test_infocus": {
            "n": int(len(f1_df)),
            "bray_mae": f1_bray_mae,
            "ensemble_mae": f1_ens_mae,
        },
        "bray_column": count_col,
        "out_of_focus_withdrawn_reason": (
            "Published CellProfiler counts drop to 0 on low-density fields at intermediate blur (F7-F14), "
            "producing non-monotonic OOD MAE (28.32 at F7 vs. 10.08 at F29) from thresholding artifacts "
            "whose pipeline parameters are outside our scope; comparison is restricted to F1."
        ),
    }


def evaluate_all(
    config_path: str = "configs/default.yaml",
    predictions_path: str = "results/predictions.parquet",
    splits_path: str = "results/splits.csv",
    image_dir: str = "data/BBBC005_v1_images",
    runs_dir: str = "runs",
    out_path: str = "results/metrics.json",
    bray_csv: str | None = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pred_df = pd.read_parquet(predictions_path)
    splits_df = pd.read_csv(splits_path)

    existing_metrics: Dict[str, Any] = {}
    out_file = Path(out_path)
    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            existing_metrics = json.load(f)

    if Path(image_dir).exists():
        from src.data import index_dataset

        full_df = index_dataset(image_dir)
        n_total = int(len(full_df))
        blur_levels = [int(b) for b in sorted(full_df["blur"].unique().tolist())]
        cell_counts = [int(c) for c in sorted(full_df["cells"].unique().tolist())]
    elif "dataset" in existing_metrics:
        n_total = int(existing_metrics["dataset"]["n_total"])
        blur_levels = [int(b) for b in existing_metrics["dataset"]["blur_levels"]]
        cell_counts = [int(c) for c in existing_metrics["dataset"]["cell_counts"]]
    else:
        n_total = int(len(splits_df))
        blur_levels = [int(b) for b in sorted(splits_df["blur"].unique().tolist())]
        cell_counts = [int(c) for c in sorted(splits_df["cells"].unique().tolist())]

    val_df = pred_df[pred_df["split"] == "val"]
    test_inf_df = pred_df[pred_df["split"] == "test_infocus"]
    test_ood_df = pred_df[pred_df["split"] == "test_ood"]
    test_all_df = pred_df[pred_df["split"].isin(["test_infocus", "test_ood"])]

    # Guardrail 3: variance scale fitted strictly on in-focus validation split.
    s = fit_variance_scale(
        y=val_df["cells"].to_numpy(),
        mu=val_df["mu_ens"].to_numpy(),
        var=val_df["var_total"].to_numpy(),
    )
    pred_df["var_total_cal"] = (s ** 2) * pred_df["var_total"]
    pred_df.to_parquet(predictions_path, index=False)

    # Constant-mean baseline from training split.
    train_df = splits_df[splits_df["split"] == "train"]
    train_mean = float(train_df["cells"].mean())
    const_val_mae = float(np.mean(np.abs(val_df["cells"].to_numpy() - train_mean)))
    const_test_inf_mae = float(np.mean(np.abs(test_inf_df["cells"].to_numpy() - train_mean)))

    # Calibration evaluation on test_infocus (out-of-sample in-focus) + val.
    nominal_summary_levels = [0.50, 0.80, 0.90, 0.95]

    def _cal_stats(sub_df: pd.DataFrame) -> Dict[str, Any]:
        y_s = sub_df["cells"].to_numpy(dtype=np.float64)
        mu_s = sub_df["mu_ens"].to_numpy(dtype=np.float64)
        v_raw = sub_df["var_total"].to_numpy(dtype=np.float64)
        v_cal = (s ** 2) * v_raw
        lvls, emp_b, cerr_b = calibration_curve_and_error(y_s, mu_s, v_raw)
        _, emp_a, cerr_a = calibration_curve_and_error(y_s, mu_s, v_cal)
        return {
            "nll_before": gaussian_nll_cells(y_s, mu_s, v_raw),
            "nll_after": gaussian_nll_cells(y_s, mu_s, v_cal),
            "coverage_before": empirical_coverage(y_s, mu_s, v_raw, nominal_summary_levels),
            "coverage_after": empirical_coverage(y_s, mu_s, v_cal, nominal_summary_levels),
            "calibration_error_before": cerr_b,
            "calibration_error_after": cerr_a,
            "curve": {
                "nominal": lvls,
                "empirical_before": emp_b,
                "empirical_after": emp_a,
            },
        }

    cal_test_inf = _cal_stats(test_inf_df)
    cal_val = _cal_stats(val_df)
    cal_test_ood = _cal_stats(test_ood_df)
    cal_blur_1_pooled = _cal_stats(pred_df[pred_df["blur"] == 1])

    # Per-blur calibrated coverage across all prediction rows (val+test_infocus at F1; test_ood at F4..F48).
    coverage_by_blur: Dict[str, Any] = {}
    for blur_val, grp in pred_df.groupby("blur"):
        y_b = grp["cells"].to_numpy(dtype=np.float64)
        mu_b = grp["mu_ens"].to_numpy(dtype=np.float64)
        v_cal_b = (s ** 2) * grp["var_total"].to_numpy(dtype=np.float64)
        _, _, cerr_b = calibration_curve_and_error(y_b, mu_b, v_cal_b)
        entry: Dict[str, Any] = {
            "n": int(len(grp)),
            "coverage": empirical_coverage(y_b, mu_b, v_cal_b, nominal_summary_levels),
            "calibration_error": cerr_b,
        }
        if int(blur_val) == 1:
            entry["includes_val"] = True
            entry["note"] = "Pools val (n=120, used to fit s) and test_infocus (n=120)."
            entry["test_infocus_only"] = {
                "n": int(len(test_inf_df)),
                "coverage": cal_test_inf["coverage_after"],
                "calibration_error": cal_test_inf["calibration_error_after"],
            }
        coverage_by_blur[str(int(blur_val))] = entry

    # Accuracy per split & per blur level (on test_infocus + test_ood).
    by_blur: Dict[str, Any] = {}
    for blur_val, grp in test_all_df.groupby("blur"):
        acc = accuracy_metrics(grp["cells"].to_numpy(), grp["mu_ens"].to_numpy())
        acc["mean_std_aleatoric"] = float(np.mean(np.sqrt(np.maximum(grp["var_aleatoric"].to_numpy(), 0.0))))
        acc["mean_std_epistemic"] = float(np.mean(np.sqrt(np.maximum(grp["var_epistemic"].to_numpy(), 0.0))))
        acc["mean_std_total"] = float(np.mean(np.sqrt(np.maximum(grp["var_total"].to_numpy(), 0.0))))
        acc["mean_std_total_cal"] = float(s * acc["mean_std_total"])
        acc["mean_pred"] = float(np.mean(grp["mu_ens"].to_numpy()))
        acc["mean_true"] = float(np.mean(grp["cells"].to_numpy()))
        by_blur[str(int(blur_val))] = acc

    selective_all = evaluate_selective(test_all_df, s=s, seed=int(cfg.get("seed", 0)))
    selective_inf = evaluate_selective(test_inf_df, s=s, seed=int(cfg.get("seed", 0)))

    # Runtime from member checkpoints (or preserved from existing metrics.json when .pt files are absent).
    seeds = [int(x) for x in cfg["ensemble"]["seeds"]]
    train_mins = []
    devices = []
    ckpt_paths = [Path(runs_dir) / f"member_{m_seed}" / "best.pt" for m_seed in seeds]
    if any(p.exists() for p in ckpt_paths):
        import torch

        for ckpt_p in ckpt_paths:
            if ckpt_p.exists():
                ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                train_mins.append(float(ckpt.get("train_minutes", 0.0)))
                devices.append(str(ckpt.get("device", "")))

        device_label = devices[0] if devices else ("cuda" if torch.cuda.is_available() else "cpu")
        if device_label.startswith("cuda") and torch.cuda.is_available():
            device_label = f"cuda ({torch.cuda.get_device_name(0)})"
        runtime_info = {
            "train_minutes_per_member": float(np.mean(train_mins)) if train_mins else 0.0,
            "total_train_minutes": float(np.sum(train_mins)) if train_mins else 0.0,
            "device": device_label,
        }
    elif "runtime" in existing_metrics:
        runtime_info = existing_metrics["runtime"]
    else:
        runtime_info = {
            "train_minutes_per_member": 0.0,
            "total_train_minutes": 0.0,
            "device": "cpu",
        }

    bray_path = bray_csv if bray_csv is not None else cfg["data"].get("bray_csv", "data/BBBC005_results_bray.csv")
    bray_info = evaluate_bray_baseline(test_inf_df, bray_path)
    if bray_info is None and "bray_comparison" in existing_metrics and isinstance(existing_metrics["bray_comparison"], dict):
        # Preserve clean F1 comparison if CSV is absent locally.
        prev = existing_metrics["bray_comparison"]
        if "f1_test_infocus" in prev:
            bray_info = prev
        elif "by_blur" in prev and "1" in prev["by_blur"]:
            bray_info = {
                "f1_test_infocus": prev["by_blur"]["1"],
                "bray_column": prev.get("bray_column", "Image_Count_DetectedNuclei"),
                "out_of_focus_withdrawn_reason": (
                    "Published CellProfiler counts drop to 0 on low-density fields at intermediate blur (F7-F14), "
                    "producing non-monotonic OOD MAE (28.32 at F7 vs. 10.08 at F29) from thresholding artifacts "
                    "whose pipeline parameters are outside our scope; comparison is restricted to F1."
                ),
            }

    metrics: Dict[str, Any] = {
        "config": {
            "img_size": list(cfg["data"]["img_size"]),
            "epochs": int(cfg["training"]["epochs"]),
            "warmup_epochs": int(cfg["training"]["warmup_epochs"]),
            "n_members": int(cfg["ensemble"]["n_members"]),
            "seeds": seeds,
            "lr": float(cfg["training"]["lr"]),
            "stain": int(cfg["data"]["stain"]),
            "loss": str(cfg["training"]["loss"]),
        },
        "dataset": {
            "n_total": n_total,
            "blur_levels": blur_levels,
            "cell_counts": cell_counts,
            "n_train": int((splits_df["split"] == "train").sum()),
            "n_val": int((splits_df["split"] == "val").sum()),
            "n_test_infocus": int((splits_df["split"] == "test_infocus").sum()),
            "n_test_ood": int((splits_df["split"] == "test_ood").sum()),
        },
        "calibration": {
            "variance_scale_s": s,
            **cal_test_inf,
            "val": cal_val,
            "test_ood": {
                "n": int(len(test_ood_df)),
                **cal_test_ood,
            },
            "blur_1_pooled": {
                "n": int((pred_df["blur"] == 1).sum()),
                **cal_blur_1_pooled,
            },
        },
        "coverage_by_blur": coverage_by_blur,
        "accuracy": {
            "val": accuracy_metrics(val_df["cells"].to_numpy(), val_df["mu_ens"].to_numpy()),
            "test_infocus": accuracy_metrics(test_inf_df["cells"].to_numpy(), test_inf_df["mu_ens"].to_numpy()),
            "test_ood": accuracy_metrics(test_ood_df["cells"].to_numpy(), test_ood_df["mu_ens"].to_numpy()),
            "test_all": accuracy_metrics(test_all_df["cells"].to_numpy(), test_all_df["mu_ens"].to_numpy()),
            "constant_mean_baseline": {
                "train_mean": train_mean,
                "val_mae": const_val_mae,
                "test_infocus_mae": const_test_inf_mae,
            },
            "bray_comparison": bray_info,
            "by_blur": by_blur,
        },
        "selective": {
            **selective_all,
            "infocus_only": selective_inf,
        },
        "runtime": runtime_info,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {out_file}")
    print(
        f"Summary: val_mae={metrics['accuracy']['val']['mae']:.2f} "
        f"(const_mean={const_val_mae:.2f}), "
        f"test_infocus_mae={metrics['accuracy']['test_infocus']['mae']:.2f}, "
        f"s={s:.3f}, "
        f"AURC(var_total)={selective_all['aurc']['var_total']:.2f} vs "
        f"AURC(random)={selective_all['aurc']['random']:.2f}, "
        f"80%-cov reduction={selective_all['error_reduction_at_80_vs_random_pct']:.1f}%"
    )
    return metrics


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate ensemble predictions and write results/metrics.json.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--predictions", default="results/predictions.parquet")
    parser.add_argument("--splits", default="results/splits.csv")
    parser.add_argument("--image-dir", default="data/BBBC005_v1_images")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="results/metrics.json")
    parser.add_argument("--bray-csv", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    evaluate_all(
        config_path=args.config,
        predictions_path=args.predictions,
        splits_path=args.splits,
        image_dir=args.image_dir,
        runs_dir=args.runs_dir,
        out_path=args.out,
        bray_csv=args.bray_csv,
    )


if __name__ == "__main__":
    main()
