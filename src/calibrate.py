"""Single-parameter post-hoc variance recalibration on the in-focus validation split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def fit_variance_scale(y: np.ndarray, mu: np.ndarray, var: np.ndarray) -> float:
    """Single-parameter variance recalibration.
        s = sqrt( mean( (y - mu)**2 / var ) )
    Calibrated variance is (s**2) * var.

    Note: this closed form is exactly the minimiser of the Gaussian
    negative log-likelihood over a scalar multiplier on the variance.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    var_arr = np.maximum(np.asarray(var, dtype=np.float64), 1e-12)
    return float(np.sqrt(np.mean(((y_arr - mu_arr) ** 2) / var_arr)))


def calibrate_predictions(predictions_path: str = "results/predictions.parquet") -> float:
    df = pd.read_parquet(predictions_path)
    val_df = df[df["split"] == "val"]
    if val_df.empty:
        raise ValueError(f"No validation rows found in {predictions_path}")

    # Guardrail 3: fit strictly on the in-focus validation split.
    assert val_df["blur"].nunique() == 1 and int(val_df["blur"].iloc[0]) == 1, (
        f"Validation split for calibration contains non-F1 blur: {val_df['blur'].unique()}"
    )

    s = fit_variance_scale(
        y=val_df["cells"].to_numpy(),
        mu=val_df["mu_ens"].to_numpy(),
        var=val_df["var_total"].to_numpy(),
    )
    df["var_total_cal"] = (s ** 2) * df["var_total"]
    df.to_parquet(predictions_path, index=False)
    print(f"Fitted variance scale s={s:.6f} on val split (n={len(val_df)}), updated {predictions_path}")
    return s


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit scalar variance calibration on in-focus validation split.")
    parser.add_argument("--predictions", default="results/predictions.parquet")
    args = parser.parse_args(list(argv) if argv is not None else None)
    calibrate_predictions(args.predictions)


if __name__ == "__main__":
    main()
