# Experiment Results & Implementation Report: `cell-count-uncertainty`

**Prepared for:** Main AI Agent / Reviewer (follow-up to `BUILD_SPEC.md`)  
**Status:** Sections 1–18 complete and verified; Section 19 optional extensions not yet run.  
**Hardware / Environment:** Google Colab `Tesla T4` (`15360 MiB`), Python `3.13.18`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130` (pinned in `requirements.txt`).  
**Repository artifacts synced locally:** `src/*.py`, `configs/default.yaml`, `README.md`, `notebooks/*.ipynb`, `results/splits.csv`, `results/predictions.parquet`, `results/metrics.json`, `results/figures/*.png`, `runs/member_{0..4}/history.csv`. *(Model `.pt` checkpoints and raw `data/` TIFs remain on the Colab session disk and are excluded by `.gitignore`.)*

---

## 1. Executive Answer to the Research Question

> **Does predictive uncertainty rise with defocus quickly enough, and selectively enough, that unreliable counts can be rejected before they are reported?**

**Yes.** Across the combined deployment evaluation set (`test_infocus` $\cup$ `test_ood`, $n = 9{,}120$), rejecting the 20% most uncertain predictions via calibrated total ensemble variance (`var_total`) reduces counting MAE from **2.541 cells** (random rejection at 80% coverage) to **1.661 cells** — a **34.68% error reduction** (AURC **1.474** vs. **2.546** random; Spearman $\rho = 0.460$, $p < 10^{-300}$).

Uncertainty decomposition via the law of total variance confirms the mechanism:
- Single-model aleatoric uncertainty ($\sqrt{\mathrm{var}_{\mathrm{aleatoric}}}$) remains nearly invariant to defocus (**3.293** cells at `F1` $\rightarrow$ **3.234** cells at `F48`).
- Ensemble disagreement ($\sqrt{\mathrm{var}_{\mathrm{epistemic}}}$) rises monotonically nearly **5×** across blur (**1.247** cells at `F1` $\rightarrow$ **6.106** cells at `F48`).

---

## 2. Dataset Audit ("Measure First" — Section 4.3)

Running `python -m src.data --image-dir data/BBBC005_v1_images --index --make-splits --sanity-fig` parsed **19,200 / 19,200** TIF files with zero regex failures:

| Property | Measured Value |
|---|---|
| Total TIF files parsed | `19,200` (zero failures) |
| Stains | `[1, 2]` (600 files per stain per blur level) |
| Blur levels (16) | `[1, 4, 7, 10, 14, 17, 20, 23, 26, 29, 32, 35, 39, 42, 45, 48]` |
| Cell counts (24) | `[1, 5, 10, 14, 18, 23, 27, 31, 35, 40, 44, 48, 53, 57, 61, 66, 70, 74, 78, 83, 87, 91, 96, 100]` |
| Samples per well | `1..25` (`min=25, max=25` across all 768 `(blur, cells, stain)` combinations) |

### Deterministic Splits (`stain = 2`, `focus_blur = 1`) -> `results/splits.csv`
- `train`: **360** (`F1`, samples `1–15`)
- `val`: **120** (`F1`, samples `16–20`)
- `test_infocus`: **120** (`F1`, samples `21–25`)
- `test_ood`: **9,000** (`F4–F48`, samples `1–25`)
- Verified zero shared `(well, sample)` pairs across `train`, `val`, and `test_infocus`.
- Visually verified label sanity grid (`results/figures/00_sanity.png`) across counts `1, 10, 23, 35, 48, 61, 74, 87, 100`.

---

## 3. Training, LR Selection & Stability (Section 10)

### 3.1 Permitted LR Selection (`seed = 0`, validation NLL only)
Tested `lr` $\in \{3\times 10^{-4}, 1\times 10^{-3}, 3\times 10^{-3}\}$ (30 epochs, 5-epoch L1 warm-up with variance head detached, Adam `wd=1e-4`, cosine annealing to `1e-5`):

| LR | Best Epoch | Val NLL | Val MAE (cells) | Stability Note |
|---|---|---|---|---|
| **`3e-4` (selected)** | **30** | **-2.1004** | **1.87** | Smooth convergence across all 30 epochs |
| `1e-3` | 30 | -1.5086 | 2.34 | Transient NLL spike at epoch 6–7 (`val_nll=2611.65`) on NLL switch, recovered |
| `3e-3` | 30 | -1.3605 | 2.26 | Severe NLL spikes (epoch 1 `12094.48`, epoch 10 `46571.35`), recovered |

`configs/default.yaml` was updated to `lr: 3.0e-4`.

### 3.2 Five-Member Ensemble Training (`lr = 3e-4`, `seeds 0..4`)
From `runs/member_{0..4}/history.csv` and `best.pt`:

| Member | Best Epoch | Train MAE | Best Val MAE | Best Val NLL | Max Val NLL (Epoch) | Train Time (min) |
|---|---|---|---|---|---|---|
| `member_0` | 30 | 1.52 | 1.87 | -2.1004 | 1.2836 (ep 1) | 1.90 |
| `member_1` | 30 | 1.70 | 1.78 | -2.0050 | 8.1908 (ep 7) | 1.91 |
| `member_2` | 30 | 1.30 | 1.80 | -2.1425 | 0.9682 (ep 1) | 1.91 |
| `member_3` | 28 | 2.17 | 1.61 | -2.0091 | 0.6039 (ep 1) | 1.93 |
| `member_4` | 22 | 1.95 | 2.42 | -1.7751 | 0.4982 (ep 2) | 1.91 |

- **Mean training time:** `1.91 min/member` (`9.56 min` total across 5 members).
- **Constant-mean baseline:** `train_mean = 50.5` yields **25.83 cells MAE** on both `val` and `test_infocus`, vs. individual members (`1.61–2.42` cells) and ensemble (`1.59` on `val`, `1.17` on `test_infocus`).
- **Stability notes:** No NaNs or training collapses occurred, so the Section 10 L1-only fallback was not needed. `member_1` had a single post-warmup validation spike at epoch 7 (`val_nll=8.1908`, `val_mae=28.10`) before converging cleanly to `-2.0050`; `member_4` oscillated mildly late in training (epochs 19 and 25) and selected `epoch=22`.

---

## 4. Accuracy & Out-of-Focus Degradation (Section 12)

### 4.1 Split-Level Accuracy
| Split | $n$ | MAE (cells) | RMSE (cells) | Bias (cells) | MAPE (%) | Context / Baseline MAE |
|---|---|---|---|---|---|---|
| `val` (`F1`) | 120 | 1.594 | 2.135 | -0.157 | 4.99 | Constant mean: 25.833 |
| `test_infocus` (`F1`) | 120 | 1.168 | 1.544 | -0.019 | 3.60 | Constant mean: 25.833; Bray: 3.350 |
| `test_ood` (`F4–F48`) | 9,000 | 2.560 | 3.845 | -0.907 | 9.33 | — |
| `test_all` (`test_infocus U test_ood`) | 9,120 | 2.541 | 3.824 | -0.895 | 9.26 | Bray (`Image_Count_DetectedNuclei`): 15.515 |

### 4.2 Per-Blur Breakdown (`test_all`, $n = 9{,}120$)
| Blur | $n$ | MAE | RMSE | Bias | MAPE (%) | Bray MAE | $\sqrt{\mathrm{var}_{\mathrm{ale}}}$ | $\sqrt{\mathrm{var}_{\mathrm{epi}}}$ | $\sqrt{\mathrm{var}_{\mathrm{tot}}}$ | $\sqrt{\mathrm{var}_{\mathrm{cal}}}$ | Mean Pred |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **1 (F1)** | 120 | 1.17 | 1.54 | -0.02 | 3.60 | 3.35 | 3.29 | 1.25 | 3.55 | 1.93 | 50.48 |
| 4 | 600 | 1.10 | 1.49 | +0.07 | 4.56 | 20.98 | 3.29 | 1.27 | 3.57 | 1.94 | 50.57 |
| 7 | 600 | 1.28 | 1.64 | +0.34 | 6.05 | 28.32 | 3.31 | 1.49 | 3.67 | 1.99 | 50.84 |
| 10 | 600 | 1.52 | 1.86 | +0.63 | 8.06 | 23.00 | 3.32 | 1.74 | 3.80 | 2.06 | 51.13 |
| 14 | 600 | 1.71 | 2.07 | +0.72 | 9.19 | 17.00 | 3.32 | 1.99 | 3.95 | 2.14 | 51.22 |
| 17 | 600 | 1.74 | 2.12 | +0.64 | 9.29 | 14.52 | 3.31 | 2.05 | 3.98 | 2.16 | 51.14 |
| 20 | 600 | 1.86 | 2.30 | +0.44 | 9.47 | 12.31 | 3.30 | 2.22 | 4.09 | 2.22 | 50.94 |
| 23 | 600 | 2.03 | 2.56 | +0.13 | 9.68 | 11.30 | 3.29 | 2.52 | 4.26 | 2.31 | 50.63 |
| 26 | 600 | 2.27 | 2.93 | -0.28 | 9.86 | 10.93 | 3.28 | 2.96 | 4.51 | 2.45 | 50.22 |
| 29 | 600 | 2.40 | 3.15 | -0.57 | 9.90 | 10.08 | 3.27 | 3.13 | 4.60 | 2.50 | 49.93 |
| 32 | 600 | 2.72 | 3.69 | -1.08 | 10.12 | 11.07 | 3.26 | 3.71 | 4.99 | 2.71 | 49.42 |
| 35 | 600 | 3.11 | 4.30 | -1.66 | 10.37 | 12.27 | 3.25 | 4.31 | 5.43 | 2.95 | 48.84 |
| 39 | 600 | 3.59 | 5.06 | -2.39 | 10.59 | 13.58 | 3.24 | 4.94 | 5.94 | 3.22 | 48.11 |
| 42 | 600 | 4.03 | 5.75 | -3.06 | 10.77 | 15.64 | 3.24 | 5.47 | 6.39 | 3.47 | 47.44 |
| 45 | 600 | 4.25 | 6.08 | -3.40 | 10.88 | 15.69 | 3.23 | 5.62 | 6.52 | 3.54 | 47.10 |
| 48 | 600 | 4.78 | 6.82 | -4.13 | 11.20 | 18.48 | 3.23 | 6.11 | 6.95 | 3.77 | 46.37 |

**Behavior under heavy blur (Section 13 diagnostic):** The ensemble does **not** collapse toward predicting the training mean (`50.5`). Instead, `05_pred_vs_true.png` shows systematic negative bias (`-4.13` at `F48`) concentrated at high cell densities (`60–100` cells), where heavily blurred adjacent nuclei merge and lose contrast. Notice also a slight positive bias (`+0.64` to `+0.72`) at moderate blur (`F10–F17`) before turning negative beyond `F26`.

---

## 5. Calibration (Sections 7.5 & 12)

Fitted strictly on `val` (`F1`, $n = 120$): **`s = 0.5427`**.

| Metric | `val` Before | `val` After (`s=0.543`) | `test_infocus` Before | `test_infocus` After (`s=0.543`) |
|---|---|---|---|---|
| Gaussian NLL | 2.282 | 2.024 | 2.236 | 1.840 |
| Calibration Error (0.05..0.95) | 0.191 | 0.017 | 0.261 | 0.092 |
| 50% Interval Coverage | 80.0% | 50.0% | 90.0% | 64.2% |
| 80% Interval Coverage | 97.5% | 80.8% | 100.0% | 90.0% |
| 90% Interval Coverage | 100.0% | 89.2% | 100.0% | 96.7% |
| 95% Interval Coverage | 100.0% | 95.8% | 100.0% | 98.3% |

**Why $s < 1$?** Uncalibrated `var_total` on in-focus images is conservative (~`3.55` std vs. `1.17–1.59` MAE), partly because individual NLL heads retain single-member residual variance plus member disagreement while ensemble averaging lowers prediction error. On `val` ($n=120$), recalibration eliminates nearly all miscalibration (`CE = 0.017`); on `test_infocus` ($n=120$, which happens to have lower MAE `1.17` vs. `1.59` on `val`), coverage remains slightly conservative (`CE = 0.092`).

---

## 6. Selective Prediction (Headline Results)

### 6.1 Full Deployment Set (`test_infocus U test_ood`, $n = 9{,}120$)
Spearman correlation between $\sqrt{\mathrm{var}_{\mathrm{total, cal}}}$ and $|y - \mu_{\mathrm{ens}}|$: **$\rho = 0.4602$** ($p < 10^{-300}$).

| Rejection Score | AURC | MAE @ 100% | MAE @ 90% | MAE @ 80% | MAE @ 70% | MAE @ 50% |
|---|---|---|---|---|---|---|
| **`var_total` (calibrated)** | **1.474** | 2.541 | **1.877** | **1.661** | **1.552** | **1.411** |
| `var_epistemic` | 1.592 | 2.541 | 1.911 | 1.755 | 1.695 | 1.561 |
| `single_member` (`var_single`) | 1.764 | 2.541 | 2.235 | 1.906 | 1.644 | 1.484 |
| `random` (20-seed mean) | 2.546 | 2.541 | 2.541 | 2.542 | 2.546 | 2.543 |

- **Headline 80%-coverage error reduction (`var_total` vs. `random`):** **34.68%** (`1.661` vs. `2.542` cells).

### 6.2 In-Focus Only (`test_infocus`, $n = 120$)
Spearman $\rho = 0.2260$ ($p = 0.0131$).

| Rejection Score | AURC | MAE @ 100% | MAE @ 90% | MAE @ 80% | MAE @ 70% | MAE @ 50% |
|---|---|---|---|---|---|---|
| **`var_total` (calibrated)** | **0.930** | 1.168 | 1.109 | **1.007** | 1.052 | **0.898** |
| `single_member` (`var_single`) | 1.024 | 1.168 | 1.140 | 1.039 | **1.016** | 0.950 |
| `var_epistemic` | 1.120 | 1.168 | **1.107** | 1.142 | 1.113 | 1.162 |
| `random` (20-seed mean) | 1.181 | 1.168 | 1.167 | 1.165 | 1.160 | 1.179 |

- **In-focus 80%-coverage error reduction:** **13.59%**. Notice the complementary roles of the two uncertainty components: in-focus error is ranked better by heteroscedastic `var_aleatoric` (`single_member` AURC `1.024` vs. `var_epistemic` `1.120`), whereas OOD defocus error is ranked better by `var_epistemic` (`1.592` vs. `1.764`), and `var_total` wins in both regimes.

---

## 7. Implementation Details & Points for Reviewer Feedback

These specific choices were made during implementation and are surfaced explicitly so the reviewing agent can critique or request changes:

1. **90°/270° rotation omission in training augmentation (`src/data.py`):** Section 9 lists "horizontal flip, vertical flip, 90-degree rotations". Because inputs are rectangular (`696x520` resized to `384x288`), 90°/270° rotations swap `(W, H)` to `288x384` and cannot be stacked in fixed-shape batches without cropping or aspect distortion (both forbidden). `CellCountDataset` applies random H-flip, V-flip (whose composition gives $180^\circ$ rotation), and Gaussian noise ($\sigma = 0.01$). *If 90°/270° rotations are desired, one option would be square padding or alternating batch orientation by epoch.*
2. **Definition of `single_member` in `evaluate.py` (`results/figures/04_risk_coverage.png`):** All four rejection scores (`var_total`, `var_epistemic`, `var_single`, `random`) rank the ensemble's absolute errors $|y - \mu_{\mathrm{ens}}|$ so that all four curves share the exact same 100%-coverage MAE (`2.541`) and isolate rejection-score quality. An alternative is evaluating `member_0`'s own errors $|y - \mu_0|$ ranked by `var_0` (which would also reflect the ensemble's accuracy gain over a single model).
3. **Low-coverage spike on `single_member` in `04_risk_coverage.png`:** At ~0.5–2% coverage, `single_member` spikes to ~2.3 cells MAE because `member_0`'s aleatoric head assigns very small variance to a few high-error OOD or edge images, whereas `var_total` remains low (~0.4–1.2 cells).
4. **`test_ood` sample range (`src/data.py`):** Per Section 7.1 (`All other blur levels -> 'test_ood'`), `test_ood` includes all 25 samples (`1–25`) for `blur > 1` (`9,000` images). Since `blur > 1` never enters training/val, this is leak-free, though `test_infocus` only has samples `21–25` (`120` images). Filtering `test_ood` to `samples 21–25` would give an exact 5-sample-per-well comparison (`120` per blur) if preferred.
5. **Scalar calibration vs. selective ranking:** Multiplying `var_total` by $s^2$ improves NLL and interval coverage without changing rank order or AURC of `var_total`. Note that `var_aleatoric` and `var_epistemic` in Figure 2 (`02_uncertainty_vs_blur.png`) are plotted unscaled so that $\mathrm{var}_{\mathrm{total}} = \mathrm{var}_{\mathrm{aleatoric}} + \mathrm{var}_{\mathrm{epistemic}}$ holds directly on the plot.
6. **Optional extensions (Section 19):** None of the 4 optional extensions (`w1` ablation, count extrapolation, MC-dropout baseline, F1 connected-components segmentation check) have been run yet.

---

## 8. Guardrails & Acceptance Criteria Checklist

- [x] **Guardrail 1:** Zero blurred images (`blur != 1`) in `train`, `val`, or `calibrate.py` fit (asserted in `train.py` & `calibrate.py`).
- [x] **Guardrail 2:** Deterministic sample-index splits saved to `results/splits.csv`; zero shared `(well, sample)` pairs across `train`/`val`/`test_infocus`.
- [x] **Guardrail 3:** Calibration scalar $s = 0.5427$ fitted strictly on `val` (`n=120`).
- [x] **Guardrail 4:** Only `lr` tuned (`{3e-4, 1e-3, 3e-3}`), selected on `val` NLL; zero test-set feedback.
- [x] **Guardrail 5:** `index_dataset` parsed `19,200 / 19,200` TIFs with assertion.
- [x] **Guardrail 6:** `results/figures/00_sanity.png` generated and visually verified before training.
- [x] **Guardrail 7:** Seeded `random`, `numpy`, `torch`, `torch.cuda`, deterministic algorithms enabled (`warn_only=True` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`).
- [x] **Guardrail 8:** All blur levels (`F1–F48`), all 5 seeds, and all coverage points reported without selective omission.
- [x] **Section 18 Acceptance:** All CLI modules, `splits.csv`, `00_sanity.png`, 5 trained members + `history.csv`, `predictions.parquet` (`9,240` rows), `metrics.json`, 5 figures (`01–05`), `README.md`, and presentation notebooks (`01_explore.ipynb`, `02_results.ipynb`) complete.
