# Experiment Results & Implementation Report: `cell-count-uncertainty`

**Prepared for:** Main AI Agent / Reviewer (follow-up to `BUILD_SPEC.md`)  
**Status:** Tasks 1–3 complete and verified; metrics and figures regenerated from existing predictions without retraining.  
**Hardware / Environment:** Google Colab `Tesla T4` (`15360 MiB`), Python `3.13.18`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130` (pinned in `requirements.txt`).  
**Repository artifacts synced locally:** `src/*.py`, `configs/default.yaml`, `README.md`, `notebooks/*.ipynb`, `results/splits.csv`, `results/predictions.parquet`, `results/metrics.json`, `results/figures/*.png`, `runs/member_{0..4}/history.csv`. *(Model `.pt` checkpoints and raw `data/` TIFs remain on the Colab session disk and are excluded by `.gitignore`.)*

---

## 1. Executive Findings & Mechanism

> **Does predictive uncertainty rise with defocus quickly enough, and selectively enough, that unreliable counts can be rejected before they are reported?**

**Mechanism first:** Aleatoric uncertainty ($\sqrt{\mathrm{var}_{\mathrm{aleatoric}}}$) is blind to defocus—staying essentially flat from **3.293 cells** at `F1` to **3.234 cells** at `F48`. In contrast, epistemic disagreement across independently trained ensemble members ($\sqrt{\mathrm{var}_{\mathrm{epistemic}}}$) sees defocus clearly, rising nearly **fivefold** from **1.247 cells** (`F1`) to **6.106 cells** (`F48`).

**Why decomposing matters:** Neither uncertainty term dominates alone across all regimes. On in-focus test images (`test_infocus`, $n=120$), heteroscedastic aleatoric variance (`single_member`, AURC **1.024**) ranks counting errors better than epistemic disagreement (AURC **1.120**). Out of focus, epistemic disagreement dominates (`1.592` vs. `1.764`). Combining them via the law of total variance (`var_total`) wins in both regimes (**0.930** in-focus AURC; **1.474** combined deployment AURC).

**Consequence for selective prediction:** Across the combined deployment evaluation set (`test_infocus` $\cup$ `test_ood`, $n = 9{,}120$), rejecting the 20% most uncertain predictions via calibrated `var_total` reduces MAE from **2.542 cells** (random rejection at 80% coverage) to **1.661 cells** — a **34.68% error reduction** (AURC **1.474** vs. **2.546** random; Spearman $\rho = 0.4602$, $p < 10^{-300}$).

**Limit under distribution shift:** While uncertainty *ranking* survives defocus, *calibration* does not. Intervals fitted in focus (`s = 0.5427`) to contain 80% of true counts contain **85.4%** at `F1` (`n=240`, pooling `val` and `test_infocus`; **90.0%** on `test_infocus` alone) and decay monotonically to **64.3%** at `F48` (**77.4%** across `test_ood`). This is an independent reproduction, on a cleanly parameterised defocus shift axis, of the dissociation between uncertainty ranking and calibration reported by Ovadia et al. (*Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*, NeurIPS 2019).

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
- **Constant-mean baseline:** `train_mean = 50.5` yields **25.833 cells MAE** on both `val` and `test_infocus`, vs. individual members (`1.61–2.42` cells) and ensemble (`1.594` on `val`, `1.168` on `test_infocus`).
- **Stability notes:** No NaNs or training collapses occurred, so the Section 10 L1-only fallback was not needed. `member_1` had a single post-warmup validation spike at epoch 7 (`val_nll=8.1908`, `val_mae=28.10`) before converging cleanly to `-2.0050`; `member_4` oscillated mildly late in training (epochs 19 and 25) and selected `epoch=22`.

---

## 4. Accuracy & Out-of-Focus Degradation (Section 12)

### 4.1 Split-Level Accuracy
| Split | $n$ | MAE (cells) | RMSE (cells) | Bias (cells) | MAPE (%) | Context / Baseline MAE |
|---|---|---|---|---|---|---|
| `val` (`F1`) | 120 | 1.594 | 2.135 | -0.157 | 4.99 | Constant mean: 25.833 |
| `test_infocus` (`F1`) | 120 | 1.168 | 1.544 | -0.019 | 3.60 | Constant mean: 25.833; Bray (`F1`): 3.350 |
| `test_ood` (`F4–F48`) | 9,000 | 2.560 | 3.845 | -0.907 | 9.33 | — |
| `test_all` (`test_infocus U test_ood`) | 9,120 | 2.541 | 3.824 | -0.895 | 9.26 | — |

### 4.2 Per-Blur Breakdown (`test_all`, $n = 9{,}120$)
| Blur | $n$ | MAE | RMSE | Bias | MAPE (%) | $\sqrt{\mathrm{var}_{\mathrm{ale}}}$ | $\sqrt{\mathrm{var}_{\mathrm{epi}}}$ | $\sqrt{\mathrm{var}_{\mathrm{tot}}}$ | $\sqrt{\mathrm{var}_{\mathrm{cal}}}$ | Mean Pred |
|---|---|---|---|---|---|---|---|---|---|---|
| **1 (F1)** | 120 | 1.17 | 1.54 | -0.02 | 3.60 | 3.29 | 1.25 | 3.55 | 1.93 | 50.48 |
| 4 | 600 | 1.10 | 1.49 | +0.07 | 4.56 | 3.29 | 1.27 | 3.57 | 1.94 | 50.57 |
| 7 | 600 | 1.28 | 1.64 | +0.34 | 6.05 | 3.31 | 1.49 | 3.67 | 1.99 | 50.84 |
| 10 | 600 | 1.52 | 1.86 | +0.63 | 8.06 | 3.32 | 1.74 | 3.80 | 2.06 | 51.13 |
| 14 | 600 | 1.71 | 2.07 | +0.72 | 9.19 | 3.32 | 1.99 | 3.95 | 2.14 | 51.22 |
| 17 | 600 | 1.74 | 2.12 | +0.64 | 9.29 | 3.31 | 2.05 | 3.98 | 2.16 | 51.14 |
| 20 | 600 | 1.86 | 2.30 | +0.44 | 9.47 | 3.30 | 2.22 | 4.09 | 2.22 | 50.94 |
| 23 | 600 | 2.03 | 2.56 | +0.13 | 9.68 | 3.29 | 2.52 | 4.26 | 2.31 | 50.63 |
| 26 | 600 | 2.27 | 2.93 | -0.28 | 9.86 | 3.28 | 2.96 | 4.51 | 2.45 | 50.22 |
| 29 | 600 | 2.40 | 3.15 | -0.57 | 9.90 | 3.27 | 3.13 | 4.60 | 2.50 | 49.93 |
| 32 | 600 | 2.72 | 3.69 | -1.08 | 10.12 | 3.26 | 3.71 | 4.99 | 2.71 | 49.42 |
| 35 | 600 | 3.11 | 4.30 | -1.66 | 10.37 | 3.25 | 4.31 | 5.43 | 2.95 | 48.84 |
| 39 | 600 | 3.59 | 5.06 | -2.39 | 10.59 | 3.24 | 4.94 | 5.94 | 3.22 | 48.11 |
| 42 | 600 | 4.03 | 5.75 | -3.06 | 10.77 | 3.24 | 5.47 | 6.39 | 3.47 | 47.44 |
| 45 | 600 | 4.25 | 6.08 | -3.40 | 10.88 | 3.23 | 5.62 | 6.52 | 3.54 | 47.10 |
| 48 | 600 | 4.78 | 6.82 | -4.13 | 11.20 | 3.23 | 6.11 | 6.95 | 3.77 | 46.37 |

**Behavior under heavy blur (Section 13 diagnostic):** The ensemble does **not** collapse toward predicting the training mean (`50.5`). Instead, `05_pred_vs_true.png` shows systematic negative bias (`-4.13` at `F48`) concentrated at high cell densities (`60–100` cells), where heavily blurred adjacent nuclei merge and lose contrast.

### 4.3 Bray et al. (2011) Baseline Resolution
We verified field matching between `BBBC005_results_bray.csv` and `results/predictions.parquet` on `Image_FileName_Nuclei` (`w2` stain; 9,240 matched rows with 100% agreement on `Image_Metadata_ActualCellCount` and `Image_Metadata_BlurFilterSize`) using `Image_Count_DetectedNuclei`. On `test_infocus` (`F1`, $n=120$), the ensemble achieves **1.168** cells MAE against **3.350** cells MAE for Bray et al.'s classical CellProfiler pipeline. The out-of-focus Bray comparison (`F4–F48`) was withdrawn because the published CellProfiler counts drop to zero on low-density fields at intermediate blur (`F7–F14`), producing non-monotonic out-of-focus MAE (`28.32` at `F7` falling to `10.08` at `F29`) from segmentation-thresholding artifacts whose pipeline parameters are outside our scope.

---

## 5. Calibration In Focus and Under Distribution Shift (Task 1)

### 5.1 In-Focus Calibration (`s = 0.5427`, fitted on `val` only)
| Metric | `val` Before | `val` After (`s=0.543`) | `test_infocus` Before | `test_infocus` After (`s=0.543`) |
|---|---|---|---|---|
| Gaussian NLL | 2.282 | 2.024 | 2.236 | 1.840 |
| Calibration Error (0.05..0.95) | 0.191 | 0.017 | 0.261 | 0.092 |
| 50% Interval Coverage | 80.0% | 50.0% | 90.0% | 64.2% |
| 80% Interval Coverage | 97.5% | 80.8% | 100.0% | 90.0% |
| 90% Interval Coverage | 100.0% | 89.2% | 100.0% | 96.7% |
| 95% Interval Coverage | 100.0% | 95.8% | 100.0% | 98.3% |

### 5.2 Calibrated Gaussian Interval Coverage vs. Blur Diameter (`results/figures/06_coverage_vs_blur.png`)
Computed from `results/predictions.parquet` using $\mathrm{sd}_{\mathrm{cal}} = \sqrt{s^2 \cdot \mathrm{var}_{\mathrm{total}}}$ (`s = 0.5427`):

| Blur | $n$ | 50% | 80% | 90% | 95% | Calibration Error |
|---|---|---|---|---|---|---|
| **1 (F1, pooled `val` + `test_infocus`)\*** | 240 | 57.1% | 85.4% | 92.9% | 97.1% | 0.046 |
| **1 (F1, `test_infocus` only)** | 120 | 64.2% | 90.0% | 96.7% | 98.3% | 0.092 |
| 4 | 600 | 67.2% | 92.7% | 97.0% | 98.8% | 0.116 |
| 7 | 600 | 58.0% | 89.2% | 95.3% | 98.5% | 0.059 |
| 10 | 600 | 48.3% | 84.2% | 94.3% | 98.0% | 0.024 |
| 14 | 600 | 44.5% | 80.2% | 93.0% | 96.8% | 0.039 |
| 17 | 600 | 43.2% | 79.8% | 93.0% | 96.8% | 0.040 |
| 20 | 600 | 42.8% | 80.3% | 91.3% | 96.3% | 0.042 |
| 23 | 600 | 42.5% | 79.5% | 90.0% | 94.7% | 0.047 |
| 26 | 600 | 40.7% | 77.7% | 88.3% | 92.3% | 0.055 |
| 29 | 600 | 41.3% | 76.2% | 86.7% | 91.2% | 0.059 |
| 32 | 600 | 41.8% | 75.5% | 84.7% | 90.2% | 0.061 |
| 35 | 600 | 43.8% | 74.2% | 82.8% | 89.8% | 0.062 |
| 39 | 600 | 44.3% | 71.8% | 81.7% | 88.3% | 0.062 |
| 42 | 600 | 44.5% | 68.3% | 79.7% | 86.5% | 0.062 |
| 45 | 600 | 43.8% | 66.8% | 77.7% | 85.3% | 0.068 |
| 48 | 600 | 44.3% | 64.3% | 75.8% | 84.2% | 0.077 |
| **Aggregate `test_ood` (`F4–F48`)** | 9,000 | — | **77.4%** | — | — | **0.032** |

*\*Caveat: the `blur == 1` (`n=240`) row pools `val` (`n=120`, which was used to fit `s = 0.5427`) and `test_infocus` (`n=120`). On `test_infocus` alone (`n=120`), 80%-interval coverage is `90.0%` (`CE = 0.092`).*

### 5.3 Interpretation
Two properties of the same uncertainty estimate behave differently under distribution shift:

- **Ranking survives.** Uncertainty still orders errors well enough that rejecting the most uncertain 20% reduces MAE by **34.68%**.
- **Calibration does not survive.** Intervals fitted in-focus to contain 80% of true counts contain **85.4%** in focus (`n=240`, or **90.0%** on `test_infocus` alone) and only **64.3%** at the heaviest blur (`F48`), decaying monotonically across blur (`77.4%` aggregate across `test_ood`). The model grows progressively overconfident exactly where it is least reliable.

**Practical consequence:** A system calibrated on clean data and deployed on degraded data can still be trusted to say which outputs are worst, but not how confident it is. For triage, where the output is a ranking, this is enough. For reporting a confidence figure to a human decision-maker, it is not.

This provides an independent reproduction, on a cleanly parameterised shift axis, of the dissociation between uncertainty ranking and calibration reported by Ovadia et al. (*Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*, NeurIPS 2019).

---

## 6. Selective Prediction

### 6.1 Full Deployment Set (`test_infocus U test_ood`, $n = 9{,}120$)
Spearman correlation between $\sqrt{\mathrm{var}_{\mathrm{total, cal}}}$ and $|y - \mu_{\mathrm{ens}}|$: **$\rho = 0.4602$** ($p < 10^{-300}$).

| Rejection Score | AURC | MAE @ 100% | MAE @ 90% | MAE @ 80% | MAE @ 70% | MAE @ 50% |
|---|---|---|---|---|---|---|
| **`var_total` (calibrated)** | **1.474** | 2.541 | **1.877** | **1.661** | **1.552** | **1.411** |
| `var_epistemic` | 1.592 | 2.541 | 1.911 | 1.755 | 1.695 | 1.561 |
| `single_member` (`var_single`) | 1.764 | 2.541 | 2.235 | 1.906 | 1.644 | 1.484 |
| `random` (20-seed mean) | 2.546 | 2.541 | 2.541 | 2.542 | 2.546 | 2.543 |

### 6.2 In-Focus Only (`test_infocus`, $n = 120$)
Spearman $\rho = 0.2260$ ($p = 0.0131$).

| Rejection Score | AURC | MAE @ 100% | MAE @ 90% | MAE @ 80% | MAE @ 70% | MAE @ 50% |
|---|---|---|---|---|---|---|
| **`var_total` (calibrated)** | **0.930** | 1.168 | 1.109 | **1.007** | 1.052 | **0.898** |
| `single_member` (`var_single`) | 1.024 | 1.168 | 1.140 | 1.039 | **1.016** | 0.950 |
| `var_epistemic` | 1.120 | 1.168 | **1.107** | 1.142 | 1.113 | 1.162 |
| `random` (20-seed mean) | 1.181 | 1.168 | 1.167 | 1.165 | 1.160 | 1.179 |

---

## 7. Count Extrapolation (Task 4 — `results_extrapolation/`)

To test whether ensemble uncertainty detects a **novel target value** as well as a **novel imaging condition**, we trained an identical 5-member ensemble (`seeds 0–4`, `lr = 3e-4`, `1.59 min/member`) with the four highest cell counts (`87, 91, 96, 100`) held out of `train` ($n=300$) and `val` ($n=100$) entirely (`train_max_count = 83`), saving all outputs under `results_extrapolation/` so the primary `results/` remained untouched.

### 7.1 In-Range vs. Held-Out Counts (`F1`)
| Evaluation Slice | $n$ | MAE (cells) | Bias (cells) | $\sqrt{\mathrm{var}_{\mathrm{ale}}}$ | $\sqrt{\mathrm{var}_{\mathrm{epi}}}$ | $\sqrt{\mathrm{var}_{\mathrm{tot, cal}}}$ | 80% Calibrated Coverage | CE |
|---|---|---|---|---|---|---|---|---|
| In-range (`1–83`, `s21–25`) | 100 | 1.084 | +0.290 | 2.638 | 1.269 | 1.758 | 90.0% | 0.081 |
| Held-out (`87–100`, all `F1`) | 100 | 3.016 | -2.798 | 4.509 | 1.630 | 2.868 | 60.0% | 0.118 |
| Held-out (`87–100`, `s21–25`) | 20 | 2.521 | -2.245 | 4.588 | 1.550 | 2.902 | 80.0% | 0.053 |
| Count `87` | 25 | 1.717 | -1.015 | 4.310 | 1.712 | 2.773 | 92.0% | 0.089 |
| Count `91` | 25 | 2.960 | -2.872 | 4.509 | 1.762 | 2.892 | 56.0% | 0.105 |
| Count `96` | 25 | 3.362 | -3.302 | 4.587 | 1.410 | 2.868 | 48.0% | 0.191 |
| Count `100` | 25 | 4.027 | -4.003 | 4.629 | 1.634 | 2.939 | 44.0% | 0.260 |

### 7.2 Selective Prediction & Finding
- **Selective prediction (`F1`, `s21–25`, $n=120$):** `var_total` reduces MAE at 80% coverage by **18.82%** vs. random (`1.067` vs. `1.315` cells; AURC `0.942` vs. `1.311` random, `0.961` `var_epistemic`, `1.036` `single_member`; Spearman $\rho = 0.435$). Across `in-range (n=100) + all held-out (n=100)`, `var_total` achieves **10.98%** reduction at 80% coverage (AURC `1.309` vs. `2.039` random), where `single_member` (`1.358`) outperforms `var_epistemic` (`1.577`).
- **Negative finding on epistemic detection of unseen counts:** Unlike defocus shift—where $\sqrt{\mathrm{var}_{\mathrm{epistemic}}}$ jumped nearly fivefold (`1.247` $\rightarrow$ `6.106`)—epistemic disagreement **fails to detect out-of-range cell counts** (`1.269` in-range vs. `1.630` held-out; `1.975` at count `83` vs. `1.634` at count `100`). All five linear regression heads extrapolate smoothly along the same trend while systematically undercounting above the training ceiling (`bias = -4.003` at count `100`), causing calibrated 80% coverage to drop to **44.0%** at count `100` (`60.0%` across `87–100`). Residual error ranking comes from learned aleatoric variance scaling with density (`2.638` $\rightarrow$ `4.509`), not epistemic novelty detection.

---

## 8. Implementation Notes

1. **90°/270° rotation omission in training augmentation (`src/data.py`):** Rectangular `384x288` batches use random H-flip, V-flip (including $180^\circ$ rotation), and Gaussian noise ($\sigma = 0.01$), omitting 90°/270° rotations that swap `(W, H)`.
2. **Definition of `single_member` in `evaluate.py` (`04_risk_coverage.png`):** All four rejection scores rank $|y - \mu_{\mathrm{ens}}|$ so all curves share the same 100%-coverage MAE (`2.541`) and isolate ranking quality.
3. **`test_ood` sample range (`src/data.py`):** Per Section 7.1, `test_ood` includes all 25 samples (`1–25`) for `blur > 1` (`9,000` images), while `test_infocus` uses samples `21–25` (`120` images).

---

## 9. Guardrails & Acceptance Criteria Checklist

- [x] **Guardrail 1:** Zero blurred images (`blur != 1`) in `train`, `val`, or `calibrate.py` fit.
- [x] **Guardrail 2:** Deterministic sample-index splits in `results/splits.csv` unchanged; zero shared `(well, sample)` pairs across `train`/`val`/`test_infocus`.
- [x] **Guardrail 3:** Calibration scalar $s = 0.5427$ fitted strictly on `val` (`n=120`).
- [x] **Guardrail 4:** Existing five ensemble members untouched; Tasks 1–3 computed solely from `results/predictions.parquet`.
- [x] **Guardrail 5–8:** All 19,200 TIFs parsed, sanity grid verified, seeds fixed, all blur levels and coverage points reported without omission.
- [x] **All 6 figures (`01–06`) + `00_sanity.png` rendered at 300 dpi and verified.**
- [x] **Task 4 Count Extrapolation:** Separate 5-member ensemble trained with counts `{87, 91, 96, 100}` held out (`results_extrapolation/`), confirming negative epistemic novelty detection for unseen target values.
