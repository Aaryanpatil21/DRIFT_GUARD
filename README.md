# Web of Memory

A compact, bounded **10-node adaptive moisture classifier** designed to maintain reliable `Wet` / `Dry` classification under sensor drift without manual threshold recalibration. Built in Python (pure standard library for core algorithms; `matplotlib` for plots) as a prototype for an ESP32 smart waste-segregation bin using the EcoIrrigate moisture dataset.

---

## Overview

Traditional fixed-threshold moisture classifiers fail permanently when capacitive sensor readings drift due to fouling, residue, or oxidation. **Web of Memory** stores at most **10 independent memory nodes**, each holding:

- `reading` — raw capacitive ADC input
- `label` — confirmed ground-truth label (`Wet` or `Dry`)
- `strength` — voting influence bounded in `[0, 1]`
- `observation_count` — number of observations represented
- `created_at_step` — step timestamp for probation protection

Core cycle (strict prequential **test-then-train** separation):
1. Predict `Wet` / `Dry` (or `Unknown` when fallback is disabled) using **only** `Raw_Capacitive_ADC` via Gaussian similarity and strength-weighted voting.
2. Reveal the confirmed ground-truth label **after** prediction (`VWC >= 11.40% -> Wet`, `< 11.40% -> Dry`).
3. Apply configurable multiplicative decay, reinforce close same-label nodes, and enforce the 10-node cap via: *update in place → insert → merge weakest same-label pair → protected class-aware eviction*.

> **Information Separation:** `Volumetric_Moisture_Pct` (VWC) and future observations are never exposed to any model during prediction. Optional graph propagation is implemented behind a config flag (`enable_graph_propagation=False` by default for V1).

---

## Key Experimental Results

Evaluated on the **EcoIrrigate** dataset (`21,312` valid rows, chronological `60/20/20` split: `12,787` train / `4,262` validation / `4,263` test). Hyperparameters were selected **only on validation** (`FixedThreshold=764.0`, `OnlineBoundedKNN k=5, sigma=25.0`, `WebOfMemory V1 sigma=15.0, update_radius=8.0, merge_gap=15.0, decay_rate=0.02, decay_scale=100.0`).

### Web of Memory V1 Across All Four Experiments

| Scenario | Exp 1: Chrono + Fallback (Acc / Bal) | Exp 2: Chrono No Fallback (Acc / Bal / Cov / Sel / Unk) | Exp 3: Balanced + Fallback (5-seed mean±std) | Exp 4: Balanced No Fallback (5-seed mean±std) |
|---|---|---|---|---|
| `original` (unmodified) | `0.9923` / `0.9899` | `0.9913` / `0.9893` / `0.9991` / `0.9923` / `4` | `0.9717±0.0013` / `0.9717±0.0013` | `0.9175±0.0108` / `0.9175±0.0108` / `0.9447` / `0.9713` / `106.8` |
| `abrupt_shift` (sim `+45`) | `0.9880` / `0.9838` | `0.9869` / `0.9827` / `0.9988` / `0.9880` / `5` | `0.9687±0.0029` / `0.9687±0.0029` | `0.9167±0.0075` / `0.9167±0.0075` / `0.9461` / `0.9689` / `104.0` |
| `gradual_linear` (sim `0→+60`) | `0.9916` / `0.9898` | `0.9906` / `0.9892` / `0.9991` / `0.9915` / `4` | `0.9713±0.0020` / `0.9713±0.0020` | `0.9203±0.0113` / `0.9203±0.0113` / `0.9473` / `0.9716` / `101.8` |
| `multistage` (sim `+45/−25`) | `0.9880` / `0.9838` | `0.9866` / `0.9826` / `0.9986` / `0.9880` / `6` | `0.9658±0.0017` / `0.9658±0.0017` | `0.9149±0.0080` / `0.9149±0.0080` / `0.9468` / `0.9663` / `102.6` |

- **Experiment 1 (Chronological + Fallback) vs. Baselines on original test split:**
  - `FixedThreshold`: Acc `0.9669`, Bal Acc `0.9431`, Macro F1 `0.9518`
  - `OnlineBoundedKNN` (10 nodes): Acc `0.9475`, Bal Acc `0.9037`, Macro F1 `0.9216`
  - `WebOfMemory_V1` (10 nodes): Acc `0.9923`, Bal Acc `0.9899`, Macro F1 `0.9890`
- **Sustained Recovery (Exp 2, 3 consecutive 100-obs blocks ≥ 95%):** `WebOfMemory_V1` recovered in **500 obs** after simulated `abrupt_shift` / `multistage` (vs. `800` for `OnlineBoundedKNN` and `1800` for `FixedThreshold`).
- **Methodological Note:** Drift scenarios (`abrupt_shift`, `gradual_linear`, `multistage`) are **controlled simulated ADC offsets**, not naturally observed drift. Experiments 3 & 4 use **non-chronological shuffled 1:1 class-balanced streams** (seeds `17, 29, 43, 59, 71`). In no-fallback runs (Exp 2 & 4), `Unknown` counts as incorrect in overall accuracy and balanced accuracy.

![Web of Memory V1 Comparison Across Experiments 1–4](plots/exp1_to_4_wom_balanced_accuracy.png)
![Model Comparison Across Original and Simulated Drift Scenarios](plots/model_comparison.png)
![Pure-Memory Coverage vs. Selective Accuracy](plots/coverage_vs_selective_accuracy.png)

---

## Repository Structure

```text
web-of-memory/
├── web_of_memory.py              # Core 10-node classifier (fallback & abstention modes)
├── data_preparation.py           # EcoIrrigate CSV/ZIP loader, 11.40% VWC labeler, 60/20/20 split
├── train_model.py                # Sequential training CLI & model/config saver
├── baselines.py                  # FixedThresholdClassifier & bounded OnlineBoundedKNN (10 nodes)
├── metrics.py                    # Abstention-aware metrics, coverage, block-wise recovery
├── drift.py                      # Controlled simulated drift transformations
├── dataset_audit.py              # Dataset audit report generator
├── run_experiment.py             # Experiment 1 runner (--mode quick / --mode full)
├── run_followup_experiments.py   # Experiments 2, 3, and 4 runner
├── tests/
│   └── test_pipeline.py          # Automated unit & invariant tests (10 tests)
├── data/
│   ├── smart_bin_labeled_moisture_dataset-compressed.zip
│   └── class_balanced/manifest.json
├── docs/
│   ├── dataset_audit.md
│   ├── final_report.md
│   └── followup_report_20261228_121234_followup.md
├── results/
│   ├── exp1_20261224_115804_full/
│   │   ├── tuning_validation.json
│   │   └── summary.json
│   └── exp2_4_20261228_121234_followup/
│       ├── chronological_no_fallback/summary.json
│       ├── class_balanced_with_fallback/summary.json
│       └── class_balanced_without_fallback/summary.json
├── plots/
│   ├── model_comparison.png
│   ├── exp1_to_4_wom_balanced_accuracy.png
│   └── coverage_vs_selective_accuracy.png
├── requirements.txt
└── .gitignore
```

---

## Quick Start

```bash
python3 -m pip install -r requirements.txt

# 1. Run unit tests
python3 -m unittest discover -s tests -v

# 2. Run quick pipeline smoke test
python3 run_experiment.py --mode quick --dataset data/smart_bin_labeled_moisture_dataset-compressed.zip

# 3. Run full Experiment 1 (chronological with fallback)
python3 run_experiment.py --mode full --dataset data/smart_bin_labeled_moisture_dataset-compressed.zip

# 4. Run Experiments 2, 3, and 4 (no-fallback & 5-seed class-balanced)
python3 run_followup_experiments.py
```

---

## Limitations

- Natural abrupt calibration drift is modest in the EcoIrrigate dataset (`Dry` mean stays `774–785` across Jan–Apr 2025).
- EcoIrrigate ADC range (`461–833`) is narrower than a typical 12-bit ESP32 moisture sensor (`0–4095`); parameters must be re-tuned on real ESP32 hardware logs.
- Prequential evaluation assumes immediate trusted feedback after every observation; sparse or delayed feedback schedules remain future work.
