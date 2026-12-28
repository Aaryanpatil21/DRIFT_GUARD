# Final Experimental Report — Web of Memory

- **Run ID:** `20261224_115804_full` (`--mode full`)
- **Dataset:** `experiment_workspace/data/smart_bin_labeled_moisture_dataset-compressed.zip` (`21,312` valid rows)
- **Ground-truth threshold (fixed):** `VWC >= 11.40% -> Wet`, `< 11.40% -> Dry`
- **Information separation:** Models receive only `Raw_Capacitive_ADC` (`reading`) during `predict()`. Labels are revealed strictly after prediction inside `update()`.

## 1. Chronological 60/20/20 Split Boundaries

| Split | Rows | Start | End | Wet | Dry |
|---|---:|---|---|---:|---:|
| `train` | 12,787 | `2025-01-05 00:00:00` | `2025-03-12 14:15:00` | 5,598 | 7,189 |
| `validation` | 4,262 | `2025-03-12 14:15:00` | `2025-04-03 19:00:00` | 1,795 | 2,467 |
| `test` | 4,263 | `2025-04-03 19:00:00` | `2025-04-25 23:45:00` | 3,298 | 965 |

## 2. Validation-Only Hyperparameter Selection

- **FixedThreshold:** cutoff = `764.0` (validation balanced acc = `0.899705`)
- **OnlineBoundedKNN (max 10 nodes):** `k=5`, `sigma=25.0`
- **WebOfMemory V1 (max 10 nodes, no graph):** `{"sigma": 15.0, "update_radius": 8.0, "merge_gap": 15.0, "decay_rate": 0.02, "decay_scale": 100.0}`

## 3. Original EcoIrrigate Test Results (Unmodified Data)

| Model | Accuracy | Balanced Acc | Precision (Wet) | Recall (Wet) | Macro F1 | Max Nodes | Avg Predict (us) | Avg Update (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FixedThreshold` | 0.9669 | 0.9431 | 0.9711 | 0.9867 | 0.9518 | 1 | 1.90 | 0.10 |
| `OnlineBoundedKNN` | 0.9475 | 0.9037 | 0.9502 | 0.9836 | 0.9216 | 10 | 4.51 | 4.65 |
| `WebOfMemory_V1` | 0.9923 | 0.9899 | 0.9957 | 0.9942 | 0.9890 | 10 | 6.00 | 9.53 |
| `WebOfMemory_Graph` | 0.9923 | 0.9899 | 0.9957 | 0.9942 | 0.9890 | 10 | 24.34 | 10.86 |

## 4. Controlled Simulated Drift Results (NOT Natural Drift)

> **Important:** All scenarios below apply synthetic ADC offsets to the unmodified test stream while preserving ground-truth labels. They must not be interpreted as naturally observed sensor drift.

### Scenario: `abrupt_shift`
- Controlled simulated abrupt ADC offset (+45.0 counts) from index 1065.

| Model | Accuracy | Balanced Acc | Macro F1 | Recovery Steps (win=100, >=80%) | Max Nodes |
|---|---:|---:|---:|---:|---:|
| `FixedThreshold` | 0.8159 | 0.8465 | 0.7792 | 1191 | 1 |
| `OnlineBoundedKNN` | 0.9468 | 0.9033 | 0.9206 | 100 | 10 |
| `WebOfMemory_V1` | 0.9880 | 0.9838 | 0.9830 | 100 | 10 |
| `WebOfMemory_Graph` | 0.9880 | 0.9838 | 0.9830 | 100 | 10 |

### Scenario: `gradual_linear`
- Controlled simulated linear ADC ramp (0 -> +60.0 counts) from index 852 to 2984.

| Model | Accuracy | Balanced Acc | Macro F1 | Recovery Steps (win=100, >=80%) | Max Nodes |
|---|---:|---:|---:|---:|---:|
| `FixedThreshold` | 0.8797 | 0.8889 | 0.8456 | 100 | 1 |
| `OnlineBoundedKNN` | 0.9087 | 0.8787 | 0.8720 | 100 | 10 |
| `WebOfMemory_V1` | 0.9916 | 0.9898 | 0.9880 | 100 | 10 |
| `WebOfMemory_Graph` | 0.9916 | 0.9898 | 0.9880 | 100 | 10 |

### Scenario: `multistage`
- Controlled simulated two-stage shift (+45.0 at index 1065, -25.0 at index 2770).

| Model | Accuracy | Balanced Acc | Macro F1 | Recovery Steps (win=100, >=80%) | Max Nodes |
|---|---:|---:|---:|---:|---:|
| `FixedThreshold` | 0.8292 | 0.8552 | 0.7925 | 1191 | 1 |
| `OnlineBoundedKNN` | 0.9468 | 0.9033 | 0.9206 | 100 | 10 |
| `WebOfMemory_V1` | 0.9880 | 0.9838 | 0.9830 | 100 | 10 |
| `WebOfMemory_Graph` | 0.9880 | 0.9838 | 0.9830 | 100 | 10 |

## 5. Ablation Study

| Variant | Original Bal Acc | Original Macro F1 | Abrupt Shift (Sim) Bal Acc | Abrupt Shift (Sim) Recovery |
|---|---:|---:|---:|---:|
| `V1_full` | 0.9899 | 0.9890 | 0.9838 | 100 |
| `no_reinforcement` | 0.9764 | 0.9801 | 0.9759 | 100 |
| `no_decay` | 0.9820 | 0.9829 | 0.9600 | 131 |
| `with_graph_prop` | 0.9899 | 0.9890 | 0.9838 | 100 |

## 6. Generated Plots

- `experiment_workspace/plots/20261224_115804_full/accuracy_over_time_original.png`
- `experiment_workspace/plots/20261224_115804_full/accuracy_over_time_abrupt_shift.png`
- `experiment_workspace/plots/20261224_115804_full/accuracy_over_time_gradual_linear.png`
- `experiment_workspace/plots/20261224_115804_full/accuracy_over_time_multistage.png`
- `experiment_workspace/plots/20261224_115804_full/model_comparison.png`
- `experiment_workspace/plots/20261224_115804_full/confusion_matrices_original.png`
- `experiment_workspace/plots/20261224_115804_full/memory_usage.png`
- `experiment_workspace/plots/20261224_115804_full/prediction_time_comparison.png`
- `experiment_workspace/plots/20261224_115804_full/drift_analysis_periods.png`
- `experiment_workspace/plots/20261224_115804_full/ablation_comparison.png`

## 7. Limitations & Honest Interpretation

- **Natural drift evidence is limited:** In the original EcoIrrigate dataset, `Dry` ADC mean stays within `774–785` across Jan–Apr 2025. The steeper April slope (`-33.26` vs `-24.18`) coincides with higher VWC mean (`13.82%` vs `11.76%`), which cannot by itself be attributed to sensor fouling/drift.
- **Simulated drift caveats:** Synthetic ADC offsets (`+45`, linear ramp `0->+60`, and multistage `+45/-25`) test algorithmic adaptability under controlled shifts, not physical ESP32 fouling dynamics.
- **Feedback assumption:** Prequential updates assume every observation receives a trusted ground-truth label immediately after prediction. Real deployments with sparse or delayed human feedback may adapt more slowly.
- **ADC scale mismatch:** The Kolkata EcoIrrigate ADC range (`461–833`) is far narrower than the illustrative 12-bit ESP32 range (`0–4095`) discussed in the hardware handoff; final ESP32 parameters must be re-tuned on real ESP32 waste-bin logs.
