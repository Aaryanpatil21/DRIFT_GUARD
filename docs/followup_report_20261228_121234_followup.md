# Combined Experimental Report — Web of Memory (Experiments 1–4)

- **Follow-up Suite ID:** `20261228_121234_followup`
- **Experiment 1 (preserved read-only):** `20261224_115804_full`
- **Dataset:** `experiment_workspace/data/smart_bin_labeled_moisture_dataset-compressed.zip` (fixed threshold `VWC >= 11.40% -> Wet`)
- **Fixed validation-selected hyperparameters (reused from Run 1, zero test tuning):**
  - `FixedThreshold`: cutoff `764.0`
  - `OnlineBoundedKNN`: `max_nodes=10`, `k=5`, `sigma=25.0`
  - `WebOfMemory_V1`: `max_nodes=10`, `sigma=15.0`, `update_radius=8.0`, `merge_gap=15.0`, `decay_rate=0.02`, `decay_scale=100.0`, `enable_graph_propagation=False`

> **Methodological disclosures:**
> - Drift scenarios (`abrupt_shift`, `gradual_linear`, `multistage`) are **controlled simulated ADC offsets**, not naturally observed sensor drift.
> - Experiments 3 and 4 use **non-chronological shuffled class-balanced test streams** (seeds `17, 29, 43, 59, 71`) saved in `experiment_workspace/data/class_balanced/`. They must not be interpreted as natural chronological drift.
> - In no-fallback experiments (2 & 4), `Unknown` predictions are counted as **incorrect** in overall accuracy and balanced accuracy; `coverage` and `selective_accuracy` are reported separately.

## 1. Web of Memory V1 Across All Four Experiments

| Scenario | Exp 1: Chrono+FB (Acc / Bal) | Exp 2: Chrono NoFB (Acc / Bal / Cov / Sel / Unk) | Exp 3: Bal+FB 5-seed mean±std (Acc / Bal) | Exp 4: Bal NoFB 5-seed mean±std (Acc / Bal / Cov / Sel / Unk) |
|---|---|---|---|---|
| `original` | 0.9923 / 0.9899 | 0.9913 / 0.9893 / 0.9991 / 0.9923 / 4 | 0.9717±0.0013 / 0.9717±0.0013 | 0.9175±0.0108 / 0.9175±0.0108 / 0.9447 / 0.9713 / 106.8 |
| `abrupt_shift` | 0.9880 / 0.9838 | 0.9869 / 0.9827 / 0.9988 / 0.9880 / 5 | 0.9687±0.0029 / 0.9687±0.0029 | 0.9167±0.0075 / 0.9167±0.0075 / 0.9461 / 0.9689 / 104.0 |
| `gradual_linear` | 0.9916 / 0.9898 | 0.9906 / 0.9892 / 0.9991 / 0.9915 / 4 | 0.9713±0.0020 / 0.9713±0.0020 | 0.9203±0.0113 / 0.9203±0.0113 / 0.9473 / 0.9716 / 101.8 |
| `multistage` | 0.9880 / 0.9838 | 0.9866 / 0.9826 / 0.9986 / 0.9880 / 6 | 0.9658±0.0017 / 0.9658±0.0017 | 0.9149±0.0080 / 0.9149±0.0080 / 0.9468 / 0.9663 / 102.6 |

## 2. Experiment 2 Details — Chronological Evaluation WITHOUT Fallback

| Scenario | Model | Acc | Bal Acc | Macro F1 | Wet Rec | Dry Rec | Coverage | Sel Acc | Mem Preds | FB Preds | Unknown | Rec Acc@90% | Rec Acc@95% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `original` | `FixedThreshold` | 0.9669 | 0.9431 | 0.9518 | 0.9867 | 0.8995 | 1.0000 | 0.9669 | 0 | 4263 | 0 | insufficient blocks | insufficient blocks |
| `original` | `OnlineBoundedKNN` | 0.9475 | 0.9037 | 0.9216 | 0.9836 | 0.8238 | 1.0000 | 0.9475 | 4263 | 0 | 0 | insufficient blocks | insufficient blocks |
| `original` | `WebOfMemory_V1` | 0.9913 | 0.9893 | 0.9887 | 0.9930 | 0.9855 | 0.9991 | 0.9923 | 4259 | 0 | 4 | insufficient blocks | insufficient blocks |
| `abrupt_shift` | `FixedThreshold` | 0.8159 | 0.8465 | 0.7792 | 0.7905 | 0.9026 | 1.0000 | 0.8159 | 0 | 4263 | 0 | recovered @1800 | recovered @1800 |
| `abrupt_shift` | `OnlineBoundedKNN` | 0.9468 | 0.9033 | 0.9206 | 0.9827 | 0.8238 | 1.0000 | 0.9468 | 4263 | 0 | 0 | recovered @600 | recovered @800 |
| `abrupt_shift` | `WebOfMemory_V1` | 0.9869 | 0.9827 | 0.9824 | 0.9903 | 0.9751 | 0.9988 | 0.9880 | 4258 | 0 | 5 | recovered @500 | recovered @500 |
| `gradual_linear` | `FixedThreshold` | 0.8797 | 0.8889 | 0.8456 | 0.8720 | 0.9057 | 1.0000 | 0.8797 | 0 | 4263 | 0 | recovered @2000 | recovered @2000 |
| `gradual_linear` | `OnlineBoundedKNN` | 0.9087 | 0.8787 | 0.8720 | 0.9336 | 0.8238 | 1.0000 | 0.9087 | 4263 | 0 | 0 | recovered @1000 | recovered @2000 |
| `gradual_linear` | `WebOfMemory_V1` | 0.9906 | 0.9892 | 0.9877 | 0.9918 | 0.9865 | 0.9991 | 0.9915 | 4259 | 0 | 4 | recovered @700 | recovered @700 |
| `multistage` | `FixedThreshold` | 0.8292 | 0.8552 | 0.7925 | 0.8078 | 0.9026 | 1.0000 | 0.8292 | 0 | 4263 | 0 | recovered @1800 | recovered @1800 |
| `multistage` | `OnlineBoundedKNN` | 0.9468 | 0.9033 | 0.9206 | 0.9827 | 0.8238 | 1.0000 | 0.9468 | 4263 | 0 | 0 | recovered @600 | recovered @800 |
| `multistage` | `WebOfMemory_V1` | 0.9866 | 0.9826 | 0.9823 | 0.9900 | 0.9751 | 0.9986 | 0.9880 | 4257 | 0 | 6 | recovered @500 | recovered @500 |

## 3. Experiment 3 Summary — Class-Balanced WITH Fallback (5 Seeds: 17, 29, 43, 59, 71)

| Scenario | Model | Acc (mean±std) | Bal Acc (mean±std) | Macro F1 (mean±std) | Wet Rec | Dry Rec | FB Rate |
|---|---|---|---|---|---:|---:|---:|
| `original` | `FixedThreshold` | 0.9452±0.0012 | 0.9452±0.0012 | 0.9451±0.0012 | 0.9909 | 0.8995 | 1.0000 |
| `original` | `OnlineBoundedKNN` | 0.9494±0.0028 | 0.9494±0.0028 | 0.9493±0.0028 | 0.9053 | 0.9936 | 0.0009 |
| `original` | `WebOfMemory_V1` | 0.9717±0.0013 | 0.9717±0.0013 | 0.9717±0.0013 | 0.9677 | 0.9758 | 0.0553 |
| `abrupt_shift` | `FixedThreshold` | 0.8905±0.0067 | 0.8905±0.0067 | 0.8897±0.0068 | 0.8060 | 0.9749 | 1.0000 |
| `abrupt_shift` | `OnlineBoundedKNN` | 0.9485±0.0027 | 0.9485±0.0027 | 0.9484±0.0027 | 0.9034 | 0.9936 | 0.0009 |
| `abrupt_shift` | `WebOfMemory_V1` | 0.9687±0.0029 | 0.9687±0.0029 | 0.9687±0.0029 | 0.9590 | 0.9784 | 0.0539 |
| `gradual_linear` | `FixedThreshold` | 0.8934±0.0052 | 0.8934±0.0052 | 0.8926±0.0053 | 0.8114 | 0.9753 | 1.0000 |
| `gradual_linear` | `OnlineBoundedKNN` | 0.9489±0.0026 | 0.9489±0.0026 | 0.9488±0.0026 | 0.9040 | 0.9938 | 0.0009 |
| `gradual_linear` | `WebOfMemory_V1` | 0.9713±0.0020 | 0.9713±0.0020 | 0.9713±0.0020 | 0.9625 | 0.9801 | 0.0527 |
| `multistage` | `FixedThreshold` | 0.7935±0.0078 | 0.7935±0.0078 | 0.7914±0.0079 | 0.8926 | 0.6943 | 1.0000 |
| `multistage` | `OnlineBoundedKNN` | 0.9478±0.0028 | 0.9478±0.0028 | 0.9477±0.0028 | 0.9036 | 0.9919 | 0.0009 |
| `multistage` | `WebOfMemory_V1` | 0.9658±0.0017 | 0.9658±0.0017 | 0.9658±0.0017 | 0.9600 | 0.9716 | 0.0532 |

## 4. Experiment 4 Summary — Class-Balanced WITHOUT Fallback (Same 5 Saved Streams)

| Scenario | Model | Acc (mean±std) | Bal Acc (mean±std) | Macro F1 (mean±std) | Wet Rec | Dry Rec | Coverage | Sel Acc | Mean Unknown |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `original` | `FixedThreshold` | 0.9452±0.0012 | 0.9452±0.0012 | 0.9451±0.0012 | 0.9909 | 0.8995 | 1.0000 | 0.9452 | 0.0 |
| `original` | `OnlineBoundedKNN` | 0.9494±0.0028 | 0.9494±0.0028 | 0.9493±0.0028 | 0.9053 | 0.9936 | 1.0000 | 0.9494 | 0.0 |
| `original` | `WebOfMemory_V1` | 0.9175±0.0108 | 0.9175±0.0108 | 0.9431±0.0059 | 0.8759 | 0.9592 | 0.9447 | 0.9713 | 106.8 |
| `abrupt_shift` | `FixedThreshold` | 0.8905±0.0067 | 0.8905±0.0067 | 0.8897±0.0068 | 0.8060 | 0.9749 | 1.0000 | 0.8905 | 0.0 |
| `abrupt_shift` | `OnlineBoundedKNN` | 0.9485±0.0027 | 0.9485±0.0027 | 0.9484±0.0027 | 0.9034 | 0.9936 | 1.0000 | 0.9485 | 0.0 |
| `abrupt_shift` | `WebOfMemory_V1` | 0.9167±0.0075 | 0.9167±0.0075 | 0.9415±0.0041 | 0.8715 | 0.9619 | 0.9461 | 0.9689 | 104.0 |
| `gradual_linear` | `FixedThreshold` | 0.8934±0.0052 | 0.8934±0.0052 | 0.8926±0.0053 | 0.8114 | 0.9753 | 1.0000 | 0.8934 | 0.0 |
| `gradual_linear` | `OnlineBoundedKNN` | 0.9489±0.0026 | 0.9489±0.0026 | 0.9488±0.0026 | 0.9040 | 0.9938 | 1.0000 | 0.9489 | 0.0 |
| `gradual_linear` | `WebOfMemory_V1` | 0.9203±0.0113 | 0.9203±0.0113 | 0.9447±0.0056 | 0.8779 | 0.9627 | 0.9473 | 0.9716 | 101.8 |
| `multistage` | `FixedThreshold` | 0.7935±0.0078 | 0.7935±0.0078 | 0.7914±0.0079 | 0.8926 | 0.6943 | 1.0000 | 0.7935 | 0.0 |
| `multistage` | `OnlineBoundedKNN` | 0.9478±0.0028 | 0.9478±0.0028 | 0.9477±0.0028 | 0.9036 | 0.9919 | 1.0000 | 0.9478 | 0.0 |
| `multistage` | `WebOfMemory_V1` | 0.9149±0.0080 | 0.9149±0.0080 | 0.9394±0.0041 | 0.8723 | 0.9575 | 0.9468 | 0.9663 | 102.6 |

## 5. Saved Plots

- `experiment_workspace/plots/20261228_121234_followup/exp1_to_4_wom_balanced_accuracy.png`
- `experiment_workspace/plots/20261228_121234_followup/exp2_rolling_accuracy_original.png`
- `experiment_workspace/plots/20261228_121234_followup/exp2_rolling_accuracy_abrupt_shift.png`
- `experiment_workspace/plots/20261228_121234_followup/exp2_rolling_accuracy_gradual_linear.png`
- `experiment_workspace/plots/20261228_121234_followup/exp2_rolling_accuracy_multistage.png`
- `experiment_workspace/plots/20261228_121234_followup/coverage_vs_selective_accuracy.png`
