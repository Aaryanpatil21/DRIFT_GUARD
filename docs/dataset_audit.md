# Dataset Audit Report

- **Source:** `experiment_workspace/data/smart_bin_labeled_moisture_dataset-compressed.zip` (`smart_bin_labeled_moisture_dataset.csv`)
- **Dimensions:** 21,312 rows × 16 columns (21,312 valid rows)
- **Timestamp range:** `2025-01-05 00:00:00` to `2025-04-25 23:45:00`
- **Already chronological:** `True` (10,656 unique timestamps)
- **Duplicates:** exact rows = `0`, `(timestamp, sensor_id)` = `0`
- **Fixed VWC threshold:** `11.40%` (mismatches vs `true_label` column: `0`)
- **Overall ADC–VWC Pearson r:** `-0.9635`

## Columns & Missing Values

| Column | Role / Notes | Missing |
|---|---|---:|
| `sample_id` | Auxiliary metadata (excluded from model) | 0 |
| `sequence_order` | Auxiliary metadata (excluded from model) | 0 |
| `timestamp` | Chronological ordering | 0 |
| `sensor_id` | Farm / sensor identifier | 0 |
| `batch_id` | Seasonal/batch period | 0 |
| `session` | Experimental stage tag | 0 |
| `reading` | ONLY model input (raw capacitive ADC) | 0 |
| `sensor_voltage_v` | Auxiliary metadata (excluded from model) | 0 |
| `reference_vwc_pct` | Evaluator ground-truth generation only | 0 |
| `true_label` | Precomputed Wet/Dry label (verified against VWC >= 11.40%) | 0 |
| `board_temp_c` | Auxiliary metadata (excluded from model) | 0 |
| `soil_temp_c` | Auxiliary metadata (excluded from model) | 0 |
| `atm_temp_c` | Auxiliary metadata (excluded from model) | 0 |
| `atm_pressure_inhg` | Auxiliary metadata (excluded from model) | 0 |
| `prediction` | Placeholder for model output | 21,312 |
| `feedback` | Placeholder for feedback flag | 21,312 |

## Class Distribution & ADC Ranges

| Class | Count | Share | ADC Min | ADC Q1 | ADC Median | ADC Mean | ADC Q3 | ADC Max | ADC Std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wet | 10,691 | 50.16% | 461.0 | 686.0 | 733.0 | 708.1144 | 753.0 | 791.0 | 65.0373 |
| Dry | 10,621 | 49.84% | 734.0 | 771.0 | 781.0 | 781.2135 | 791.0 | 833.0 | 13.8631 |

- **Wet/Dry ADC overlap range:** `[734.00, 791.00]`

## Chronological 60/20/20 Split Boundaries

| Split | Rows | Start | End | Wet | Dry |
|---|---:|---|---|---:|---:|
| `train` | 12,787 | `2025-01-05 00:00:00` | `2025-03-12 14:15:00` | 5,598 | 7,189 |
| `validation` | 4,262 | `2025-03-12 14:15:00` | `2025-04-03 19:00:00` | 1,795 | 2,467 |
| `test` | 4,263 | `2025-04-03 19:00:00` | `2025-04-25 23:45:00` | 3,298 | 965 |

## Chronological Periods (ADC & VWC Relationship)

| Period | Rows | Start | End | Wet | Dry | ADC Mean (Std) | VWC Mean (Std) | Wet ADC Mean | Dry ADC Mean | r(VWC,ADC) | Slope dADC/dVWC |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_Jan2025` | 5,184 | `2025-01-05 00:00:00` | `2025-01-31 23:45:00` | 2,984 | 2,200 | 752.8193 (29.1825) | 11.7606 (1.12) | 737.0178 | 774.2518 | -0.9282 | -24.1843 |
| `B2_Feb2025` | 5,376 | `2025-02-01 00:00:00` | `2025-02-28 23:45:00` | 1,488 | 3,888 | 771.5515 (32.578) | 10.7672 (1.3801) | 735.3582 | 785.4033 | -0.9185 | -21.6826 |
| `B3_Mar2025` | 5,952 | `2025-03-01 00:00:00` | `2025-03-31 23:45:00` | 2,727 | 3,225 | 757.6156 (41.0549) | 11.5193 (1.5407) | 728.3594 | 782.3541 | -0.9508 | -25.3368 |
| `B4_Apr2025` | 4,800 | `2025-04-01 00:00:00` | `2025-04-25 23:45:00` | 3,492 | 1,308 | 689.1492 (86.0762) | 13.8209 (2.5417) | 655.9968 | 777.6567 | -0.9822 | -33.2641 |

## Sensor-Level Summary

| Sensor | Rows | Wet | Dry | ADC Mean (Std) | VWC Mean (Std) | r(VWC,ADC) | Slope dADC/dVWC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Kolkata_Farm_1` | 10,656 | 5,298 | 5,358 | 746.6789 (55.5468) | 11.8485 (1.9375) | -0.9589 | -27.4931 |
| `Kolkata_Farm_2` | 10,656 | 5,393 | 5,263 | 742.409 (63.3458) | 11.9648 (2.1086) | -0.9675 | -29.0668 |

## Natural Drift Assessment

- A shift in VWC/class balance alone does **not** prove sensor drift.
- Look at **within-class ADC means** and the **ADC-on-VWC regression slope/intercept** across chronological periods above.
- Any substantial change in `Slope dADC/dVWC` or `Wet/Dry ADC Mean` across periods suggests a possible relationship shift; if the relationship remains mostly stable across periods, controlled simulated drift experiments are required to rigorously test drift adaptation and recovery time.
