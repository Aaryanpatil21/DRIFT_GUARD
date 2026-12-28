"""Dataset audit script for the EcoIrrigate / smart-bin moisture dataset.

Generates:
- ``experiment_workspace/reports/dataset_audit.json``
- ``experiment_workspace/reports/dataset_audit.md``
- ``experiment_workspace/data/processed_chronological.csv`` (optional export)
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime
from io import TextIOWrapper
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from typing import Dict, List, Optional, Tuple
import zipfile

VWC_THRESHOLD_PCT = 11.40
DEFAULT_DATASET_PATH = Path(
    "experiment_workspace/data/smart_bin_labeled_moisture_dataset-compressed.zip"
)
REPORT_JSON_PATH = Path("experiment_workspace/reports/dataset_audit.json")
REPORT_MD_PATH = Path("experiment_workspace/reports/dataset_audit.md")


def _safe_stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "std": None}
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    q1 = sorted_vals[int(0.25 * (n - 1))]
    q3 = sorted_vals[int(0.75 * (n - 1))]
    return {
        "count": n,
        "min": round(sorted_vals[0], 4),
        "q1": round(q1, 4),
        "median": round(median(sorted_vals), 4),
        "mean": round(mean(sorted_vals), 4),
        "q3": round(q3, 4),
        "max": round(sorted_vals[-1], 4),
        "std": round(stdev(sorted_vals), 4) if n > 1 else 0.0,
    }


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def _linear_slope_intercept(xs: List[float], ys: List[float]) -> Tuple[Optional[float], Optional[float]]:
    n = len(xs)
    if n < 2:
        return None, None
    mx = mean(xs)
    my = mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0.0:
        return None, None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    intercept = my - slope * mx
    return round(slope, 4), round(intercept, 4)


def _resolve_col(fieldnames: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    for c in candidates:
        if c in fieldnames:
            return c
    lower_map = {f.lower(): f for f in fieldnames}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def _read_rows(path: Path) -> Tuple[str, List[str], List[Dict[str, str]]]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV inside {path}")
            with zf.open(csv_names[0], "r") as f:
                reader = csv.DictReader(TextIOWrapper(f, encoding="utf-8-sig", newline=""))
                return csv_names[0], list(reader.fieldnames or []), list(reader)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return path.name, list(reader.fieldnames or []), list(reader)


def run_audit(dataset_path: Path = DEFAULT_DATASET_PATH) -> Dict[str, object]:
    member_name, fieldnames, rows = _read_rows(dataset_path)
    ts_col = _resolve_col(fieldnames, ("Timestamp", "timestamp"))
    adc_col = _resolve_col(fieldnames, ("Raw_Capacitive_ADC", "reading"))
    vwc_col = _resolve_col(
        fieldnames, ("Volumetric_Moisture_Pct", "reference_vwc_pct", "VWC", "vwc")
    )
    sensor_col = _resolve_col(fieldnames, ("Farm_ID", "sensor_id"))
    batch_col = _resolve_col(fieldnames, ("batch_id",))
    session_col = _resolve_col(fieldnames, ("session",))
    label_col = _resolve_col(fieldnames, ("true_label",))

    missing_counts: Dict[str, int] = {col: 0 for col in fieldnames}
    for r in rows:
        for col in fieldnames:
            if (r.get(col) or "").strip() == "":
                missing_counts[col] += 1

    # Duplicate checks
    full_row_tuples = [tuple((r.get(c) or "").strip() for c in fieldnames) for r in rows]
    exact_duplicates = len(rows) - len(set(full_row_tuples))
    ts_sensor_pairs = [
        ((r.get(ts_col) or "").strip(), (r.get(sensor_col) or "").strip() if sensor_col else "")
        for r in rows
    ]
    ts_sensor_duplicates = len(rows) - len(set(ts_sensor_pairs))

    # Parse valid observations
    parsed: List[Dict[str, object]] = []
    label_mismatch_count = 0
    for idx, r in enumerate(rows):
        raw_ts = (r.get(ts_col) or "").strip() if ts_col else ""
        raw_adc = (r.get(adc_col) or "").strip() if adc_col else ""
        raw_vwc = (r.get(vwc_col) or "").strip() if vwc_col else ""
        if not raw_ts or not raw_adc or not raw_vwc:
            continue
        ts = datetime.fromisoformat(raw_ts)
        adc = float(raw_adc)
        vwc = float(raw_vwc)
        derived_label = "Wet" if vwc >= VWC_THRESHOLD_PCT else "Dry"
        if label_col and (r.get(label_col) or "").strip():
            if (r.get(label_col) or "").strip() != derived_label:
                label_mismatch_count += 1
        parsed.append(
            {
                "row_idx": idx,
                "timestamp": ts,
                "adc": adc,
                "vwc": vwc,
                "label": derived_label,
                "sensor_id": (r.get(sensor_col) or "").strip() if sensor_col else "unknown",
                "batch_id": (r.get(batch_col) or "").strip() if batch_col else "unknown",
                "session": (r.get(session_col) or "").strip() if session_col else "unknown",
            }
        )

    # Check whether original file order is already sorted chronologically
    orig_timestamps = [p["timestamp"] for p in parsed]
    is_already_sorted = all(
        orig_timestamps[i] >= orig_timestamps[i - 1] for i in range(1, len(orig_timestamps))
    )
    parsed.sort(key=lambda p: (p["timestamp"], p["row_idx"]))

    total = len(parsed)
    train_end = int(total * 0.60)
    val_end = train_end + int(total * 0.20)
    splits = {
        "train": parsed[:train_end],
        "validation": parsed[train_end:val_end],
        "test": parsed[val_end:],
    }

    split_summary: Dict[str, object] = {}
    for name, part in splits.items():
        lbls = Counter(p["label"] for p in part)
        split_summary[name] = {
            "count": len(part),
            "start": part[0]["timestamp"].isoformat(sep=" "),
            "end": part[-1]["timestamp"].isoformat(sep=" "),
            "class_counts": dict(lbls),
            "adc_stats": _safe_stats([float(p["adc"]) for p in part]),
            "vwc_stats": _safe_stats([float(p["vwc"]) for p in part]),
        }

    # Class distributions overall
    wet_adc = [float(p["adc"]) for p in parsed if p["label"] == "Wet"]
    dry_adc = [float(p["adc"]) for p in parsed if p["label"] == "Dry"]
    wet_vwc = [float(p["vwc"]) for p in parsed if p["label"] == "Wet"]
    dry_vwc = [float(p["vwc"]) for p in parsed if p["label"] == "Dry"]

    # Overlap between Wet and Dry ADC ranges
    overlap_low = max(min(wet_adc), min(dry_adc)) if wet_adc and dry_adc else None
    overlap_high = min(max(wet_adc), max(dry_adc)) if wet_adc and dry_adc else None
    has_adc_overlap = overlap_low is not None and overlap_high is not None and overlap_low <= overlap_high

    # Chronological periods (by batch_id if available, else month)
    period_groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for p in parsed:
        key = str(p["batch_id"]) if p["batch_id"] != "unknown" else p["timestamp"].strftime("%Y-%m")
        period_groups[key].append(p)

    # Order periods by earliest timestamp in each group
    ordered_periods = sorted(
        period_groups.items(), key=lambda kv: min(x["timestamp"] for x in kv[1])
    )
    period_stats: List[Dict[str, object]] = []
    for period_name, items in ordered_periods:
        xs_vwc = [float(x["vwc"]) for x in items]
        ys_adc = [float(x["adc"]) for x in items]
        p_wet_adc = [float(x["adc"]) for x in items if x["label"] == "Wet"]
        p_dry_adc = [float(x["adc"]) for x in items if x["label"] == "Dry"]
        slope, intercept = _linear_slope_intercept(xs_vwc, ys_adc)
        period_stats.append(
            {
                "period": period_name,
                "count": len(items),
                "start": min(x["timestamp"] for x in items).isoformat(sep=" "),
                "end": max(x["timestamp"] for x in items).isoformat(sep=" "),
                "class_counts": dict(Counter(x["label"] for x in items)),
                "adc_mean": _safe_stats(ys_adc)["mean"],
                "adc_std": _safe_stats(ys_adc)["std"],
                "vwc_mean": _safe_stats(xs_vwc)["mean"],
                "vwc_std": _safe_stats(xs_vwc)["std"],
                "wet_adc_mean": _safe_stats(p_wet_adc)["mean"],
                "dry_adc_mean": _safe_stats(p_dry_adc)["mean"],
                "adc_vwc_corr": _pearson(xs_vwc, ys_adc),
                "adc_on_vwc_slope": slope,
                "adc_on_vwc_intercept": intercept,
            }
        )

    # Sensor-level summary
    sensor_groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for p in parsed:
        sensor_groups[str(p["sensor_id"])].append(p)
    sensor_summary = {}
    for sid, items in sorted(sensor_groups.items()):
        xs_vwc = [float(x["vwc"]) for x in items]
        ys_adc = [float(x["adc"]) for x in items]
        slope, intercept = _linear_slope_intercept(xs_vwc, ys_adc)
        sensor_summary[sid] = {
            "count": len(items),
            "class_counts": dict(Counter(x["label"] for x in items)),
            "adc_stats": _safe_stats(ys_adc),
            "vwc_stats": _safe_stats(xs_vwc),
            "adc_vwc_corr": _pearson(xs_vwc, ys_adc),
            "adc_on_vwc_slope": slope,
            "adc_on_vwc_intercept": intercept,
        }

    # Check fixed-ADC-threshold separability across full data and by period
    # Note: we do NOT tune on test here; this is purely descriptive audit of the ADC->VWC relationship
    wet_means = [ps["wet_adc_mean"] for ps in period_stats if ps["wet_adc_mean"] is not None]
    dry_means = [ps["dry_adc_mean"] for ps in period_stats if ps["dry_adc_mean"] is not None]
    slopes = [ps["adc_on_vwc_slope"] for ps in period_stats if ps["adc_on_vwc_slope"] is not None]

    audit: Dict[str, object] = {
        "source_archive": str(dataset_path),
        "csv_member": member_name,
        "dimensions": {"rows": len(rows), "columns": len(fieldnames), "valid_rows": total},
        "columns": fieldnames,
        "resolved_columns": {
            "timestamp": ts_col,
            "adc": adc_col,
            "vwc": vwc_col,
            "sensor_id": sensor_col,
            "batch_id": batch_col,
            "session": session_col,
            "existing_label": label_col,
        },
        "missing_values": missing_counts,
        "duplicates": {
            "exact_row_duplicates": exact_duplicates,
            "timestamp_sensor_duplicates": ts_sensor_duplicates,
        },
        "label_check": {
            "vwc_threshold_pct": VWC_THRESHOLD_PCT,
            "existing_label_mismatches": label_mismatch_count,
            "class_counts": {"Wet": len(wet_adc), "Dry": len(dry_adc)},
            "wet_fraction": round(len(wet_adc) / total, 4),
            "dry_fraction": round(len(dry_adc) / total, 4),
        },
        "timestamp_info": {
            "start": parsed[0]["timestamp"].isoformat(sep=" "),
            "end": parsed[-1]["timestamp"].isoformat(sep=" "),
            "is_already_chronological": is_already_sorted,
            "unique_timestamps": len(set(orig_timestamps)),
        },
        "adc_by_class": {
            "Wet": _safe_stats(wet_adc),
            "Dry": _safe_stats(dry_adc),
            "overlap_range": [round(overlap_low, 4), round(overlap_high, 4)] if has_adc_overlap else None,
        },
        "vwc_by_class": {
            "Wet": _safe_stats(wet_vwc),
            "Dry": _safe_stats(dry_vwc),
        },
        "overall_adc_vwc_corr": _pearson(
            [float(p["vwc"]) for p in parsed], [float(p["adc"]) for p in parsed]
        ),
        "chronological_splits_60_20_20": split_summary,
        "periods": period_stats,
        "sensors": sensor_summary,
        "natural_drift_assessment": {
            "wet_adc_mean_range_across_periods": [min(wet_means), max(wet_means)] if wet_means else None,
            "dry_adc_mean_range_across_periods": [min(dry_means), max(dry_means)] if dry_means else None,
            "adc_on_vwc_slope_range_across_periods": [min(slopes), max(slopes)] if slopes else None,
        },
    }

    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Render concise Markdown report
    lines: List[str] = [
        "# Dataset Audit Report",
        "",
        f"- **Source:** `{dataset_path}` (`{member_name}`)",
        f"- **Dimensions:** {len(rows):,} rows × {len(fieldnames)} columns ({total:,} valid rows)",
        f"- **Timestamp range:** `{audit['timestamp_info']['start']}` to `{audit['timestamp_info']['end']}`",
        f"- **Already chronological:** `{is_already_sorted}` ({audit['timestamp_info']['unique_timestamps']:,} unique timestamps)",
        f"- **Duplicates:** exact rows = `{exact_duplicates}`, `(timestamp, sensor_id)` = `{ts_sensor_duplicates}`",
        f"- **Fixed VWC threshold:** `{VWC_THRESHOLD_PCT:.2f}%` (mismatches vs `true_label` column: `{label_mismatch_count}`)",
        f"- **Overall ADC–VWC Pearson r:** `{audit['overall_adc_vwc_corr']}`",
        "",
        "## Columns & Missing Values",
        "",
        "| Column | Role / Notes | Missing |",
        "|---|---|---:|",
    ]
    role_notes = {
        ts_col: "Chronological ordering",
        adc_col: "ONLY model input (raw capacitive ADC)",
        vwc_col: "Evaluator ground-truth generation only",
        sensor_col: "Farm / sensor identifier",
        batch_col: "Seasonal/batch period",
        session_col: "Experimental stage tag",
        label_col: "Precomputed Wet/Dry label (verified against VWC >= 11.40%)",
        "prediction": "Placeholder for model output",
        "feedback": "Placeholder for feedback flag",
    }
    for col in fieldnames:
        note = role_notes.get(col, "Auxiliary metadata (excluded from model)")
        lines.append(f"| `{col}` | {note} | {missing_counts[col]:,} |")

    lines.extend([
        "",
        "## Class Distribution & ADC Ranges",
        "",
        "| Class | Count | Share | ADC Min | ADC Q1 | ADC Median | ADC Mean | ADC Q3 | ADC Max | ADC Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cls in ("Wet", "Dry"):
        s = audit["adc_by_class"][cls]
        share = audit["label_check"][f"{cls.lower()}_fraction"] * 100
        lines.append(
            f"| {cls} | {s['count']:,} | {share:.2f}% | {s['min']} | {s['q1']} | {s['median']} | {s['mean']} | {s['q3']} | {s['max']} | {s['std']} |"
        )
    if has_adc_overlap:
        lines.append(f"\n- **Wet/Dry ADC overlap range:** `[{overlap_low:.2f}, {overlap_high:.2f}]`")

    lines.extend([
        "",
        "## Chronological 60/20/20 Split Boundaries",
        "",
        "| Split | Rows | Start | End | Wet | Dry |",
        "|---|---:|---|---|---:|---:|",
    ])
    for name in ("train", "validation", "test"):
        sp = split_summary[name]
        lines.append(
            f"| `{name}` | {sp['count']:,} | `{sp['start']}` | `{sp['end']}` | {sp['class_counts'].get('Wet', 0):,} | {sp['class_counts'].get('Dry', 0):,} |"
        )

    lines.extend([
        "",
        "## Chronological Periods (ADC & VWC Relationship)",
        "",
        "| Period | Rows | Start | End | Wet | Dry | ADC Mean (Std) | VWC Mean (Std) | Wet ADC Mean | Dry ADC Mean | r(VWC,ADC) | Slope dADC/dVWC |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ps in period_stats:
        lines.append(
            f"| `{ps['period']}` | {ps['count']:,} | `{ps['start']}` | `{ps['end']}` | "
            f"{ps['class_counts'].get('Wet', 0):,} | {ps['class_counts'].get('Dry', 0):,} | "
            f"{ps['adc_mean']} ({ps['adc_std']}) | {ps['vwc_mean']} ({ps['vwc_std']}) | "
            f"{ps['wet_adc_mean']} | {ps['dry_adc_mean']} | {ps['adc_vwc_corr']} | {ps['adc_on_vwc_slope']} |"
        )

    lines.extend([
        "",
        "## Sensor-Level Summary",
        "",
        "| Sensor | Rows | Wet | Dry | ADC Mean (Std) | VWC Mean (Std) | r(VWC,ADC) | Slope dADC/dVWC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sid, ss in sensor_summary.items():
        lines.append(
            f"| `{sid}` | {ss['count']:,} | {ss['class_counts'].get('Wet', 0):,} | "
            f"{ss['class_counts'].get('Dry', 0):,} | {ss['adc_stats']['mean']} ({ss['adc_stats']['std']}) | "
            f"{ss['vwc_stats']['mean']} ({ss['vwc_stats']['std']}) | {ss['adc_vwc_corr']} | {ss['adc_on_vwc_slope']} |"
        )

    lines.extend([
        "",
        "## Natural Drift Assessment",
        "",
        "- A shift in VWC/class balance alone does **not** prove sensor drift.",
        "- Look at **within-class ADC means** and the **ADC-on-VWC regression slope/intercept** across chronological periods above.",
        "- Any substantial change in `Slope dADC/dVWC` or `Wet/Dry ADC Mean` across periods suggests a possible relationship shift; if the relationship remains mostly stable across periods, controlled simulated drift experiments are required to rigorously test drift adaptation and recovery time.",
    ])

    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    result = run_audit()
    print(f"Audit complete: {result['dimensions']['valid_rows']:,} valid rows, {len(result['periods'])} periods.")
    print(f"Saved: {REPORT_MD_PATH} and {REPORT_JSON_PATH}")
