"""Follow-up experiments runner (Experiments 2, 3, and 4).

Preserves Experiment 1 (RUN_ID=20261224_115804_full) completely untouched.
Reuses its exact chronological splits and validation-selected hyperparameters.

Generates and saves 5 reproducible per-farm 1:1 Wet/Dry class-balanced test CSVs
under ``experiment_workspace/data/class_balanced/`` (seeds 17, 29, 43, 59, 71),
then reuses those exact saved files for both Experiment 3 and Experiment 4.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import mean, stdev
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from baselines import FixedThresholdClassifier, OnlineBoundedKNN  # noqa: E402
from data_preparation import (  # noqa: E402
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    Sample,
    VWC_THRESHOLD_PCT,
    prepare_dataset,
)
from drift import DriftScenario, apply_drift_scenario  # noqa: E402
from metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_post_drift_blocks,
    rolling_accuracy,
    sustained_recovery_summary,
)
from web_of_memory import WebOfMemory, WebOfMemoryConfig  # noqa: E402


WORKSPACE_ROOT = Path("experiment_workspace")
RUN1_ID = "20261224_115804_full"
RUN1_DIR = WORKSPACE_ROOT / "results" / RUN1_ID
DATASET_PATH = WORKSPACE_ROOT / "data" / "smart_bin_labeled_moisture_dataset-compressed.zip"
BALANCED_DATA_DIR = WORKSPACE_ROOT / "data" / "class_balanced"
SEEDS: Tuple[int, ...] = (17, 29, 43, 59, 71)
SCENARIOS: Tuple[str, ...] = ("original", "abrupt_shift", "gradual_linear", "multistage")
MODEL_NAMES: Tuple[str, ...] = ("FixedThreshold", "OnlineBoundedKNN", "WebOfMemory_V1")


def _utc_followup_id() -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_followup"


def _load_run1_settings() -> Dict[str, Any]:
    tuning_path = RUN1_DIR / "tuning_validation.json"
    summary_path = RUN1_DIR / "summary.json"
    if not tuning_path.exists() or not summary_path.exists():
        raise FileNotFoundError(f"Expected preserved Experiment 1 files under {RUN1_DIR}")
    return {
        "tuning": json.loads(tuning_path.read_text(encoding="utf-8")),
        "summary": json.loads(summary_path.read_text(encoding="utf-8")),
    }


def generate_balanced_test_datasets(
    test_samples: Sequence[Sample],
    seeds: Sequence[int] = SEEDS,
    output_dir: Path = BALANCED_DATA_DIR,
) -> Dict[int, Path]:
    """Create and persist per-farm 1:1 Wet/Dry balanced test CSVs for each seed.

    If files already exist for a seed, they are preserved and reused unchanged.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest: Dict[str, Any] = {
        "source_split": "held_out_test_20pct",
        "source_run_id": RUN1_ID,
        "vwc_threshold_pct": VWC_THRESHOLD_PCT,
        "note": (
            "Non-chronological class-balanced controlled evaluation streams. "
            "Within each Farm_ID, all minority-class rows are kept and an equal "
            "number of majority-class rows are sampled without replacement, then shuffled."
        ),
        "seeds": {},
    }

    by_farm: Dict[str, Dict[str, List[Sample]]] = defaultdict(lambda: {"Wet": [], "Dry": []})
    for s in test_samples:
        farm = s.farm_id or "unknown"
        by_farm[farm][s.label].append(s)

    paths: Dict[int, Path] = {}
    for seed in seeds:
        csv_path = output_dir / f"balanced_test_seed_{seed}.csv"
        paths[seed] = csv_path
        rng = random.Random(seed)

        selected: List[Sample] = []
        farm_stats: Dict[str, Dict[str, int]] = {}
        for farm in sorted(by_farm.keys()):
            wet_rows = list(by_farm[farm]["Wet"])
            dry_rows = list(by_farm[farm]["Dry"])
            minority_n = min(len(wet_rows), len(dry_rows))
            if len(wet_rows) > minority_n:
                chosen_wet = rng.sample(wet_rows, minority_n)
                chosen_dry = dry_rows
            elif len(dry_rows) > minority_n:
                chosen_wet = wet_rows
                chosen_dry = rng.sample(dry_rows, minority_n)
            else:
                chosen_wet = wet_rows
                chosen_dry = dry_rows

            selected.extend(chosen_wet)
            selected.extend(chosen_dry)
            farm_stats[farm] = {
                "orig_wet": len(wet_rows),
                "orig_dry": len(dry_rows),
                "selected_wet": len(chosen_wet),
                "selected_dry": len(chosen_dry),
            }

        rng.shuffle(selected)

        # Save balanced CSV preserving original sample fields intact.
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["stream_idx", "sample_id", "sequence_order", "timestamp", "farm_id", "reading", "label"]
            )
            for idx, s in enumerate(selected):
                writer.writerow(
                    [
                        idx,
                        s.sample_id or "",
                        s.sequence_order if s.sequence_order is not None else "",
                        s.timestamp.isoformat(sep=" "),
                        s.farm_id or "",
                        s.reading,
                        s.label,
                    ]
                )

        id_list = [s.sample_id or f"idx_{i}" for i, s in enumerate(selected)]
        id_record_path = output_dir / f"sample_ids_seed_{seed}.json"
        id_record_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "n_samples": len(selected),
                    "class_counts": dict(Counter(s.label for s in selected)),
                    "farm_stats": farm_stats,
                    "ordered_sample_ids": id_list,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        manifest["seeds"][str(seed)] = {
            "csv_path": str(csv_path),
            "sample_ids_path": str(id_record_path),
            "n_samples": len(selected),
            "class_counts": dict(Counter(s.label for s in selected)),
            "farm_stats": farm_stats,
        }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths


def load_saved_balanced_samples(csv_path: Path) -> List[Sample]:
    """Load exact saved balanced test stream CSV without reshuffling."""
    samples: List[Sample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            samples.append(
                Sample(
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    reading=float(row["reading"]),
                    label=row["label"],
                    sample_id=row["sample_id"] or None,
                    sequence_order=int(row["sequence_order"]) if row["sequence_order"] else None,
                    farm_id=row["farm_id"] or None,
                )
            )
    return samples


def _warmup_model(model: Any, train_val_samples: Sequence[Sample]) -> None:
    """Populate adaptive model sequentially using train + validation splits only."""
    for s in train_val_samples:
        _ = model.predict(s.reading)
        model.update(s.reading, s.label)


def _evaluate_stream(
    model: Any,
    samples: Sequence[Sample],
    model_name: str,
    drift_start_idx: Optional[int],
    log_csv_path: Path,
    mem_history_rows: List[List[object]],
    exp_tag: str,
    scenario_name: str,
    seed: Optional[int],
) -> Dict[str, Any]:
    y_true: List[str] = []
    y_pred: List[str] = []
    confidences: List[float] = []
    correct_flags: List[int] = []
    mem_sizes: List[int] = []
    pred_ms_list: List[float] = []
    upd_ms_list: List[float] = []
    source_counts: Counter[str] = Counter()

    log_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with log_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "idx",
                "sample_id",
                "farm_id",
                "timestamp",
                "reading",
                "prediction",
                "source",
                "confidence",
                "is_fallback",
                "is_abstention",
                "is_tie",
                "true_label",
                "correct",
                "update_action",
                "memory_size",
                "predict_ms",
                "update_ms",
            ]
        )

        for idx, s in enumerate(samples):
            t0 = time.perf_counter()
            res = model.predict(s.reading)
            t1 = time.perf_counter()

            true_label = s.label
            pred_label = res.label
            is_correct = 1 if pred_label == true_label else 0
            source = getattr(res, "source", "memory")
            source_counts[source] += 1

            t2 = time.perf_counter()
            action = model.update(s.reading, true_label)
            t3 = time.perf_counter()

            mem_size = model.get_memory_size()
            p_ms = (t1 - t0) * 1000.0
            u_ms = (t3 - t2) * 1000.0

            y_true.append(true_label)
            y_pred.append(pred_label)
            confidences.append(float(res.confidence))
            correct_flags.append(is_correct)
            mem_sizes.append(mem_size)
            pred_ms_list.append(p_ms)
            upd_ms_list.append(u_ms)

            writer.writerow(
                [
                    idx,
                    s.sample_id or "",
                    s.farm_id or "",
                    s.timestamp.isoformat(sep=" "),
                    round(s.reading, 4),
                    pred_label,
                    source,
                    round(float(res.confidence), 6),
                    int(bool(getattr(res, "is_fallback", False))),
                    int(bool(getattr(res, "is_abstention", False))),
                    int(bool(getattr(res, "is_tie", False))),
                    true_label,
                    is_correct,
                    action,
                    mem_size,
                    round(p_ms, 6),
                    round(u_ms, 6),
                ]
            )
            if idx % 25 == 0 or idx == len(samples) - 1:
                mem_history_rows.append(
                    [exp_tag, scenario_name, seed if seed is not None else "", model_name, idx, mem_size]
                )

    metrics = compute_classification_metrics(y_true, y_pred)
    total_n = len(samples)
    mem_preds = source_counts.get("memory", 0)
    fb_preds = source_counts.get("threshold_fallback", 0)
    unk_preds = source_counts.get("abstention", 0)

    blocks = compute_post_drift_blocks(y_true, y_pred, drift_start_idx=drift_start_idx, block_size=100)
    rec_acc = sustained_recovery_summary(blocks, metric_key="accuracy", targets=(0.90, 0.95), consecutive_required=3)
    rec_bal = sustained_recovery_summary(blocks, metric_key="balanced_accuracy", targets=(0.90, 0.95), consecutive_required=3)
    rec_wet = sustained_recovery_summary(blocks, metric_key="recall_wet", targets=(0.90, 0.95), consecutive_required=3)
    rec_dry = sustained_recovery_summary(blocks, metric_key="recall_dry", targets=(0.90, 0.95), consecutive_required=3)

    return {
        "model": model_name,
        "metrics": metrics,
        "avg_confidence": round(mean(confidences), 6) if confidences else 0.0,
        "memory_predictions": mem_preds,
        "threshold_fallback_predictions": fb_preds,
        "unknown_predictions": unk_preds,
        "fallback_rate": round(fb_preds / total_n, 6) if total_n else 0.0,
        "abstention_rate": round(unk_preds / total_n, 6) if total_n else 0.0,
        "avg_predict_ms": round(mean(pred_ms_list), 6) if pred_ms_list else 0.0,
        "avg_update_ms": round(mean(upd_ms_list), 6) if upd_ms_list else 0.0,
        "max_memory_size": max(mem_sizes) if mem_sizes else 0,
        "avg_memory_size": round(mean(mem_sizes), 4) if mem_sizes else 0.0,
        "rolling_accuracy": [round(v, 5) for v in rolling_accuracy(correct_flags, window=100)],
        "post_drift_blocks": blocks,
        "recovery": {
            "accuracy": rec_acc,
            "balanced_accuracy": rec_bal,
            "recall_wet": rec_wet,
            "recall_dry": rec_dry,
        },
        "log_csv": str(log_csv_path),
    }


def _make_model(
    model_name: str,
    fixed_threshold: float,
    knn_cfg: Dict[str, Any],
    wom_params: Dict[str, Any],
    allow_fallback: bool,
) -> Any:
    if model_name == "FixedThreshold":
        return FixedThresholdClassifier(threshold=fixed_threshold)
    if model_name == "OnlineBoundedKNN":
        return OnlineBoundedKNN(
            max_nodes=10,
            k=knn_cfg["k"],
            sigma=knn_cfg["sigma"],
            fallback_threshold=fixed_threshold,
        )
    if model_name == "WebOfMemory_V1":
        return WebOfMemory(
            config=WebOfMemoryConfig(
                max_nodes=10,
                fallback_threshold=fixed_threshold if allow_fallback else None,
                allow_fallback=allow_fallback,
                enable_graph_propagation=False,
                **wom_params,
            )
        )
    raise ValueError(f"Unknown model {model_name!r}")


def _write_experiment_artifacts(
    exp_dir: Path,
    exp_name: str,
    config_payload: Dict[str, Any],
    drift_params: Dict[str, Any],
    metrics_rows: List[List[object]],
    per_class_rows: List[List[object]],
    confusion_matrices: Dict[str, Any],
    mem_history_rows: List[List[object]],
    summary_payload: Dict[str, Any],
) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    (exp_dir / "drift_parameters.json").write_text(json.dumps(drift_params, indent=2), encoding="utf-8")
    (exp_dir / "confusion_matrices.json").write_text(json.dumps(confusion_matrices, indent=2), encoding="utf-8")
    (exp_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    with (exp_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "experiment",
                "scenario",
                "seed",
                "model",
                "n_samples",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "coverage",
                "selective_accuracy",
                "avg_confidence",
                "memory_preds",
                "fallback_preds",
                "unknown_preds",
                "fallback_rate",
                "max_memory_size",
                "avg_predict_us",
                "avg_update_us",
                "rec_acc_90",
                "rec_acc_95",
                "rec_bal_90",
                "rec_bal_95",
            ]
        )
        w.writerows(metrics_rows)

    with (exp_dir / "per_class_results.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "experiment",
                "scenario",
                "seed",
                "model",
                "precision_wet",
                "recall_wet",
                "f1_wet",
                "precision_dry",
                "recall_dry",
                "f1_dry",
                "wet_unknown",
                "dry_unknown",
            ]
        )
        w.writerows(per_class_rows)

    with (exp_dir / "memory_history.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "scenario", "seed", "model", "stream_idx", "memory_size"])
        w.writerows(mem_history_rows)


def _fmt_rec(rec_obj: Dict[str, Any]) -> str:
    st = rec_obj["status"]
    if st == "recovered":
        return f"recovered @{rec_obj['recovery_obs_after_drift']}"
    return st


def _append_metric_rows(
    metrics_rows: List[List[object]],
    per_class_rows: List[List[object]],
    exp_tag: str,
    sc_name: str,
    seed: Optional[int],
    res: Dict[str, Any],
) -> None:
    m = res["metrics"]
    cm = m["confusion_matrix"]
    rec = res["recovery"]
    metrics_rows.append(
        [
            exp_tag,
            sc_name,
            seed if seed is not None else "chrono",
            res["model"],
            m["n_samples"],
            m["accuracy"],
            m["balanced_accuracy"],
            m["macro_f1"],
            m["coverage"],
            m["selective_accuracy"],
            res["avg_confidence"],
            res["memory_predictions"],
            res["threshold_fallback_predictions"],
            res["unknown_predictions"],
            res["fallback_rate"],
            res["max_memory_size"],
            round(res["avg_predict_ms"] * 1000.0, 2),
            round(res["avg_update_ms"] * 1000.0, 2),
            _fmt_rec(rec["accuracy"]["90pct"]),
            _fmt_rec(rec["accuracy"]["95pct"]),
            _fmt_rec(rec["balanced_accuracy"]["90pct"]),
            _fmt_rec(rec["balanced_accuracy"]["95pct"]),
        ]
    )
    per_class_rows.append(
        [
            exp_tag,
            sc_name,
            seed if seed is not None else "chrono",
            res["model"],
            m["precision_wet"],
            m["recall_wet"],
            m["f1_wet"],
            m["precision_dry"],
            m["recall_dry"],
            m["f1_dry"],
            cm["wet_unknown"],
            cm["dry_unknown"],
        ]
    )


def _aggregate_seed_results(
    by_seed: Dict[int, Dict[str, Dict[str, Any]]]
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Compute mean/std across the 5 seeds for each scenario and model."""
    agg: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sc in SCENARIOS:
        agg[sc] = {}
        for m_name in MODEL_NAMES:
            accs = [by_seed[s][sc][m_name]["metrics"]["accuracy"] for s in SEEDS]
            bals = [by_seed[s][sc][m_name]["metrics"]["balanced_accuracy"] for s in SEEDS]
            f1s = [by_seed[s][sc][m_name]["metrics"]["macro_f1"] for s in SEEDS]
            covs = [by_seed[s][sc][m_name]["metrics"]["coverage"] for s in SEEDS]
            sels = [by_seed[s][sc][m_name]["metrics"]["selective_accuracy"] for s in SEEDS]
            fbrs = [by_seed[s][sc][m_name]["fallback_rate"] for s in SEEDS]
            unks = [by_seed[s][sc][m_name]["unknown_predictions"] for s in SEEDS]
            wet_r = [by_seed[s][sc][m_name]["metrics"]["recall_wet"] for s in SEEDS]
            dry_r = [by_seed[s][sc][m_name]["metrics"]["recall_dry"] for s in SEEDS]
            agg[sc][m_name] = {
                "accuracy_mean": round(mean(accs), 6),
                "accuracy_std": round(stdev(accs), 6) if len(accs) > 1 else 0.0,
                "balanced_accuracy_mean": round(mean(bals), 6),
                "balanced_accuracy_std": round(stdev(bals), 6) if len(bals) > 1 else 0.0,
                "macro_f1_mean": round(mean(f1s), 6),
                "macro_f1_std": round(stdev(f1s), 6) if len(f1s) > 1 else 0.0,
                "coverage_mean": round(mean(covs), 6),
                "selective_accuracy_mean": round(mean(sels), 6),
                "fallback_rate_mean": round(mean(fbrs), 6),
                "unknown_mean": round(mean(unks), 2),
                "recall_wet_mean": round(mean(wet_r), 6),
                "recall_dry_mean": round(mean(dry_r), 6),
            }
    return agg


def _update_progress_docs(followup_id: str, completed_step: str, status: str = "in_progress") -> None:
    status_path = WORKSPACE_ROOT / "PROJECT_STATUS.json"
    data = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    data["latest_followup_run_id"] = followup_id
    data["followup_status"] = status
    data["followup_last_completed"] = completed_step
    data["last_updated"] = datetime.now(timezone.utc).isoformat()
    # Explicitly keep Run 1 reference intact.
    data["experiment_1_run_id"] = RUN1_ID
    status_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    changelog_path = WORKSPACE_ROOT / "CHANGELOG.md"
    with changelog_path.open("a", encoding="utf-8") as fh:
        fh.write(
            f"- [{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}] "
            f"`{followup_id}` `{completed_step}` ({status})\n"
        )


def _generate_followup_plots(
    followup_id: str,
    run1_summary: Dict[str, Any],
    exp2_res: Dict[str, Any],
    exp3_agg: Dict[str, Any],
    exp4_agg: Dict[str, Any],
    plots_dir: Path,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. Four-experiment comparison for WebOfMemory_V1 balanced accuracy
    x = list(range(len(SCENARIOS)))
    w = 0.2
    e1 = [run1_summary["scenarios"][sc]["models"]["WebOfMemory_V1"]["metrics"]["balanced_accuracy"] for sc in SCENARIOS]
    e2 = [exp2_res[sc]["WebOfMemory_V1"]["metrics"]["balanced_accuracy"] for sc in SCENARIOS]
    e3 = [exp3_agg[sc]["WebOfMemory_V1"]["balanced_accuracy_mean"] for sc in SCENARIOS]
    e4 = [exp4_agg[sc]["WebOfMemory_V1"]["balanced_accuracy_mean"] for sc in SCENARIOS]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar([i - 1.5 * w for i in x], e1, w, label="Exp1: Chrono + Fallback", color="#4c78a8")
    ax.bar([i - 0.5 * w for i in x], e2, w, label="Exp2: Chrono No Fallback", color="#f58518")
    ax.bar([i + 0.5 * w for i in x], e3, w, label="Exp3: Balanced + Fallback (5-seed mean)", color="#54a24b")
    ax.bar([i + 1.5 * w for i in x], e4, w, label="Exp4: Balanced No Fallback (5-seed mean)", color="#e45756")
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Web of Memory V1 — Comparison Across Experiments 1–4")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    out = plots_dir / "exp1_to_4_wom_balanced_accuracy.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved.append(str(out))

    # 2. Experiment 2 rolling accuracy over time (abrupt_shift & multistage)
    for sc in ("original", "abrupt_shift", "gradual_linear", "multistage"):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for m_name, color in (
            ("FixedThreshold", "#6c757d"),
            ("OnlineBoundedKNN", "#1f77b4"),
            ("WebOfMemory_V1", "#d62728"),
        ):
            ax.plot(exp2_res[sc][m_name]["rolling_accuracy"], label=m_name, color=color, linewidth=1.5)
        ax.set_title(f"Experiment 2 (Chronological, No Fallback) — {sc}")
        ax.set_xlabel("Test Observation Index")
        ax.set_ylabel("Causal Rolling Accuracy (win=100)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        out = plots_dir / f"exp2_rolling_accuracy_{sc}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        saved.append(str(out))

    # 3. Coverage vs Selective Accuracy without fallback (Exp 2 & Exp 4)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    cov_e2 = [exp2_res[sc]["WebOfMemory_V1"]["metrics"]["coverage"] for sc in SCENARIOS]
    sel_e2 = [exp2_res[sc]["WebOfMemory_V1"]["metrics"]["selective_accuracy"] for sc in SCENARIOS]
    cov_e4 = [exp4_agg[sc]["WebOfMemory_V1"]["coverage_mean"] for sc in SCENARIOS]
    sel_e4 = [exp4_agg[sc]["WebOfMemory_V1"]["selective_accuracy_mean"] for sc in SCENARIOS]
    ax.bar([i - 1.5 * w for i in x], cov_e2, w, label="Exp2 Coverage", color="#f58518")
    ax.bar([i - 0.5 * w for i in x], sel_e2, w, label="Exp2 Selective Acc", color="#eeca3b")
    ax.bar([i + 0.5 * w for i in x], cov_e4, w, label="Exp4 Coverage (mean)", color="#e45756")
    ax.bar([i + 1.5 * w for i in x], sel_e4, w, label="Exp4 Selective Acc (mean)", color="#b279a2")
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Rate / Accuracy")
    ax.set_title("Pure-Memory Web of Memory V1: Coverage vs. Selective Accuracy")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    out = plots_dir / "coverage_vs_selective_accuracy.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved.append(str(out))

    return saved


def _write_combined_report(
    followup_id: str,
    run1_summary: Dict[str, Any],
    exp2_res: Dict[str, Any],
    exp3_agg: Dict[str, Any],
    exp4_agg: Dict[str, Any],
    plots: List[str],
    report_path: Path,
) -> None:
    lines: List[str] = [
        "# Combined Experimental Report — Web of Memory (Experiments 1–4)",
        "",
        f"- **Follow-up Suite ID:** `{followup_id}`",
        f"- **Experiment 1 (preserved read-only):** `{RUN1_ID}`",
        f"- **Dataset:** `{DATASET_PATH}` (fixed threshold `VWC >= {VWC_THRESHOLD_PCT:.2f}% -> Wet`)",
        "- **Fixed validation-selected hyperparameters (reused from Run 1, zero test tuning):**",
        "  - `FixedThreshold`: cutoff `764.0`",
        "  - `OnlineBoundedKNN`: `max_nodes=10`, `k=5`, `sigma=25.0`",
        "  - `WebOfMemory_V1`: `max_nodes=10`, `sigma=15.0`, `update_radius=8.0`, `merge_gap=15.0`, `decay_rate=0.02`, `decay_scale=100.0`, `enable_graph_propagation=False`",
        "",
        "> **Methodological disclosures:**",
        "> - Drift scenarios (`abrupt_shift`, `gradual_linear`, `multistage`) are **controlled simulated ADC offsets**, not naturally observed sensor drift.",
        "> - Experiments 3 and 4 use **non-chronological shuffled class-balanced test streams** (seeds `17, 29, 43, 59, 71`) saved in `experiment_workspace/data/class_balanced/`. They must not be interpreted as natural chronological drift.",
        "> - In no-fallback experiments (2 & 4), `Unknown` predictions are counted as **incorrect** in overall accuracy and balanced accuracy; `coverage` and `selective_accuracy` are reported separately.",
        "",
        "## 1. Web of Memory V1 Across All Four Experiments",
        "",
        "| Scenario | Exp 1: Chrono+FB (Acc / Bal) | Exp 2: Chrono NoFB (Acc / Bal / Cov / Sel / Unk) | Exp 3: Bal+FB 5-seed mean±std (Acc / Bal) | Exp 4: Bal NoFB 5-seed mean±std (Acc / Bal / Cov / Sel / Unk) |",
        "|---|---|---|---|---|",
    ]
    for sc in SCENARIOS:
        r1 = run1_summary["scenarios"][sc]["models"]["WebOfMemory_V1"]["metrics"]
        r2 = exp2_res[sc]["WebOfMemory_V1"]
        m2 = r2["metrics"]
        r3 = exp3_agg[sc]["WebOfMemory_V1"]
        r4 = exp4_agg[sc]["WebOfMemory_V1"]
        lines.append(
            f"| `{sc}` | {r1['accuracy']:.4f} / {r1['balanced_accuracy']:.4f} | "
            f"{m2['accuracy']:.4f} / {m2['balanced_accuracy']:.4f} / {m2['coverage']:.4f} / {m2['selective_accuracy']:.4f} / {r2['unknown_predictions']} | "
            f"{r3['accuracy_mean']:.4f}±{r3['accuracy_std']:.4f} / {r3['balanced_accuracy_mean']:.4f}±{r3['balanced_accuracy_std']:.4f} | "
            f"{r4['accuracy_mean']:.4f}±{r4['accuracy_std']:.4f} / {r4['balanced_accuracy_mean']:.4f}±{r4['balanced_accuracy_std']:.4f} / {r4['coverage_mean']:.4f} / {r4['selective_accuracy_mean']:.4f} / {r4['unknown_mean']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Experiment 2 Details — Chronological Evaluation WITHOUT Fallback",
        "",
        "| Scenario | Model | Acc | Bal Acc | Macro F1 | Wet Rec | Dry Rec | Coverage | Sel Acc | Mem Preds | FB Preds | Unknown | Rec Acc@90% | Rec Acc@95% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for sc in SCENARIOS:
        for m_name in MODEL_NAMES:
            r = exp2_res[sc][m_name]
            m = r["metrics"]
            r90 = _fmt_rec(r["recovery"]["accuracy"]["90pct"])
            r95 = _fmt_rec(r["recovery"]["accuracy"]["95pct"])
            lines.append(
                f"| `{sc}` | `{m_name}` | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | {m['macro_f1']:.4f} | "
                f"{m['recall_wet']:.4f} | {m['recall_dry']:.4f} | {m['coverage']:.4f} | {m['selective_accuracy']:.4f} | "
                f"{r['memory_predictions']} | {r['threshold_fallback_predictions']} | {r['unknown_predictions']} | {r90} | {r95} |"
            )

    lines.extend([
        "",
        "## 3. Experiment 3 Summary — Class-Balanced WITH Fallback (5 Seeds: 17, 29, 43, 59, 71)",
        "",
        "| Scenario | Model | Acc (mean±std) | Bal Acc (mean±std) | Macro F1 (mean±std) | Wet Rec | Dry Rec | FB Rate |",
        "|---|---|---|---|---|---:|---:|---:|",
    ])
    for sc in SCENARIOS:
        for m_name in MODEL_NAMES:
            a = exp3_agg[sc][m_name]
            lines.append(
                f"| `{sc}` | `{m_name}` | {a['accuracy_mean']:.4f}±{a['accuracy_std']:.4f} | "
                f"{a['balanced_accuracy_mean']:.4f}±{a['balanced_accuracy_std']:.4f} | "
                f"{a['macro_f1_mean']:.4f}±{a['macro_f1_std']:.4f} | {a['recall_wet_mean']:.4f} | {a['recall_dry_mean']:.4f} | {a['fallback_rate_mean']:.4f} |"
            )

    lines.extend([
        "",
        "## 4. Experiment 4 Summary — Class-Balanced WITHOUT Fallback (Same 5 Saved Streams)",
        "",
        "| Scenario | Model | Acc (mean±std) | Bal Acc (mean±std) | Macro F1 (mean±std) | Wet Rec | Dry Rec | Coverage | Sel Acc | Mean Unknown |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for sc in SCENARIOS:
        for m_name in MODEL_NAMES:
            a = exp4_agg[sc][m_name]
            lines.append(
                f"| `{sc}` | `{m_name}` | {a['accuracy_mean']:.4f}±{a['accuracy_std']:.4f} | "
                f"{a['balanced_accuracy_mean']:.4f}±{a['balanced_accuracy_std']:.4f} | "
                f"{a['macro_f1_mean']:.4f}±{a['macro_f1_std']:.4f} | {a['recall_wet_mean']:.4f} | {a['recall_dry_mean']:.4f} | "
                f"{a['coverage_mean']:.4f} | {a['selective_accuracy_mean']:.4f} | {a['unknown_mean']:.1f} |"
            )

    lines.extend([
        "",
        "## 5. Saved Plots",
        "",
    ])
    for p in plots:
        lines.append(f"- `{p}`")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Web of Memory Follow-up Experiments 2, 3, and 4.")
    parser.add_argument("--followup-id", type=str, default=None)
    args = parser.parse_args()

    followup_id = args.followup_id or _utc_followup_id()
    suite_dir = WORKSPACE_ROOT / "results" / followup_id
    plots_dir = WORKSPACE_ROOT / "plots" / followup_id
    ckpt_dir = WORKSPACE_ROOT / "checkpoints" / followup_id
    suite_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run1 = _load_run1_settings()
    tuning = run1["tuning"]
    run1_summary = run1["summary"]
    fixed_threshold = float(tuning["fixed_threshold"])
    knn_cfg = tuning["best_knn"]
    wom_params = tuning["best_wom"]

    splits = prepare_dataset(
        dataset_path=DATASET_PATH,
        vwc_threshold_pct=VWC_THRESHOLD_PCT,
        train_ratio=DEFAULT_TRAIN_RATIO,
        val_ratio=DEFAULT_VAL_RATIO,
        test_ratio=DEFAULT_TEST_RATIO,
    )
    train_val = splits.train + splits.validation

    # Generate and save the 5 class-balanced test CSVs BEFORE running Exp 3 & 4.
    balanced_paths = generate_balanced_test_datasets(splits.test, seeds=SEEDS, output_dir=BALANCED_DATA_DIR)
    saved_balanced_streams = {seed: load_saved_balanced_samples(path) for seed, path in balanced_paths.items()}
    _update_progress_docs(followup_id, "generated_balanced_csvs")

    common_cfg = {
        "followup_id": followup_id,
        "source_run_id": RUN1_ID,
        "fixed_threshold": fixed_threshold,
        "knn_cfg": knn_cfg,
        "wom_params": wom_params,
        "max_nodes": 10,
        "enable_graph_propagation": False,
        "vwc_threshold_pct": VWC_THRESHOLD_PCT,
    }

    # --- EXPERIMENT 2: Chronological WITHOUT fallback ---
    exp2_dir = suite_dir / "chronological_no_fallback"
    exp2_res: Dict[str, Dict[str, Any]] = {}
    exp2_metrics_rows: List[List[object]] = []
    exp2_pc_rows: List[List[object]] = []
    exp2_cms: Dict[str, Any] = {}
    exp2_mem_rows: List[List[object]] = []
    exp2_drift_params: Dict[str, Any] = {}

    for sc_name in SCENARIOS:
        sc: DriftScenario = apply_drift_scenario(splits.test, sc_name)
        exp2_drift_params[sc_name] = {
            "description": sc.description,
            "is_simulated": sc.is_simulated,
            "drift_start_idx": sc.drift_start_idx,
            "parameters": sc.parameters,
        }
        exp2_res[sc_name] = {}
        exp2_cms[sc_name] = {}
        for m_name in MODEL_NAMES:
            model = _make_model(m_name, fixed_threshold, knn_cfg, wom_params, allow_fallback=False)
            _warmup_model(model, train_val)
            res = _evaluate_stream(
                model=model,
                samples=sc.samples,
                model_name=m_name,
                drift_start_idx=sc.drift_start_idx,
                log_csv_path=exp2_dir / "logs" / f"{sc_name}_{m_name}.csv",
                mem_history_rows=exp2_mem_rows,
                exp_tag="exp2_chrono_no_fallback",
                scenario_name=sc_name,
                seed=None,
            )
            exp2_res[sc_name][m_name] = res
            exp2_cms[sc_name][m_name] = res["metrics"]["confusion_matrix"]
            _append_metric_rows(exp2_metrics_rows, exp2_pc_rows, "exp2_chrono_no_fallback", sc_name, None, res)
            if sc_name == "original" and isinstance(model, WebOfMemory):
                model.save_model(ckpt_dir / "exp2_WebOfMemory_V1_after_original.json")

    _write_experiment_artifacts(
        exp2_dir,
        "chronological_no_fallback",
        {**common_cfg, "allow_fallback": False},
        exp2_drift_params,
        exp2_metrics_rows,
        exp2_pc_rows,
        exp2_cms,
        exp2_mem_rows,
        {
            sc: {m: {k: v for k, v in r.items() if k != "rolling_accuracy"} for m, r in d.items()}
            for sc, d in exp2_res.items()
        },
    )
    _update_progress_docs(followup_id, "experiment_2_chronological_no_fallback")

    # --- EXPERIMENT 3 & 4: Class-balanced (WITH and WITHOUT fallback) ---
    def run_balanced_suite(allow_fallback: bool, subdir_name: str, exp_tag: str) -> Tuple[Dict[int, Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Dict[str, Any]]]]:
        exp_dir = suite_dir / subdir_name
        by_seed: Dict[int, Dict[str, Dict[str, Any]]] = {}
        metrics_rows: List[List[object]] = []
        pc_rows: List[List[object]] = []
        cms: Dict[str, Any] = {}
        mem_rows: List[List[object]] = []
        drift_params: Dict[str, Any] = {}

        for seed in SEEDS:
            base_samples = saved_balanced_streams[seed]
            by_seed[seed] = {}
            cms[str(seed)] = {}
            for sc_name in SCENARIOS:
                sc = apply_drift_scenario(base_samples, sc_name)
                if sc_name not in drift_params:
                    drift_params[sc_name] = {
                        "description": sc.description,
                        "is_simulated": sc.is_simulated,
                        "drift_start_idx": sc.drift_start_idx,
                        "parameters": sc.parameters,
                    }
                by_seed[seed][sc_name] = {}
                cms[str(seed)][sc_name] = {}
                for m_name in MODEL_NAMES:
                    model = _make_model(m_name, fixed_threshold, knn_cfg, wom_params, allow_fallback=allow_fallback)
                    _warmup_model(model, train_val)
                    res = _evaluate_stream(
                        model=model,
                        samples=sc.samples,
                        model_name=m_name,
                        drift_start_idx=sc.drift_start_idx,
                        log_csv_path=exp_dir / "logs" / f"seed{seed}_{sc_name}_{m_name}.csv",
                        mem_history_rows=mem_rows,
                        exp_tag=exp_tag,
                        scenario_name=sc_name,
                        seed=seed,
                    )
                    by_seed[seed][sc_name][m_name] = res
                    cms[str(seed)][sc_name][m_name] = res["metrics"]["confusion_matrix"]
                    _append_metric_rows(metrics_rows, pc_rows, exp_tag, sc_name, seed, res)
                    if seed == SEEDS[0] and sc_name == "original" and isinstance(model, WebOfMemory):
                        model.save_model(ckpt_dir / f"{exp_tag}_seed{seed}_WebOfMemory_V1_after_original.json")

        agg = _aggregate_seed_results(by_seed)
        _write_experiment_artifacts(
            exp_dir,
            subdir_name,
            {
                **common_cfg,
                "allow_fallback": allow_fallback,
                "seeds": list(SEEDS),
                "balanced_csvs": {str(k): str(v) for k, v in balanced_paths.items()},
            },
            drift_params,
            metrics_rows,
            pc_rows,
            cms,
            mem_rows,
            {"aggregated_5_seeds": agg},
        )
        return by_seed, agg

    _, exp3_agg = run_balanced_suite(True, "class_balanced_with_fallback", "exp3_balanced_with_fallback")
    _update_progress_docs(followup_id, "experiment_3_class_balanced_with_fallback")

    _, exp4_agg = run_balanced_suite(False, "class_balanced_without_fallback", "exp4_balanced_without_fallback")
    _update_progress_docs(followup_id, "experiment_4_class_balanced_without_fallback")

    saved_plots = _generate_followup_plots(followup_id, run1_summary, exp2_res, exp3_agg, exp4_agg, plots_dir)
    report_path = WORKSPACE_ROOT / "reports" / f"followup_report_{followup_id}.md"
    _write_combined_report(followup_id, run1_summary, exp2_res, exp3_agg, exp4_agg, saved_plots, report_path)
    _update_progress_docs(followup_id, "completed_all_followup_experiments", status="completed")

    print(f"FOLLOWUP_RUN_ID={followup_id}")
    print(f"SUITE_DIR={suite_dir}")
    print(f"REPORT={report_path}")
    print(f"PLOTS={len(saved_plots)} saved under {plots_dir}")


if __name__ == "__main__":
    main()
