"""Automated end-to-end experiment runner for Web of Memory.

Usage:
    python3 run_experiment.py --mode quick
    python3 run_experiment.py --mode full
    python3 run_experiment.py --mode full --stage test
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    export_processed_csv,
    prepare_dataset,
)
from dataset_audit import run_audit  # noqa: E402
from drift import DriftScenario, apply_drift_scenario  # noqa: E402
from metrics import (  # noqa: E402
    compute_classification_metrics,
    recovery_time_after_drift,
    rolling_accuracy,
)
from web_of_memory import WebOfMemory, WebOfMemoryConfig  # noqa: E402


DEFAULT_DATASET_PATH = Path(
    "experiment_workspace/data/smart_bin_labeled_moisture_dataset-compressed.zip"
)
WORKSPACE_ROOT = Path("experiment_workspace")


def _utc_run_id(mode: str) -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{mode}"


def _update_status_files(
    run_id: str,
    stage: str,
    status: str,
    mode: str,
    notes: str,
    error: Optional[str] = None,
) -> None:
    status_path = WORKSPACE_ROOT / "PROJECT_STATUS.json"
    if status_path.exists():
        data = json.loads(status_path.read_text(encoding="utf-8"))
    else:
        data = {}
    data["status"] = status
    data["current_stage"] = stage
    data["latest_run_id"] = run_id
    data["last_updated"] = datetime.now(timezone.utc).isoformat()
    data["last_mode"] = mode
    data["resume_command"] = f"python3 run_experiment.py --mode {mode}"
    if error:
        bugs = data.get("known_bugs", [])
        bugs.append({"run_id": run_id, "stage": stage, "error": error})
        data["known_bugs"] = bugs[-10:]
    status_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    changelog_path = WORKSPACE_ROOT / "CHANGELOG.md"
    entry = f"- [{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}] `{run_id}` `{stage}` ({status}): {notes}\n"
    if changelog_path.exists():
        with changelog_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)


def _evaluate_prequential(
    model: Any,
    samples: Sequence[Sample],
    model_name: str,
    drift_start_idx: Optional[int] = None,
    log_csv_path: Optional[Path] = None,
    rolling_window: int = 200,
    recovery_window: int = 100,
    recovery_target: float = 0.80,
) -> Dict[str, Any]:
    """Run strict test-then-train chronological prequential evaluation.

    1. Predict from raw ADC reading ONLY.
    2. Record prediction and confidence.
    3. Reveal true label only AFTER prediction.
    4. Update model with confirmed label.
    """
    y_true: List[str] = []
    y_pred: List[str] = []
    confidences: List[float] = []
    correct_flags: List[int] = []
    mem_sizes: List[int] = []
    pred_times_ms: List[float] = []
    update_times_ms: List[float] = []
    rows_to_log: List[List[object]] = []

    for idx, sample in enumerate(samples):
        t0 = time.perf_counter()
        result = model.predict(sample.reading)
        t1 = time.perf_counter()

        # Reveal confirmed ground-truth label ONLY after prediction.
        true_label = sample.label
        pred_label = result.label
        is_correct = 1 if pred_label == true_label else 0

        t2 = time.perf_counter()
        action = model.update(sample.reading, true_label)
        t3 = time.perf_counter()

        mem_size = model.get_memory_size()
        pred_ms = (t1 - t0) * 1000.0
        upd_ms = (t3 - t2) * 1000.0

        y_true.append(true_label)
        y_pred.append(pred_label)
        confidences.append(round(float(result.confidence), 6))
        correct_flags.append(is_correct)
        mem_sizes.append(mem_size)
        pred_times_ms.append(pred_ms)
        update_times_ms.append(upd_ms)

        if log_csv_path is not None:
            rows_to_log.append(
                [
                    idx,
                    sample.sample_id or "",
                    sample.timestamp.isoformat(sep=" "),
                    round(sample.reading, 4),
                    pred_label,
                    round(float(result.confidence), 6),
                    true_label,
                    is_correct,
                    action,
                    mem_size,
                    round(pred_ms, 6),
                    round(upd_ms, 6),
                ]
            )

    if log_csv_path is not None:
        log_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with log_csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "idx",
                    "sample_id",
                    "timestamp",
                    "reading",
                    "prediction",
                    "confidence",
                    "true_label",
                    "correct",
                    "update_action",
                    "memory_size",
                    "predict_ms",
                    "update_ms",
                ]
            )
            writer.writerows(rows_to_log)

    metrics = compute_classification_metrics(y_true, y_pred)
    roll = rolling_accuracy(correct_flags, window=min(rolling_window, max(1, len(correct_flags))))
    rec_steps = recovery_time_after_drift(
        correct_flags,
        drift_start_idx=drift_start_idx,
        window=min(recovery_window, max(10, len(correct_flags) // 4)),
        target_accuracy=recovery_target,
    )

    return {
        "model": model_name,
        "metrics": metrics,
        "avg_predict_ms": round(sum(pred_times_ms) / len(pred_times_ms), 6),
        "total_predict_ms": round(sum(pred_times_ms), 4),
        "avg_update_ms": round(sum(update_times_ms) / len(update_times_ms), 6),
        "total_update_ms": round(sum(update_times_ms), 4),
        "max_memory_size": max(mem_sizes),
        "avg_memory_size": round(sum(mem_sizes) / len(mem_sizes), 4),
        "recovery_steps": rec_steps,
        "rolling_accuracy": [round(v, 5) for v in roll],
        "memory_sizes": mem_sizes,
        "log_csv": str(log_csv_path) if log_csv_path is not None else None,
    }


def _warmup_model(model: Any, train_samples: Sequence[Sample]) -> None:
    """Populate adaptive model sequentially using the training split only."""
    for sample in train_samples:
        _ = model.predict(sample.reading)
        model.update(sample.reading, sample.label)


def _select_best_fixed_threshold(train_samples: Sequence[Sample]) -> float:
    """Pick best fixed ADC cutoff using ONLY the training split."""
    readings = sorted(set(s.reading for s in train_samples))
    if len(readings) <= 120:
        candidates = readings
    else:
        step = max(1, len(readings) // 100)
        candidates = readings[::step]

    best_thresh = candidates[len(candidates) // 2]
    best_bal_acc = -1.0
    y_true = [s.label for s in train_samples]
    for thresh in candidates:
        y_pred = ["Wet" if s.reading < thresh else "Dry" for s in train_samples]
        bal_acc = compute_classification_metrics(y_true, y_pred)["balanced_accuracy"]
        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            best_thresh = thresh
    return float(best_thresh)


def _tune_on_validation(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    mode: str,
) -> Dict[str, Any]:
    """Tune FixedThreshold, OnlineBoundedKNN, and WebOfMemory on train/validation ONLY."""
    fixed_threshold = _select_best_fixed_threshold(train_samples)

    # Tune OnlineBoundedKNN on validation
    knn_grid: List[Tuple[int, float]] = (
        [(3, 25.0), (5, 40.0)]
        if mode == "quick"
        else [(1, 20.0), (3, 15.0), (3, 25.0), (3, 40.0), (5, 25.0), (5, 40.0)]
    )
    knn_results: List[Dict[str, Any]] = []
    best_knn_cfg = {"k": 3, "sigma": 25.0}
    best_knn_score = -1.0
    for k, sigma in knn_grid:
        model = OnlineBoundedKNN(max_nodes=10, k=k, sigma=sigma, fallback_threshold=fixed_threshold)
        _warmup_model(model, train_samples)
        res = _evaluate_prequential(model, val_samples, model_name=f"OnlineKNN_k{k}_s{sigma}")
        score = float(res["metrics"]["balanced_accuracy"])
        knn_results.append({"k": k, "sigma": sigma, "val_accuracy": res["metrics"]["accuracy"], "val_balanced_accuracy": score, "val_macro_f1": res["metrics"]["macro_f1"]})
        if score > best_knn_score:
            best_knn_score = score
            best_knn_cfg = {"k": k, "sigma": sigma}

    # Tune WebOfMemory V1 (no graph) on validation
    wom_grid: List[Dict[str, Any]] = (
        [
            {"sigma": 25.0, "update_radius": 10.0, "merge_gap": 18.0, "decay_rate": 0.02, "decay_scale": 100.0},
            {"sigma": 40.0, "update_radius": 15.0, "merge_gap": 25.0, "decay_rate": 0.05, "decay_scale": 100.0},
        ]
        if mode == "quick"
        else [
            {"sigma": 15.0, "update_radius": 8.0, "merge_gap": 15.0, "decay_rate": 0.02, "decay_scale": 100.0},
            {"sigma": 25.0, "update_radius": 10.0, "merge_gap": 18.0, "decay_rate": 0.02, "decay_scale": 100.0},
            {"sigma": 25.0, "update_radius": 12.0, "merge_gap": 20.0, "decay_rate": 0.05, "decay_scale": 100.0},
            {"sigma": 40.0, "update_radius": 15.0, "merge_gap": 25.0, "decay_rate": 0.02, "decay_scale": 100.0},
            {"sigma": 40.0, "update_radius": 15.0, "merge_gap": 25.0, "decay_rate": 0.08, "decay_scale": 100.0},
            {"sigma": 60.0, "update_radius": 20.0, "merge_gap": 30.0, "decay_rate": 0.05, "decay_scale": 150.0},
        ]
    )
    wom_results: List[Dict[str, Any]] = []
    best_wom_params = wom_grid[0]
    best_wom_score = -1.0
    for params in wom_grid:
        cfg = WebOfMemoryConfig(
            max_nodes=10,
            fallback_threshold=fixed_threshold,
            enable_graph_propagation=False,
            **params,
        )
        model = WebOfMemory(config=cfg)
        _warmup_model(model, train_samples)
        res = _evaluate_prequential(model, val_samples, model_name="WebOfMemory_tune")
        score = float(res["metrics"]["balanced_accuracy"])
        wom_results.append(
            {
                **params,
                "val_accuracy": res["metrics"]["accuracy"],
                "val_balanced_accuracy": score,
                "val_macro_f1": res["metrics"]["macro_f1"],
            }
        )
        if score > best_wom_score:
            best_wom_score = score
            best_wom_params = params

    fixed_val_model = FixedThresholdClassifier(threshold=fixed_threshold)
    fixed_val_res = _evaluate_prequential(fixed_val_model, val_samples, model_name="FixedThreshold")

    return {
        "fixed_threshold": fixed_threshold,
        "fixed_val_metrics": fixed_val_res["metrics"],
        "best_knn": best_knn_cfg,
        "knn_val_search": knn_results,
        "best_wom": best_wom_params,
        "wom_val_search": wom_results,
    }


def _generate_plots(
    run_id: str,
    scenario_results: Dict[str, Dict[str, Any]],
    ablation_results: Dict[str, Dict[str, Any]],
    audit: Dict[str, Any],
    plots_dir: Path,
) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    colors = {
        "FixedThreshold": "#6c757d",
        "OnlineBoundedKNN": "#1f77b4",
        "WebOfMemory_V1": "#d62728",
        "WebOfMemory_Graph": "#2ca02c",
    }

    # 1. Accuracy-over-time plots for each scenario
    for sc_name, sc_data in scenario_results.items():
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for m_name, res in sc_data["models"].items():
            ax.plot(res["rolling_accuracy"], label=m_name, color=colors.get(m_name), linewidth=1.6)
        ds_idx = sc_data["drift_start_idx"]
        if ds_idx is not None:
            ax.axvline(ds_idx, color="black", linestyle="--", linewidth=1.1, label="Simulated Drift Start")
        title_tag = "Original EcoIrrigate" if not sc_data["is_simulated"] else f"Controlled Simulated Drift: {sc_name}"
        ax.set_title(f"Rolling Accuracy Over Time — {title_tag}")
        ax.set_xlabel("Test Observation Index")
        ax.set_ylabel("Causal Rolling Accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        out = plots_dir / f"accuracy_over_time_{sc_name}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        saved.append(str(out))

    # 2. Model comparison bar chart (accuracy & balanced accuracy across scenarios)
    sc_names = list(scenario_results.keys())
    model_names = ["FixedThreshold", "OnlineBoundedKNN", "WebOfMemory_V1", "WebOfMemory_Graph"]
    x_positions = list(range(len(sc_names)))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, m_name in enumerate(model_names):
        vals = [scenario_results[s]["models"][m_name]["metrics"]["balanced_accuracy"] for s in sc_names]
        offset = [x + (i - 1.5) * width for x in x_positions]
        ax.bar(offset, vals, width=width, label=m_name, color=colors.get(m_name))
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"{s}\n({'sim' if scenario_results[s]['is_simulated'] else 'orig'})" for s in sc_names])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Model Comparison Across Original and Simulated Drift Scenarios")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    out = plots_dir / "model_comparison.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved.append(str(out))

    # 3. Confusion matrices (original test stream)
    orig_models = scenario_results["original"]["models"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, m_name in zip(axes, model_names):
        cm = orig_models[m_name]["metrics"]["confusion_matrix"]
        mat = [[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]]
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Wet", "Pred Dry"], fontsize=8)
        ax.set_yticklabels(["True Wet", "True Dry"], fontsize=8)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(mat[r][c]), ha="center", va="center", color="black", fontsize=10, fontweight="bold")
        ax.set_title(m_name, fontsize=9)
    fig.suptitle("Confusion Matrices — Original EcoIrrigate Test Split", fontsize=11)
    out = plots_dir / "confusion_matrices_original.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved.append(str(out))

    # 4. Memory usage graph
    fig, ax = plt.subplots(figsize=(9, 4.0))
    for m_name in model_names:
        ax.plot(orig_models[m_name]["memory_sizes"], label=m_name, color=colors.get(m_name), linewidth=1.5)
    ax.axhline(10, color="black", linestyle=":", linewidth=1.0, label="Max Cap (10 nodes)")
    ax.set_ylim(0, 11.5)
    ax.set_xlabel("Test Observation Index")
    ax.set_ylabel("Stored Nodes / Parameters")
    ax.set_title("Memory Usage Over Time (Original Test Split)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = plots_dir / "memory_usage.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved.append(str(out))

    # 5. Prediction-time comparison
    fig, ax = plt.subplots(figsize=(8, 4.0))
    pred_ms = [orig_models[m]["avg_predict_ms"] * 1000.0 for m in model_names]  # microseconds
    bars = ax.bar(model_names, pred_ms, color=[colors.get(m) for m in model_names])
    for bar, val in zip(bars, pred_ms):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f} us", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Average Prediction Time (microseconds)")
    ax.set_title("Average Prediction Latency Comparison (Original Test Split)")
    ax.grid(axis="y", alpha=0.3)
    out = plots_dir / "prediction_time_comparison.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved.append(str(out))

    # 6. Natural drift analysis graph (ADC means & slope by period)
    periods = audit["periods"]
    p_labels = [p["period"] for p in periods]
    wet_means = [p["wet_adc_mean"] for p in periods]
    dry_means = [p["dry_adc_mean"] for p in periods]
    slopes = [p["adc_on_vwc_slope"] for p in periods]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(p_labels, wet_means, marker="o", label="Wet ADC Mean", color="#1f77b4")
    ax1.plot(p_labels, dry_means, marker="s", label="Dry ADC Mean", color="#ff7f0e")
    ax1.set_title("Within-Class Mean ADC by Period")
    ax1.set_ylabel("Raw ADC")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.bar(p_labels, slopes, color="#4c78a8")
    ax2.set_title("ADC-on-VWC Slope (dADC/dVWC) by Period")
    ax2.set_ylabel("Slope")
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle("EcoIrrigate Chronological Drift Audit", fontsize=11)
    out = plots_dir / "drift_analysis_periods.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved.append(str(out))

    # 7. Ablation comparison
    if ablation_results:
        ab_names = list(ablation_results["original"].keys())
        orig_bal = [ablation_results["original"][k]["metrics"]["balanced_accuracy"] for k in ab_names]
        drift_bal = [ablation_results["abrupt_shift"][k]["metrics"]["balanced_accuracy"] for k in ab_names]
        x = list(range(len(ab_names)))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        ax.bar([i - w / 2 for i in x], orig_bal, w, label="Original (Unmodified)", color="#4c78a8")
        ax.bar([i + w / 2 for i in x], drift_bal, w, label="Abrupt Shift (Simulated)", color="#e45756")
        ax.set_xticks(x)
        ax.set_xticklabels(ab_names, rotation=15, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Balanced Accuracy")
        ax.set_title("Web of Memory Ablation Study")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        out = plots_dir / "ablation_comparison.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        saved.append(str(out))

    return saved


def _write_final_report(
    run_id: str,
    mode: str,
    audit: Dict[str, Any],
    tuning: Dict[str, Any],
    scenario_results: Dict[str, Dict[str, Any]],
    ablation_results: Dict[str, Dict[str, Any]],
    plots: List[str],
    output_path: Path,
) -> None:
    lines: List[str] = [
        "# Final Experimental Report — Web of Memory",
        "",
        f"- **Run ID:** `{run_id}` (`--mode {mode}`)",
        f"- **Dataset:** `{audit['source_archive']}` (`{audit['dimensions']['valid_rows']:,}` valid rows)",
        f"- **Ground-truth threshold (fixed):** `VWC >= {VWC_THRESHOLD_PCT:.2f}% -> Wet`, `< {VWC_THRESHOLD_PCT:.2f}% -> Dry`",
        "- **Information separation:** Models receive only `Raw_Capacitive_ADC` (`reading`) during `predict()`. Labels are revealed strictly after prediction inside `update()`.",
        "",
        "## 1. Chronological 60/20/20 Split Boundaries",
        "",
        "| Split | Rows | Start | End | Wet | Dry |",
        "|---|---:|---|---|---:|---:|",
    ]
    for name in ("train", "validation", "test"):
        sp = audit["chronological_splits_60_20_20"][name]
        lines.append(
            f"| `{name}` | {sp['count']:,} | `{sp['start']}` | `{sp['end']}` | {sp['class_counts'].get('Wet', 0):,} | {sp['class_counts'].get('Dry', 0):,} |"
        )

    lines.extend([
        "",
        "## 2. Validation-Only Hyperparameter Selection",
        "",
        f"- **FixedThreshold:** cutoff = `{tuning['fixed_threshold']}` (validation balanced acc = `{tuning['fixed_val_metrics']['balanced_accuracy']}`)",
        f"- **OnlineBoundedKNN (max 10 nodes):** `k={tuning['best_knn']['k']}`, `sigma={tuning['best_knn']['sigma']}`",
        f"- **WebOfMemory V1 (max 10 nodes, no graph):** `{json.dumps(tuning['best_wom'])}`",
        "",
        "## 3. Original EcoIrrigate Test Results (Unmodified Data)",
        "",
        "| Model | Accuracy | Balanced Acc | Precision (Wet) | Recall (Wet) | Macro F1 | Max Nodes | Avg Predict (us) | Avg Update (us) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m_name, res in scenario_results["original"]["models"].items():
        m = res["metrics"]
        lines.append(
            f"| `{m_name}` | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['precision_wet']:.4f} | {m['recall_wet']:.4f} | {m['macro_f1']:.4f} | "
            f"{res['max_memory_size']} | {res['avg_predict_ms']*1000:.2f} | {res['avg_update_ms']*1000:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Controlled Simulated Drift Results (NOT Natural Drift)",
        "",
        "> **Important:** All scenarios below apply synthetic ADC offsets to the unmodified test stream while preserving ground-truth labels. They must not be interpreted as naturally observed sensor drift.",
        "",
    ])
    for sc_name in ("abrupt_shift", "gradual_linear", "multistage"):
        if sc_name not in scenario_results:
            continue
        sc = scenario_results[sc_name]
        lines.extend([
            f"### Scenario: `{sc_name}`",
            f"- {sc['description']}",
            "",
            "| Model | Accuracy | Balanced Acc | Macro F1 | Recovery Steps (win=100, >=80%) | Max Nodes |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for m_name, res in sc["models"].items():
            m = res["metrics"]
            rec = res["recovery_steps"] if res["recovery_steps"] is not None else "N/R"
            lines.append(
                f"| `{m_name}` | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
                f"{m['macro_f1']:.4f} | {rec} | {res['max_memory_size']} |"
            )
        lines.append("")

    lines.extend([
        "## 5. Ablation Study",
        "",
        "| Variant | Original Bal Acc | Original Macro F1 | Abrupt Shift (Sim) Bal Acc | Abrupt Shift (Sim) Recovery |",
        "|---|---:|---:|---:|---:|",
    ])
    for ab_name in ablation_results["original"].keys():
        ro = ablation_results["original"][ab_name]
        rd = ablation_results["abrupt_shift"][ab_name]
        rec = rd["recovery_steps"] if rd["recovery_steps"] is not None else "N/R"
        lines.append(
            f"| `{ab_name}` | {ro['metrics']['balanced_accuracy']:.4f} | {ro['metrics']['macro_f1']:.4f} | "
            f"{rd['metrics']['balanced_accuracy']:.4f} | {rec} |"
        )

    lines.extend([
        "",
        "## 6. Generated Plots",
        "",
    ])
    for p in plots:
        lines.append(f"- `{p}`")

    lines.extend([
        "",
        "## 7. Limitations & Honest Interpretation",
        "",
        "- **Natural drift evidence is limited:** In the original EcoIrrigate dataset, `Dry` ADC mean stays within `774–785` across Jan–Apr 2025. The steeper April slope (`-33.26` vs `-24.18`) coincides with higher VWC mean (`13.82%` vs `11.76%`), which cannot by itself be attributed to sensor fouling/drift.",
        "- **Simulated drift caveats:** Synthetic ADC offsets (`+45`, linear ramp `0->+60`, and multistage `+45/-25`) test algorithmic adaptability under controlled shifts, not physical ESP32 fouling dynamics.",
        "- **Feedback assumption:** Prequential updates assume every observation receives a trusted ground-truth label immediately after prediction. Real deployments with sparse or delayed human feedback may adapt more slowly.",
        "- **ADC scale mismatch:** The Kolkata EcoIrrigate ADC range (`461–833`) is far narrower than the illustrative 12-bit ESP32 range (`0–4095`) discussed in the hardware handoff; final ESP32 parameters must be re-tuned on real ESP32 waste-bin logs.",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Web of Memory experiments.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument(
        "--stage",
        choices=("all", "audit", "tune", "test", "drift", "ablations"),
        default="all",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    args = parser.parse_args(argv)

    run_id = _utc_run_id(args.mode)
    results_dir = WORKSPACE_ROOT / "results" / run_id
    logs_dir = results_dir / "logs"
    plots_dir = WORKSPACE_ROOT / "plots" / run_id
    ckpt_dir = WORKSPACE_ROOT / "checkpoints" / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Stage: audit
        audit = run_audit(args.dataset)
        if args.stage == "audit":
            _update_status_files(run_id, "audit", "completed", args.mode, "Dataset audit refreshed.")
            return

        # Load chronological splits
        splits = prepare_dataset(
            dataset_path=args.dataset,
            vwc_threshold_pct=VWC_THRESHOLD_PCT,
            train_ratio=DEFAULT_TRAIN_RATIO,
            val_ratio=DEFAULT_VAL_RATIO,
            test_ratio=DEFAULT_TEST_RATIO,
        )
        export_processed_csv(
            splits.train + splits.validation + splits.test,
            WORKSPACE_ROOT / "data" / "processed_chronological.csv",
        )

        if args.mode == "quick":
            train_samples = splits.train[:600]
            val_samples = splits.validation[:200]
            test_samples = splits.test[:250]
        else:
            train_samples = splits.train
            val_samples = splits.validation
            test_samples = splits.test

        # Stage: validation tuning
        tuning = _tune_on_validation(train_samples, val_samples, mode=args.mode)
        (results_dir / "tuning_validation.json").write_text(
            json.dumps(tuning, indent=2), encoding="utf-8"
        )
        _update_status_files(run_id, "tune", "in_progress", args.mode, "Validation tuning complete.")
        if args.stage == "tune":
            return

        # Helper constructors with tuned validation parameters
        fixed_thresh = tuning["fixed_threshold"]
        knn_cfg = tuning["best_knn"]
        wom_cfg_params = tuning["best_wom"]

        def make_models() -> List[Tuple[str, Any]]:
            return [
                ("FixedThreshold", FixedThresholdClassifier(threshold=fixed_thresh)),
                (
                    "OnlineBoundedKNN",
                    OnlineBoundedKNN(
                        max_nodes=10,
                        k=knn_cfg["k"],
                        sigma=knn_cfg["sigma"],
                        fallback_threshold=fixed_thresh,
                    ),
                ),
                (
                    "WebOfMemory_V1",
                    WebOfMemory(
                        config=WebOfMemoryConfig(
                            max_nodes=10,
                            fallback_threshold=fixed_thresh,
                            enable_graph_propagation=False,
                            **wom_cfg_params,
                        )
                    ),
                ),
                (
                    "WebOfMemory_Graph",
                    WebOfMemory(
                        config=WebOfMemoryConfig(
                            max_nodes=10,
                            fallback_threshold=fixed_thresh,
                            enable_graph_propagation=True,
                            graph_boost_weight=0.25,
                            **wom_cfg_params,
                        )
                    ),
                ),
            ]

        # Stage: original + drift experiments
        scenario_names = (
            ("original", "abrupt_shift")
            if args.stage == "test"
            else ("original", "abrupt_shift", "gradual_linear", "multistage")
        )
        scenario_results: Dict[str, Dict[str, Any]] = {}
        for sc_name in scenario_names:
            scenario: DriftScenario = apply_drift_scenario(test_samples, sc_name)
            sc_models: Dict[str, Any] = {}
            for m_name, model in make_models():
                _warmup_model(model, train_samples + val_samples)
                res = _evaluate_prequential(
                    model=model,
                    samples=scenario.samples,
                    model_name=m_name,
                    drift_start_idx=scenario.drift_start_idx,
                    log_csv_path=logs_dir / f"{sc_name}_{m_name}.csv",
                    rolling_window=200 if args.mode == "full" else 40,
                    recovery_window=100 if args.mode == "full" else 30,
                )
                sc_models[m_name] = res
                if sc_name == "original" and isinstance(model, WebOfMemory):
                    model.save_model(ckpt_dir / f"{m_name}_after_original_test.json")

            scenario_results[sc_name] = {
                "description": scenario.description,
                "is_simulated": scenario.is_simulated,
                "drift_start_idx": scenario.drift_start_idx,
                "parameters": scenario.parameters,
                "models": sc_models,
            }

        # Stage: ablations
        ablation_variants = [
            ("V1_full", {"enable_reinforcement": True, "enable_decay": True, "enable_graph_propagation": False}),
            ("no_reinforcement", {"enable_reinforcement": False, "enable_decay": True, "enable_graph_propagation": False}),
            ("no_decay", {"enable_reinforcement": True, "enable_decay": False, "enable_graph_propagation": False}),
            ("with_graph_prop", {"enable_reinforcement": True, "enable_decay": True, "enable_graph_propagation": True}),
        ]
        ablation_results: Dict[str, Dict[str, Any]] = {"original": {}, "abrupt_shift": {}}
        for sc_name in ("original", "abrupt_shift"):
            scenario = apply_drift_scenario(test_samples, sc_name)
            for ab_name, flags in ablation_variants:
                cfg = WebOfMemoryConfig(
                    max_nodes=10,
                    fallback_threshold=fixed_thresh,
                    **wom_cfg_params,
                    **flags,
                )
                model = WebOfMemory(config=cfg)
                _warmup_model(model, train_samples + val_samples)
                res = _evaluate_prequential(
                    model=model,
                    samples=scenario.samples,
                    model_name=ab_name,
                    drift_start_idx=scenario.drift_start_idx,
                    rolling_window=200 if args.mode == "full" else 40,
                    recovery_window=100 if args.mode == "full" else 30,
                )
                ablation_results[sc_name][ab_name] = res

        # Persist compact summary JSON (without long rolling lists for quick reading)
        summary = {
            "run_id": run_id,
            "mode": args.mode,
            "dataset": str(args.dataset),
            "tuning": tuning,
            "scenarios": {
                sc: {
                    "description": d["description"],
                    "is_simulated": d["is_simulated"],
                    "drift_start_idx": d["drift_start_idx"],
                    "parameters": d["parameters"],
                    "models": {
                        m: {k: v for k, v in r.items() if k not in ("rolling_accuracy", "memory_sizes")}
                        for m, r in d["models"].items()
                    },
                }
                for sc, d in scenario_results.items()
            },
            "ablations": {
                sc: {
                    ab: {k: v for k, v in r.items() if k not in ("rolling_accuracy", "memory_sizes")}
                    for ab, r in d.items()
                }
                for sc, d in ablation_results.items()
            },
        }
        (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        saved_plots = _generate_plots(run_id, scenario_results, ablation_results, audit, plots_dir)
        report_path = WORKSPACE_ROOT / "reports" / (
            "final_report.md" if args.mode == "full" else f"quick_report_{run_id}.md"
        )
        _write_final_report(
            run_id, args.mode, audit, tuning, scenario_results, ablation_results, saved_plots, report_path
        )

        _update_status_files(
            run_id,
            f"completed_{args.mode}",
            "completed",
            args.mode,
            f"Saved summary, {len(saved_plots)} plots, and {report_path.name}.",
        )
        print(f"RUN_ID={run_id}")
        print(f"SUMMARY={results_dir / 'summary.json'}")
        print(f"REPORT={report_path}")
        print(f"PLOTS={len(saved_plots)} saved under {plots_dir}")

    except Exception as exc:
        _update_status_files(run_id, args.stage, "failed", args.mode, "Run failed.", error=str(exc))
        raise


if __name__ == "__main__":
    main()
