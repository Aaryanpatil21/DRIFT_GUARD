"""Evaluation metrics for chronological prequential Wet/Dry classification.

Properly handles ``Unknown`` abstentions:
- Counts ``Unknown`` as incorrect in overall accuracy and balanced accuracy.
- Includes explicit abstention counts in the confusion matrix.
- Reports ``coverage`` and ``selective_accuracy`` separately.
- Provides corrected non-overlapping block-wise recovery measurement against
  90% and 95% targets requiring 3 consecutive sustained blocks.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence


UNKNOWN_LABEL = "Unknown"


def compute_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive_label: str = "Wet",
    negative_label: str = "Dry",
    unknown_label: str = UNKNOWN_LABEL,
) -> Dict[str, int]:
    """Compute binary confusion matrix with explicit abstention columns."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)}, len(y_pred)={len(y_pred)}.")
    tp = tn = fp = fn = 0
    wet_unknown = dry_unknown = 0
    for truth, pred in zip(y_true, y_pred):
        if pred == unknown_label:
            if truth == positive_label:
                wet_unknown += 1
            elif truth == negative_label:
                dry_unknown += 1
        elif truth == positive_label and pred == positive_label:
            tp += 1
        elif truth == negative_label and pred == negative_label:
            tn += 1
        elif truth == negative_label and pred == positive_label:
            fp += 1
        elif truth == positive_label and pred == negative_label:
            fn += 1
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "wet_unknown": wet_unknown,
        "dry_unknown": dry_unknown,
        "abstained": wet_unknown + dry_unknown,
    }


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive_label: str = "Wet",
    negative_label: str = "Dry",
    unknown_label: str = UNKNOWN_LABEL,
) -> Dict[str, object]:
    """Calculate overall, per-class, and abstention-aware classification metrics."""
    cm = compute_confusion_matrix(
        y_true, y_pred, positive_label, negative_label, unknown_label
    )
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    wet_unk, dry_unk, abstained = cm["wet_unknown"], cm["dry_unknown"], cm["abstained"]
    total = tp + tn + fp + fn + abstained
    classified = tp + tn + fp + fn
    correct = tp + tn

    # Unknown counts as incorrect in overall accuracy & balanced accuracy.
    accuracy = _safe_div(correct, total)
    recall_pos = _safe_div(tp, tp + fn + wet_unk)
    recall_neg = _safe_div(tn, tn + fp + dry_unk)

    precision_pos = _safe_div(tp, tp + fp)
    precision_neg = _safe_div(tn, tn + fn)

    f1_pos = _safe_div(2.0 * precision_pos * recall_pos, precision_pos + recall_pos)
    f1_neg = _safe_div(2.0 * precision_neg * recall_neg, precision_neg + recall_neg)

    balanced_accuracy = 0.5 * (recall_pos + recall_neg)
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    coverage = _safe_div(classified, total)
    selective_accuracy = _safe_div(correct, classified)

    return {
        "n_samples": total,
        "classified": classified,
        "abstained": abstained,
        "coverage": round(coverage, 6),
        "selective_accuracy": round(selective_accuracy, 6),
        "accuracy": round(accuracy, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "precision_wet": round(precision_pos, 6),
        "recall_wet": round(recall_pos, 6),
        "f1_wet": round(f1_pos, 6),
        "precision_dry": round(precision_neg, 6),
        "recall_dry": round(recall_neg, 6),
        "f1_dry": round(f1_neg, 6),
        "macro_f1": round(macro_f1, 6),
        "confusion_matrix": cm,
    }


def rolling_accuracy(correct_flags: Sequence[int], window: int = 200) -> List[float]:
    """Compute causal rolling accuracy using only current and past outcomes."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}.")
    result: List[float] = []
    running_sum = 0
    for idx, flag in enumerate(correct_flags):
        running_sum += int(flag)
        if idx >= window:
            running_sum -= int(correct_flags[idx - window])
        count = min(idx + 1, window)
        result.append(running_sum / count)
    return result


def compute_post_drift_blocks(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    drift_start_idx: Optional[int],
    block_size: int = 100,
) -> List[Dict[str, object]]:
    """Compute non-overlapping post-drift block metrics (default 100 obs/block)."""
    if drift_start_idx is None or drift_start_idx >= len(y_true):
        return []
    blocks: List[Dict[str, object]] = []
    post_true = y_true[drift_start_idx:]
    post_pred = y_pred[drift_start_idx:]
    n_post = len(post_true)
    for b_idx, start in enumerate(range(0, n_post, block_size)):
        end = min(start + block_size, n_post)
        if end - start < block_size:
            # Skip short trailing remainder so all blocks have equal sample weight.
            break
        m = compute_classification_metrics(post_true[start:end], post_pred[start:end])
        blocks.append(
            {
                "block_index": b_idx,
                "offset_start": start,
                "offset_end": end,
                "n_samples": end - start,
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "recall_wet": m["recall_wet"],
                "recall_dry": m["recall_dry"],
                "coverage": m["coverage"],
                "abstained": m["abstained"],
            }
        )
    return blocks


def sustained_recovery_summary(
    blocks: Sequence[Dict[str, object]],
    metric_key: str = "accuracy",
    targets: Sequence[float] = (0.90, 0.95),
    consecutive_required: int = 3,
) -> Dict[str, Dict[str, object]]:
    """Evaluate sustained recovery requiring consecutive blocks >= target.

    Statuses:
    - ``"no measurable drop below target"``: every post-drift block stayed >= target.
    - ``"recovered"``: dropped below target, then achieved ``consecutive_required``
      consecutive blocks >= target.
    - ``"not recovered"``: dropped below target and did not sustain recovery.
    - ``"insufficient blocks"``: fewer than ``consecutive_required`` post-drift blocks.
    """
    summary: Dict[str, Dict[str, object]] = {}
    for target in targets:
        t_key = f"{int(round(target * 100))}pct"
        if len(blocks) < consecutive_required:
            summary[t_key] = {
                "target": target,
                "metric": metric_key,
                "status": "insufficient blocks",
                "first_drop_block": None,
                "recovery_block": None,
                "recovery_obs_after_drift": None,
            }
            continue

        values = [float(b[metric_key]) for b in blocks]
        first_drop = next((i for i, v in enumerate(values) if v < target), None)
        if first_drop is None:
            summary[t_key] = {
                "target": target,
                "metric": metric_key,
                "status": "no measurable drop below target",
                "first_drop_block": None,
                "recovery_block": None,
                "recovery_obs_after_drift": None,
            }
            continue

        # Search for consecutive_required consecutive blocks >= target AFTER first_drop.
        streak = 0
        rec_block: Optional[int] = None
        for i in range(first_drop + 1, len(values)):
            if values[i] >= target:
                streak += 1
                if streak >= consecutive_required:
                    rec_block = i - consecutive_required + 1
                    break
            else:
                streak = 0

        if rec_block is not None:
            summary[t_key] = {
                "target": target,
                "metric": metric_key,
                "status": "recovered",
                "first_drop_block": first_drop,
                "recovery_block": rec_block,
                "recovery_obs_after_drift": int(blocks[rec_block + consecutive_required - 1]["offset_end"]),
            }
        else:
            summary[t_key] = {
                "target": target,
                "metric": metric_key,
                "status": "not recovered",
                "first_drop_block": first_drop,
                "recovery_block": None,
                "recovery_obs_after_drift": None,
            }
    return summary
