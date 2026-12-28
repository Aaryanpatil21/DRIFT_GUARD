"""Comparison baseline classifiers with matched memory constraints.

Provides:
- ``FixedThresholdClassifier``: static ADC cutoff baseline.
- ``OnlineBoundedKNN``: bounded (max 10 nodes) class-aware FIFO prototype/kNN
  classifier using Gaussian distance-weighted voting.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from web_of_memory import DRY_LABEL, PredictionResult, VALID_LABELS, WET_LABEL


@dataclass
class FixedThresholdClassifier:
    """Static threshold classifier: Wet if reading < threshold else Dry."""

    threshold: float
    name: str = "FixedThreshold"

    def predict(self, reading: float) -> PredictionResult:
        """Predict Wet/Dry solely from raw ADC reading against fixed threshold."""
        x = float(reading)
        label = WET_LABEL if x < self.threshold else DRY_LABEL
        distance = abs(x - self.threshold)
        # Smooth monotonic margin mapped to [0.5, 1.0) for descriptive confidence only.
        margin_conf = 0.5 + 0.5 * (1.0 - math.exp(-distance / 50.0))
        scores = {
            WET_LABEL: margin_conf if label == WET_LABEL else 1.0 - margin_conf,
            DRY_LABEL: margin_conf if label == DRY_LABEL else 1.0 - margin_conf,
        }
        return PredictionResult(
            label=label,
            confidence=margin_conf,
            scores=scores,
            total_evidence=1.0,
            is_fallback=False,
            is_tie=False,
            is_abstention=False,
            source="threshold_fallback",
        )

    def update(self, reading: float, actual_label: str) -> str:
        """No-op update: fixed threshold baseline never adapts."""
        if actual_label not in VALID_LABELS:
            raise ValueError(f"Invalid actual_label {actual_label!r}.")
        return "static"

    def get_memory_size(self) -> int:
        """Return effective stored parameter count (single scalar threshold)."""
        return 1

    def reset_memory(self) -> None:
        """No-op reset for stateless baseline."""


@dataclass
class _KNNEntry:
    reading: float
    label: str
    step: int


class OnlineBoundedKNN:
    """Bounded online kNN classifier with a strict max-node cap and class-aware FIFO eviction."""

    def __init__(
        self,
        max_nodes: int = 10,
        k: int = 3,
        sigma: float = 25.0,
        fallback_threshold: Optional[float] = None,
        tie_break_label: str = DRY_LABEL,
        name: str = "OnlineBoundedKNN",
    ) -> None:
        if max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {max_nodes}.")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}.")
        self.max_nodes = max_nodes
        self.k = k
        self.sigma = sigma
        self.fallback_threshold = fallback_threshold
        self.tie_break_label = tie_break_label
        self.name = name
        self._entries: List[_KNNEntry] = []
        self._step = 0

    def _fallback_label(self, reading: float) -> str:
        if self.fallback_threshold is not None:
            return WET_LABEL if reading < self.fallback_threshold else DRY_LABEL
        return self.tie_break_label

    def predict(self, reading: float) -> PredictionResult:
        """Predict Wet/Dry from the k nearest stored observations (ADC only)."""
        x = float(reading)
        scores: Dict[str, float] = {label: 0.0 for label in VALID_LABELS}
        if not self._entries:
            return PredictionResult(
                label=self._fallback_label(x),
                confidence=0.0,
                scores=scores,
                total_evidence=0.0,
                is_fallback=True,
                is_tie=False,
                is_abstention=False,
                source="threshold_fallback",
            )

        nearest = sorted(self._entries, key=lambda e: abs(x - e.reading))[: self.k]
        for entry in nearest:
            dist = abs(x - entry.reading)
            weight = math.exp(-0.5 * (dist / self.sigma) ** 2)
            scores[entry.label] += weight

        total = sum(scores.values())
        if total <= 1e-12:
            return PredictionResult(
                label=self._fallback_label(x),
                confidence=0.0,
                scores=scores,
                total_evidence=total,
                is_fallback=True,
                is_tie=False,
                is_abstention=False,
                source="threshold_fallback",
            )

        if math.isclose(scores[WET_LABEL], scores[DRY_LABEL], rel_tol=1e-9, abs_tol=1e-12):
            return PredictionResult(
                label=self._fallback_label(x),
                confidence=0.5,
                scores=scores,
                total_evidence=total,
                is_fallback=False,
                is_tie=True,
                is_abstention=False,
                source="threshold_fallback",
            )

        pred = WET_LABEL if scores[WET_LABEL] > scores[DRY_LABEL] else DRY_LABEL
        return PredictionResult(
            label=pred,
            confidence=scores[pred] / total,
            scores=scores,
            total_evidence=total,
            is_fallback=False,
            is_tie=False,
            is_abstention=False,
            source="memory",
        )

    def update(self, reading: float, actual_label: str) -> str:
        """Store confirmed observation; evict oldest from majority class when full."""
        if actual_label not in VALID_LABELS:
            raise ValueError(f"Invalid actual_label {actual_label!r}.")
        self._step += 1
        entry = _KNNEntry(reading=float(reading), label=actual_label, step=self._step)

        if len(self._entries) < self.max_nodes:
            self._entries.append(entry)
            return "inserted"

        counts = Counter(e.label for e in self._entries)
        majority_label = max(counts.items(), key=lambda kv: kv[1])[0]
        evict_idx = min(
            (i for i, e in enumerate(self._entries) if e.label == majority_label),
            key=lambda i: self._entries[i].step,
        )
        del self._entries[evict_idx]
        self._entries.append(entry)
        return "evicted_and_inserted"

    def get_memory_size(self) -> int:
        """Return number of stored observations."""
        return len(self._entries)

    def reset_memory(self) -> None:
        """Clear stored observations."""
        self._entries.clear()
        self._step = 0
