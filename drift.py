"""Controlled simulated sensor-drift scenarios.

All transformations modify ONLY raw ADC readings (``Sample.reading``), preserve
original timestamps and ground-truth labels, and never use future label info.
Simulated drift outputs are explicitly tagged as simulated (``is_simulated=True``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from data_preparation import Sample


@dataclass(frozen=True)
class DriftScenario:
    """Description and transformed sample stream for a drift experiment."""

    name: str
    description: str
    is_simulated: bool
    drift_start_idx: Optional[int]
    samples: List[Sample]
    parameters: Dict[str, object]


def apply_drift_scenario(samples: Sequence[Sample], scenario: str) -> DriftScenario:
    """Create a named drift stream from unmodified chronological samples."""
    n = len(samples)
    if n == 0:
        raise ValueError("samples must not be empty.")

    if scenario == "original":
        return DriftScenario(
            name="original",
            description="Unmodified EcoIrrigate chronological observations (no simulated drift).",
            is_simulated=False,
            drift_start_idx=None,
            samples=list(samples),
            parameters={},
        )

    if scenario == "abrupt_shift":
        start_idx = int(0.25 * n)
        shift = 45.0
        transformed: List[Sample] = []
        for idx, s in enumerate(samples):
            delta = shift if idx >= start_idx else 0.0
            transformed.append(
                Sample(
                    timestamp=s.timestamp,
                    reading=s.reading + delta,
                    label=s.label,
                    sample_id=s.sample_id,
                    sequence_order=s.sequence_order,
                    farm_id=s.farm_id,
                )
            )
        return DriftScenario(
            name="abrupt_shift",
            description=f"Controlled simulated abrupt ADC offset (+{shift} counts) from index {start_idx}.",
            is_simulated=True,
            drift_start_idx=start_idx,
            samples=transformed,
            parameters={"shift_adc": shift, "start_frac": 0.25, "start_idx": start_idx},
        )

    if scenario == "gradual_linear":
        start_idx = int(0.20 * n)
        end_idx = max(start_idx + 1, int(0.70 * n))
        max_shift = 60.0
        transformed = []
        for idx, s in enumerate(samples):
            if idx < start_idx:
                delta = 0.0
            elif idx >= end_idx:
                delta = max_shift
            else:
                frac = (idx - start_idx) / (end_idx - start_idx)
                delta = max_shift * frac
            transformed.append(
                Sample(
                    timestamp=s.timestamp,
                    reading=s.reading + delta,
                    label=s.label,
                    sample_id=s.sample_id,
                    sequence_order=s.sequence_order,
                    farm_id=s.farm_id,
                )
            )
        return DriftScenario(
            name="gradual_linear",
            description=(
                f"Controlled simulated linear ADC ramp (0 -> +{max_shift} counts) "
                f"from index {start_idx} to {end_idx}."
            ),
            is_simulated=True,
            drift_start_idx=start_idx,
            samples=transformed,
            parameters={
                "max_shift_adc": max_shift,
                "start_frac": 0.20,
                "end_frac": 0.70,
                "start_idx": start_idx,
                "end_idx": end_idx,
            },
        )

    if scenario == "multistage":
        stage1_idx = int(0.25 * n)
        stage2_idx = int(0.65 * n)
        shift1 = 45.0
        shift2 = -25.0
        transformed = []
        for idx, s in enumerate(samples):
            if idx < stage1_idx:
                delta = 0.0
            elif idx < stage2_idx:
                delta = shift1
            else:
                delta = shift2
            transformed.append(
                Sample(
                    timestamp=s.timestamp,
                    reading=s.reading + delta,
                    label=s.label,
                    sample_id=s.sample_id,
                    sequence_order=s.sequence_order,
                    farm_id=s.farm_id,
                )
            )
        return DriftScenario(
            name="multistage",
            description=(
                f"Controlled simulated two-stage shift (+{shift1} at index {stage1_idx}, "
                f"{shift2} at index {stage2_idx})."
            ),
            is_simulated=True,
            drift_start_idx=stage1_idx,
            samples=transformed,
            parameters={
                "shift1_adc": shift1,
                "stage1_idx": stage1_idx,
                "shift2_adc": shift2,
                "stage2_idx": stage2_idx,
            },
        )

    raise ValueError(
        f"Unknown drift scenario {scenario!r}; expected one of "
        "('original', 'abrupt_shift', 'gradual_linear', 'multistage')."
    )
