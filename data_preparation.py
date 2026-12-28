"""Data preparation utilities for Web of Memory V1 (EcoIrrigate dataset).

Loads the EcoIrrigate CSV (directly or from a .zip archive), isolates
``Raw_Capacitive_ADC`` as the sole model input, derives binary moisture labels
from the fixed 11.40% VWC threshold, orders records chronologically by
``Timestamp``, and creates leakage-free 60/20/20 train/validation/test splits.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from io import TextIOWrapper
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import zipfile


VWC_THRESHOLD_PCT: float = 11.40
WET_LABEL: str = "Wet"
DRY_LABEL: str = "Dry"

DEFAULT_TRAIN_RATIO: float = 0.60
DEFAULT_VAL_RATIO: float = 0.20
DEFAULT_TEST_RATIO: float = 0.20

ADC_COLUMN_CANDIDATES: Tuple[str, ...] = ("Raw_Capacitive_ADC", "reading")
TIMESTAMP_COLUMN_CANDIDATES: Tuple[str, ...] = ("Timestamp", "timestamp")
VWC_COLUMN_CANDIDATES: Tuple[str, ...] = (
    "Volumetric_Moisture_Pct",
    "reference_vwc_pct",
    "VWC",
    "VWC_Pct",
    "VWC_pct",
    "Soil_Moisture_VWC",
    "vwc",
)
SEQUENCE_COLUMN_CANDIDATES: Tuple[str, ...] = ("sequence_order",)
SAMPLE_ID_COLUMN_CANDIDATES: Tuple[str, ...] = ("sample_id", "Sample_ID")
FARM_ID_COLUMN_CANDIDATES: Tuple[str, ...] = ("Farm_ID", "farm_id", "sensor_id")


@dataclass(frozen=True)
class Sample:
    """A single chronologically ordered observation.

    Callers must pass only ``reading`` to ``WebOfMemory.predict`` and reveal
    ``label`` exclusively to ``WebOfMemory.update`` after prediction.
    """

    timestamp: datetime
    reading: float
    label: str
    sample_id: Optional[str] = None
    sequence_order: Optional[int] = None
    farm_id: Optional[str] = None


@dataclass(frozen=True)
class DatasetSplits:
    """Chronological 60/20/20 dataset partitions."""

    train: List[Sample]
    validation: List[Sample]
    test: List[Sample]


def label_from_vwc(vwc_pct: float, threshold_pct: float = VWC_THRESHOLD_PCT) -> str:
    """Assign binary moisture label using a fixed VWC threshold.

    Rules:
        Wet: ``vwc_pct >= threshold_pct`` (default 11.40%)
        Dry: ``vwc_pct < threshold_pct``
    """
    return WET_LABEL if vwc_pct >= threshold_pct else DRY_LABEL


def _resolve_column(
    fieldnames: Sequence[str],
    candidates: Sequence[str],
    description: str,
) -> str:
    """Find the first matching column name (exact or case-insensitive)."""
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate

    lowered_map: Dict[str, str] = {name.strip().lower(): name for name in fieldnames}
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lowered_map:
            return lowered_map[key]

    raise ValueError(
        f"Could not find {description} column. Tried {list(candidates)}; "
        f"available columns: {list(fieldnames)}."
    )


def _find_optional_column(
    fieldnames: Sequence[str],
    candidates: Sequence[str],
) -> Optional[str]:
    """Return the first matching optional column name, or None if absent."""
    lowered_map: Dict[str, str] = {name.strip().lower(): name for name in fieldnames}
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
        key = candidate.strip().lower()
        if key in lowered_map:
            return lowered_map[key]
    return None


def _parse_timestamp(value: str) -> datetime:
    """Parse common ISO and slash-delimited timestamp strings."""
    cleaned = value.strip()
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        pass

    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
    ):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue

    raise ValueError(f"Unsupported timestamp format: {value!r}.")


def _read_header_and_rows(dataset_path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    """Read CSV fieldnames and all rows from a .csv or .zip dataset path."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    if dataset_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(dataset_path, "r") as archive:
            csv_members = [
                name for name in archive.namelist() if name.lower().endswith(".csv")
            ]
            if not csv_members:
                raise ValueError(f"No CSV file found inside archive: {dataset_path}")
            with archive.open(csv_members[0], "r") as raw_file:
                text_stream = TextIOWrapper(raw_file, encoding="utf-8-sig", newline="")
                reader = csv.DictReader(text_stream)
                if not reader.fieldnames:
                    raise ValueError(f"CSV file has no header row: {csv_members[0]}")
                return list(reader.fieldnames), list(reader)

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as text_stream:
        reader = csv.DictReader(text_stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {dataset_path}")
        return list(reader.fieldnames), list(reader)


def load_ecoirrigate_samples(
    dataset_path: str | Path,
    vwc_threshold_pct: float = VWC_THRESHOLD_PCT,
    adc_column: Optional[str] = None,
    timestamp_column: Optional[str] = None,
    vwc_column: Optional[str] = None,
) -> List[Sample]:
    """Load, label, and chronologically sort observations from the EcoIrrigate CSV.

    Only ``Raw_Capacitive_ADC`` (or ``reading`` in the prepared dataset schema)
    is retained as model input. Labels are always computed from the fixed VWC
    threshold (``Wet >= 11.40%``, ``Dry < 11.40%``) and VWC itself is discarded
    after label generation so it cannot leak into prediction.

    Rows missing timestamp, ADC reading, or VWC value are skipped.
    """
    path = Path(dataset_path)
    fieldnames, rows = _read_header_and_rows(path)

    resolved_adc = (
        adc_column
        if adc_column is not None
        else _resolve_column(fieldnames, ADC_COLUMN_CANDIDATES, "ADC input")
    )
    resolved_ts = (
        timestamp_column
        if timestamp_column is not None
        else _resolve_column(fieldnames, TIMESTAMP_COLUMN_CANDIDATES, "Timestamp")
    )
    resolved_vwc = (
        vwc_column
        if vwc_column is not None
        else _resolve_column(fieldnames, VWC_COLUMN_CANDIDATES, "VWC")
    )
    resolved_seq = _find_optional_column(fieldnames, SEQUENCE_COLUMN_CANDIDATES)
    resolved_id = _find_optional_column(fieldnames, SAMPLE_ID_COLUMN_CANDIDATES)
    resolved_farm = _find_optional_column(fieldnames, FARM_ID_COLUMN_CANDIDATES)

    indexed_samples: List[Tuple[datetime, int, int, Sample]] = []
    for row_idx, row in enumerate(rows):
        raw_ts = (row.get(resolved_ts) or "").strip()
        raw_adc = (row.get(resolved_adc) or "").strip()
        raw_vwc = (row.get(resolved_vwc) or "").strip()
        if not raw_ts or not raw_adc or not raw_vwc:
            continue

        timestamp = _parse_timestamp(raw_ts)
        reading = float(raw_adc)
        vwc_pct = float(raw_vwc)
        label = label_from_vwc(vwc_pct, threshold_pct=vwc_threshold_pct)

        seq_order: Optional[int] = None
        if resolved_seq is not None:
            raw_seq = (row.get(resolved_seq) or "").strip()
            if raw_seq:
                seq_order = int(raw_seq)

        sample_id: Optional[str] = None
        if resolved_id is not None:
            raw_id = (row.get(resolved_id) or "").strip()
            sample_id = raw_id or None

        farm_id: Optional[str] = None
        if resolved_farm is not None:
            raw_farm = (row.get(resolved_farm) or "").strip()
            farm_id = raw_farm or None

        sample = Sample(
            timestamp=timestamp,
            reading=reading,
            label=label,
            sample_id=sample_id,
            sequence_order=seq_order,
            farm_id=farm_id,
        )
        sort_seq = seq_order if seq_order is not None else row_idx
        indexed_samples.append((timestamp, sort_seq, row_idx, sample))

    if not indexed_samples:
        raise ValueError(f"No valid observations loaded from {path}.")

    # Strict chronological ordering with deterministic tie-breaking.
    indexed_samples.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in indexed_samples]


def _validate_no_temporal_leakage(
    train: Sequence[Sample],
    validation: Sequence[Sample],
    test: Sequence[Sample],
) -> None:
    """Verify chronological non-overlap across dataset partitions."""
    if not train or not validation or not test:
        raise ValueError(
            "All partitions (train, validation, test) must be non-empty; "
            f"got sizes train={len(train)}, validation={len(validation)}, test={len(test)}."
        )

    if train[-1].timestamp > validation[0].timestamp:
        raise ValueError(
            "Temporal leakage detected between train and validation partitions: "
            f"{train[-1].timestamp} > {validation[0].timestamp}."
        )
    if validation[-1].timestamp > test[0].timestamp:
        raise ValueError(
            "Temporal leakage detected between validation and test partitions: "
            f"{validation[-1].timestamp} > {test[0].timestamp}."
        )


def chronological_split(
    samples: Sequence[Sample],
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> DatasetSplits:
    """Split chronologically ordered samples into 60/20/20 train/val/test partitions."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(
            f"Split ratios must sum to 1.0; got {train_ratio} + {val_ratio} + {test_ratio} = {ratio_sum}."
        )
    if train_ratio <= 0.0 or val_ratio <= 0.0 or test_ratio <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")

    total = len(samples)
    if total < 3:
        raise ValueError(f"Need at least 3 samples to split into 3 partitions, got {total}.")

    # Defensive chronological verification without altering caller order.
    for idx in range(1, total):
        if samples[idx].timestamp < samples[idx - 1].timestamp:
            raise ValueError(
                "Samples must be sorted chronologically before splitting; "
                f"found {samples[idx - 1].timestamp} followed by {samples[idx].timestamp}."
            )

    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train = list(samples[:train_end])
    validation = list(samples[train_end:val_end])
    test = list(samples[val_end:])

    _validate_no_temporal_leakage(train, validation, test)
    return DatasetSplits(train=train, validation=validation, test=test)


def prepare_dataset(
    dataset_path: str | Path,
    vwc_threshold_pct: float = VWC_THRESHOLD_PCT,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> DatasetSplits:
    """Load the EcoIrrigate CSV and return leakage-free chronological 60/20/20 splits."""
    samples = load_ecoirrigate_samples(
        dataset_path=dataset_path,
        vwc_threshold_pct=vwc_threshold_pct,
    )
    return chronological_split(
        samples=samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )


def export_processed_csv(samples: Sequence[Sample], output_path: str | Path) -> Path:
    """Write chronologically ordered samples (excluding VWC) to a CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "sequence_order", "timestamp", "reading", "label"])
        for s in samples:
            writer.writerow(
                [
                    s.sample_id or "",
                    s.sequence_order if s.sequence_order is not None else "",
                    s.timestamp.isoformat(sep=" "),
                    s.reading,
                    s.label,
                ]
            )
    return path
