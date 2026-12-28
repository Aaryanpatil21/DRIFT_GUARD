"""Sequential training script for Web of Memory V1.

Loads the initial chronological 60% training partition via
``data_preparation.prepare_dataset``, trains ``WebOfMemory`` sequentially
(predicting from raw ADC only, then revealing the confirmed label to update),
enforces the strict 10-node cap, and saves the trained model and configuration.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from data_preparation import (
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    Sample,
    VWC_THRESHOLD_PCT,
    prepare_dataset,
)
from web_of_memory import WebOfMemory, WebOfMemoryConfig


DEFAULT_MODEL_PATH: Path = Path("artifacts/web_of_memory_v1.json")
DEFAULT_CONFIG_PATH: Path = Path("artifacts/web_of_memory_v1_config.json")


def train_sequential(
    train_samples: Sequence[Sample],
    config: Optional[WebOfMemoryConfig] = None,
) -> WebOfMemory:
    """Train a WebOfMemory model sequentially on historical observations.

    For each sample in chronological order:
    1. Call ``model.predict(sample.reading)`` without revealing VWC or label.
    2. Reveal ``sample.label`` only afterward via ``model.update(...)``.
    3. Verify that memory never exceeds ``config.max_nodes`` (strictly <= 10).
    """
    if not train_samples:
        raise ValueError("train_samples must not be empty.")

    model = WebOfMemory(config=config)
    for sample in train_samples:
        # Prediction sees strictly the raw ADC reading.
        _ = model.predict(sample.reading)
        # Confirmed label is revealed only after prediction.
        model.update(sample.reading, sample.label)

        if len(model.nodes) > model.config.max_nodes:
            raise RuntimeError(
                f"Node cap violated: {len(model.nodes)} > {model.config.max_nodes}."
            )

    return model


def save_model_and_config(
    model: WebOfMemory,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: Optional[str | Path] = None,
    vwc_threshold_pct: float = VWC_THRESHOLD_PCT,
    train_sample_count: Optional[int] = None,
) -> Dict[str, Path]:
    """Persist the trained model state and its configuration metadata to JSON."""
    saved_model_path = model.save(model_path)

    cfg_path = Path(config_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: Dict[str, object] = {
        "model_version": "1.0",
        "model_path": str(saved_model_path),
        "dataset_path": str(dataset_path) if dataset_path is not None else None,
        "vwc_threshold_pct": vwc_threshold_pct,
        "train_sample_count": train_sample_count,
        "split_ratios": {
            "train": DEFAULT_TRAIN_RATIO,
            "validation": DEFAULT_VAL_RATIO,
            "test": DEFAULT_TEST_RATIO,
        },
        "final_step": model.step,
        "final_node_count": len(model.nodes),
        "config": asdict(model.config),
    }
    cfg_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {"model_path": saved_model_path, "config_path": cfg_path}


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Web of Memory V1 training."""
    parser = argparse.ArgumentParser(
        description="Sequentially train Web of Memory V1 on the chronological 60% training split."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the EcoIrrigate CSV file or ZIP archive containing it.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Output path for the saved model JSON (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--config-out",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Output path for the saved configuration JSON (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--vwc-threshold",
        type=float,
        default=VWC_THRESHOLD_PCT,
        help=f"Fixed VWC threshold in percent for Wet/Dry labeling (default: {VWC_THRESHOLD_PCT}).",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=10,
        help="Maximum allowed memory nodes (strictly <= 10).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=200.0,
        help="Gaussian similarity bandwidth parameter (default: 200.0).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.30,
        help="Reinforcement rate in [0.0, 1.0] (default: 0.30).",
    )
    parser.add_argument(
        "--decay-rate",
        type=float,
        default=0.02,
        help="Multiplicative decay rate (default: 0.02).",
    )
    parser.add_argument(
        "--decay-scale",
        type=float,
        default=1000.0,
        help="Distance scale for distance-based decay (default: 1000.0).",
    )
    parser.add_argument(
        "--decay-mode",
        choices=("distance", "uniform"),
        default="distance",
        help="Decay mode applied on each update (default: distance).",
    )
    parser.add_argument(
        "--update-radius",
        type=float,
        default=100.0,
        help="Max ADC distance for in-place same-label node update (default: 100.0).",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=150.0,
        help="Max ADC gap for same-label node merging (default: 150.0).",
    )
    parser.add_argument(
        "--fallback-threshold",
        type=float,
        default=None,
        help="Optional fixed ADC fallback cutoff for cold-start/low-evidence states.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """Entry point for training and saving Web of Memory V1."""
    args = build_arg_parser().parse_args(argv)

    splits = prepare_dataset(
        dataset_path=args.dataset,
        vwc_threshold_pct=args.vwc_threshold,
        train_ratio=DEFAULT_TRAIN_RATIO,
        val_ratio=DEFAULT_VAL_RATIO,
        test_ratio=DEFAULT_TEST_RATIO,
    )

    config = WebOfMemoryConfig(
        max_nodes=args.max_nodes,
        sigma=args.sigma,
        alpha=args.alpha,
        decay_rate=args.decay_rate,
        decay_scale=args.decay_scale,
        decay_mode=args.decay_mode,
        update_radius=args.update_radius,
        merge_gap=args.merge_gap,
        fallback_threshold=args.fallback_threshold,
    )

    model = train_sequential(train_samples=splits.train, config=config)

    save_model_and_config(
        model=model,
        model_path=args.model_out,
        config_path=args.config_out,
        dataset_path=args.dataset,
        vwc_threshold_pct=args.vwc_threshold,
        train_sample_count=len(splits.train),
    )


if __name__ == "__main__":
    main()
