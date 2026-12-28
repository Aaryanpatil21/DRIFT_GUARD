"""Web of Memory V1: compact, bounded, node-based adaptive moisture classifier.

Implements a 10-node memory model using Gaussian similarity, strength-weighted
voting, reinforcement, configurable decay, same-label merging, and class-aware
eviction. Contains no graph connections or graph propagation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple


WET_LABEL = "Wet"
DRY_LABEL = "Dry"
UNKNOWN_LABEL = "Unknown"
VALID_LABELS: Tuple[str, ...] = (WET_LABEL, DRY_LABEL)


@dataclass
class MemoryNode:
    """A single stored observation in Web of Memory.

    Attributes:
        reading: Raw capacitive ADC moisture reading.
        label: Confirmed ground-truth label ('Wet' or 'Dry').
        strength: Current voting influence, bounded in [0.0, 1.0].
        observation_count: Total observations represented by this node.
        created_at_step: Sequential update step when this node was created.
    """

    reading: float
    label: str
    strength: float
    observation_count: int = 1
    created_at_step: int = 0

    def __post_init__(self) -> None:
        if self.label not in VALID_LABELS:
            raise ValueError(f"Invalid label {self.label!r}; expected one of {VALID_LABELS}.")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"Strength must be in [0.0, 1.0], got {self.strength}.")
        if self.observation_count < 1:
            raise ValueError(f"observation_count must be >= 1, got {self.observation_count}.")


@dataclass
class WebOfMemoryConfig:
    """Configuration parameters for Web of Memory V1."""

    max_nodes: int = 10
    sigma: float = 200.0
    initial_strength: float = 0.50
    alpha: float = 0.30
    decay_rate: float = 0.02
    decay_scale: float = 1000.0
    decay_mode: str = "distance"
    update_radius: float = 100.0
    merge_gap: float = 150.0
    probation_steps: int = 10
    min_nodes_per_class: int = 2
    min_seed_per_class: int = 2
    min_vote_evidence: float = 0.05
    fallback_threshold: Optional[float] = None
    allow_fallback: bool = True
    tie_break_label: str = DRY_LABEL
    min_strength: float = 1e-6
    enable_reinforcement: bool = True
    enable_decay: bool = True
    enable_graph_propagation: bool = False
    graph_boost_weight: float = 0.25
    graph_edge_bandwidth: Optional[float] = None

    def __post_init__(self) -> None:
        if self.max_nodes < 1 or self.max_nodes > 10:
            raise ValueError(f"max_nodes must be between 1 and 10, got {self.max_nodes}.")
        if self.sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}.")
        if not 0.0 < self.initial_strength <= 1.0:
            raise ValueError(
                f"initial_strength must be in (0.0, 1.0], got {self.initial_strength}."
            )
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {self.alpha}.")
        if self.decay_rate < 0.0:
            raise ValueError(f"decay_rate must be >= 0, got {self.decay_rate}.")
        if self.decay_scale <= 0.0:
            raise ValueError(f"decay_scale must be > 0, got {self.decay_scale}.")
        if self.decay_mode not in ("distance", "uniform"):
            raise ValueError(
                f"decay_mode must be 'distance' or 'uniform', got {self.decay_mode!r}."
            )
        if self.update_radius < 0.0:
            raise ValueError(f"update_radius must be >= 0, got {self.update_radius}.")
        if self.merge_gap < 0.0:
            raise ValueError(f"merge_gap must be >= 0, got {self.merge_gap}.")
        if self.probation_steps < 0:
            raise ValueError(f"probation_steps must be >= 0, got {self.probation_steps}.")
        if self.min_nodes_per_class < 0:
            raise ValueError(
                f"min_nodes_per_class must be >= 0, got {self.min_nodes_per_class}."
            )
        if self.min_seed_per_class < 0:
            raise ValueError(f"min_seed_per_class must be >= 0, got {self.min_seed_per_class}.")
        if self.min_vote_evidence < 0.0:
            raise ValueError(f"min_vote_evidence must be >= 0, got {self.min_vote_evidence}.")
        if self.tie_break_label not in VALID_LABELS:
            raise ValueError(
                f"tie_break_label must be one of {VALID_LABELS}, got {self.tie_break_label!r}."
            )
        if not 0.0 <= self.min_strength < 1.0:
            raise ValueError(f"min_strength must be in [0.0, 1.0), got {self.min_strength}.")
        if self.graph_boost_weight < 0.0:
            raise ValueError(
                f"graph_boost_weight must be >= 0, got {self.graph_boost_weight}."
            )
        if self.graph_edge_bandwidth is not None and self.graph_edge_bandwidth <= 0.0:
            raise ValueError(
                f"graph_edge_bandwidth must be > 0 when set, got {self.graph_edge_bandwidth}."
            )


@dataclass(frozen=True)
class PredictionResult:
    """Output returned by :meth:`WebOfMemory.predict`."""

    label: str
    confidence: float = 0.0
    scores: Dict[str, float] = field(default_factory=dict)
    total_evidence: float = 0.0
    is_fallback: bool = False
    is_tie: bool = False
    is_abstention: bool = False
    source: str = "memory"

    def __str__(self) -> str:
        return self.label


class WebOfMemory:
    """Node-based adaptive moisture classifier with a strict 10-node cap.

    Prediction uses only the raw ADC reading and never accepts VWC or true
    labels. Ground-truth labels are supplied separately to :meth:`update`.
    """

    def __init__(self, config: Optional[WebOfMemoryConfig] = None) -> None:
        self.config: WebOfMemoryConfig = config or WebOfMemoryConfig()
        self.nodes: List[MemoryNode] = []
        self.step: int = 0

    def gaussian_similarity(self, reading_a: float, reading_b: float) -> float:
        """Compute Gaussian (RBF) similarity between two ADC readings in (0, 1]."""
        distance = abs(reading_a - reading_b)
        exponent = -0.5 * (distance / self.config.sigma) ** 2
        return math.exp(exponent)

    def _class_counts(self) -> Dict[str, int]:
        """Count current memory nodes per class."""
        counts: Dict[str, int] = {label: 0 for label in VALID_LABELS}
        for node in self.nodes:
            counts[node.label] += 1
        return counts

    def _fallback_label(self, reading: float) -> str:
        """Determine fallback prediction when memory cannot vote confidently."""
        if self.config.fallback_threshold is not None:
            return WET_LABEL if reading < self.config.fallback_threshold else DRY_LABEL
        return self.config.tie_break_label

    def _graph_support(self, node_index: int) -> float:
        """Compute 1-hop same-label neighborhood support for optional graph propagation."""
        if not self.config.enable_graph_propagation or len(self.nodes) < 2:
            return 0.0
        target = self.nodes[node_index]
        bandwidth = self.config.graph_edge_bandwidth or self.config.sigma
        support = 0.0
        for j, neighbor in enumerate(self.nodes):
            if j == node_index or neighbor.label != target.label:
                continue
            distance = abs(target.reading - neighbor.reading)
            edge_weight = math.exp(-0.5 * (distance / bandwidth) ** 2)
            support += neighbor.strength * edge_weight
        return support / max(1, len(self.nodes) - 1)

    def predict(self, reading: float) -> PredictionResult:
        """Predict class label and confidence for a single raw ADC reading.

        Args:
            reading: Raw capacitive ADC sensor value (no VWC or label allowed).

        Returns:
            PredictionResult containing the predicted label, confidence in [0, 1],
            class vote totals, total vote evidence, and fallback/tie indicators.
        """
        x = float(reading)
        scores: Dict[str, float] = {label: 0.0 for label in VALID_LABELS}

        if not self.nodes:
            if not self.config.allow_fallback:
                return PredictionResult(
                    label=UNKNOWN_LABEL,
                    confidence=0.0,
                    scores=scores,
                    total_evidence=0.0,
                    is_fallback=False,
                    is_tie=False,
                    is_abstention=True,
                    source="abstention",
                )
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

        for idx, node in enumerate(self.nodes):
            similarity = self.gaussian_similarity(x, node.reading)
            effective_strength = node.strength
            if self.config.enable_graph_propagation:
                effective_strength = min(
                    1.0,
                    node.strength + self.config.graph_boost_weight * self._graph_support(idx),
                )
            scores[node.label] += effective_strength * similarity

        total_evidence = sum(scores.values())
        counts = self._class_counts()
        has_enough_seeds = all(
            counts[label] >= self.config.min_seed_per_class for label in VALID_LABELS
        )

        if not has_enough_seeds or total_evidence < self.config.min_vote_evidence:
            if not self.config.allow_fallback:
                return PredictionResult(
                    label=UNKNOWN_LABEL,
                    confidence=0.0,
                    scores=scores,
                    total_evidence=total_evidence,
                    is_fallback=False,
                    is_tie=False,
                    is_abstention=True,
                    source="abstention",
                )
            return PredictionResult(
                label=self._fallback_label(x),
                confidence=0.0,
                scores=scores,
                total_evidence=total_evidence,
                is_fallback=True,
                is_tie=False,
                is_abstention=False,
                source="threshold_fallback",
            )

        wet_score = scores[WET_LABEL]
        dry_score = scores[DRY_LABEL]

        if math.isclose(wet_score, dry_score, rel_tol=1e-9, abs_tol=1e-12):
            if not self.config.allow_fallback:
                return PredictionResult(
                    label=UNKNOWN_LABEL,
                    confidence=0.0,
                    scores=scores,
                    total_evidence=total_evidence,
                    is_fallback=False,
                    is_tie=True,
                    is_abstention=True,
                    source="abstention",
                )
            return PredictionResult(
                label=self._fallback_label(x),
                confidence=0.5,
                scores=scores,
                total_evidence=total_evidence,
                is_fallback=False,
                is_tie=True,
                is_abstention=False,
                source="threshold_fallback",
            )

        predicted_label = WET_LABEL if wet_score > dry_score else DRY_LABEL
        confidence = scores[predicted_label] / total_evidence if total_evidence > 0.0 else 0.0
        return PredictionResult(
            label=predicted_label,
            confidence=confidence,
            scores=scores,
            total_evidence=total_evidence,
            is_fallback=False,
            is_tie=False,
            is_abstention=False,
            source="memory",
        )

    def _reinforce_strength(self, strength: float, similarity: float) -> float:
        """Apply bounded multiplicative reinforcement toward 1.0."""
        if not self.config.enable_reinforcement:
            return strength
        updated = strength + self.config.alpha * similarity * (1.0 - strength)
        return min(1.0, max(self.config.min_strength, updated))

    def _apply_decay(self, reading: float) -> None:
        """Apply configured multiplicative decay across all stored nodes."""
        if not self.config.enable_decay or self.config.decay_rate == 0.0:
            return

        for node in self.nodes:
            if self.config.decay_mode == "distance":
                distance = abs(reading - node.reading)
                factor = math.exp(-self.config.decay_rate * distance / self.config.decay_scale)
            else:
                factor = math.exp(-self.config.decay_rate)
            node.strength = max(self.config.min_strength, node.strength * factor)

    def _reinforce_nearby_same_label(
        self, reading: float, actual_label: str, exclude_index: Optional[int] = None
    ) -> None:
        """Reinforce same-label nodes based on Gaussian similarity to the new reading."""
        for idx, node in enumerate(self.nodes):
            if idx == exclude_index or node.label != actual_label:
                continue
            similarity = self.gaussian_similarity(reading, node.reading)
            node.strength = self._reinforce_strength(node.strength, similarity)

    def _find_closest_same_label_within_radius(
        self, reading: float, actual_label: str
    ) -> Optional[int]:
        """Return index of nearest same-label node within update_radius, if any."""
        best_idx: Optional[int] = None
        best_distance = float("inf")
        for idx, node in enumerate(self.nodes):
            if node.label != actual_label:
                continue
            distance = abs(reading - node.reading)
            if distance <= self.config.update_radius and distance < best_distance:
                best_distance = distance
                best_idx = idx
        return best_idx

    def _merge_weakest_same_label_pair(self) -> bool:
        """Merge the weakest eligible same-label pair within merge_gap.

        Never merges nodes with conflicting labels. Returns True if a merge occurred.
        """
        best_pair: Optional[Tuple[int, int]] = None
        best_combined_strength = float("inf")

        num_nodes = len(self.nodes)
        for i in range(num_nodes):
            node_a = self.nodes[i]
            for j in range(i + 1, num_nodes):
                node_b = self.nodes[j]
                if node_a.label != node_b.label:
                    continue
                if abs(node_a.reading - node_b.reading) > self.config.merge_gap:
                    continue
                combined_strength = node_a.strength + node_b.strength
                if combined_strength < best_combined_strength:
                    best_combined_strength = combined_strength
                    best_pair = (i, j)

        if best_pair is None:
            return False

        idx_a, idx_b = best_pair
        node_a = self.nodes[idx_a]
        node_b = self.nodes[idx_b]

        total_strength = node_a.strength + node_b.strength
        if total_strength > 0.0:
            merged_reading = (
                node_a.strength * node_a.reading + node_b.strength * node_b.reading
            ) / total_strength
        else:
            merged_reading = 0.5 * (node_a.reading + node_b.reading)

        # Noisy-OR keeps merged strength strictly <= 1.0.
        merged_strength = 1.0 - (1.0 - node_a.strength) * (1.0 - node_b.strength)
        merged_strength = min(1.0, max(self.config.min_strength, merged_strength))

        merged_node = MemoryNode(
            reading=merged_reading,
            label=node_a.label,
            strength=merged_strength,
            observation_count=node_a.observation_count + node_b.observation_count,
            created_at_step=min(node_a.created_at_step, node_b.created_at_step),
        )

        # Remove higher index first so idx_a remains valid.
        del self.nodes[idx_b]
        self.nodes[idx_a] = merged_node
        return True

    def _evict_weakest_eligible_node(self) -> None:
        """Evict one node using class-minimum and probation protection."""
        counts = self._class_counts()

        def is_on_probation(node: MemoryNode) -> bool:
            return (self.step - node.created_at_step) < self.config.probation_steps

        # Tier 1: respect both probation and min_nodes_per_class.
        candidates = [
            idx
            for idx, node in enumerate(self.nodes)
            if not is_on_probation(node)
            and counts[node.label] > self.config.min_nodes_per_class
        ]

        # Tier 2: relax probation, still protect class minimums.
        if not candidates:
            candidates = [
                idx
                for idx, node in enumerate(self.nodes)
                if counts[node.label] > self.config.min_nodes_per_class
            ]

        # Tier 3: last resort if all classes are at/below minimum; evict from largest class.
        if not candidates:
            max_count = max(counts.values())
            candidates = [
                idx for idx, node in enumerate(self.nodes) if counts[node.label] == max_count
            ]

        evict_idx = min(candidates, key=lambda idx: (self.nodes[idx].strength, self.nodes[idx].created_at_step))
        del self.nodes[evict_idx]

    def update(self, reading: float, actual_label: str) -> str:
        """Update memory with a single confirmed observation after prediction.

        Enforces the 4-rule priority ladder to respect max_nodes:
        1. Update closest same-label node within update_radius.
        2. Insert new node if a free slot is available.
        3. Merge weakest eligible same-label pair within merge_gap.
        4. Evict weakest eligible node with class-aware and probation protection.

        Args:
            reading: Raw capacitive ADC sensor reading.
            actual_label: Confirmed ground-truth label ('Wet' or 'Dry').

        Returns:
            Action taken: 'updated', 'inserted', 'merged_and_inserted', or
            'evicted_and_inserted'.
        """
        if actual_label not in VALID_LABELS:
            raise ValueError(
                f"Invalid actual_label {actual_label!r}; expected one of {VALID_LABELS}."
            )

        x = float(reading)
        self.step += 1

        # Decay existing nodes before reinforcing/updating from the new observation.
        self._apply_decay(x)

        match_idx = self._find_closest_same_label_within_radius(x, actual_label)
        if match_idx is not None:
            node = self.nodes[match_idx]
            similarity = self.gaussian_similarity(x, node.reading)
            w_new = self.config.initial_strength
            node.reading = (node.strength * node.reading + w_new * x) / (node.strength + w_new)
            node.strength = self._reinforce_strength(node.strength, similarity)
            node.observation_count += 1
            self._reinforce_nearby_same_label(x, actual_label, exclude_index=match_idx)
            return "updated"

        self._reinforce_nearby_same_label(x, actual_label, exclude_index=None)

        new_node = MemoryNode(
            reading=x,
            label=actual_label,
            strength=self.config.initial_strength,
            observation_count=1,
            created_at_step=self.step,
        )

        if len(self.nodes) < self.config.max_nodes:
            self.nodes.append(new_node)
            return "inserted"

        if self._merge_weakest_same_label_pair():
            self.nodes.append(new_node)
            return "merged_and_inserted"

        self._evict_weakest_eligible_node()
        self.nodes.append(new_node)
        return "evicted_and_inserted"

    def to_dict(self) -> Dict[str, object]:
        """Serialize model state and configuration to a JSON-compatible dictionary."""
        return {
            "version": "1.0",
            "step": self.step,
            "config": asdict(self.config),
            "nodes": [asdict(node) for node in self.nodes],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "WebOfMemory":
        """Reconstruct a WebOfMemory instance from a serialized dictionary."""
        config_data = payload.get("config", {})
        if not isinstance(config_data, dict):
            raise ValueError("Serialized model 'config' must be a dict.")
        config = WebOfMemoryConfig(**config_data)
        model = cls(config=config)
        model.step = int(payload.get("step", 0))

        nodes_data = payload.get("nodes", [])
        if not isinstance(nodes_data, list):
            raise ValueError("Serialized model 'nodes' must be a list.")
        if len(nodes_data) > config.max_nodes:
            raise ValueError(
                f"Serialized model contains {len(nodes_data)} nodes, exceeding max_nodes={config.max_nodes}."
            )
        model.nodes = [MemoryNode(**node_dict) for node_dict in nodes_data]
        return model

    def save(self, path: str | Path) -> Path:
        """Save model state and configuration to a JSON file."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path

    def save_model(self, path: str | Path) -> Path:
        """Alias for :meth:`save`."""
        return self.save(path)

    @classmethod
    def load(cls, path: str | Path) -> "WebOfMemory":
        """Load a saved WebOfMemory model from a JSON file."""
        input_path = Path(path)
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    @classmethod
    def load_model(cls, path: str | Path) -> "WebOfMemory":
        """Alias for :meth:`load`."""
        return cls.load(path)

    def fit_initial(self, readings: List[float], labels: List[str]) -> int:
        """Sequentially populate memory from historical labeled observations."""
        if len(readings) != len(labels):
            raise ValueError(
                f"Length mismatch: len(readings)={len(readings)}, len(labels)={len(labels)}."
            )
        for reading, label in zip(readings, labels):
            self.update(reading, label)
        return len(self.nodes)

    def get_memory(self) -> List[MemoryNode]:
        """Return a shallow copy of current memory nodes."""
        return [
            MemoryNode(
                reading=n.reading,
                label=n.label,
                strength=n.strength,
                observation_count=n.observation_count,
                created_at_step=n.created_at_step,
            )
            for n in self.nodes
        ]

    def get_memory_size(self) -> int:
        """Return current number of stored memory nodes."""
        return len(self.nodes)

    def reset_memory(self) -> None:
        """Clear all memory nodes and reset step counter."""
        self.nodes.clear()
        self.step = 0
