"""Automated unit and invariant tests for Web of Memory pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from baselines import FixedThresholdClassifier, OnlineBoundedKNN
from data_preparation import Sample, chronological_split, label_from_vwc
from drift import apply_drift_scenario
from metrics import compute_classification_metrics, recovery_time_after_drift, rolling_accuracy
from web_of_memory import WebOfMemory, WebOfMemoryConfig


class TestWebOfMemory(unittest.TestCase):
    def test_empty_memory_and_confidence(self) -> None:
        model = WebOfMemory(WebOfMemoryConfig(fallback_threshold=760.0))
        res = model.predict(720.0)
        self.assertEqual(res.label, "Wet")
        self.assertTrue(res.is_fallback)
        self.assertEqual(res.confidence, 0.0)

    def test_strict_10_node_cap_and_no_conflicting_merge(self) -> None:
        cfg = WebOfMemoryConfig(max_nodes=10, sigma=20.0, update_radius=2.0, merge_gap=15.0)
        model = WebOfMemory(cfg)
        for i in range(40):
            reading = 700.0 + (i * 7) % 120
            label = "Wet" if i % 2 == 0 else "Dry"
            model.update(reading, label)
            self.assertLessEqual(model.get_memory_size(), 10)
            for node in model.get_memory():
                self.assertGreaterEqual(node.strength, 0.0)
                self.assertLessEqual(node.strength, 1.0)
                self.assertIn(node.label, ("Wet", "Dry"))

    def test_tie_handling(self) -> None:
        cfg = WebOfMemoryConfig(
            min_seed_per_class=1,
            min_vote_evidence=0.01,
            decay_rate=0.0,
            tie_break_label="Dry",
        )
        model = WebOfMemory(cfg)
        model.update(700.0, "Wet")
        model.update(800.0, "Dry")
        res = model.predict(750.0)
        self.assertTrue(res.is_tie)
        self.assertEqual(res.confidence, 0.5)

    def test_save_and_load_roundtrip(self) -> None:
        model = WebOfMemory(WebOfMemoryConfig(sigma=30.0, enable_graph_propagation=False))
        model.fit_initial([700.0, 710.0, 780.0, 790.0], ["Wet", "Wet", "Dry", "Dry"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save_model(path)
            loaded = WebOfMemory.load_model(path)
            self.assertEqual(loaded.get_memory_size(), model.get_memory_size())
            self.assertEqual(loaded.predict(705.0).label, model.predict(705.0).label)

    def test_ablation_toggles(self) -> None:
        m_no_reinforce = WebOfMemory(WebOfMemoryConfig(enable_reinforcement=False, enable_decay=False))
        m_no_reinforce.update(700.0, "Wet")
        s0 = m_no_reinforce.get_memory()[0].strength
        m_no_reinforce.update(705.0, "Wet")
        self.assertAlmostEqual(m_no_reinforce.get_memory()[0].strength, s0, places=6)

        m_graph = WebOfMemory(
            WebOfMemoryConfig(enable_graph_propagation=True, min_seed_per_class=1, sigma=30.0)
        )
        m_graph.fit_initial([700.0, 705.0, 780.0], ["Wet", "Wet", "Dry"])
        self.assertEqual(m_graph.predict(702.0).label, "Wet")


class TestDataAndDrift(unittest.TestCase):
    def test_fixed_vwc_threshold(self) -> None:
        self.assertEqual(label_from_vwc(11.40), "Wet")
        self.assertEqual(label_from_vwc(11.3999), "Dry")

    def test_chronological_split_no_leakage(self) -> None:
        base = datetime(2025, 1, 1)
        samples = [
            Sample(timestamp=base + timedelta(minutes=15 * i), reading=700.0 + i, label="Wet" if i % 2 == 0 else "Dry")
            for i in range(20)
        ]
        splits = chronological_split(samples, 0.6, 0.2, 0.2)
        self.assertEqual(len(splits.train), 12)
        self.assertEqual(len(splits.validation), 4)
        self.assertEqual(len(splits.test), 4)
        self.assertLessEqual(splits.train[-1].timestamp, splits.validation[0].timestamp)
        self.assertLessEqual(splits.validation[-1].timestamp, splits.test[0].timestamp)

    def test_drift_preserves_labels_and_timestamps(self) -> None:
        base = datetime(2025, 1, 1)
        samples = [
            Sample(timestamp=base + timedelta(minutes=i), reading=730.0, label="Wet" if i % 2 == 0 else "Dry")
            for i in range(20)
        ]
        sc = apply_drift_scenario(samples, "abrupt_shift")
        self.assertTrue(sc.is_simulated)
        self.assertEqual([s.label for s in sc.samples], [s.label for s in samples])
        self.assertEqual([s.timestamp for s in sc.samples], [s.timestamp for s in samples])
        self.assertGreater(sc.samples[-1].reading, samples[-1].reading)


class TestBaselinesAndMetrics(unittest.TestCase):
    def test_baselines_node_cap(self) -> None:
        ft = FixedThresholdClassifier(threshold=760.0)
        self.assertEqual(ft.predict(700.0).label, "Wet")
        self.assertEqual(ft.predict(800.0).label, "Dry")
        self.assertEqual(ft.get_memory_size(), 1)

        knn = OnlineBoundedKNN(max_nodes=10, k=3, sigma=25.0)
        for i in range(25):
            knn.update(700.0 + i, "Wet" if i % 2 == 0 else "Dry")
            self.assertLessEqual(knn.get_memory_size(), 10)

    def test_metrics_and_recovery(self) -> None:
        y_true = ["Wet", "Wet", "Dry", "Dry"]
        y_pred = ["Wet", "Dry", "Dry", "Dry"]
        m = compute_classification_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["balanced_accuracy"], 0.75)
        flags = [1, 1, 0, 0, 1, 1, 1, 1, 1]
        self.assertEqual(len(rolling_accuracy(flags, window=3)), len(flags))
        self.assertEqual(recovery_time_after_drift(flags, drift_start_idx=2, window=3, target_accuracy=0.80), 5)


if __name__ == "__main__":
    unittest.main()
