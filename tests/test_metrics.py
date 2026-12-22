"""Regression checks for metric comparability, units, and undefined relative errors."""

import json
import unittest
from pathlib import Path

import numpy as np

from dpa4c_ascend.metrics import (
    ARTIFACTS,
    INPUT_DIGEST,
    LOGICAL_FLOPS,
    PEAK_TFLOPS,
    errors,
    performance,
)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.work = dict(
            model_format="pt",
            model_hash=ARTIFACTS["pt"],
            precision="fp32",
            device_name="Ascend910_9382",
            frames=6144,
            edges=4_735_208,
            input_hash=INPUT_DIGEST,
        )

    def test_different_graphs_use_different_ledgers(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "operations.json"
        ledger = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(ledger["input_sha256"], INPUT_DIGEST)
        for kind, logical in LOGICAL_FLOPS.items():
            values = ledger[kind]
            self.assertEqual(sum(values["arithmetic"].values()), values["flops"])
            self.assertEqual(values["flops"] + ledger["chunks"] - 1, logical)
            self.assertEqual(values["logical_flops"], logical)
            for precision, peak in PEAK_TFLOPS.items():
                info = self.work | dict(
                    model_format=kind, model_hash=ARTIFACTS[kind], precision=precision
                )
                r = performance([40.0, 60.0], **info)
                self.assertAlmostEqual(r["mfu_pct"], 100 * logical / (50.0e-3 * peak * 1.0e12))
                self.assertAlmostEqual(r["atoms_per_s"], 6144 * 32 / 0.05)

    def test_unknown_configuration_does_not_emit_mfu(self):
        for key, value in (
            ("frames", 512),
            ("edges", 1),
            ("input_hash", "other"),
            ("device_name", "other"),
            ("fallback_frames", 3),
            ("model_hash", "wrong"),
        ):
            with self.subTest(key=key):
                r = performance([32.0], **(self.work | {key: value}))
                self.assertIsNone(r["mfu_pct"])
                self.assertTrue(r["unmatched"])
                self.assertEqual(r["mean_ms"], 32.0)

    def test_timing_input(self):
        for times in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                performance(times, **self.work)

    def test_errors_use_global_l2_and_per_atom_energy(self):
        ref = dict(
            energy=np.array([32.0, 64.0]), force=np.ones((2, 32, 3)), virial=np.zeros((2, 3, 3))
        )
        pred = dict(
            energy=np.array([32.0, 96.0]), force=ref["force"] * 1.1, virial=ref["virial"].copy()
        )
        q = errors(pred, ref)
        self.assertAlmostEqual(q["energy"]["rmse"], np.sqrt(0.5))
        self.assertAlmostEqual(q["energy"]["relative_l2_pct"], 100 / np.sqrt(5))
        self.assertFalse(q["energy"]["passed"])
        self.assertAlmostEqual(q["force"]["rmse"], 0.1)
        self.assertAlmostEqual(q["force"]["relative_l2_pct"], 10.0)
        self.assertIsNone(q["virial"]["relative_l2_pct"])
        self.assertTrue(q["virial"]["passed"])
        with self.assertRaises(FloatingPointError):
            errors(pred | dict(energy=np.array([0.0, np.inf])), ref)
        with self.assertRaises(ValueError):
            errors(pred | dict(energy=pred["energy"].reshape(-1, 1)), ref)


if __name__ == "__main__":
    unittest.main()
