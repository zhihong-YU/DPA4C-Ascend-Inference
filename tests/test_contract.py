"""CPU-only contract checks. No model weights or Ascend runtime are required."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dpa4c_ascend.cli import parser
from dpa4c_ascend.route import FORMAT, PRECISION, STEPS, WARMUP
from dpa4c_ascend.data import digest, fixture, inputs, write_arrays
from dpa4c_ascend.engine import capacity_for
from dpa4c_ascend.weights import cubic_table, nearest


class InputTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((3, 32, 3), dtype=np.float64)
        self.z = np.arange(32, dtype=np.int32) % 2
        self.elements = ("O", "H")

    def test_broadcast_and_reverse_views(self):
        xx, tt = inputs(
            {"coord": self.x[::-1], "atype": self.z[::-1], "charge_spin": [0, 1]}, self.elements
        )
        self.assertEqual(xx.dtype, np.float32)
        self.assertTrue(xx.flags.c_contiguous and tt.flags.c_contiguous)
        self.assertTrue(xx.flags.writeable and tt.flags.writeable)
        self.assertEqual(tt.shape, (3, 32))
        self.assertEqual(tt.dtype, np.int64)
        np.testing.assert_array_equal(tt[1], self.z[::-1])

    def test_charge_spin(self):
        for bad in ([0, 2], [1, 1], [[0, 1]], [[0, 1], [0, 1], [1, 1]]):
            with self.subTest(state=bad), self.assertRaises(ValueError):
                inputs(dict(coord=self.x, atype=self.z, charge_spin=bad), self.elements)

    def test_invalid_geometry_and_ambiguous_features(self):
        for item in (
            {"coord": self.x[:0]},
            {"coord": self.x[:, :31]},
            {"coord": self.x.astype(int)},
            {"coord": self.x + np.nan},
            {"coord": self.x + 1.0e20},
            {"Z": self.z},
            {"box": None},
            {"pbc": False},
            {"atype": self.z - 1},
            {"atype": self.z + 1},
            {"atype": self.z * 1.0},
            {"atype": self.z[None]},
        ):
            with self.subTest(keys=list(item)), self.assertRaises(ValueError):
                inputs(dict(coord=self.x, atype=self.z) | item, self.elements)

    @unittest.skipUnless(importlib.util.find_spec("ase"), "requires ASE")
    def test_elements_and_fixture(self):
        numbers = np.where(self.z, 1, 8)
        _, tt = inputs({"coord": self.x, "Z": numbers}, self.elements)
        np.testing.assert_array_equal(tt[0], self.z)
        for bad in (0, 6, 119):
            with self.assertRaises(ValueError):
                inputs(dict(coord=self.x, Z=np.full(32, bad)), self.elements)
        data = dict(
            coord=np.zeros((12, 32, 3), dtype=np.float32),
            Z=np.tile(numbers, (12, 1)),
            charge_spin=np.array([[1, 1]] + [[0, 1]] * 11),
        )
        a, z = fixture(data, self.elements)
        self.assertEqual(a.shape, (6144, 32, 3))
        self.assertEqual(digest(a, z), digest(*fixture(data, self.elements)))
        self.assertEqual(len({row.numpy().tobytes() for row in a}), 6144)

    def test_repeat_padding_capacity(self):
        for limit in (64, 256, 1024, 6144):
            self.assertEqual(capacity_for(limit), limit)
        for n, k in ((1, 64), (65, 256), (257, 1024), (1025, 6144), (6145, 6144)):
            self.assertEqual(capacity_for(n), k)
        with self.assertRaises(ValueError):
            capacity_for(0)

    def test_no_prediction_clobber(self):
        with tempfile.TemporaryDirectory() as path:
            out = Path(path) / "prediction.npz"
            write_arrays(out, dict(energy=np.array([1.0])))
            with self.assertRaises(FileExistsError):
                write_arrays(out, dict(energy=np.array([4.0])))
            with np.load(out, allow_pickle=False) as saved:
                self.assertEqual(float(saved["energy"][0]), 1.0)
            self.assertEqual(list(out.parent.iterdir()), [out])
            with self.assertRaises(ValueError):
                write_arrays(out.with_suffix(".pt"), {})

    def test_cli_defaults(self):
        args = parser().parse_args(["benchmark", "--model", "m." + FORMAT, "--input", "x.npz"])
        self.assertEqual(
            (args.precision, args.device, args.warmup, args.steps), (PRECISION, 0, WARMUP, STEPS)
        )


class WeightTests(unittest.TestCase):
    def test_hf32_nearest_even(self):
        cases = torch.tensor([0x3F8007FF, 0x3F800800, 0x3F800801, 0x3F801800], dtype=torch.int32)
        expected = torch.tensor([0x3F800000, 0x3F800000, 0x3F801000, 0x3F802000], dtype=torch.int32)
        x = cases.view(torch.float32)
        y = nearest(x)
        self.assertTrue(torch.equal(y.view(torch.int32), expected))
        self.assertTrue(torch.equal(nearest(-x), -y))
        self.assertTrue(torch.equal(nearest(y), y))

    def test_cubic_matches_both_endpoint_values_and_slopes(self):
        g = torch.Generator().manual_seed(41)
        coeff = torch.randn(2, 4, 6, 8, generator=g)

        def evaluate(c, x):
            result = c[..., 0, :].double()
            slope = torch.zeros_like(result)
            for n in range(1, c.shape[-2]):
                value = c[..., n, :].double()
                result = result + value * x**n
                slope = slope + value * n * x ** (n - 1)
            return result, slope

        for splits in (1, 2):
            converted = cubic_table(coeff, 0.1, splits)
            h = 0.1 / splits
            for j in range(splits):
                c = converted[:, j::splits]
                for t in (0.0, h):
                    value, slope = evaluate(coeff, j * h + t)
                    u = (
                        torch.arange(4, dtype=torch.float64)[None, :, None] * 0.1 + j * h + t
                    ) / 6.0
                    # Expanded cutoff polynomial, differentiated independently.
                    w = 1.0 - 56 * u**5 + 140 * u**6 - 120 * u**7 + 35 * u**8
                    dw = (-280 * u**4 + 840 * u**5 - 840 * u**6 + 280 * u**7) / 6.0
                    expected = (value * w, slope * w + value * dw)
                    for a, b in zip(evaluate(c, t), expected, strict=True):
                        torch.testing.assert_close(a, b, atol=3.0e-7, rtol=2.0e-7)

    def test_cutoff_value_and_slope_vanish(self):
        coeff = torch.ones(1, 600, 6, 1)
        for pieces in (1, 2):
            final = cubic_table(coeff, 0.01, pieces)[0, -1, :, 0].double()
            h = 0.01 / pieces
            a, b, c, d = final.unbind()
            self.assertLess(abs(float(a + h * (b + h * (c + h * d)))), 1.0e-12)
            self.assertLess(abs(float(b + h * (2 * c + 3 * h * d))), 1.0e-10)


if __name__ == "__main__":
    unittest.main()
