"""CPU replacement must preserve large virials and leave other frames intact."""

import unittest

import numpy as np
import torch

from dpa4c_ascend.engine import _merge_reference


class FallbackTests(unittest.TestCase):
    def test_replacement_preserves_double_virials(self):
        virial = np.arange(36, dtype=np.float32).reshape(4, 3, 3)
        out = {"virial": virial.copy(), "energy": np.zeros(4)}
        value = torch.full((2, 3, 3), 15_517_644.83939735, dtype=torch.float64)
        value[1] *= -1
        _merge_reference(out, [1, 3], {"virial": value, "energy": torch.tensor([4.0, 5.0])})
        self.assertEqual(out["virial"].dtype, np.dtype(np.float64))
        np.testing.assert_array_equal(out["virial"][[1, 3]], value.numpy())
        np.testing.assert_array_equal(out["virial"][[0, 2]], virial[[0, 2]])
        np.testing.assert_array_equal(out["energy"], [0, 4, 0, 5])

    def test_replacement_keeps_single_precision_when_sufficient(self):
        force = np.zeros((2, 32, 3), dtype=np.float32)
        out = {"force": force}
        _merge_reference(out, [1], {"force": torch.ones(1, 32, 3, dtype=torch.float32)})
        self.assertIs(out["force"], force)
        self.assertEqual(force[1].sum(), 96)
        self.assertEqual(force[0].sum(), 0)
