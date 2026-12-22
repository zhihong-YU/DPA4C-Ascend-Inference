"""Topology checks independent of the Ascend kernels. No model or NPU needed."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is needed to generate crystals")
class Lattice(unittest.TestCase):
    def test_reverse(self):
        from lab.lattice import CELLS, positions, SLOTS, segment

        for n in [2048, 4096, 16384]:
            xy = positions(n)
            self.assertEqual(len(xy), n)
            self.assertEqual(np.prod(CELLS[n]) * 8, n)
            peer, inverse, up = segment(n, 0, n)
            slots = np.arange(n * SLOTS, dtype="i")
            center = slots // SLOTS
            np.testing.assert_array_equal(peer[inverse], center)
            np.testing.assert_array_equal(inverse[inverse], slots)
            local = peer // 2048 == center // 2048
            active = center != peer
            self.assertTrue((up[~local] & up[inverse[~local]]).all())
            once = local & active
            self.assertTrue((up[once] ^ up[inverse[once]]).all())
            self.assertFalse(up[~active].any())
            if n > 2048:
                self.assertFalse(local.all())
                sub = segment(n, 2048, 4096)
                for matrix, part in zip((peer, inverse, up), sub, strict=True):
                    np.testing.assert_array_equal(matrix[2048 * SLOTS : 4096 * SLOTS], part)

    def test_all_pairs(self):
        from lab.lattice import SLOTS, positions, segment, MAX_MOVE

        rng = np.random.default_rng(42)
        for n in [128, 1024]:
            x = positions(n)
            # Deliberately near the displacement bound, much larger than the production noise.
            noise = rng.normal(size=x.shape)
            x += noise / np.linalg.norm(noise, axis=1, keepdims=True) * (MAX_MOVE - 0.001)
            peer, rev, upper = segment(n, 0, n)
            true = x[:, None, :] - x[None, :, :]
            dist = (true * true).sum(2)
            row, col = np.nonzero((dist < 36.0) & (dist > 0.0))
            c = np.arange(n * SLOTS) // SLOTS
            sq = dist[c, peer]
            sel = (sq < 36.0) & (sq > 0.0)
            got = np.sort(c[sel] * n + peer[sel])
            np.testing.assert_array_equal(row * n + col, got)
            self.assertTrue((sel == sel[rev]).all())

    def test_full_cluster_boundary(self):
        from lab.lattice import CELLS, segment, SLOTS

        for n, shape in CELLS.items():
            self.assertEqual(int(np.prod(shape)) * 8, n)
            if n >= 65536:
                for start in [0, n // 2, n - 2048]:
                    p, inv, up = segment(n, start, start + 2048)
                    self.assertTrue(np.all((p >= 0) & (p < n)))
                    self.assertTrue(np.all((inv >= 0) & (inv < n * SLOTS)))
                    self.assertTrue((p == inv // SLOTS).all())
                    self.assertTrue(up.any())

    def test_invalid_segments(self):
        from lab.lattice import segment

        for bounds in [(1, 8), (0, 0), (8, 16 + 128), (8, 13)]:
            with self.assertRaises(ValueError):
                segment(128, *bounds)
