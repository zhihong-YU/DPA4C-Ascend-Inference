"""Check that packed frames remain independent and cross-tile matching is complete."""

import unittest
from itertools import combinations
from lab.plans import alert_range, orders_for
from lab.strong import subset


class TestMappings(unittest.TestCase):
    def test_pair_coverage(self):
        for n in (64, 128, 256, 512, 1024):
            groups = n // 32
            orders = orders_for(n, "auto")
            self.assertEqual(orders[0], list(range(groups)))
            edges = []
            for order in orders[1:]:
                self.assertEqual(sorted(order), list(range(groups)))
                edges.extend(tuple(sorted(t)) for t in zip(order[::2], order[1::2]))
            self.assertEqual(sorted(edges), list(combinations(range(groups), 2)))

    def test_stacked_pairs(self):
        for n in (128, 256, 512, 1024):
            orders = orders_for(n, "stack")
            pairs = [tuple(sorted(t)) for order in orders[1:] for t in zip(order[::2], order[1::2])]
            self.assertEqual(len(pairs), n // 32)
            self.assertTrue(all((a, a + 1) in pairs for a in range(n // 32 - 1)))

    def test_alerts(self):
        for n in (8, 16, 32, 64, 128, 256, 512, 1024):
            passes = len(orders_for(n, "auto"))
            start = 0
            last = 0
            for part in (12, 15, 15, 15, 15, 12, 12) * 9:
                end = start + part * 2048 // n
                a, b = alert_range(start, end, n, passes)
                self.assertEqual(last, a)
                self.assertEqual(b - a, part * 128 * passes)
                last = b
                start = end
            self.assertEqual(last, 884736 * 2 * passes // 16)
        with self.assertRaises(ValueError):
            alert_range(1, 3, 8, 1)

    def test_input_shards(self):
        for w in (1, 2, 4, 8, 16):
            indices = []
            for r in range(w):
                ids = subset(r, w)
                indices.extend(ids)
                self.assertEqual(ids, subset(r, 1 << r.bit_length())[: 16 // w])
            self.assertEqual(sorted(indices), list(range(16)))

    def test_transpose_key(self):
        for i in range(32):
            for j in range(32):
                rev = j * 32 + i
                self.assertEqual(i * 32 + j, (rev % 32) * 32 + rev // 32)
        self.assertEqual(3072, 3 * 32 * 32)
        self.assertEqual(2048, 2 * 32 * 32)


if __name__ == "__main__":
    unittest.main()
