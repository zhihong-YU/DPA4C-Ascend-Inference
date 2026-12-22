"""Guard the H100 uncompressed arithmetic convention against changes in the .pt graph."""

import unittest
from pathlib import Path
from benchmarks import compare_h100 as verify

ROOT = Path(__file__).resolve().parents[1]


class RawTraceTests(unittest.TestCase):
    def test_raw_trace(self):
        from cuda_bench.raw_count import cost

        x = verify.read(ROOT / "benchmarks/evidence/h100_flops.json")
        verify.provenance.raw_ledger(
            x, verify.read(ROOT / "configs/route.json"), verify.PT_COEFF, verify.FIXTURE
        )
        self.assertEqual(verify.raw_pt_work(32, 2048, 1518336, 1), 2122997049251)
        self.assertEqual(verify.raw_pt_work(32, 6144, 4735208, 3), 6603363952953)
        self.assertEqual(
            cost("aten.mm.default", [[1518338, 688], [688, 768]], [1518338 * 768]),
            2 * 1518338 * 688 * 768,
        )
        with self.assertRaises(ValueError):
            cost("aten.unknown", [[3, 2]], [6])
        x["reference_gpu"][1]["chunks"][0]["projection"]["inputs"][1] = [688, 512]
        with self.assertRaises(ValueError):
            verify.provenance.raw_ledger(
                x, verify.read(ROOT / "configs/route.json"), verify.PT_COEFF, verify.FIXTURE
            )


if __name__ == "__main__":
    unittest.main()
