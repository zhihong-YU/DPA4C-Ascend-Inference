"""Checks for the published benchmark contract. No device or weights needed."""

import copy
import unittest
from pathlib import Path

from benchmarks import compare_h100 as verify

from cuda_bench.data import parts, split_sizes, subset
from dpa4c_ascend.route import FORMAT, PRECISION, STEPS
from lab.cases import work
from lab.strong import subset as ascend_subset

ROOT = Path(__file__).resolve().parents[1]


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route = verify.read(ROOT / "configs/route.json")
        cls.spec = verify.read(ROOT / "configs/h100/R32.json")
        cls.record = verify.read(ROOT / "benchmarks/evidence/R32.json")

    def test_branch(self):
        self.assertEqual((FORMAT, PRECISION), (self.route["fmt"], self.route["prec"]))
        self.assertEqual(self.route["branch"], FORMAT + "-" + PRECISION)
        self.assertEqual(STEPS, 600 if FORMAT == "pt" else 1200)

    def test_input_or_weight_change_is_rejected(self):
        for key in ("input_sha256", "edges", "flops"):
            evidence = copy.deepcopy(self.record)
            evidence["h100"]["checked_inputs"][3][key] = 0
            with self.assertRaises(ValueError):
                verify.sync_rows(self.route, self.spec, evidence)
        evidence = copy.deepcopy(self.record)
        evidence["h100"]["engine"]["model_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            verify.sync_rows(self.route, self.spec, evidence)

    def test_reject_truncated_batch_and_wrong_precision(self):
        evidence = copy.deepcopy(self.record)
        evidence["h100"]["phases"][0]["chunk_frames"][0][0] -= 1
        with self.assertRaises(ValueError):
            verify.sync_rows(self.route, self.spec, evidence)
        evidence = copy.deepcopy(self.record)
        evidence["h100"]["engine"]["precision"] = "unknown"
        with self.assertRaises(ValueError):
            verify.sync_rows(self.route, self.spec, evidence)

    def test_operation_ledger(self):
        for n, f, e in ((32, 6144, 4735208), (8, 357, 9120), (1024, 3, 50000)):
            self.assertEqual(work(FORMAT, n, f, e), verify.logical(FORMAT, n, f, e))
        self.assertEqual(
            verify.logical(FORMAT, 32, 6144, 4735208),
            {"pt": 1520685740855, "pt2": 444941187415}[FORMAT],
        )

    def test_equal_batches(self):
        for n in (23, 6144, 55296):
            chunks = split_sizes(n, 7)
            self.assertEqual(sum(chunks), n)
            self.assertLessEqual(max(chunks) - min(chunks), 1)
        self.assertEqual(parts(self.spec), 3 if FORMAT == "pt" else 1)

    def test_interval_includes_waiting(self):
        stamps = [[[2, 8], [12, 18]], [[3, 10], [13, 17]]]
        self.assertEqual(verify.window(stamps, 2, 2), 16)
        stamps[1][0][1] = 13
        with self.assertRaises(ValueError):
            verify.window(stamps, 2, 2)

    def test_relative_mfu_and_speed_are_distinct(self):
        row = verify.stats_for(PRECISION, FORMAT, 3.0, 3.0, 1000, 2048, 32, 8)
        self.assertEqual(row["relative_throughput_pct"], 100)
        self.assertNotEqual(row["relative_mfu_pct"], 100)
        self.assertAlmostEqual(
            row["relative_mfu_pct"],
            100 * verify.GPU[self.route["h100_mode"]] / verify.NPU[PRECISION],
        )

    def test_each_fixed_shard_appears_once(self):
        for world in verify.DEVICES:
            groups = [subset(i, world) for i in range(world)]
            self.assertEqual(groups, [ascend_subset(i, world) for i in range(world)])
            self.assertEqual(sorted(i for group in groups for i in group), list(range(16)))

    def test_native_cutoff_preserves_both_counts(self):
        paired = copy.deepcopy(self.record)
        g = paired["h100"]["checked_inputs"][0]
        g["edges"] += 2
        g["flops"] = verify.logical(FORMAT, 32, 6144, g["edges"])
        row = verify.sync_rows(self.route, self.spec, paired)[0]
        self.assertEqual(row["h100_directed_edges"], row["directed_edges"] + 2)
        self.assertGreater(row["h100_logical_flop"], row["logical_flop"])

    def test_no_phantom_tf32(self):
        ref = verify.executed(FORMAT, PRECISION)
        self.assertEqual(ref, "tf32" if PRECISION == "hf32" else "fp32")
        altered = copy.deepcopy(self.record)
        altered["h100"]["profile"]["tf32_kernels"] += 1
        with self.assertRaises(ValueError):
            verify.sync_rows(self.route, self.spec, altered)

    def test_paired_schedule(self):
        rows = verify.sync_rows(self.route, self.spec, self.record)
        self.assertEqual([r["devices"] for r in rows], list(verify.DEVICES))
        for row in rows:
            self.assertEqual(row["frames_total"], 6144 * row["devices"])
            self.assertAlmostEqual(
                row["relative_throughput_pct"], 100 * row["h100_ms"] / row["ascend_ms"]
            )

    def test_same_work_and_native_work(self):
        for row in verify.sync_rows(self.route, self.spec, self.record):
            self.assertAlmostEqual(
                row["h100_common_mfu_pct"] / row["h100_mfu_pct"],
                row["logical_flop"] / row["h100_logical_flop"],
            )
            self.assertAlmostEqual(
                row["common_relative_mfu_pct"],
                100 * row["ascend_mfu_pct"] / row["h100_common_mfu_pct"],
            )
            self.assertAlmostEqual(
                row["relative_mfu_pct"],
                100 * row["ascend_mfu_pct"] / row["h100_mfu_pct"],
            )
            calls = 3 if FORMAT == "pt" else 1
            self.assertEqual(row["h100_model_calls"], calls * row["devices"])
            if row["devices"] == 1:
                self.assertEqual(
                    row["h100_logical_flop"],
                    6603363952953 if FORMAT == "pt" else 444941187415,
                )

    def test_no_implicit_change_to_official_switch(self):
        bad = copy.deepcopy(self.record)
        bad["h100"]["engine"]["cuda_infer"] = 0
        with self.assertRaises(ValueError):
            verify.sync_rows(self.route, self.spec, bad)
        if FORMAT == "pt":
            bad = copy.deepcopy(self.record)
            bad["h100"]["profile"]["upstream_ops"].clear()
            with self.assertRaises(ValueError):
                verify.sync_rows(self.route, self.spec, bad)

    def test_call_count_matters(self):
        bad = copy.deepcopy(self.record)
        bad["h100"]["phases"][0]["chunk_frames"] = [[1024, 5120]]
        with self.assertRaises(ValueError):
            verify.sync_rows(self.route, self.spec, bad)

    def test_source_is_pinned(self):
        q = verify.read(ROOT / "benchmarks/evidence/upstream.json")
        p = verify.read(ROOT / "benchmarks/evidence/standard.json")
        verify.provenance.source(q, p, ROOT)
        q["altered_loaded"] = ["deepmd/pt_expt/model/make_model.py"]
        with self.assertRaises(ValueError):
            verify.provenance.source(q, p, ROOT)

    def test_tf32_peak_and_official_control(self):
        other = verify.read(ROOT / "benchmarks/official/standard.json")
        current = verify.read(ROOT / "benchmarks/evidence/standard.json")
        self.assertNotEqual(
            other["engine"]["extension_sha256"], current["engine"]["extension_sha256"]
        )
        self.assertGreater(current["profile"]["tf32_kernels"], other["profile"]["tf32_kernels"])
        if FORMAT == "pt2":
            self.assertEqual(other["profile"]["tf32_kernels"], 0)
            self.assertEqual(
                current["engine"]["cuda_package_sha256"], other["engine"]["cuda_package_sha256"]
            )
        rows = verify.audit(ROOT)["fitter_comparison.csv"]
        self.assertEqual(
            len(rows), 1 + 4 * len(self.route["cases"]) - len(self.route["four_device_cases"])
        )
        for row in rows:
            self.assertEqual(row["peak_tflops"], 494.7)
            self.assertAlmostEqual(row["saved_ms"], row["official_ms"] - row["tf32_fit_ms"])
            self.assertAlmostEqual(
                row["throughput_gain_pct"], 100 * (row["official_ms"] / row["tf32_fit_ms"] - 1)
            )
            if row["case"] != "standard":
                for key, ms in (
                    ("tf32_fit_mfu_pct", "tf32_fit_ms"),
                    ("official_mfu_at_tf32_peak_pct", "official_ms"),
                ):
                    self.assertAlmostEqual(
                        row[key],
                        100 * row["h100_logical_flop"] / row["devices"] / row[ms] / 1e9 / 494.7,
                    )

    def test_matched_devices_only(self):
        rows = verify.audit(ROOT)["scaling.csv"]
        for case in self.route["cases"]:
            actual = [r["devices"] for r in rows if r["case"] == case]
            expected = [1, 2, 4] if case in self.route["four_device_cases"] else [1, 2, 4, 8]
            self.assertEqual(actual, expected)
            if expected[-1] == 4:
                spec = verify.read(ROOT / f"configs/h100/{case}.json")
                record = verify.read(ROOT / f"benchmarks/evidence/{case}.json")
                self.assertEqual(record["h100"]["devices"], [0, 1, 2, 3])
                self.assertEqual([p["world"] for p in record["h100"]["phases"]], [1, 2, 4, 4, 2, 1])
                self.assertEqual(len(record["h100"]["checked_inputs"]), 4)
                for bad_key in ("devices", "phases", "checked_inputs"):
                    bad = copy.deepcopy(record)
                    bad["h100"][bad_key].pop()
                    with self.assertRaises(ValueError):
                        verify.sync_rows(self.route, spec, bad)

    def test_patched_library_required(self):
        other = verify.read(ROOT / "benchmarks/official/R32.json")
        with self.assertRaises(ValueError):
            verify.sync_rows(self.route, self.spec, other)
        proof = verify.read(ROOT / "benchmarks/evidence/upstream.json")
        proof["tf32_fit"]["patched"]["fit.patch"] = "0" * 64
        with self.assertRaises(ValueError):
            verify.provenance.source(
                proof, verify.read(ROOT / "benchmarks/evidence/standard.json"), ROOT
            )

    def test_calculated_tables(self):
        for name, rows in verify.audit(ROOT).items():
            self.assertEqual(verify.format_csv(rows), verify.load(ROOT / "benchmarks" / name))


if __name__ == "__main__":
    unittest.main()
