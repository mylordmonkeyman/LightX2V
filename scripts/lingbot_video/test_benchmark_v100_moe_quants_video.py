import unittest

from benchmark_v100_moe_quants_video import CONFIGURATIONS, CONTROL, comparison, parse_preparation
from phase61_video_entry import EXPERT_SHAPES, expert_keys


class Phase61Tests(unittest.TestCase):
    def test_expert_geometry(self):
        keys = expert_keys(47)
        self.assertEqual(len(keys), 3)
        self.assertEqual(keys["blocks.47.ffn.experts.w2"], (128, 2048, 768))
        self.assertEqual(set(keys.values()), set(EXPERT_SHAPES.values()))

    def test_preparation_coverage(self):
        line = "Phase 61 preparation: variant=nf4-g64, blocks=48, resident=18, quantized=48, original_bytes=1000, staged_cpu_bytes=500, seconds=2.100000"
        self.assertEqual(parse_preparation(line, "nf4-g64"), {"seconds": 2.1, "original_bytes": 1000, "staged_cpu_bytes": 500})
        self.assertEqual(parse_preparation("", CONTROL), {"seconds": 0.0})
        for log, name in ((line, CONTROL), ("", "nf4-g64"), (line, "int8-g64"), (line.replace("quantized=48", "quantized=47"), "nf4-g64")):
            with self.assertRaises(RuntimeError):
                parse_preparation(log, name)

    def test_comparison_retains_nonexact_measurements(self):
        ref = {"valid_measurement": True, "accepted": True, "timings_s": {"Total Cost": [100]}, "dit_without_encoding_s": 60, "driver_peak_used_mib": 30000}
        candidate = {"valid_measurement": True, "accepted": False, "timings_s": {"Total Cost": [110]}, "dit_without_encoding_s": 40, "driver_peak_used_mib": 28000}
        results = {"market": {CONTROL: ref, "nf4-g64": candidate}}
        rows = comparison(results)
        self.assertEqual(len(rows), len(CONFIGURATIONS))
        self.assertEqual(rows["nf4-g64"]["completed_pairs"], 1)
        self.assertEqual(rows["nf4-g64"]["dit_speedup_excluding_encoding"], 1.5)
        self.assertLess(rows["nf4-g64"]["cold_total_speedup"], 1)


if __name__ == "__main__":
    unittest.main()
