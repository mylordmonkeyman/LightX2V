import unittest

from benchmark_v100_moe_g32_residency import CONFIGURATIONS, CONTROL, FUSED_CONFIGURATIONS, RESIDENCY, comparison, fused_coverage, parse_preparation
from phase61_video_entry import EXPERT_SHAPES, expert_keys


class Phase61BTests(unittest.TestCase):
    def test_expert_geometry(self):
        keys = expert_keys(47)
        self.assertEqual(len(keys), 3)
        self.assertEqual(keys["blocks.47.ffn.experts.w2"], (128, 2048, 768))
        self.assertEqual(set(keys.values()), set(EXPERT_SHAPES.values()))

    def test_preparation_coverage(self):
        line = "Phase 61B preparation: variant=int8-g32-r18, blocks=48, resident=18, quantized=48, original_bytes=1000, staged_cpu_bytes=500, seconds=2.100000"
        self.assertEqual(parse_preparation(line, "int8-g32-r18"), {"seconds": 2.1, "original_bytes": 1000, "staged_cpu_bytes": 500})
        self.assertEqual(parse_preparation(line.replace("r18", "r36").replace("resident=18", "resident=36"), "int8-g32-r36")["seconds"], 2.1)
        self.assertEqual(parse_preparation("", CONTROL), {"seconds": 0.0})
        for log, name in ((line, CONTROL), ("", "int8-g32-r18"), (line, "int8-g32-r36"), (line.replace("quantized=48", "quantized=47"), "int8-g32-r18")):
            with self.assertRaises(RuntimeError):
                parse_preparation(log, name)

    def test_fused_coverage(self):
        self.assertEqual(len(CONFIGURATIONS), 7)
        self.assertEqual(len(FUSED_CONFIGURATIONS), 4)
        for name in FUSED_CONFIGURATIONS:
            self.assertIn(RESIDENCY[name], (18, 36))
            rotations = 48 if name.startswith("convrot-") else 0
            counts = [100, 220, 360, 520]
            expected = [(300, rotations), (360, rotations), (420, rotations), (480, rotations)]
            log = "\n".join(f"Phase 61B fused coverage: gemms={a}, rotations={b}" for a, b in expected)
            self.assertEqual(fused_coverage(log, name, counts), expected)
            for invalid in (log.replace("gemms=300", "gemms=297"), log.replace(f"rotations={rotations}", "rotations=1"), ""):
                with self.assertRaises(RuntimeError):
                    fused_coverage(invalid, name, counts)
            with self.assertRaises(RuntimeError):
                fused_coverage(log, CONTROL, counts)

    def test_comparison_retains_nonexact_measurements(self):
        ref = {"valid_measurement": True, "accepted": True, "timings_s": {"Total Cost": [100]}, "dit_without_encoding_s": 60, "driver_peak_used_mib": 30000}
        candidate = {"valid_measurement": True, "accepted": False, "timings_s": {"Total Cost": [110]}, "dit_without_encoding_s": 40, "driver_peak_used_mib": 28000}
        results = {"market": {CONTROL: ref, "int8-g32-r18": candidate}}
        rows = comparison(results)
        self.assertEqual(len(rows), len(CONFIGURATIONS))
        self.assertEqual(rows["int8-g32-r18"]["completed_pairs"], 1)
        self.assertEqual(rows["int8-g32-r18"]["dit_speedup_excluding_encoding"], 1.5)
        self.assertLess(rows["int8-g32-r18"]["cold_total_speedup"], 1)


if __name__ == "__main__":
    unittest.main()
