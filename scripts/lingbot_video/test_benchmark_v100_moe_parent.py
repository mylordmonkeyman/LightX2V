import unittest

from benchmark_v100_moe_parent import CONFIGURATIONS, CONTROL, parent_coverage
from benchmark_v100_moe_streams_video import aggregate, schedule


class ParentWorkerTests(unittest.TestCase):
    def test_coverage(self):
        log = "\n".join(f"LingBot concurrent experts parent stream cumulative calls: {n}" for n in (48, 96, 144, 192))
        self.assertEqual(parent_coverage(log, True), [48, 96, 144, 192])
        self.assertEqual(parent_coverage("", False), [])
        with self.assertRaises(RuntimeError):
            parent_coverage(log, False)
        with self.assertRaises(RuntimeError):
            parent_coverage("", True)

    def test_schedule_and_nonexact_timing(self):
        jobs = list(schedule(("market", "fox", "sailboat"), CONFIGURATIONS))
        self.assertEqual(len(set(jobs)), 6)
        self.assertEqual(jobs[0][1], CONTROL)
        self.assertEqual(jobs[2][1], "parent-worker")

        def record(seconds, accepted):
            return {
                "accepted": accepted,
                "video_completed": True,
                "timings_s": {"Run DiT": [seconds], "Total Cost": [seconds + 10]},
                "coverage": {"ffn_s": seconds / 3},
                "driver_peak_used_mib": 29000,
            }

        results = {"market": {CONTROL: record(60, True), "parent-worker": record(50, False)}}
        row = aggregate(results, CONFIGURATIONS, CONTROL)["parent-worker"]
        self.assertEqual(row["completed_pairs"], 1)
        self.assertEqual(row["exact_accepted_pairs"], 0)
        self.assertEqual(row["Run DiT"]["median_paired_speedup"], 1.2)


if __name__ == "__main__":
    unittest.main()
