import unittest

from benchmark_v100_long_sweep import CONTROL
from benchmark_v100_moe_streams_video import CONFIGURATIONS, aggregate, coverage, schedule


class ConcurrentVideoTests(unittest.TestCase):
    def test_rotation(self):
        prompts = ("market", "fox", "sailboat")
        jobs = list(schedule(prompts))
        self.assertEqual(len(jobs), 9)
        self.assertEqual(len(set(jobs)), 9)
        for offset in range(3):
            self.assertEqual({jobs[i * 3 + offset][1] for i in range(3)}, set(CONFIGURATIONS))

    def test_real_stream_coverage(self):
        log = "\n".join(f"LingBot concurrent experts: streams=2, cumulative calls={n}" for n in (48, 96, 144, 192))
        self.assertEqual(coverage(log, 2), [(2, n) for n in (48, 96, 144, 192)])
        self.assertEqual(coverage("", 1), [])
        for streams in (1, 4):
            with self.assertRaises(RuntimeError):
                coverage(log, streams)
        with self.assertRaises(RuntimeError):
            coverage(log.rsplit("\n", 1)[0], 2)

    def test_nonexact_video_retains_performance(self):
        def record(seconds, accepted):
            return {
                "video_completed": True,
                "accepted": accepted,
                "timings_s": {"Total Cost": [seconds + 10], "Run DiT": [seconds]},
                "coverage": {"ffn_s": seconds / 3},
                "driver_peak_used_mib": 30000,
            }

        results = {"market": {CONTROL: record(60, True), "streams-2": record(50, False)}}
        row = aggregate(results)["streams-2"]
        self.assertEqual(row["completed_pairs"], 1)
        self.assertEqual(row["exact_accepted_pairs"], 0)
        self.assertAlmostEqual(row["Run DiT"]["median_paired_speedup"], 1.2)


if __name__ == "__main__":
    unittest.main()
