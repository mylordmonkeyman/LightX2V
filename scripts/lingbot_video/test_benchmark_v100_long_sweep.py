import json
import unittest

from benchmark_v100_long_sweep import CANDIDATES, CONTROL, aggregate, schedule, workloads


class LongSweepTests(unittest.TestCase):
    def test_workloads_and_schedule(self):
        original = {
            "prompt": json.dumps({"duration": 2, "caption": {"prominent_elements": [{"actions": [{"timestamp": "[0.0s - 2.0s]", "action": "only two relaxed steps over two seconds"}]}]}}),
            "num_frames": 49,
            "seed": 42,
            "size": [480, 832],
        }
        requests = workloads(original)
        self.assertEqual(len(requests), 3)
        self.assertEqual(len({r["prompt"] for r in requests.values()}), 3)
        self.assertEqual(original["num_frames"], 49)
        for request in requests.values():
            self.assertEqual(request["num_frames"], 97)
            self.assertEqual(request["seed"], 42)
            self.assertEqual(request["size"], [480, 832])
            self.assertEqual(json.loads(request["prompt"])["duration"], 4)
        jobs = list(schedule(requests))
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len(set(jobs)), 24)
        for prompt in requests:
            self.assertEqual([name for p, name in jobs if p == prompt][0], CONTROL)
            self.assertEqual({name for p, name in jobs if p == prompt}, set(CANDIDATES))

    def test_aggregate_excludes_failed_quality(self):
        def run(seconds, valid=True):
            return {
                "accepted": valid,
                "timings_s": {name: [seconds] for name in ("Total Cost", "Run DiT", "Run VAE Decoder")},
                "driver_peak_used_mib": 30000,
            }

        results = {f"p{i}": {CONTROL: run(100), "resident20": run(90, valid=i != 2)} for i in range(3)}
        report = aggregate(results)
        self.assertTrue(report[CONTROL]["all_three_valid"])
        self.assertFalse(report["resident20"]["all_three_valid"])
        self.assertEqual(report["resident20"]["attempted"], 3)
        self.assertEqual(report["resident20"]["exact_or_control"], 2)
        self.assertAlmostEqual(report["resident20"]["total"]["median_paired_speedup"], 100 / 90)
        self.assertFalse(report["full-qk-rope"]["all_three_valid"])


if __name__ == "__main__":
    unittest.main()
