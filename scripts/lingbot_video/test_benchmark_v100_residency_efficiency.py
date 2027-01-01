import tempfile
import unittest
from pathlib import Path

import benchmark_v100_residency_efficiency as phase


def row(count, seconds, accepted=True):
    return {
        "resident_blocks": count,
        "cap_reached": True,
        "accepted": accepted,
        "timings_s": {"Run DiT": [seconds], "Total Cost": [seconds + 30]},
        "driver_peak_used_mib": 20000 + count * 500,
        "min_driver_free_mib": 32768 - 20000 - count * 500,
        "prefetch": {
            "ready_wait_s": [0.1, 0.02, 0.02, 0.02],
            "copied_gib": [56, 42, 42, 42],
            "scheduler_free_before_bytes": [1000] * 4,
        },
    }


class ResidencyEfficiencyTests(unittest.TestCase):
    def test_smallest_exact_near_reference(self):
        groups = {f"{prompt}-97": {"cap-r18": row(18, 60), "cap-r0": row(0, 65), "cap-r6": row(6, 60.3), "cap-r12": row(12, 60)} for prompt in phase.profile.ANCHORS}
        result = phase.summarize(groups)["97"]
        self.assertEqual(result["lowest_near_fastest_cap"], 6)
        self.assertEqual(result["configs"]["cap-r6"]["median_steady_ready_wait_s"], 0.06)
        groups["fox-97"]["cap-r6"] = row(6, 63)
        self.assertEqual(phase.summarize(groups)["97"]["lowest_near_fastest_cap"], 12)

    def test_reduced_actual_count_not_claimed_as_exact_cap(self):
        groups = {f"{prompt}-289": {"cap-r0": row(0, 420), "cap-r6": dict(row(4, 410), cap_reached=False)} for prompt in phase.profile.ANCHORS}
        result = phase.summarize(groups)["289"]
        self.assertEqual(result["configs"]["cap-r6"]["actual_counts"], [4, 4, 4])
        self.assertFalse(result["configs"]["cap-r6"]["all_exact_counts"])
        self.assertEqual(result["lowest_near_fastest_cap"], 0)

    def test_longer_cap_can_win_against_zero_reference(self):
        groups = {f"{prompt}-289": {"cap-r0": row(0, 420), "cap-r6": row(6, 400)} for prompt in phase.profile.ANCHORS}
        result = phase.summarize(groups)["289"]
        self.assertEqual(result["fastest_complete_cap"], 6)
        self.assertEqual(result["lowest_near_fastest_cap"], 6)

    def test_partial_results_and_rejected_video(self):
        groups = {"fox-193": {"cap-r12": row(12, 190), "cap-r0": row(0, 190, accepted=False)}}
        result = phase.summarize(groups)["193"]
        self.assertIsNone(result["lowest_near_fastest_cap"])
        self.assertEqual(result["configs"]["cap-r0"]["attempted"], 1)
        self.assertEqual(result["configs"]["cap-r0"]["accepted_pairs"], 0)
        with tempfile.TemporaryDirectory() as temp:
            phase.save(Path(temp), {"results": groups})
            self.assertTrue((Path(temp) / "summary.json").is_file())
            self.assertIn("fox-193", (Path(temp) / "index.html").read_text())


if __name__ == "__main__":
    unittest.main()
