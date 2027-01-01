"""CPU tests for Phase 47 redo comparison and output reporting."""

import tempfile
import unittest
from pathlib import Path

import benchmark_v100_attention_review as review


class ReviewTests(unittest.TestCase):
    def test_rotation(self):
        self.assertEqual(review.timing_order(["a", "b", "c"], 2), ["c", "a", "b"])

    def test_frame_stats(self):
        import numpy as np

        a = np.array([[[0, 255, 2], [1, 2, 3]]], dtype=np.uint8)
        b = np.array([[[255, 0, 1], [1, 2, 3]]], dtype=np.uint8)
        self.assertEqual(review.frame_stats(a, b), {"abs_sum": 511, "square_sum": 130051, "changed_channels": 3, "changed_pixels": 1, "max_abs": 255})

    def test_direct_video_gate(self):
        direct = review.diagnostics.DIRECT
        result = {"variants": {direct: {"timing_valid": True, "repeat_bit_exact": True, "speedup": 1.1}}}
        records = {name: result for name in review.profile.ANCHORS}
        self.assertTrue(review.direct_video_gate(records))
        records["fox"] = {"variants": {direct: {"timing_valid": True, "repeat_bit_exact": True, "speedup": 0.99}}}
        self.assertFalse(review.direct_video_gate(records))
        self.assertFalse(review.direct_video_gate({}))

    def test_direct_summary(self):
        base, direct = review.DIRECT_NAMES
        summary = {
            "configurations": review.DIRECT_NAMES,
            "videos": {},
            "replays": {"market": {"variants": {base: {"timing_valid": True, "speedup": 1}, direct: {"timing_valid": True, "speedup": 1.15}}}},
        }
        result = review.aggregate(summary)
        self.assertEqual(set(result), {base, direct})
        self.assertAlmostEqual(result[direct]["kernel_median_paired_speedup"], 1.15)

    def test_nonexact_video_is_comparable(self):
        baseline, candidate = review.NAMES[:2]
        base = {"video_completed": True, "matches_control": True, "timings_s": {"Total Cost": [100], "Run DiT": [80]}}
        changed = {"video_completed": True, "matches_control": False, "accepted": False, "timings_s": {"Total Cost": [80], "Run DiT": [40]}}
        summary = {"videos": {"market": {baseline: base, candidate: changed}}, "replays": {}}
        result = review.aggregate(summary)[candidate]
        self.assertEqual(result["completed_videos"], 1)
        self.assertEqual(result["exact_videos"], 0)
        self.assertEqual(result["Run DiT"]["median_paired_speedup"], 2)
        with tempfile.TemporaryDirectory() as folder:
            review.write_index(Path(folder), summary)
            self.assertIn("DiT 40.00s", (Path(folder) / "index.html").read_text())


if __name__ == "__main__":
    unittest.main()
