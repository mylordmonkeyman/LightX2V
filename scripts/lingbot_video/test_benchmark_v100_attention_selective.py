import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import benchmark_v100_attention_selective as phase
from attention_selective_probe import sample_selective_head, video_samples


def observation(step, block, head, start, ids, variant="calibration", error=0.002):
    return {
        "step": step,
        "block": block,
        "head": head,
        "query_tile_start": start,
        "query_indices": ids,
        "tokens": 1100,
        "n_video": 1024,
        "grid": [8, 8, 16],
        "variant": variant,
        "dense_reference_relative_l2": 0.001,
        "selections": {
            m: {"tile_fraction": 0.5, "key_fraction": 0.5, "mean_mass": 0.99, "min_mass": 0.98, "relative_l2": error if m != phase.METHODS[0] else 0.1, "worst_row_relative_l2": 0.03}
            for m in phase.METHODS
        },
    }


class SelectiveTests(unittest.TestCase):
    def test_disjoint_sampling(self):
        a, b = (video_samples(1024, v) for v in ("calibration", "validation"))
        self.assertEqual(len(a), 3)
        self.assertEqual(len(b), 3)
        self.assertFalse({s for s, _ in a} & {s for s, _ in b})
        self.assertTrue(all(len(ids) == 16 and all(s <= i < s + 128 <= 1024 for i in ids) for s, ids in a + b))

    def test_complete_coverage(self):
        rows = [observation(s, b, h, start, ids) for s in range(4) for b in phase.BLOCKS for h in range(16) for start, ids in video_samples(1024, "calibration")]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "samples.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            self.assertEqual(len(phase.read_samples(path, 1100, "calibration")), 9216)
            path.write_text("\n".join(json.dumps(r) for r in rows[:-1] + rows[:1]))
            with self.assertRaises(RuntimeError):
                phase.read_samples(path, 1100, "calibration")

    def test_frozen_policy(self):
        a = [observation(0, 0, 0, start, ids) for start, ids in video_samples(1024, "calibration")]
        b = [observation(0, 0, 0, start, ids, "validation", error=0.02) for start, ids in video_samples(1024, "validation")]
        policies = phase.build_policies({"train": a})
        policy = policies["relative_l2-0.005"]
        self.assertEqual(policy["selected"]["0:0:0"]["method"], "pooled-0.25")
        self.assertEqual(policies["worst_row_relative_l2-0.005"]["eligible_groups"], 0)
        result = phase.evaluate(policy, {"heldout": b})
        self.assertEqual(result["violating_groups_union"], 1)
        self.assertEqual(result["runs"]["heldout"]["violating_observations"], 3)
        self.assertAlmostEqual(result["runs"]["heldout"]["estimated_attention_matmul_fraction_skipped"], 0.5 * 1024 / 1100)
        self.assertEqual(policy["selected"]["0:0:0"]["method"], "pooled-0.25")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_constant_values(self):
        import torch

        torch.manual_seed(23)
        q = torch.randn(28, 4)
        k = torch.randn_like(q)
        v = torch.ones_like(q)
        reference = torch.softmax(q @ k.T / 2, dim=-1) @ v
        rows = sample_selective_head(q, k, v, reference, 24, video_samples(24, "calibration", tile=4, rows=2), tile=4)
        self.assertEqual(len(rows), 3)
        for row in rows:
            for selection in row["selections"].values():
                self.assertLess(selection["relative_l2"], 1e-6)
                self.assertLess(selection["worst_row_relative_l2"], 1e-6)
                self.assertGreaterEqual(selection["key_fraction"], 8 / 28 - 1e-6)


if __name__ == "__main__":
    unittest.main()
