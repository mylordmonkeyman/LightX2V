import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lightx2v/models/networks/lingbot_video/infer"))
from reference_residency_budget import GIB, REFERENCE_TOKENS, estimate_residency, workspace_budget

sys.path.pop(0)


class ResidencyBudgetTests(unittest.TestCase):
    def setUp(self):
        self.block = round(1.166 * GIB)
        self.sizes = [self.block] * 48

    def test_measured_reference_and_doubled_tokens(self):
        initial = round(30.614 * GIB)
        base = estimate_residency(self.sizes, 18, initial, REFERENCE_TOKENS)
        long = estimate_residency(self.sizes, 18, initial, 2 * REFERENCE_TOKENS)
        self.assertEqual(base["count"], 18)
        self.assertLess(long["count"], 18)
        self.assertEqual(long["workspace_bytes"], 9 * GIB)
        self.assertEqual(base["workspace_bytes"], 5 * GIB)
        self.assertLessEqual(long["required_bound_bytes"], initial)

    def test_zero_count_and_failure(self):
        staging = 2 * self.block
        available = workspace_budget(REFERENCE_TOKENS) + staging
        self.assertEqual(estimate_residency(self.sizes, 18, available, REFERENCE_TOKENS)["count"], 0)
        with self.assertRaises(RuntimeError):
            estimate_residency(self.sizes, 18, available - 1, REFERENCE_TOKENS)
        self.assertEqual(estimate_residency(self.sizes, 0, available + 18 * self.block, REFERENCE_TOKENS)["count"], 0)

    def test_conservative_heterogeneous_bound(self):
        sizes = self.sizes.copy()
        sizes[7] += GIB // 2
        plan = estimate_residency(sizes, 18, 30 * GIB, REFERENCE_TOKENS)
        self.assertEqual(plan["staging_bound_bytes"], 2 * max(sizes))
        self.assertEqual(plan["resident_bound_bytes"], plan["count"] * max(sizes))
        self.assertLessEqual(plan["required_bound_bytes"], plan["free_bytes"])

    def test_available_memory_and_cap(self):
        a = estimate_residency(self.sizes, 18, 30 * GIB, 40000)
        b = estimate_residency(self.sizes, 18, 25 * GIB, 40000)
        self.assertLess(b["count"], a["count"])
        self.assertEqual(estimate_residency(self.sizes, 10, 30 * GIB, 40000)["count"], 10)
        self.assertEqual(workspace_budget(1), 5 * GIB)

    def test_invalid_inputs(self):
        for sizes, cap, free, tokens in (([], 18, GIB, 1), ([0] * 48, 18, GIB, 1), (self.sizes, 19, GIB, 1), (self.sizes, 18, -1, 1), (self.sizes, 18, GIB, 0)):
            with self.assertRaises(ValueError):
                estimate_residency(sizes, cap, free, tokens)


if __name__ == "__main__":
    unittest.main()
