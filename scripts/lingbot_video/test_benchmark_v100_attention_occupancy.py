"""CPU-side tests of the Phase 47 source transformation."""

import os
import unittest
from pathlib import Path

import benchmark_v100_attention_occupancy as occupancy


class OccupancyTests(unittest.TestCase):
    def test_rejects_unexpected_source(self):
        with self.assertRaisesRegex(RuntimeError, "source identity"):
            occupancy.generate("not the pinned vendor source", False, 1)

    def test_replace_exact(self):
        self.assertEqual(occupancy.replace_exact("aba", "a", "c", 2), "cbc")
        with self.assertRaises(RuntimeError):
            occupancy.replace_exact("aba", "a", "c")

    def test_derived_geometry_and_barriers(self):
        path = Path(os.environ.get("LINGBOT_PHASE47_TEST_VENDOR", str(occupancy.SOURCE)))
        if not path.is_file():
            self.skipTest("Vendored CUDA source unavailable")
        source = path.read_text()
        for alias, blocks in occupancy.VARIANTS.values():
            with self.subTest(alias=alias, blocks=blocks):
                derived = occupancy.generate(source, alias, blocks)
                start = derived.index("template <int kHeadDim>\nstruct FlashRegPSmem")
                end = derived.index("template <int kHeadDim, bool kCausal>\nOnecatStatus launch_impl", start)
                kernel = derived[start:end]
                self.assertIn("Q[64][kHeadDim]", kernel)
                self.assertIn("K[128][kHeadDim]", kernel)
                self.assertIn("kBN = 128", kernel)
                self.assertIn("(seq + 63) / 64", kernel)
                self.assertIn(f"__launch_bounds__(256, {blocks})", kernel)
                self.assertEqual(kernel.count("p < kQPasses"), 2)
                self.assertEqual(kernel.count("All warps finished reading K."), 2 if alias else 0)
                self.assertEqual(kernel.count("All warps finished reading V."), int(alias))
                self.assertEqual("V[128][kHeadDim]" in kernel, not alias)
                self.assertNotIn("o1.store_half_smem", kernel)
                original_end = source.index("template <int kHeadDim, bool kCausal>\nOnecatStatus launch_impl", start)
                self.assertEqual(derived[:start], source[:start])
                self.assertEqual(derived[end:], source[original_end:])


if __name__ == "__main__":
    unittest.main()
