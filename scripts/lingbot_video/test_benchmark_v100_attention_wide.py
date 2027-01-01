"""Phase 49 source transformation invariants."""

import os
import unittest
from pathlib import Path

import benchmark_v100_attention_wide as wide


class WideTests(unittest.TestCase):
    def test_wide_source(self):
        path = Path(os.environ.get("LINGBOT_PHASE47_TEST_VENDOR", str(wide.pilot.SOURCE)))
        if not path.is_file():
            self.skipTest("Vendored CUDA source unavailable")
        source = path.read_text()
        start = source.index("template <int kHeadDim>\nstruct FlashRegPSmem")
        end = source.index("template <int kHeadDim, bool kCausal>\nOnecatStatus launch_impl", start)
        for direct in (False, True):
            with self.subTest(direct=direct):
                derived = wide.generate(source, direct)
                new_end = derived.index("template <int kHeadDim, bool kCausal>\nOnecatStatus launch_impl", start)
                kernel = derived[start:new_end]
                self.assertEqual(source[:start], derived[:start])
                self.assertEqual(source[end:], derived[new_end:])
                for tile in "QKV":
                    self.assertIn(f"{tile}[128][kHeadDim]", kernel)
                for marker in ("kBM = 128", "kBN = 128", "512 / kCols8", "__launch_bounds__(512, 1)", "<<<grid, 512, kSmemBytes, cu>>>", "(seq + 127) / 128"):
                    self.assertIn(marker, kernel)
                self.assertEqual(kernel.count("warp * 8"), 2)
                self.assertNotIn("All warps finished reading", kernel)
                self.assertIn("&sm.V[k0 + v_k_sub][0]", kernel)
                self.assertEqual("uint4 vr[kPasses]" in kernel, not direct)
                self.assertEqual("stage(v_base, kv_tile, true, true)" in kernel, direct)

    def test_reject_unpinned(self):
        with self.assertRaisesRegex(RuntimeError, "source identity"):
            wide.generate("not the vendor", False)


if __name__ == "__main__":
    unittest.main()
