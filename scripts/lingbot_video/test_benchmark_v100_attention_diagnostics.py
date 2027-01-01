"""CPU tests for direct staging transformation and optional FP16 diagnostics."""

import os
import unittest
from pathlib import Path

import benchmark_v100_attention_diagnostics as diagnostics


class DiagnosticsTests(unittest.TestCase):
    def test_direct_source(self):
        path = Path(os.environ.get("LINGBOT_PHASE47_TEST_VENDOR", str(diagnostics.pilot.SOURCE)))
        if not path.is_file():
            self.skipTest("Vendored CUDA source unavailable")
        source = path.read_text()
        derived = diagnostics.generate_direct(source)
        start = derived.index("struct FlashRegPSmem")
        end = derived.index("OnecatStatus launch_impl", start)
        kernel = derived[start:end]
        self.assertIn("Q[64][kHeadDim]", kernel)
        self.assertIn("K[128][kHeadDim]", kernel)
        self.assertIn("__launch_bounds__(256, 2)", kernel)
        self.assertNotIn("uint4 vr[kPasses]", kernel)
        self.assertNotIn("uint4 nk[kPasses]", kernel)
        self.assertNotIn("ld_full(", kernel)
        self.assertNotIn("st_v(", kernel)
        self.assertEqual(kernel.count("stage(v_base,"), 2)
        self.assertEqual(kernel.count("stage(k_base,"), 2)
        self.assertEqual(kernel.count("All warps finished reading K."), 2)
        self.assertEqual(kernel.count("All warps finished reading V."), 1)
        self.assertIn("stage(v_base, full_end, true, false)", kernel)

    def test_fp16_diagnostics(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        reference = torch.zeros((1, 16, 16, 128), dtype=torch.float16)
        output = reference.clone()
        output[0, 0, 0, 0] = -0.0
        output[0, 1, 1, 0] = 2**-24
        output[0, 2, 2, 0] = -(2**-23)
        result = diagnostics.differences(output, reference)
        self.assertEqual(result["bit_mismatches"], 3)
        self.assertEqual(result["value_mismatches"], 2)
        self.assertEqual(result["ulp_1"], 1)
        self.assertEqual(result["ulp_2_to_4"], 1)
        self.assertEqual(result["max_ulp"], 2)
        self.assertEqual(result["bit_mismatches_by_row_mod16"][:3], [1, 1, 1])
        self.assertEqual(result["bit_mismatches_by_head"][:3], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
