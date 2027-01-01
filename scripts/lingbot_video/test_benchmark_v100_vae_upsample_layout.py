import importlib.util
import unittest

from benchmark_v100_vae_padding import overview
from benchmark_v100_vae_upsample_layout import VARIANTS, install_variant, upsample_nhwc


class UpsampleLayoutTests(unittest.TestCase):
    def test_overview(self):
        row = {
            "cold_s": 12,
            "warm_median_s": 11,
            "decoded_sha256": "anchor",
            "frame_difference": {"exact": True},
            "matches_phase54": True,
            "timings": [{"matches_first": True}],
        }
        candidate = dict(row, cold_s=10, warm_median_s=10, decoded_sha256="changed")
        result = overview({"market": {"control": row, "upsample-nhwc": candidate}}, VARIANTS)["upsample-nhwc"]
        self.assertAlmostEqual(result["median_cold_speedup"], 1.2)
        self.assertFalse(result["all_replay_rgb24_exact"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_wrapped_upsample(self):
        import torch
        from torch import nn

        x = torch.randn(2, 8, 5, 7)
        up = nn.Upsample(scale_factor=2, mode="nearest-exact")
        expected = up(x)
        y = upsample_nhwc(up.forward)(x)
        self.assertTrue(torch.equal(y, expected))
        self.assertTrue(y.is_contiguous(memory_format=torch.channels_last))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_install_only_spatial(self):
        import torch
        from torch import nn

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                unit = nn.Module()
                unit.resample = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest-exact"), nn.Conv2d(8, 4, 3, padding=1))
                self.upsamplers = nn.ModuleList([unit])

        model = nn.Module()
        model.decoder = nn.Module()
        model.decoder.up_blocks = nn.ModuleList([Block() for _ in range(3)])
        model.decoder.attention = nn.Conv2d(8, 8, 1)
        x = torch.randn(2, 8, 5, 7)
        seq = model.decoder.up_blocks[0].upsamplers[0].resample
        expected = seq(x)
        self.assertEqual(install_variant(model, "control"), 0)
        self.assertEqual(install_variant(model, "upsample-nhwc"), 3)
        self.assertEqual(seq[1].weight.dtype, torch.float32)
        self.assertTrue(seq[1].weight.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(model.decoder.attention.weight.is_contiguous())
        torch.testing.assert_close(seq(x), expected, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
