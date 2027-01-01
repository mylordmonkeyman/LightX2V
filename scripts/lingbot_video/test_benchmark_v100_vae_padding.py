import importlib.util
import unittest

from benchmark_v100_vae_padding import causal_forward, frame_difference, overview


def row(cold, warm, exact=True):
    return {
        "cold_s": cold,
        "warm_median_s": warm,
        "decoded_sha256": "baseline" if exact else "changed",
        "frame_difference": {"exact": exact},
        "matches_phase54": exact,
        "timings": [{"matches_first": True}],
    }


class PaddingTests(unittest.TestCase):
    def test_overview_keeps_deviation(self):
        results = {
            "market": {"control": row(12, 10), "implicit-spatial-cl": row(9, 8, False)},
            "fox": {"control": row(12, 10), "implicit-spatial-cl": row(9, 8)},
        }
        result = overview(results)["implicit-spatial-cl"]
        self.assertEqual(result["prompts"], 2)
        self.assertAlmostEqual(result["median_cold_speedup"], 12 / 9)
        self.assertAlmostEqual(result["median_warm_speedup"], 10 / 8)
        self.assertFalse(result["all_replay_rgb24_exact"])
        self.assertFalse(result["all_raw_exact"])
        self.assertTrue(result["all_controls_match_phase54"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_causal_padding_and_cached_history(self):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(5)
        conv = torch.nn.Conv3d(4, 8, 3, padding=0)
        conv._padding = (1, 1, 1, 1, 2, 0)
        x = torch.randn(1, 4, 4, 7, 9)
        for cache in (None, torch.randn(1, 4, 1, 7, 9), torch.randn(1, 4, 2, 7, 9)):
            pad = list(conv._padding)
            data = x
            if cache is not None:
                data = torch.cat((cache, x), dim=2)
                pad[4] -= cache.shape[2]
            expected = conv(F.pad(data, pad))
            for implicit in (False, True):
                torch.testing.assert_close(causal_forward(conv, x, cache, implicit), expected, atol=2e-6, rtol=2e-5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_frame_difference(self):
        import torch

        a = torch.zeros(2, 3, 4, 3)
        b = a.clone()
        self.assertTrue(frame_difference(a, b)["exact"])
        b[0, 0, 0, 0] = 1
        result = frame_difference(a, b)
        self.assertFalse(result["exact"])
        self.assertAlmostEqual(result["changed_fraction"], 1 / a.numel())
        self.assertEqual(result["max_error_255"], 255)


if __name__ == "__main__":
    unittest.main()
