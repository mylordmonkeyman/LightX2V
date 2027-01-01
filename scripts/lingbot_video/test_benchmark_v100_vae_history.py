import importlib.util
import unittest

from benchmark_v100_vae_history import VARIANTS, pack_history
from benchmark_v100_vae_padding import overview


class HistoryTests(unittest.TestCase):
    def test_overview(self):
        row = {
            "cold_s": 12,
            "warm_median_s": 11,
            "decoded_sha256": "anchor",
            "frame_difference": {"exact": True},
            "matches_phase54": True,
            "timings": [{"matches_first": True}],
        }
        results = {"market": {"control": row, "packed-history": dict(row, cold_s=10, warm_median_s=10)}}
        result = overview(results, VARIANTS)["packed-history"]
        self.assertEqual(result["median_cold_speedup"], 1.2)
        self.assertTrue(result["all_raw_exact"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_pack_history(self):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(10)
        for memory_format in (torch.contiguous_format, torch.channels_last_3d):
            for t in (1, 2, 4):
                x = torch.randn(1, 8, t, 5, 7).contiguous(memory_format=memory_format)
                for history in (0, 1, 2):
                    for cache_t in (0, 1, 2, 3):
                        cache = torch.randn(1, 8, cache_t, 5, 7).contiguous(memory_format=memory_format) if cache_t else None
                        expected = x.half()
                        pad = history
                        if cache is not None and history:
                            expected = torch.cat((cache.half(), expected), dim=2)
                            pad -= cache_t
                        expected = F.pad(expected, (0, 0, 0, 0, pad, 0)).contiguous(memory_format=torch.channels_last_3d)
                        packed = pack_history(x, cache, history)
                        self.assertTrue(torch.equal(expected, packed))
                        self.assertTrue(packed.is_contiguous(memory_format=torch.channels_last_3d))


if __name__ == "__main__":
    unittest.main()
