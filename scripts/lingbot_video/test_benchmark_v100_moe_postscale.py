import importlib.util
import unittest

from benchmark_v100_moe_postscale import CASES, FUSED_CASES, FUSED_PAIRS, PAIRS, encode_group, overview, payload_bytes


class PostscaleTests(unittest.TestCase):
    def test_matched_cases(self):
        self.assertEqual(len(CASES), 10)
        shapes = [(128, 768, 2048), (128, 768, 2048), (128, 2048, 768)]
        self.assertEqual(payload_bytes(shapes, None), 1207959552)
        self.assertEqual(payload_bytes(shapes, 32), 641728512)
        self.assertEqual(payload_bytes(shapes, 64), 622854144)
        self.assertEqual(payload_bytes(shapes, 0), 605814784)
        for candidate, control in PAIRS.items():
            self.assertEqual(payload_bytes(shapes, CASES[candidate][0]), payload_bytes(shapes, CASES[control][0]))

    def test_fused_matched_cases(self):
        self.assertEqual(len(FUSED_CASES), 5)
        for name, control in FUSED_PAIRS.items():
            self.assertEqual(FUSED_CASES[name], FUSED_CASES[control])
            self.assertEqual(FUSED_CASES[name][0], 0)
        rows = {
            name: {
                "quality": {"finite": True, "repeat_exact": True, "relative_rmse": 0.01, "cosine": 0.99},
                "weight_bytes": 100,
                "expanded_weight_workspace_bytes": 0 if name in FUSED_PAIRS else 10,
                "median_ms": {"resident": 2 if name in FUSED_PAIRS else 4, "staged": 5},
            }
            for name in FUSED_CASES
        }
        result = overview({"market": {"replay": {"results": rows}}}, fused_replay=True)
        for name, control in FUSED_PAIRS.items():
            self.assertEqual(result[name]["matched_control"], control)
            self.assertEqual(result[name]["speedup_vs_matched"]["resident"], 2.0)

    def test_overview_pairs(self):
        rows = {}
        for name in CASES:
            rows[name] = {
                "quality": {"finite": True, "repeat_exact": True, "relative_rmse": 0.01, "cosine": 0.99},
                "weight_bytes": 100,
                "expanded_weight_workspace_bytes": 10,
                "median_ms": {"resident": 2 if name.endswith("bounded") else 4, "staged": 5},
            }
        result = overview({"market": {"replay": {"results": rows}}})
        self.assertEqual(result["int8-channel-post-bounded"]["speedup_vs_matched"]["resident"], 2.0)
        self.assertEqual(result["int8-channel-post-bounded"]["matched_control"], "int8-channel-post")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_g32_quantization(self):
        import torch

        x = torch.arange(128, dtype=torch.float16).reshape(2, 64) / 128
        x[0, :32].zero_()
        q, s = encode_group(x, 32)
        self.assertEqual(tuple(q.shape), (2, 64))
        self.assertEqual(tuple(s.shape), (2, 2))
        self.assertEqual(q.numel() + s.numel() * 2, payload_bytes([x.shape], 32))
        restored = (q.reshape(-1, 32).float() * s.reshape(-1, 1)).reshape_as(x)
        self.assertLess((x.float() - restored).abs().max().item(), 0.005)


if __name__ == "__main__":
    unittest.main()
