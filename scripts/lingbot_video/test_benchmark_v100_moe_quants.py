import importlib.util
import unittest

from benchmark_v100_moe_quants import W8A8_NAME, WEIGHT_ONLY_NAMES, encode, packed_bytes, reference_unpack, weight_payload_bytes


class QuantTests(unittest.TestCase):
    def test_payload_sizes(self):
        n = 128 * 768 * 2048 * 3
        self.assertEqual(packed_bytes(n, "fp16"), 1207959552)
        self.assertEqual(packed_bytes(64, "int8-g64"), 66)
        self.assertEqual(packed_bytes(64, "int4-g64"), 34)
        self.assertEqual(packed_bytes(64, "nf4-g64"), 34)
        for size, name in ((63, "fp16"), (64, "unknown")):
            with self.assertRaises(ValueError):
                packed_bytes(size, name)

    def test_w8a8_payload(self):
        shapes = [(128, 768, 2048), (128, 768, 2048), (128, 2048, 768)]
        self.assertEqual(weight_payload_bytes(shapes, W8A8_NAME), 605814784)
        self.assertEqual(weight_payload_bytes(shapes, "fp16"), 1207959552)
        self.assertEqual(weight_payload_bytes([(2, 64)], W8A8_NAME), 136)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_group_quant(self):
        import torch

        weight = torch.linspace(-1, 1, 128).half().reshape(2, 64)
        weight[0].zero_()
        for name in WEIGHT_ONLY_NAMES[1:]:
            q, scales = encode(weight, name)
            self.assertEqual(q.numel() * q.element_size() + scales.numel() * scales.element_size(), packed_bytes(weight.numel(), name))
            unpacked = reference_unpack(q, scales, name).view_as(weight)
            self.assertTrue(torch.isfinite(unpacked).all())
            self.assertTrue(torch.equal(unpacked[0], weight[0]))
            self.assertLess((unpacked - weight).abs().max().item(), 0.16)
            self.assertEqual(unpacked.dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()
