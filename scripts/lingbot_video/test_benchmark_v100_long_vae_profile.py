import json
import unittest

from benchmark_v100_long_vae_profile import overview, parse_profile


def module(kind, calls, ms):
    return {"kind": kind, "calls": calls, "ms": ms, "shapes": [{"calls": calls, "ms": ms}]}


class VaeProfileTests(unittest.TestCase):
    def profile(self):
        return {
            "latent_shape": [1, 16, 25, 30, 52],
            "model_ms": 100,
            "decoder_ms": 80,
            "post_quant_ms": 5,
            "outside_decoder_and_post_quant_ms": 15,
            "category_inclusive_ms": {"conv3d": 60},
            "modules": {
                "model": module("total", 1, 100),
                "decoder": module("total", 25, 80),
                "post_quant_conv": module("post_quant", 1, 5),
                "decoder.conv_in": module("conv3d", 25, 60),
                "decoder.up_blocks.0": module("decoder_stage", 25, 15),
            },
        }

    def parse(self, record):
        return parse_profile("LingBot VAE module profile: " + json.dumps(record))

    def test_valid_and_overview(self):
        record = self.profile()
        self.assertEqual(self.parse(record), record)
        summary = overview({"market": {"profile": record}})
        self.assertEqual(summary["median_ms"]["model_ms"], 100)
        self.assertEqual(summary["median_category_inclusive_ms"]["conv3d"], 60)

    def test_reject_invalid_coverage_and_timing(self):
        record = self.profile()
        record["latent_shape"][2] = 13
        with self.assertRaises(RuntimeError):
            self.parse(record)
        record = self.profile()
        record["modules"]["decoder"]["calls"] = 24
        with self.assertRaises(RuntimeError):
            self.parse(record)
        record = self.profile()
        record["modules"]["decoder.conv_in"]["shapes"][0]["ms"] = 61
        with self.assertRaises(RuntimeError):
            self.parse(record)


if __name__ == "__main__":
    unittest.main()
