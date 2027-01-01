import unittest

from benchmark_v100_vae_padding_video import CANDIDATE, CONTROL, padding_coverage, vae_comparison


class PaddingVideoTests(unittest.TestCase):
    def test_coverage(self):
        row = "LingBot VAE implicit spatial padding: causal Conv3d count=33"
        self.assertEqual(padding_coverage(row, True), [33])
        self.assertEqual(padding_coverage("", False), [])
        for log, enabled in ((row, False), ("", True), (row + "\n" + row, True)):
            with self.assertRaises(RuntimeError):
                padding_coverage(log, enabled)

    def test_vae_comparison(self):
        def row(t, accepted=True):
            return {"video_completed": True, "accepted": accepted, "timings_s": {"Run VAE Decoder": [t]}}

        result = {prompt: {CONTROL: row(12), CANDIDATE: row(11)} for prompt in ("market", "fox", "sailboat")}
        self.assertTrue(vae_comparison(result)["all_exact_accepted"])
        self.assertAlmostEqual(vae_comparison(result)["median_paired_speedup"], 12 / 11)
        result["fox"][CANDIDATE]["accepted"] = False
        self.assertFalse(vae_comparison(result)["all_exact_accepted"])


if __name__ == "__main__":
    unittest.main()
