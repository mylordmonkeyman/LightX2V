import unittest

from benchmark_v100_vae_history_video import CANDIDATE, CONTROL, history_coverage
from benchmark_v100_vae_padding_video import vae_comparison


class HistoryVideoTests(unittest.TestCase):
    def test_coverage(self):
        log = "LingBot VAE packed history: causal Conv3d count=33"
        self.assertEqual(history_coverage(log, True), [33])
        self.assertEqual(history_coverage("", False), [])
        for text, enabled in ((log, False), ("", True), (log + "\n" + log, True)):
            with self.assertRaises(RuntimeError):
                history_coverage(text, enabled)

    def test_vae_comparison(self):
        def row(t):
            return {"video_completed": True, "accepted": True, "timings_s": {"Run VAE Decoder": [t]}}

        pairs = {p: {CONTROL: row(12), CANDIDATE: row(11.5)} for p in ("market", "fox", "sailboat")}
        result = vae_comparison(pairs, CONTROL, CANDIDATE)
        self.assertTrue(result["all_exact_accepted"])
        self.assertEqual(result["median_seconds_saved"], 0.5)
        pairs["fox"][CANDIDATE]["accepted"] = False
        self.assertFalse(vae_comparison(pairs, CONTROL, CANDIDATE)["all_exact_accepted"])


if __name__ == "__main__":
    unittest.main()
