import json
import unittest

from benchmark_v100_long_profile import ATTENTION_STAGES, OTHER_STAGES, parse_profile, request_digest


def fixture():
    stages = {name: {"calls": 48, "seconds": 0.048, "per_block_ms": [1.0] * 48} for name in (*ATTENTION_STAGES, *OTHER_STAGES)}
    return [{"tokens": 39615, "blocks": 48, "stages": stages} for _ in range(4)]


def as_log(steps):
    return "\n".join("LingBot breakdown profile: " + json.dumps(step) for step in steps)


class Phase45ProfileTests(unittest.TestCase):
    def test_profile_coverage_and_totals(self):
        result = parse_profile(as_log(fixture()), 39615)
        self.assertEqual(result["totals"]["attention_kernel"]["calls"], 192)
        self.assertAlmostEqual(result["totals"]["attention_kernel"]["seconds"], 0.192)
        self.assertAlmostEqual(result["attention_s"], 0.192 * len(ATTENTION_STAGES))
        self.assertGreater(result["kernel_effective_tflops"], 0)

    def test_wrong_token_count(self):
        with self.assertRaises(RuntimeError):
            parse_profile(as_log(fixture()), 20896)

    def test_missing_step_or_bad_stage(self):
        with self.assertRaises(RuntimeError):
            parse_profile(as_log(fixture()[:3]), 39615)
        steps = fixture()
        del steps[0]["stages"]["attention_kernel"]
        with self.assertRaises(RuntimeError):
            parse_profile(as_log(steps), 39615)

    def test_bad_per_block_samples(self):
        steps = fixture()
        steps[0]["stages"]["attention_kernel"]["per_block_ms"][0] = -1.0
        with self.assertRaises(RuntimeError):
            parse_profile(as_log(steps), 39615)

    def test_request_digest_ignores_only_output_path(self):
        self.assertEqual(request_digest({"seed": 1, "save_result_path": "a"}), request_digest({"seed": 1, "save_result_path": "b"}))
        self.assertNotEqual(request_digest({"seed": 1}), request_digest({"seed": 2}))


if __name__ == "__main__":
    unittest.main()
