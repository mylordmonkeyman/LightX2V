import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_v100_auto_residency as auto


def failure_log(cap, count, error):
    return f"LingBot automatic residency plan: {json.dumps({'cap': cap, 'count': count})}\n{error}"


SOLVER_ERROR = "RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling `cusolverDnCreate(handle)`"


class AutoRecoveryTests(unittest.TestCase):
    def test_retry_specific_memory_errors(self):
        self.assertEqual(auto.retry_cap(failure_log(18, 16, SOLVER_ERROR), 18), 14)
        self.assertEqual(auto.retry_cap(failure_log(14, 12, "torch.OutOfMemoryError: CUDA out of memory"), 14), 10)
        self.assertEqual(auto.retry_cap(failure_log(2, 1, SOLVER_ERROR), 2), 0)
        self.assertIsNone(auto.retry_cap(failure_log(18, 0, SOLVER_ERROR), 18))
        self.assertIsNone(auto.retry_cap(failure_log(18, 16, "Decoded RGB24 mismatch"), 18))
        self.assertIsNone(auto.retry_cap(SOLVER_ERROR, 18))
        self.assertIsNone(auto.retry_cap(failure_log(18, 16, SOLVER_ERROR), 14))

    def test_fresh_retry_and_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp) / "auto"
            caps = []
            request = {"seed": 17}

            def run(path, config, req, name, gpu, ref, expected_frames):
                self.assertEqual(req, request)
                cap = config["lingbot_reference_resident_blocks"]
                caps.append(cap)
                path.mkdir()
                if len(caps) == 1:
                    (path / "combined.log").write_text(failure_log(cap, 16, SOLVER_ERROR))
                    return {"accepted": False, "error": "Inference exited 1"}
                return {"accepted": True}

            with patch.object(auto.sweep, "run_one", side_effect=run):
                result = auto.run_auto(work, {"lingbot_reference_resident_blocks": 18}, request, {}, {}, 193)
            self.assertEqual(caps, [18, 14])
            self.assertEqual(result["attempted_cap"], 14)
            self.assertTrue((work.parent / "auto-attempt1-failed" / "combined.log").is_file())
            self.assertTrue(result["accepted"])

    def test_reuse_fixed_requires_matching_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "old"
            old = source / "market-193" / "fixed"
            old.mkdir(parents=True)
            record = {"accepted": True, "video_completed": True, "decoded_sha256": "anchor"}
            previous = {"results": {"market-193": {"fixed": record}}}
            request = {"seed": 10, "num_frames": 193, "save_result_path": "old"}
            config = {"lingbot_reference_resident_blocks": 12}
            for filename, payload in (("summary.json", record), ("request.json", request), ("config.json", config)):
                (old / filename).write_text(json.dumps(payload))
            (old / "candidate.mp4").touch()
            work = Path(temp) / "new" / "fixed"
            with patch.object(auto.bench, "inspect_video", return_value="anchor"):
                result = auto.reuse_fixed(source, work, previous, "market-193", config, dict(request, save_result_path="new"), 193)
                self.assertEqual(result["reused_from"], str(old))
                self.assertTrue((work / "candidate.mp4").exists())
                with self.assertRaises(RuntimeError):
                    auto.reuse_fixed(source, work, previous, "market-193", config, dict(request, seed=11), 193)


if __name__ == "__main__":
    unittest.main()
