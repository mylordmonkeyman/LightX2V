import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import benchmark_v100_attention_sparsity as phase
from attention_sparsity import query_samples, sample_head, summarize_selection


class SparsityTests(unittest.TestCase):
    def test_sample_video_and_text(self):
        samples = query_samples(37440, 39615)
        self.assertEqual(len(samples), 4)
        for region, start, ids in samples:
            self.assertEqual(start % 128, 0)
            self.assertEqual(len(ids), 16)
            self.assertEqual(len(set(ids)), 16)
            self.assertTrue(all(start <= index < start + 128 for index in ids))
            self.assertTrue(all((index < 37440) == (region == "video") for index in ids))

    def test_coverage_and_aggregation(self):
        grid = [4, 8, 16]
        n_video = 512
        tokens = 576
        selection = {"tile_fraction": 0.5, "key_fraction": 0.5, "mean_mass": 0.99, "min_mass": 0.97, "relative_l2": 0.01}
        rows = [
            dict(
                step=step,
                block=block,
                head=head,
                region=region,
                query_tile_start=start,
                query_indices=ids,
                tokens=tokens,
                grid=grid,
                n_video=n_video,
                dense_reference_relative_l2=0.001,
                locality={"text_mass": 0.25},
                selections={method: selection for method in phase.METHODS},
            )
            for step in range(4)
            for block in phase.BLOCKS
            for head in range(16)
            for region, start, ids in query_samples(n_video, tokens)
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "samples.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            data = phase.read_samples(path, tokens)
            self.assertEqual(len(data), 768)
            self.assertEqual(phase.summarize(data)["video"]["observations"], 576)
            phase.save(Path(temp), {"results": {}}, {97: data})
            self.assertTrue((Path(temp) / "policy-summary.csv").is_file())
            path.write_text("\n".join(json.dumps(r) for r in rows[:-1] + rows[:1]))
            with self.assertRaises(RuntimeError):
                phase.read_samples(path, tokens)

    def test_undefined_errors(self):
        self.assertEqual(phase.stats([None, None]), {"count": 0, "missing": 2})
        self.assertEqual(phase.stats([None, 0.1, 0.2])["median"], 0.15000000000000002)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_tensor_math(self):
        import torch

        prob = torch.tensor([[0.6, 0.3, 0.1, 0.0]])
        v = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        dense = prob @ v
        result = summarize_selection(prob, v, dense, torch.tensor([True, False]), 2)
        self.assertAlmostEqual(result["mean_mass"], 0.9, places=6)
        self.assertAlmostEqual(result["relative_l2"], abs(1.2 / 0.9 - 1.5) / 1.5, places=6)
        q = torch.zeros(28, 4)
        k = torch.zeros_like(q)
        v = torch.arange(28.0)[:, None].expand(-1, 4).contiguous()
        ref = v.mean(dim=0).expand_as(q)
        rows = sample_head(q, k, v, ref, 24, (3, 2, 4), query_samples(24, 28, tile=4, rows=2), tile=4)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertAlmostEqual(row["dense_reference_relative_l2"], 0.0, places=6)
            self.assertAlmostEqual(row["selections"]["oracle-0.9999"]["tile_fraction"], 1.0)
            self.assertAlmostEqual(row["selections"]["oracle-0.9999"]["relative_l2"], 0.0, places=6)
        self.assertEqual(rows[-1]["selections"]["temporal-1"]["tile_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
