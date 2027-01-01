import json
import unittest
from pathlib import Path

from benchmark_v100_attention_counters import KERNEL, REPEATS, SECTIONS, parse_replay, profile_cli


class CounterReplayTests(unittest.TestCase):
    def result(self, counters=False):
        return {
            "exact": True,
            "finite": True,
            "tokens": 39615,
            "counter_replay": counters,
            "adapter_times_ms": [] if counters else [210.0] * REPEATS,
        }

    def test_clean_and_counter_replays(self):
        for counters in (False, True):
            record = self.result(counters)
            self.assertEqual(parse_replay("Phase 46 replay result: " + json.dumps(record), 39615, counters), record)

    def test_bad_replay(self):
        record = self.result()
        record["exact"] = False
        with self.assertRaises(RuntimeError):
            parse_replay("Phase 46 replay result: " + json.dumps(record), 39615)

    def test_profile_filter_and_sections(self):
        cli = profile_cli("/cuda/bin/ncu", Path("input.pt"), 39615, Path("report"))
        self.assertIn(KERNEL, cli)
        self.assertEqual(cli[cli.index("--launch-skip") + 1], "2")
        self.assertEqual(cli[cli.index("--launch-count") + 1], "1")
        for section in SECTIONS:
            self.assertIn(section, cli)
        self.assertIn("--counter-replay", cli)


if __name__ == "__main__":
    unittest.main()
