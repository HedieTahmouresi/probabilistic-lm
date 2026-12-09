"""Check that each fixture score is saved at the correct position."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.score_smoke import write_scores


class ScoreSmokeTest(unittest.TestCase):
    def test_saved_scores(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "scores.json"
            write_scores(output)
            artifact = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(artifact["model"], "fixture")
        self.assertEqual(artifact["vocabulary"], ["cat", "dog"])
        rows = artifact["rows"]
        self.assertEqual(len(rows), 2)
        for row, passage_id, position, expected in zip(
            rows, (0, 1), (1, 2), (-1.3862943611198906, -0.6931471805599453)
        ):
            self.assertAlmostEqual(row.pop("log_probability"), expected, delta=1e-12)
            self.assertEqual(row, {
                "split": "fixture",
                "passage_id": passage_id,
                "position": position,
                "observed_token_id": 1,
            })
