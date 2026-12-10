"""Exercise the full Section 1 runner on a small, independent corpus."""

import csv
import gzip
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.tokenization_study import collect_evidence


class TokenizationStudyTest(unittest.TestCase):
    def test_artifacts_match_training_fixture(self):
        raw = b"B A B\n\nFOX\n\nEOS"
        with TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "fixture.txt"
            source.write_bytes(raw)
            config = {
                "source": str(source), "source_sha256": sha256(raw).hexdigest(),
                "cut_percentages": [47, 80], "training_stop": 7, "training_passages": 1,
                "lags": [1, 2], "zipf_rank_min": 10, "zipf_rank_max": 1000,
                "zipf_min_count": 5,
            }
            summary = {}
            collect_evidence(config, output, summary)
            self.assertEqual(summary["training"]["stop_byte"], 7)
            self.assertEqual(summary["tokenizers"]["character"]["lags"][0]["pairs"], 6)
            self.assertEqual(summary["tokenizers"]["word"]["lags"][0]["pairs"], 5)
            self.assertIsNone(summary["zipf_fit"])
            with (output / "tokens.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertNotIn("FOX", {row["token"] for row in rows})
            with gzip.open(output / "lag_pairs.csv.gz", "rt", newline="", encoding="utf-8") as file:
                rows = [row for row in csv.DictReader(file)
                        if row["tokenizer"] == "word" and row["lag"] == "1"]
            self.assertEqual(sum(int(row["count"]) for row in rows), 5)
            self.assertAlmostEqual(sum(float(row["joint"]) for row in rows), 1.0, delta=1e-12)
            for name in ("lengths", "lag_mi", "zipf"):
                self.assertTrue((output / f"{name}.png").read_bytes().startswith(b"\x89PNG"))
