"""Reproduce the fixed Step 4 pilot from the repository root."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from probabilistic_lm.data import split_passages


def main():
    results = Path("results")
    results.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="setup-step-4-", dir=results))
    print(output)
    summary = {
        "run": {
            "command": "PYTHONPATH=src .venv/bin/python experiments/split_pilot.py",
            "numpy": np.__version__,
            "code_sha256": {
                name: sha256(Path(name).read_bytes()).hexdigest()
                for name in ("src/probabilistic_lm/data.py", "experiments/split_pilot.py")
            },
        },
    }
    try:
        config = json.loads(Path("experiments/split-pilot.json").read_text(encoding="utf-8"))
        summary["config"] = config
        collect_evidence(config, output, summary)
        summary["run"]["status"] = "passed"
    except Exception as error:
        summary["run"].update(status="failed", error=str(error))
        raise
    finally:
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def collect_evidence(config, output, summary):
    raw = Path(config["source"]).read_bytes()
    if sha256(raw).hexdigest() != config["source_sha256"]:
        raise ValueError("source checksum mismatch")

    summary["splits"] = {}
    seen = defaultdict(list)
    train_bytes, train_characters = [], []
    passage_id = next_byte = 0

    with (output / "passages.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["passage_id", "split", "start_byte", "stop_byte",
                         "train_bytes", "train_code_points"])
        for split, ranges in split_passages(raw, tuple(config["cut_percentages"])).items():
            first, last = ranges[0][0], ranges[-1][1]
            summary["splits"][split] = {
                "start_byte": first, "stop_byte": last,
                "share": (last - first) / len(raw), "passages": len(ranges),
            }
            for start, stop in ranges:
                if start != next_byte or not start < stop <= len(raw):
                    raise ValueError("passage ranges must cover the corpus exactly")
                next_byte = stop
                passage_id += 1
                passage = raw[start:stop]
                seen[passage].append({"passage_id": passage_id, "split": split})
                lengths = (None, None)
                if split == "train":
                    lengths = len(passage), len(passage.decode("utf-8"))
                    train_bytes.append(lengths[0])
                    train_characters.append(lengths[1])
                writer.writerow([passage_id, split, start, stop, *lengths])
    if next_byte != len(raw):
        raise ValueError("passage ranges must cover the corpus exactly")

    duplicates = [
        {"sha256": sha256(passage).hexdigest(), "occurrences": locations}
        for passage, locations in seen.items()
        if len({location["split"] for location in locations}) > 1
    ]
    summary["cross_split_duplicates"] = duplicates
    summary["cross_split_duplicate_groups"] = len(duplicates)
    summary["train_lengths"] = {}
    for unit, lengths in (("bytes", train_bytes), ("code_points", train_characters)):
        values = np.percentile(lengths, [10, 50, 90], method=config["percentile_method"])
        summary["train_lengths"][unit] = dict(zip(("p10", "median", "p90"), values.tolist()))

    continuous = sum(train_characters) - 1
    removed = len(train_characters) - 1
    summary["train_character_adjacency"] = {
        "continuous_pairs": continuous,
        "within_chunk_pairs": continuous - removed,
        "removed_pairs": removed,
        "removed_share": removed / continuous,
    }


if __name__ == "__main__":
    main()
