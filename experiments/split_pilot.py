"""Archive the approved split audit and training passage summaries."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from probabilistic_lm.data import split_passages


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run(config, output):
    raw = Path(config["source"]).read_bytes()
    if sha256(raw).hexdigest() != config["source_sha256"]:
        raise ValueError("source checksum mismatch")
    splits = split_passages(raw, tuple(config["cut_percentages"]))

    passages = []
    occurrences = defaultdict(list)
    split_summary = {}
    next_byte = 0

    for split, ranges in splits.items():
        first, last = ranges[0][0], ranges[-1][1]
        split_summary[split] = {
            "start_byte": first, "stop_byte": last,
            "share": (last - first) / len(raw), "passages": len(ranges),
        }
        for start, stop in ranges:
            if start != next_byte or not start < stop <= len(raw):
                raise ValueError("passage ranges must cover the corpus exactly")
            next_byte = stop
            passage_id = len(passages) + 1
            passage = raw[start:stop]
            code_points = len(passage.decode("utf-8")) if split == "train" else None
            passages.append((passage_id, split, start, stop, code_points))
            occurrences[passage].append({"passage_id": passage_id, "split": split})
    if next_byte != len(raw):
        raise ValueError("passage ranges must cover the corpus exactly")

    duplicates = [
        {"sha256": sha256(passage).hexdigest(), "occurrences": locations}
        for passage, locations in occurrences.items()
        if len({location["split"] for location in locations}) > 1
    ]
    with (output / "passages.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["passage_id", "split", "start_byte", "stop_byte",
                         "train_bytes", "train_code_points"])
        for passage_id, split, start, stop, code_points in passages:
            train_bytes = stop - start if split == "train" else None
            writer.writerow([passage_id, split, start, stop, train_bytes, code_points])

    train_bytes = [stop - start for _, split, start, stop, _ in passages if split == "train"]
    train_code_points = [length for *_, length in passages if length is not None]
    length_summary = {}
    for unit, lengths in (("bytes", train_bytes), ("code_points", train_code_points)):
        p10, median, p90 = np.percentile(
            lengths, [10, 50, 90],
            method=config["percentile_method"],
        )
        length_summary[unit] = {"p10": float(p10), "median": float(median), "p90": float(p90)}

    continuous_pairs = sum(train_code_points) - 1
    removed = len(train_code_points) - 1
    return {
        "splits": split_summary,
        "cross_split_duplicate_groups": len(duplicates),
        "cross_split_duplicates": duplicates,
        "train_lengths": length_summary,
        "train_character_adjacency": {
            "continuous_pairs": continuous_pairs,
            "within_chunk_pairs": continuous_pairs - removed,
            "removed_pairs": removed,
            "removed_share": removed / continuous_pairs,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    revision = subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
                              capture_output=True, text=True, check=False)
    record = {
        "command": ["env", "PYTHONPATH=src", *sys.orig_argv],
        "revision": revision.stdout.strip() or None,
        "dirty": bool(subprocess.check_output(["git", "status", "--short"], text=True).strip()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "code_sha256": {
            name: sha256(Path(name).read_bytes()).hexdigest()
            for name in ("src/probabilistic_lm/data.py", "experiments/split_pilot.py")
        },
    }
    summary = {"run": record}
    try:
        config_bytes = args.config.read_bytes()
        record["config_sha256"] = sha256(config_bytes).hexdigest()
        config = json.loads(config_bytes)
        summary["config"] = config
        summary.update(run(config, args.output))
        record["status"] = "passed"
    except Exception as error:
        record["status"] = "failed"
        record["error"] = repr(error)
        raise
    finally:
        record["seconds"] = time.monotonic() - started
        write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
