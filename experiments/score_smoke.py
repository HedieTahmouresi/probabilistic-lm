"""Save scores for two known targets in a deterministic offline fixture."""

import json
from math import log
from pathlib import Path
from tempfile import mkdtemp


def write_scores(output: Path) -> None:
    """Score only the final token of each fixture passage and save the rows."""
    vocabulary = ["cat", "dog"]
    passages = [(0, 1), (0, 0, 1)]
    predictions = {(0,): (0.75, 0.25), (0, 0): (0.5, 0.5)}
    rows = []
    for passage_id, passage in enumerate(passages):
        observed_token_id = passage[-1]
        distribution = predictions[passage[:-1]]
        rows.append({
            "split": "fixture",
            "passage_id": passage_id,
            "position": len(passage) - 1,
            "observed_token_id": observed_token_id,
            "log_probability": log(distribution[observed_token_id]),
        })

    artifact = {"model": "fixture", "vocabulary": vocabulary, "rows": rows}
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    output = Path(mkdtemp(prefix="setup-step-7-", dir="results")) / "scores.json"
    write_scores(output)
    print(output)
