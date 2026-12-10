"""Archive the Section 1 training-only descriptive analysis."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import fsum, isclose
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

import matplotlib
from matplotlib.figure import Figure
import numpy as np

from probabilistic_lm.data import split_passages
from probabilistic_lm.statistics import (
    entropy, lag_counts, length_moments, lexical_ranks, token_counts, token_probabilities,
)
from probabilistic_lm.tokenization import FIRST_SOURCE_ID, character_tokens, fit_vocabulary, word_tokens


CONFIG = Path("experiments/tokenization-study.json")


def collect_evidence(config, output, summary):
    """Verify the pinned corpus and save tables and figures for its training span."""
    raw, ranges, training = load_training(config)
    summary["training"] = training
    results, sizes, ranks = analyze_training(raw, ranges, config["lags"], output)
    summary["tokenizers"] = results
    summary["zipf_fit"] = plot_zipf(ranks, config, output)
    plot_lengths_and_lags(sizes, results, config["lags"], output)


def load_training(config):
    raw = Path(config["source"]).read_bytes()
    if sha256(raw).hexdigest() != config["source_sha256"]:
        raise ValueError("source checksum mismatch")
    splits = split_passages(raw, tuple(config["cut_percentages"]))
    ranges = splits["train"]
    stop = ranges[-1][1]
    if stop != config["training_stop"] or len(ranges) != config["training_passages"]:
        raise ValueError("training split disagrees with the approved range")
    training = {
        "stop_byte": stop, "passages": len(ranges), "sha256": sha256(raw[:stop]).hexdigest(),
        "split_sha256": fingerprint(splits),
    }
    return raw, ranges, training


def analyze_training(raw, ranges, lags, output):
    results = {}
    sizes_by_tokenizer = {}
    with (
        (output / "passage_lengths.csv").open("w", newline="", encoding="utf-8") as lengths_file,
        (output / "tokens.csv").open("w", newline="", encoding="utf-8") as tokens_file,
        gzip.open(output / "lag_pairs.csv.gz", "wt", newline="", encoding="utf-8") as pairs_file,
    ):
        lengths = csv.writer(lengths_file)
        tokens = csv.writer(tokens_file)
        pairs = csv.writer(pairs_file)
        lengths.writerow(["tokenizer", "passage_id", "start_byte", "stop_byte", "tokens"])
        tokens.writerow(["tokenizer", "id", "token", "count", "probability"])
        pairs.writerow(["tokenizer", "lag", "left", "right", "count", "joint", "conditional"])
        for name, tokenize in (("character", character_tokens), ("word", word_tokens)):
            passages = [tokenize(raw[start:end]) for start, end in ranges]
            sizes = [len(passage) for passage in passages]
            counts = token_counts(passages)
            probabilities = token_probabilities(counts)
            if counts.total() != sum(sizes) or not isclose(
                fsum(probabilities.values()), 1, rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError(f"{name} source-token counts or probability mass are inconsistent")
            vocabulary = fit_vocabulary(passages).source_tokens
            indicator = vocabulary[:2]
            mean, variance = length_moments(passages)

            sizes_by_tokenizer[name] = sizes
            lengths.writerows(
                (name, index, start, end, size)
                for index, ((start, end), size) in enumerate(zip(ranges, sizes, strict=True))
            )
            tokens.writerows(
                (name, token_id, token, counts[token], probabilities[token])
                for token_id, token in enumerate(vocabulary, start=FIRST_SOURCE_ID)
            )
            results[name] = {
                "source_tokens": counts.total(), "vocabulary_size": len(vocabulary),
                "vocabulary_sha256": fingerprint(vocabulary),
                "mean_length": mean, "length_variance": variance,
                "entropy_bits": entropy(probabilities.values()),
                "indicators": [{"token": token, "count": counts[token]} for token in indicator],
                "lags": analyze_lags(name, passages, lags, indicator, pairs),
            }
            if name == "word":
                ranks = [(rank, token, count)
                         for rank, (token, count) in enumerate(lexical_ranks(counts), start=1)]

    with (output / "lexical_ranks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["rank", "token", "count"])
        writer.writerows(ranks)
    return results, sizes_by_tokenizer, ranks


def analyze_lags(name, passages, lags, indicator, writer):
    rows = []
    for lag in lags:
        table = lag_counts(passages, lag)
        expected = sum(max(len(passage) - lag, 0) for passage in passages)
        if table.total != expected or table.left.total() != expected or table.right.total() != expected:
            raise ValueError(f"{name} pair counts are inconsistent at lag {lag}")
        if expected and not isclose(
            fsum(table.joint(left, right) for left, right in table.pairs),
            1, rel_tol=0, abs_tol=1e-12,
        ):
            raise ValueError(f"{name} joint probabilities fail normalization at lag {lag}")
        writer.writerows(
            (name, lag, left, right, count, table.joint(left, right), table.conditional(left, right))
            for (left, right), count in table.pairs.items()
        )
        rows.append({
            "lag": lag, "pairs": table.total, "observed_pair_types": len(table.pairs),
            "left_entropy_bits": entropy(token_probabilities(table.left).values()) if expected else None,
            "right_entropy_bits": entropy(token_probabilities(table.right).values()) if expected else None,
            "conditional_entropy_bits": table.conditional_entropy(),
            "mi_bits": table.mutual_information(),
            "indicator_covariance": table.covariance(*indicator) if len(indicator) == 2 else None,
        })
    return rows


def plot_lengths_and_lags(sizes, results, lags, output):
    lengths_figure = Figure(figsize=(7, 4))
    lengths_plot = lengths_figure.subplots()
    lag_figure = Figure(figsize=(7, 6), layout="constrained")
    mi_plot, count_plot = lag_figure.subplots(2, 1, sharex=True)
    for name, lengths in sizes.items():
        lengths_plot.ecdf(lengths, label=name)
        lag_rows = results[name]["lags"]
        mi_plot.plot(lags, [row["mi_bits"] for row in lag_rows], "o-", label=name)
        count_plot.plot(lags, [row["pairs"] for row in lag_rows], "o-")
    lengths_plot.set(xlabel="Source tokens per passage", ylabel="Cumulative fraction", xscale="log")
    lengths_plot.legend()
    lengths_figure.savefig(output / "lengths.png", dpi=150, bbox_inches="tight")
    mi_plot.set(ylabel="Mutual information (bits)")
    mi_plot.legend()
    count_plot.set(xlabel="Lag (token positions)", ylabel="Eligible pairs", yscale="log")
    count_plot.set_xticks(lags)
    lag_figure.savefig(output / "lag_mi.png", dpi=150)


def plot_zipf(ranked, config, output):
    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    axes.loglog([rank for rank, _, _ in ranked], [count for _, _, count in ranked],
                ".", markersize=3, label="Observed")
    window = [(rank, count) for rank, _, count in ranked
              if config["zipf_rank_min"] <= rank <= config["zipf_rank_max"]
              and count >= config["zipf_min_count"]]
    fit = None
    if len(window) >= 2:
        ranks, counts = np.asarray(window).T
        x, y = np.log10(ranks), np.log10(counts)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        total_variation = np.sum((y - y.mean()) ** 2)
        fit = {
            "first_rank": int(ranks[0]), "last_rank": int(ranks[-1]), "points": len(window),
            "slope": float(slope), "intercept_log10": float(intercept),
            "r_squared": float(1 - np.sum((y - fitted) ** 2) / total_variation)
            if total_variation else None,
        }
        axes.loglog(ranks, 10**fitted, label="Fit over selected ranks")
    axes.set(xlabel="Lexical word rank", ylabel="Training frequency")
    axes.legend()
    figure.savefig(output / "zipf.png", dpi=150)
    return fit


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def run_metadata():
    source_dir = Path("src/probabilistic_lm")
    code = [Path("experiments/tokenization_study.py"),
            *(source_dir / name for name in ("data.py", "tokenization.py", "statistics.py"))]
    return {
        "command": [sys.executable, *sys.argv],
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "environment": {key: os.environ.get(key) for key in ("PYTHONPATH", "MPLCONFIGDIR")},
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "code_sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in code},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-lag", type=int, help="Add one positive lag to the primary grid.")
    args = parser.parse_args()
    if args.extra_lag is not None and args.extra_lag < 1:
        parser.error("--extra-lag must be positive")

    output = Path(mkdtemp(prefix="s1-training-", dir="results"))
    print(output, flush=True)
    started = perf_counter()
    run = {}
    summary = {"run": run}
    try:
        run.update(run_metadata())
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        if args.extra_lag is not None:
            config["lags"] = sorted(set(config["lags"]) | {args.extra_lag})
        summary["config"] = config
        run["config_sha256"] = fingerprint(config)
        collect_evidence(config, output, summary)
        run["status"] = "passed"
    except Exception as error:
        run.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        run["seconds"] = perf_counter() - started
        run["artifacts"] = {
            path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(output.iterdir())
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
