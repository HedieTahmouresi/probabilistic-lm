"""Section 1: Tokenization, corpus statistics, mutual information across lags, and Zipf's law."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from probabilistic_lm.data import load_text, split_passages, split_train_val_test
from probabilistic_lm.statistics import (
    conditional_entropy,
    conditional_probability,
    count_lag_pairs,
    count_tokens,
    entropy,
    indicator_covariance,
    joint_probability,
    lexical_ranks,
    mutual_information,
    sequence_length_stats,
    token_probabilities,
)
from probabilistic_lm.tokenization import Vocabulary, tokenize_chars, tokenize_words

DATA_PATH = Path("data/raw/tiny-shakespeare.txt")
OUT_DIR = Path("results/section1")
LAGS = [1, 2, 3, 4, 5, 10]
ZIPF_MIN_RANK = 10
ZIPF_MAX_RANK = 1000


def analyze_tokenizer(name, tokenize_fn, train_passages):
    """Compute marginal and lag statistics on training passages for one tokenizer."""
    tokenized = [tokenize_fn(p) for p in train_passages]
    counts = count_tokens(tokenized)
    probs = token_probabilities(counts)
    vocab = Vocabulary.from_passages(tokenized)
    mean_len, var_len = sequence_length_stats(tokenized)
    token_entropy = entropy(probs.values())

    # Use the two most frequent tokens as our indicator covariance pair.
    tok_x, tok_y = vocab.source_tokens[0], vocab.source_tokens[1]

    lag_rows = []
    for lag in LAGS:
        pairs = count_lag_pairs(tokenized, lag)
        lag_rows.append({
            "tokenizer": name,
            "lag": lag,
            "num_pairs": sum(pairs.values()),
            "cond_entropy_bits": conditional_entropy(pairs),
            "mi_bits": mutual_information(pairs),
            "joint_xy": joint_probability(pairs, tok_x, tok_y),
            "cond_y_given_x": conditional_probability(pairs, tok_x, tok_y),
            "indicator_cov": indicator_covariance(pairs, tok_x, tok_y),
        })

    summary = {
        "total_tokens": sum(counts.values()),
        "vocab_size": len(vocab.source_tokens),
        "mean_length": mean_len,
        "var_length": var_len,
        "entropy_bits": token_entropy,
        "top_two_tokens": [tok_x, tok_y],
        "top_two_counts": [counts[tok_x], counts[tok_y]],
        "lags": lag_rows,
    }
    lengths = [len(p) for p in tokenized]
    return summary, counts, lengths


def fit_and_plot_zipf(word_counts, out_dir):
    """Fit a line to log10(frequency) vs. log10(rank) over ranks 10-1000 and plot Zipf's law."""
    ranked = lexical_ranks(word_counts)
    ranks = np.arange(1, len(ranked) + 1)
    freqs = np.array([count for _, count in ranked], dtype=float)

    mask = (ranks >= ZIPF_MIN_RANK) & (ranks <= ZIPF_MAX_RANK)
    log_r = np.log10(ranks[mask])
    log_f = np.log10(freqs[mask])
    slope, intercept = np.polyfit(log_r, log_f, 1)
    fitted = slope * log_r + intercept
    r_squared = 1.0 - np.sum((log_f - fitted) ** 2) / np.sum((log_f - log_f.mean()) ** 2)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(ranks, freqs, ".", markersize=3, alpha=0.7, label="Observed words")
    ax.loglog(ranks[mask], 10 ** fitted, "-", linewidth=2,
              label=f"OLS fit (ranks {ZIPF_MIN_RANK}-{ZIPF_MAX_RANK}): slope={slope:.2f}")
    ax.set_xlabel("Word rank")
    ax.set_ylabel("Training frequency")
    ax.set_title("Zipf's Law on Tiny Shakespeare (Training Split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "zipf.png", dpi=150)
    plt.close(fig)

    return {
        "num_lexical_types": len(ranked),
        "fit_rank_range": [ZIPF_MIN_RANK, ZIPF_MAX_RANK],
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
    }


def plot_lengths_and_lags(lengths_by_tok, summaries, out_dir):
    """Save passage-length ECDF and lag mutual information plots."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, lengths in lengths_by_tok.items():
        sorted_len = np.sort(lengths)
        ecdf = np.arange(1, len(sorted_len) + 1) / len(sorted_len)
        ax.plot(sorted_len, ecdf, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("Passage length (tokens)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title("Training Passage Length Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "passage_lengths.png", dpi=150)
    plt.close(fig)

    fig, (ax_mi, ax_h) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for name, info in summaries.items():
        lags = [row["lag"] for row in info["lags"]]
        mis = [row["mi_bits"] for row in info["lags"]]
        cond_hs = [row["cond_entropy_bits"] for row in info["lags"]]
        ax_mi.plot(lags, mis, "o-", label=name)
        ax_h.plot(lags, cond_hs, "o-", label=name)

    ax_mi.set_ylabel("Mutual Information I(X; Y) (bits)")
    ax_mi.set_title("Within-Passage Dependence Across Lags")
    ax_mi.legend()
    ax_h.set_xlabel("Lag k (token positions)")
    ax_h.set_ylabel("Conditional Entropy H(Y | X) (bits)")
    ax_h.set_xticks(LAGS)
    fig.tight_layout()
    fig.savefig(out_dir / "lag_mi.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    text = load_text(DATA_PATH)
    passages = split_passages(text)
    splits = split_train_val_test(passages, train_ratio=0.8, val_ratio=0.1)
    train_passages = splits["train"]

    split_summary = {
        name: {
            "passages": len(part),
            "chars": sum(len(p) for p in part),
            "share": sum(len(p) for p in part) / len(text),
        }
        for name, part in splits.items()
    }

    summaries = {}
    lengths_by_tok = {}
    all_lag_rows = []
    word_counts = None

    for name, fn in [("character", tokenize_chars), ("word", tokenize_words)]:
        info, counts, lengths = analyze_tokenizer(name, fn, train_passages)
        summaries[name] = info
        lengths_by_tok[name] = lengths
        all_lag_rows.extend(info["lags"])
        if name == "word":
            word_counts = counts

    zipf_stats = fit_and_plot_zipf(word_counts, OUT_DIR)
    plot_lengths_and_lags(lengths_by_tok, summaries, OUT_DIR)

    # Save clean CSV and JSON outputs.
    with (OUT_DIR / "lag_stats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_lag_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_lag_rows)

    output = {
        "dataset": str(DATA_PATH),
        "splits": split_summary,
        "tokenizers": summaries,
        "zipf": zipf_stats,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    # Print quick overview.
    print("Splits:", {k: v["passages"] for k, v in split_summary.items()})
    for name, info in summaries.items():
        print(
            f"[{name}] tokens={info['total_tokens']:,}, vocab={info['vocab_size']:,}, "
            f"mean_len={info['mean_length']:.2f}, var_len={info['var_length']:.2f}, "
            f"H={info['entropy_bits']:.4f} bits"
        )
    print(f"[zipf] slope={zipf_stats['slope']:.4f}, R^2={zipf_stats['r_squared']:.4f}")
    print(f"Saved outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
