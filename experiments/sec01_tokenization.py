"""Section 1: Tokenization, corpus statistics, mutual information across lags, and Zipf's law."""

from pathlib import Path
import numpy as np

from common import SHAKESPEARE_PATH, load_shakespeare, save_csv, save_fig, save_json
import matplotlib.pyplot as plt
from probabilistic_lm.statistics import (
    conditional_entropy,
    conditional_probability,
    count_lag_pairs,
    count_tokens,
    entropy,
    indicator_covariance,
    joint_probability,
    lag_marginals,
    lexical_ranks,
    mutual_information,
    sequence_length_stats,
    token_probabilities,
)

OUT_DIR = Path("results/section1")
LAGS = [1, 2, 3, 4, 5, 6, 8, 10]
ZIPF_MIN_RANK = 10
ZIPF_MAX_RANK = 1000


def analyze_tokenizer(name, tok_data):
    """Compute marginal and lag statistics on training passages for one tokenizer."""
    tokenized = tok_data["train_tok"]
    counts = count_tokens(tokenized)
    probs = token_probabilities(counts)
    vocab = tok_data["vocab"]
    mean_len, var_len = sequence_length_stats(tokenized)
    tok_x, tok_y = vocab.source_tokens[0], vocab.source_tokens[1]

    lag_rows = []
    for lag in LAGS:
        pairs = count_lag_pairs(tokenized, lag)
        _, right_counts = lag_marginals(pairs)
        right_probs = token_probabilities(right_counts)
        lag_rows.append({
            "tokenizer": name,
            "lag": lag,
            "num_pairs": sum(pairs.values()),
            "right_entropy_bits": entropy(right_probs.values()),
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
        "entropy_bits": entropy(probs.values()),
        "top_two_tokens": [tok_x, tok_y],
        "top_two_counts": [counts[tok_x], counts[tok_y]],
        "top_two_shares": [probs[tok_x], probs[tok_y]],
        "lags": lag_rows,
    }
    return summary, counts, [len(p) for p in tokenized]


def fit_and_plot_zipf(word_counts):
    """Fit log10(freq) vs. log10(rank) over ranks 10-1000 and save Zipf plot."""
    ranked = lexical_ranks(word_counts)
    ranks = np.arange(1, len(ranked) + 1)
    freqs = np.array([c for _, c in ranked], dtype=float)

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
    ax.set(xlabel="Word rank", ylabel="Training frequency", title="Zipf's Law on Tiny Shakespeare (Train)")
    ax.legend()
    save_fig(fig, OUT_DIR / "zipf.png")

    return {
        "num_lexical_types": len(ranked),
        "fit_rank_range": [ZIPF_MIN_RANK, ZIPF_MAX_RANK],
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
    }


def plot_lengths_and_lags(lengths_by_tok, summaries):
    """Save passage-length ECDF and lag mutual information plots."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, lengths in lengths_by_tok.items():
        s = np.sort(lengths)
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), label=name)
    ax.set_xscale("log")
    ax.set(xlabel="Passage length (tokens)", ylabel="Cumulative fraction", title="Training Passage Length Distribution")
    ax.legend()
    save_fig(fig, OUT_DIR / "passage_lengths.png")

    fig, (ax_mi, ax_h) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for name, info in summaries.items():
        lags = [r["lag"] for r in info["lags"]]
        ax_mi.plot(lags, [r["mi_bits"] for r in info["lags"]], "o-", label=name)
        ax_h.plot(lags, [r["cond_entropy_bits"] for r in info["lags"]], "o-", label=name)
    ax_mi.set(ylabel="Mutual Information I(X; Y) (bits)", title="Within-Passage Dependence Across Lags")
    ax_mi.legend()
    ax_h.set(xlabel="Lag k (token positions)", ylabel="Conditional Entropy H(Y | X) (bits)", xticks=LAGS)
    save_fig(fig, OUT_DIR / "lag_mi.png")


def main():
    data = load_shakespeare()
    text = data["raw_text"]
    split_summary = {
        name: {"passages": len(part), "chars": sum(len(p) for p in part), "share": sum(len(p) for p in part) / len(text)}
        for name, part in data["splits"].items()
    }

    summaries = {}
    lengths_by_tok = {}
    all_lag_rows = []
    word_counts = None
    for name in ("character", "word"):
        info, counts, lengths = analyze_tokenizer(name, data[name])
        summaries[name] = info
        lengths_by_tok[name] = lengths
        all_lag_rows.extend(info["lags"])
        if name == "word":
            word_counts = counts

    zipf_stats = fit_and_plot_zipf(word_counts)
    plot_lengths_and_lags(lengths_by_tok, summaries)

    save_csv(OUT_DIR / "lag_stats.csv", all_lag_rows)
    save_json(OUT_DIR / "summary.json", {
        "dataset": str(SHAKESPEARE_PATH),
        "splits": split_summary,
        "tokenizers": summaries,
        "zipf": zipf_stats,
    })

    print("Splits:", {k: v["passages"] for k, v in split_summary.items()})
    for name, info in summaries.items():
        print(
            f"[{name}] tokens={info['total_tokens']:,}, vocab={info['vocab_size']:,}, "
            f"mean_len={info['mean_length']:.2f}, var_len={info['var_length']:.2f}, H={info['entropy_bits']:.4f} bits"
        )
    print(f"[zipf] slope={zipf_stats['slope']:.4f}, R^2={zipf_stats['r_squared']:.4f}")


if __name__ == "__main__":
    main()
