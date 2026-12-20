"""Section 2: Statistical n-gram models (18 combos, priors, data size, rare tokens, adaptive Bayes)."""

from collections import Counter
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.data import load_text, split_passages, split_train_val_test
from probabilistic_lm.tokenization import (
    BOS_ID,
    EOS_ID,
    UNK_ID,
    Vocabulary,
    add_boundaries,
    tokenize_chars,
    tokenize_words,
)

DATA_PATH = Path("data/raw/tiny-shakespeare.txt")
OUT_DIR = Path("results/section2")

# Same Dirichlet prior alpha=2.0 for MAP (mode, pseudocount=1) and Bayesian (mean, pseudocount=2).
DEFAULT_ALPHA = 2.0
PRIOR_ALPHAS = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
DATA_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
ADAPTIVE_ALPHA = 1.0


def evaluate_model(model, val_passages):
    """Compute validation NLL, perplexity, zero-probability rate, and unseen-context rate."""
    context_len = model.order - 1
    total_targets = 0
    zero_count = 0
    unseen_contexts = 0
    nonzero_nll_sum = 0.0

    for passage in val_passages:
        seq = add_boundaries(passage, model.order)
        for i in range(context_len, len(seq)):
            history = seq[i - context_len : i]
            target = seq[i]
            total_targets += 1

            if not model.is_context_seen(history):
                unseen_contexts += 1

            p = model.prob(target, history)
            if p == 0.0:
                zero_count += 1
            else:
                nonzero_nll_sum -= math.log(p)

    nonzero_targets = total_targets - zero_count
    nonzero_nll = nonzero_nll_sum / nonzero_targets if nonzero_targets > 0 else math.inf
    mean_nll = math.inf if zero_count > 0 else nonzero_nll
    perplexity = math.inf if math.isinf(mean_nll) else math.exp(mean_nll)

    return {
        "num_targets": total_targets,
        "num_contexts": len(model.context_totals),
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "nonzero_mean_nll": nonzero_nll,
        "zero_prob_rate": zero_count / total_targets,
        "unseen_context_rate": unseen_contexts / total_targets,
    }


def run_18_combinations(datasets):
    """Train and evaluate all 18 combinations: 2 tokenizers x 3 orders x 3 estimators."""
    rows = []
    for tok_name, data in datasets.items():
        vocab_size = len(data["vocab"])
        for order in (1, 2, 3):
            for estimator in ("mle", "map", "bayesian"):
                alpha = None if estimator == "mle" else DEFAULT_ALPHA
                model = NGramModel(order, vocab_size, estimator=estimator, alpha=alpha)
                model.fit(data["train"])
                metrics = evaluate_model(model, data["val"])
                rows.append({
                    "tokenizer": tok_name,
                    "order": order,
                    "estimator": estimator,
                    "alpha": alpha,
                    **metrics,
                })
    return rows


def run_prior_sweep(datasets):
    """Evaluate Bayesian predictive models across Dirichlet prior strengths alpha."""
    rows = []
    for tok_name, data in datasets.items():
        vocab_size = len(data["vocab"])
        for order in (1, 2, 3):
            # Fit once with alpha=1.0 and reuse counts by varying self.alpha / self.pseudocount.
            model = NGramModel(order, vocab_size, estimator="bayesian", alpha=1.0)
            model.fit(data["train"])
            for alpha in PRIOR_ALPHAS:
                model.alpha = alpha
                model.pseudocount = alpha
                metrics = evaluate_model(model, data["val"])
                rows.append({
                    "tokenizer": tok_name,
                    "order": order,
                    "alpha": alpha,
                    "mean_nll": metrics["mean_nll"],
                    "perplexity": metrics["perplexity"],
                })
    return rows


def run_data_size_study(datasets):
    """Evaluate how training data size affects NLL, zero-prob rate, and unseen-context rate."""
    rows = []
    for tok_name, data in datasets.items():
        train_all = data["train"]
        val_all = data["val"]
        vocab_size = len(data["vocab"])

        for frac in DATA_FRACTIONS:
            n_passages = max(1, int(len(train_all) * frac))
            subset = train_all[:n_passages]
            for order in (2, 3):
                mle = NGramModel(order, vocab_size, estimator="mle").fit(subset)
                bayes = NGramModel(order, vocab_size, estimator="bayesian", alpha=1.0).fit(subset)
                mle_m = evaluate_model(mle, val_all)
                bayes_m = evaluate_model(bayes, val_all)
                rows.append({
                    "tokenizer": tok_name,
                    "order": order,
                    "fraction": frac,
                    "train_passages": n_passages,
                    "bayes_nll": bayes_m["mean_nll"],
                    "bayes_ppl": bayes_m["perplexity"],
                    "mle_zero_prob_rate": mle_m["zero_prob_rate"],
                    "unseen_context_rate": bayes_m["unseen_context_rate"],
                })
    return rows


def run_rare_token_study(word_data):
    """Compare MLE, MAP, and Bayesian probabilities by target training-frequency bucket."""
    train_counts = Counter()
    for passage in word_data["train"]:
        train_counts.update(passage)
        train_counts[EOS_ID] += 1

    def freq_bucket(token_id):
        if token_id == UNK_ID or train_counts[token_id] == 0:
            return "unseen (0 / UNK)"
        c = train_counts[token_id]
        if c <= 5:
            return "rare (1-5)"
        if c <= 50:
            return "medium (6-50)"
        return "frequent (>50)"

    vocab_size = len(word_data["vocab"])
    models = {
        "mle": NGramModel(2, vocab_size, estimator="mle").fit(word_data["train"]),
        "map": NGramModel(2, vocab_size, estimator="map", alpha=DEFAULT_ALPHA).fit(word_data["train"]),
        "bayesian": NGramModel(2, vocab_size, estimator="bayesian", alpha=DEFAULT_ALPHA).fit(word_data["train"]),
    }

    buckets = ["unseen (0 / UNK)", "rare (1-5)", "medium (6-50)", "frequent (>50)"]
    rows = []
    for est_name, model in models.items():
        prob_sums = Counter()
        zero_counts = Counter()
        totals = Counter()
        for passage in word_data["val"]:
            seq = add_boundaries(passage, order=2)
            for i in range(1, len(seq)):
                target = seq[i]
                bucket = freq_bucket(target)
                p = model.prob(target, [seq[i - 1]])
                prob_sums[bucket] += p
                totals[bucket] += 1
                if p == 0.0:
                    zero_counts[bucket] += 1

        for bucket in buckets:
            n = totals[bucket]
            rows.append({
                "estimator": est_name,
                "bucket": bucket,
                "count": n,
                "mean_prob": prob_sums[bucket] / n if n else 0.0,
                "zero_prob_rate": zero_counts[bucket] / n if n else 0.0,
            })
    return rows


def run_frozen_vs_adaptive(datasets):
    """Compare frozen vs. posterior-updated multi-token Bayesian sequence scoring."""
    passage_rows = []
    char_bigram_diffs = []
    word_bigram_diffs = []

    for tok_name, data in datasets.items():
        vocab_size = len(data["vocab"])
        for order in (1, 2, 3):
            model = NGramModel(order, vocab_size, estimator="bayesian", alpha=ADAPTIVE_ALPHA)
            model.fit(data["train"])

            diffs = []
            total_tokens = 0
            for passage in data["val"]:
                frozen_lp = model.bayesian_sequence_log_prob(passage, adaptive=False)
                adaptive_lp = model.bayesian_sequence_log_prob(passage, adaptive=True)
                diffs.append(adaptive_lp - frozen_lp)
                total_tokens += len(passage) + 1  # including EOS

            if tok_name == "character" and order == 2:
                char_bigram_diffs = diffs
            if tok_name == "word" and order == 2:
                word_bigram_diffs = diffs

            diffs_arr = np.array(diffs)
            passage_rows.append({
                "tokenizer": tok_name,
                "order": order,
                "alpha": ADAPTIVE_ALPHA,
                "mean_delta_logp_per_passage": float(diffs_arr.mean()),
                "median_delta_logp_per_passage": float(np.median(diffs_arr)),
                "delta_nll_per_token": float(-diffs_arr.sum() / total_tokens),
                "frac_adaptive_higher": float(np.mean(diffs_arr > 0)),
            })

    # Controlled short-sequence illustration (repetitive vs. diverse).
    examples = []
    char_vocab = datasets["character"]["vocab"]
    char_uni = NGramModel(1, len(char_vocab), "bayesian", alpha=ADAPTIVE_ALPHA).fit(datasets["character"]["train"])
    char_bi = NGramModel(2, len(char_vocab), "bayesian", alpha=ADAPTIVE_ALPHA).fit(datasets["character"]["train"])

    for label, text, model in [
        ("char unigram repetitive ('zzzzzzzz')", "zzzzzzzz", char_uni),
        ("char unigram diverse ('abcdefgh')", "abcdefgh", char_uni),
        ("char bigram repetitive ('abababab')", "abababab", char_bi),
        ("char bigram diverse ('abcdefgh')", "abcdefgh", char_bi),
    ]:
        ids = char_vocab.encode(tokenize_chars(text))
        f_lp = model.bayesian_sequence_log_prob(ids, adaptive=False, include_eos=False)
        a_lp = model.bayesian_sequence_log_prob(ids, adaptive=True, include_eos=False)
        examples.append({
            "case": label,
            "frozen_logp": f_lp,
            "adaptive_logp": a_lp,
            "delta_logp": a_lp - f_lp,
        })

    return passage_rows, examples, char_bigram_diffs, word_bigram_diffs


def plot_prior_sensitivity(prior_rows, out_dir):
    """Plot validation NLL across Dirichlet prior strengths alpha."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, tok_name in zip(axes, ("character", "word")):
        for order in (1, 2, 3):
            sub = [r for r in prior_rows if r["tokenizer"] == tok_name and r["order"] == order]
            ax.plot([r["alpha"] for r in sub], [r["mean_nll"] for r in sub], "o-", label=f"{order}-gram")
        ax.set_xscale("log")
        ax.set_xlabel("Dirichlet prior alpha")
        ax.set_ylabel("Validation NLL (nats/token)")
        ax.set_title(f"{tok_name.capitalize()} Bayesian Models")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "prior_sensitivity.png", dpi=150)
    plt.close(fig)


def plot_data_size(size_rows, out_dir):
    """Plot validation NLL and unseen-context rate vs. training data fraction."""
    fig, (ax_nll, ax_unseen) = plt.subplots(1, 2, figsize=(10, 4))
    for tok_name in ("character", "word"):
        for order in (2, 3):
            sub = [r for r in size_rows if r["tokenizer"] == tok_name and r["order"] == order]
            fracs = [r["fraction"] * 100 for r in sub]
            label = f"{tok_name[:4]} {order}-gram"
            ax_nll.plot(fracs, [r["bayes_nll"] for r in sub], "o-", label=label)
            ax_unseen.plot(fracs, [r["unseen_context_rate"] * 100 for r in sub], "o-", label=label)

    ax_nll.set_xlabel("Training set size (%)")
    ax_nll.set_ylabel("Bayesian Validation NLL (alpha=1)")
    ax_nll.set_title("Validation NLL vs. Data Size")
    ax_nll.legend()

    ax_unseen.set_xlabel("Training set size (%)")
    ax_unseen.set_ylabel("Unseen-context rate (%)")
    ax_unseen.set_title("Unseen Contexts vs. Data Size")
    ax_unseen.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "data_size_effect.png", dpi=150)
    plt.close(fig)


def plot_rare_tokens(rare_rows, out_dir):
    """Plot average assigned probability per word frequency bucket (log scale)."""
    buckets = ["unseen (0 / UNK)", "rare (1-5)", "medium (6-50)", "frequent (>50)"]
    estimators = ["mle", "map", "bayesian"]
    x = np.arange(len(buckets))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4))
    for idx, est in enumerate(estimators):
        vals = [
            next(r["mean_prob"] for r in rare_rows if r["estimator"] == est and r["bucket"] == b)
            for b in buckets
        ]
        # Replace exact zero with a tiny floor only for display on log axis (annotated separately).
        ax.bar(x + (idx - 1) * width, vals, width, label=est.upper())

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_ylabel("Mean assigned probability (log scale)")
    ax.set_title("Word Bigram Probabilities by Training Frequency Bucket")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rare_tokens.png", dpi=150)
    plt.close(fig)


def plot_frozen_vs_adaptive(char_diffs, word_diffs, out_dir):
    """Plot distribution of (adaptive - frozen) log-probability differences across validation passages."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, diffs, title in [
        (axes[0], char_diffs, "Character Bigram (alpha=1)"),
        (axes[1], word_diffs, "Word Bigram (alpha=1)"),
    ]:
        arr = np.array(diffs)
        lo, hi = np.percentile(arr, [2, 98])
        clipped = arr[(arr >= lo) & (arr <= hi)]
        ax.hist(clipped, bins=30, alpha=0.8, edgecolor="black")
        ax.axvline(0.0, color="red", linestyle="--", label="Zero difference")
        ax.axvline(arr.mean(), color="green", linestyle="-", label=f"Mean = {arr.mean():+.2f}")
        ax.set_xlabel("log P(adaptive) - log P(frozen) per passage")
        ax.set_ylabel("Number of validation passages")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "frozen_vs_adaptive.png", dpi=150)
    plt.close(fig)


def save_csv(path, rows):
    """Write a list of dicts to a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    text = load_text(DATA_PATH)
    splits = split_train_val_test(split_passages(text), train_ratio=0.8, val_ratio=0.1)

    datasets = {}
    for tok_name, tok_fn in [("character", tokenize_chars), ("word", tokenize_words)]:
        train_toks = [tok_fn(p) for p in splits["train"]]
        val_toks = [tok_fn(p) for p in splits["validation"]]
        vocab = Vocabulary.from_passages(train_toks)
        datasets[tok_name] = {
            "vocab": vocab,
            "train": [vocab.encode(p) for p in train_toks],
            "val": [vocab.encode(p) for p in val_toks],
        }

    combos = run_18_combinations(datasets)
    prior_rows = run_prior_sweep(datasets)
    size_rows = run_data_size_study(datasets)
    rare_rows = run_rare_token_study(datasets["word"])
    adaptive_rows, adaptive_examples, char_diffs, word_diffs = run_frozen_vs_adaptive(datasets)

    save_csv(OUT_DIR / "combos_18.csv", combos)
    save_csv(OUT_DIR / "prior_sweep.csv", prior_rows)
    save_csv(OUT_DIR / "data_size.csv", size_rows)
    save_csv(OUT_DIR / "rare_tokens.csv", rare_rows)
    save_csv(OUT_DIR / "frozen_vs_adaptive.csv", adaptive_rows)

    plot_prior_sensitivity(prior_rows, OUT_DIR)
    plot_data_size(size_rows, OUT_DIR)
    plot_rare_tokens(rare_rows, OUT_DIR)
    plot_frozen_vs_adaptive(char_diffs, word_diffs, OUT_DIR)

    summary = {
        "default_alpha": DEFAULT_ALPHA,
        "combos_18": combos,
        "best_bayesian_alphas": {
            f"{tok}_{order}gram": min(
                [r for r in prior_rows if r["tokenizer"] == tok and r["order"] == order],
                key=lambda r: r["mean_nll"],
            )
            for tok in ("character", "word")
            for order in (1, 2, 3)
        },
        "rare_tokens": rare_rows,
        "frozen_vs_adaptive_validation": adaptive_rows,
        "frozen_vs_adaptive_examples": adaptive_examples,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== 18-Combination Summary (Validation Split) ===")
    for r in combos:
        nll_str = "inf" if math.isinf(r["mean_nll"]) else f"{r['mean_nll']:.4f}"
        ppl_str = "inf" if math.isinf(r["perplexity"]) else f"{r['perplexity']:.2f}"
        print(
            f"{r['tokenizer']:9s} {r['order']}-gram {r['estimator']:8s} | "
            f"NLL={nll_str:>7s} PPL={ppl_str:>8s} | "
            f"zero={r['zero_prob_rate']*100:5.2f}% unseen_ctx={r['unseen_context_rate']*100:5.2f}%"
        )
    print(f"\nSaved all Section 2 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
