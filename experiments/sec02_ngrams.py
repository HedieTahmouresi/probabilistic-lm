"""Section 2: Statistical n-gram models (18 combos, priors, data size, rare tokens, adaptive Bayes)."""

from collections import Counter
import math
from pathlib import Path
import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.tokenization import EOS_ID, UNK_ID, add_boundaries, tokenize_chars

OUT_DIR = Path("results/section2")
DEFAULT_ALPHA = 2.0  # Shared prior: MAP uses alpha-1=1, Bayesian uses alpha=2.
PRIOR_ALPHAS = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
DATA_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
ADAPTIVE_ALPHA = 1.0
FREQ_BUCKETS = ["unseen (0 / UNK)", "rare (1-5)", "medium (6-50)", "frequent (>50)"]


def evaluate_model(model, val_passages):
    """Compute validation NLL, perplexity, zero-probability rate, and unseen-context rate."""
    ctx_len = model.order - 1
    total = 0
    zeros = 0
    unseen = 0
    nll_sum = 0.0

    for passage in val_passages:
        seq = add_boundaries(passage, model.order)
        for i in range(ctx_len, len(seq)):
            history = seq[i - ctx_len : i]
            target = seq[i]
            total += 1
            if not model.is_context_seen(history):
                unseen += 1
            p = model.prob(target, history)
            if p == 0.0:
                zeros += 1
            else:
                nll_sum -= math.log(p)

    nonzero_nll = nll_sum / (total - zeros) if total > zeros else math.inf
    mean_nll = math.inf if zeros > 0 else nonzero_nll
    return {
        "num_targets": total,
        "num_contexts": len(model.context_totals),
        "mean_nll": mean_nll,
        "perplexity": math.inf if math.isinf(mean_nll) else math.exp(mean_nll),
        "nonzero_mean_nll": nonzero_nll,
        "zero_prob_rate": zeros / total,
        "unseen_context_rate": unseen / total,
    }


def run_18_combinations(data):
    """Evaluate all 2 tokenizers x 3 orders x 3 estimators."""
    rows = []
    for tok in ("character", "word"):
        vocab_size = len(data[tok]["vocab"])
        for order in (1, 2, 3):
            for estimator in ("mle", "map", "bayesian"):
                alpha = None if estimator == "mle" else DEFAULT_ALPHA
                model = NGramModel(order, vocab_size, estimator=estimator, alpha=alpha)
                model.fit(data[tok]["train"])
                metrics = evaluate_model(model, data[tok]["val"])
                rows.append({
                    "tokenizer": tok,
                    "order": order,
                    "estimator": estimator,
                    "alpha": alpha,
                    **metrics,
                })
    return rows


def run_prior_sweep(data):
    """Sweep Dirichlet alpha for Bayesian n-grams by reusing fitted counts."""
    rows = []
    for tok in ("character", "word"):
        vocab_size = len(data[tok]["vocab"])
        for order in (1, 2, 3):
            model = NGramModel(order, vocab_size, estimator="bayesian", alpha=1.0)
            model.fit(data[tok]["train"])
            for alpha in PRIOR_ALPHAS:
                model.alpha = alpha
                model.pseudocount = alpha
                metrics = evaluate_model(model, data[tok]["val"])
                rows.append({
                    "tokenizer": tok,
                    "order": order,
                    "alpha": alpha,
                    "mean_nll": metrics["mean_nll"],
                    "perplexity": metrics["perplexity"],
                })
    return rows


def run_data_size_study(data):
    """Measure validation NLL, MLE zero-prob rate, and unseen-context rate vs. training fraction."""
    rows = []
    for tok in ("character", "word"):
        train_all = data[tok]["train"]
        val_all = data[tok]["val"]
        vocab_size = len(data[tok]["vocab"])
        for frac in DATA_FRACTIONS:
            n_passages = max(1, int(len(train_all) * frac))
            subset = train_all[:n_passages]
            for order in (2, 3):
                mle = NGramModel(order, vocab_size, "mle").fit(subset)
                bayes = NGramModel(order, vocab_size, "bayesian", alpha=1.0).fit(subset)
                mle_metrics = evaluate_model(mle, val_all)
                bayes_metrics = evaluate_model(bayes, val_all)
                rows.append({
                    "tokenizer": tok,
                    "order": order,
                    "fraction": frac,
                    "train_passages": n_passages,
                    "bayes_nll": bayes_metrics["mean_nll"],
                    "bayes_ppl": bayes_metrics["perplexity"],
                    "mle_zero_prob_rate": mle_metrics["zero_prob_rate"],
                    "unseen_context_rate": bayes_metrics["unseen_context_rate"],
                })
    return rows


def run_rare_token_study(word_data):
    """Compare MLE, MAP, and Bayesian probabilities across word-frequency buckets."""
    train_counts = Counter()
    for passage in word_data["train"]:
        train_counts.update(passage)
        train_counts[EOS_ID] += 1

    def freq_bucket(tid):
        if tid == UNK_ID or train_counts[tid] == 0:
            return FREQ_BUCKETS[0]
        if train_counts[tid] <= 5:
            return FREQ_BUCKETS[1]
        if train_counts[tid] <= 50:
            return FREQ_BUCKETS[2]
        return FREQ_BUCKETS[3]

    vocab_size = len(word_data["vocab"])
    models = {
        "mle": NGramModel(2, vocab_size, "mle").fit(word_data["train"]),
        "map": NGramModel(2, vocab_size, "map", alpha=DEFAULT_ALPHA).fit(word_data["train"]),
        "bayesian": NGramModel(2, vocab_size, "bayesian", alpha=DEFAULT_ALPHA).fit(word_data["train"]),
    }

    rows = []
    for estimator, model in models.items():
        prob_sum = Counter()
        zero_count = Counter()
        total_count = Counter()
        for passage in word_data["val"]:
            seq = add_boundaries(passage, order=2)
            for i in range(1, len(seq)):
                bucket = freq_bucket(seq[i])
                p = model.prob(seq[i], [seq[i - 1]])
                prob_sum[bucket] += p
                total_count[bucket] += 1
                if p == 0.0:
                    zero_count[bucket] += 1
        for bucket in FREQ_BUCKETS:
            n = total_count[bucket]
            rows.append({
                "estimator": estimator,
                "bucket": bucket,
                "count": n,
                "mean_prob": prob_sum[bucket] / n if n else 0.0,
                "zero_prob_rate": zero_count[bucket] / n if n else 0.0,
            })
    return rows


def run_frozen_vs_adaptive(data):
    """Compare frozen vs. posterior-updated multi-token Bayesian scoring."""
    rows = []
    bigram_diffs = {}

    for tok in ("character", "word"):
        vocab_size = len(data[tok]["vocab"])
        val_passages = data[tok]["val"]
        total_tokens = sum(len(p) + 1 for p in val_passages)
        for order in (1, 2, 3):
            model = NGramModel(order, vocab_size, "bayesian", alpha=ADAPTIVE_ALPHA)
            model.fit(data[tok]["train"])
            diffs = []
            for p in val_passages:
                adaptive_lp = model.bayesian_sequence_log_prob(p, adaptive=True)
                frozen_lp = model.bayesian_sequence_log_prob(p, adaptive=False)
                diffs.append(adaptive_lp - frozen_lp)

            if order == 2:
                bigram_diffs[tok] = diffs
            arr = np.array(diffs)
            rows.append({
                "tokenizer": tok,
                "order": order,
                "alpha": ADAPTIVE_ALPHA,
                "mean_delta_logp_per_passage": float(arr.mean()),
                "median_delta_logp_per_passage": float(np.median(arr)),
                "delta_nll_per_token": float(-arr.sum() / total_tokens),
                "frac_adaptive_higher": float(np.mean(arr > 0)),
            })

    cv = data["character"]["vocab"]
    char_uni = NGramModel(1, len(cv), "bayesian", alpha=ADAPTIVE_ALPHA).fit(data["character"]["train"])
    char_bi = NGramModel(2, len(cv), "bayesian", alpha=ADAPTIVE_ALPHA).fit(data["character"]["train"])
    controlled = [
        ("char unigram repetitive ('zzzzzzzz')", "zzzzzzzz", char_uni),
        ("char unigram diverse ('abcdefgh')", "abcdefgh", char_uni),
        ("char bigram repetitive ('abababab')", "abababab", char_bi),
        ("char bigram diverse ('abcdefgh')", "abcdefgh", char_bi),
    ]
    examples = []
    for label, text, model in controlled:
        ids = cv.encode(tokenize_chars(text))
        frozen_lp = model.bayesian_sequence_log_prob(ids, adaptive=False, include_eos=False)
        adaptive_lp = model.bayesian_sequence_log_prob(ids, adaptive=True, include_eos=False)
        examples.append({
            "case": label,
            "frozen_logp": frozen_lp,
            "adaptive_logp": adaptive_lp,
            "delta_logp": adaptive_lp - frozen_lp,
        })
    return rows, examples, bigram_diffs["character"], bigram_diffs["word"]


def plot_prior_sensitivity(prior_rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, tok in zip(axes, ("character", "word")):
        for order in (1, 2, 3):
            sub = [r for r in prior_rows if r["tokenizer"] == tok and r["order"] == order]
            ax.plot([r["alpha"] for r in sub], [r["mean_nll"] for r in sub], "o-", label=f"{order}-gram")
        ax.set_xscale("log")
        ax.set_xlabel("Dirichlet prior alpha")
        ax.set_ylabel("Validation NLL (nats/token)")
        ax.set_title(f"{tok.capitalize()} Bayesian Models")
        ax.legend()
    save_fig(fig, OUT_DIR / "prior_sensitivity.png")


def plot_data_size(size_rows):
    fig, (ax_nll, ax_unseen) = plt.subplots(1, 2, figsize=(10, 4))
    for tok in ("character", "word"):
        for order in (2, 3):
            sub = [r for r in size_rows if r["tokenizer"] == tok and r["order"] == order]
            fracs = [r["fraction"] * 100 for r in sub]
            label = f"{tok[:4]} {order}-gram"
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
    save_fig(fig, OUT_DIR / "data_size_effect.png")


def plot_rare_tokens(rare_rows):
    prob_lookup = {(r["estimator"], r["bucket"]): r["mean_prob"] for r in rare_rows}
    x = np.arange(len(FREQ_BUCKETS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4))
    for idx, est in enumerate(("mle", "map", "bayesian")):
        vals = [prob_lookup[(est, b)] for b in FREQ_BUCKETS]
        ax.bar(x + (idx - 1) * width, vals, width, label=est.upper())
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(FREQ_BUCKETS)
    ax.set_ylabel("Mean assigned probability (log scale)")
    ax.set_title("Word Bigram Probabilities by Training Frequency")
    ax.legend()
    save_fig(fig, OUT_DIR / "rare_tokens.png")


def plot_frozen_vs_adaptive(char_diffs, word_diffs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [
        (axes[0], char_diffs, "Character Bigram (alpha=1)"),
        (axes[1], word_diffs, "Word Bigram (alpha=1)"),
    ]
    for ax, diffs, title in panels:
        arr = np.array(diffs)
        lo, hi = np.percentile(arr, [2, 98])
        trimmed = arr[(arr >= lo) & (arr <= hi)]
        ax.hist(trimmed, bins=30, alpha=0.8, edgecolor="black")
        ax.axvline(0.0, color="red", linestyle="--", label="Zero")
        ax.axvline(arr.mean(), color="green", label=f"Mean = {arr.mean():+.2f}")
        ax.set_xlabel("log P(adaptive) - log P(frozen) per passage")
        ax.set_ylabel("Validation passages")
        ax.set_title(title)
        ax.legend()
    save_fig(fig, OUT_DIR / "frozen_vs_adaptive.png")


def main():
    data = load_shakespeare()
    combos = run_18_combinations(data)
    prior_rows = run_prior_sweep(data)
    size_rows = run_data_size_study(data)
    rare_rows = run_rare_token_study(data["word"])
    adaptive_rows, adaptive_examples, char_diffs, word_diffs = run_frozen_vs_adaptive(data)

    save_csv(OUT_DIR / "combos_18.csv", combos)
    save_csv(OUT_DIR / "prior_sweep.csv", prior_rows)
    save_csv(OUT_DIR / "data_size.csv", size_rows)
    save_csv(OUT_DIR / "rare_tokens.csv", rare_rows)
    save_csv(OUT_DIR / "frozen_vs_adaptive.csv", adaptive_rows)

    plot_prior_sensitivity(prior_rows)
    plot_data_size(size_rows)
    plot_rare_tokens(rare_rows)
    plot_frozen_vs_adaptive(char_diffs, word_diffs)

    best_alphas = {}
    for tok in ("character", "word"):
        for order in (1, 2, 3):
            group = [r for r in prior_rows if r["tokenizer"] == tok and r["order"] == order]
            best_alphas[f"{tok}_{order}gram"] = min(group, key=lambda r: r["mean_nll"])

    save_json(OUT_DIR / "summary.json", {
        "default_alpha": DEFAULT_ALPHA,
        "combos_18": combos,
        "best_bayesian_alphas": best_alphas,
        "rare_tokens": rare_rows,
        "frozen_vs_adaptive_validation": adaptive_rows,
        "frozen_vs_adaptive_examples": adaptive_examples,
    })

    print("=== 18-Combination Summary (Validation Split) ===")
    for r in combos:
        nll = "inf" if math.isinf(r["mean_nll"]) else f"{r['mean_nll']:.4f}"
        ppl = "inf" if math.isinf(r["perplexity"]) else f"{r['perplexity']:.2f}"
        zero_pct = r["zero_prob_rate"] * 100
        unseen_pct = r["unseen_context_rate"] * 100
        print(
            f"{r['tokenizer']:9s} {r['order']}-gram {r['estimator']:8s} | "
            f"NLL={nll:>7s} PPL={ppl:>8s} | zero={zero_pct:5.2f}% unseen={unseen_pct:5.2f}%"
        )


if __name__ == "__main__":
    main()
