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


def evaluate_model(model, val_passages):
    """Compute validation NLL, perplexity, zero-probability rate, and unseen-context rate."""
    ctx_len = model.order - 1
    total = zeros = unseen = 0
    nll_sum = 0.0

    for passage in val_passages:
        seq = add_boundaries(passage, model.order)
        for i in range(ctx_len, len(seq)):
            history, target = seq[i - ctx_len : i], seq[i]
            total += 1
            unseen += int(not model.is_context_seen(history))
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
        v = len(data[tok]["vocab"])
        for order in (1, 2, 3):
            for est in ("mle", "map", "bayesian"):
                alpha = None if est == "mle" else DEFAULT_ALPHA
                model = NGramModel(order, v, estimator=est, alpha=alpha).fit(data[tok]["train"])
                rows.append({"tokenizer": tok, "order": order, "estimator": est, "alpha": alpha, **evaluate_model(model, data[tok]["val"])})
    return rows


def run_prior_sweep(data):
    """Sweep Dirichlet alpha for Bayesian n-grams by reusing fitted counts."""
    rows = []
    for tok in ("character", "word"):
        v = len(data[tok]["vocab"])
        for order in (1, 2, 3):
            model = NGramModel(order, v, estimator="bayesian", alpha=1.0).fit(data[tok]["train"])
            for alpha in PRIOR_ALPHAS:
                model.alpha = model.pseudocount = alpha
                m = evaluate_model(model, data[tok]["val"])
                rows.append({"tokenizer": tok, "order": order, "alpha": alpha, "mean_nll": m["mean_nll"], "perplexity": m["perplexity"]})
    return rows


def run_data_size_study(data):
    """Measure validation NLL, MLE zero-prob rate, and unseen-context rate vs. training fraction."""
    rows = []
    for tok in ("character", "word"):
        train_all, val_all, v = data[tok]["train"], data[tok]["val"], len(data[tok]["vocab"])
        for frac in DATA_FRACTIONS:
            n_pass = max(1, int(len(train_all) * frac))
            subset = train_all[:n_pass]
            for order in (2, 3):
                mle_m = evaluate_model(NGramModel(order, v, "mle").fit(subset), val_all)
                bayes_m = evaluate_model(NGramModel(order, v, "bayesian", alpha=1.0).fit(subset), val_all)
                rows.append({
                    "tokenizer": tok, "order": order, "fraction": frac, "train_passages": n_pass,
                    "bayes_nll": bayes_m["mean_nll"], "bayes_ppl": bayes_m["perplexity"],
                    "mle_zero_prob_rate": mle_m["zero_prob_rate"], "unseen_context_rate": bayes_m["unseen_context_rate"],
                })
    return rows


def run_rare_token_study(word_data):
    """Compare MLE, MAP, and Bayesian probabilities across word-frequency buckets."""
    counts = Counter()
    for p in word_data["train"]:
        counts.update(p)
        counts[EOS_ID] += 1

    def bucket_of(tid):
        if tid == UNK_ID or counts[tid] == 0:
            return "unseen (0 / UNK)"
        if counts[tid] <= 5:
            return "rare (1-5)"
        return "medium (6-50)" if counts[tid] <= 50 else "frequent (>50)"

    v = len(word_data["vocab"])
    models = {
        "mle": NGramModel(2, v, "mle").fit(word_data["train"]),
        "map": NGramModel(2, v, "map", alpha=DEFAULT_ALPHA).fit(word_data["train"]),
        "bayesian": NGramModel(2, v, "bayesian", alpha=DEFAULT_ALPHA).fit(word_data["train"]),
    }
    buckets = ["unseen (0 / UNK)", "rare (1-5)", "medium (6-50)", "frequent (>50)"]
    rows = []
    for est, model in models.items():
        p_sum, zeros, totals = Counter(), Counter(), Counter()
        for passage in word_data["val"]:
            seq = add_boundaries(passage, order=2)
            for i in range(1, len(seq)):
                b = bucket_of(seq[i])
                p = model.prob(seq[i], [seq[i - 1]])
                p_sum[b] += p
                totals[b] += 1
                zeros[b] += int(p == 0.0)
        for b in buckets:
            n = totals[b]
            rows.append({"estimator": est, "bucket": b, "count": n, "mean_prob": p_sum[b] / n if n else 0.0, "zero_prob_rate": zeros[b] / n if n else 0.0})
    return rows


def run_frozen_vs_adaptive(data):
    """Compare frozen vs. posterior-updated multi-token Bayesian scoring."""
    rows, bigram_diffs = [], {}
    for tok in ("character", "word"):
        v = len(data[tok]["vocab"])
        for order in (1, 2, 3):
            model = NGramModel(order, v, "bayesian", alpha=ADAPTIVE_ALPHA).fit(data[tok]["train"])
            diffs = [model.bayesian_sequence_log_prob(p, adaptive=True) - model.bayesian_sequence_log_prob(p, adaptive=False) for p in data[tok]["val"]]
            total_tokens = sum(len(p) + 1 for p in data[tok]["val"])
            if order == 2:
                bigram_diffs[tok] = diffs
            arr = np.array(diffs)
            rows.append({
                "tokenizer": tok, "order": order, "alpha": ADAPTIVE_ALPHA,
                "mean_delta_logp_per_passage": float(arr.mean()),
                "median_delta_logp_per_passage": float(np.median(arr)),
                "delta_nll_per_token": float(-arr.sum() / total_tokens),
                "frac_adaptive_higher": float(np.mean(arr > 0)),
            })

    cv = data["character"]["vocab"]
    c_uni = NGramModel(1, len(cv), "bayesian", alpha=ADAPTIVE_ALPHA).fit(data["character"]["train"])
    c_bi = NGramModel(2, len(cv), "bayesian", alpha=ADAPTIVE_ALPHA).fit(data["character"]["train"])
    examples = []
    for label, txt, m in [
        ("char unigram repetitive ('zzzzzzzz')", "zzzzzzzz", c_uni),
        ("char unigram diverse ('abcdefgh')", "abcdefgh", c_uni),
        ("char bigram repetitive ('abababab')", "abababab", c_bi),
        ("char bigram diverse ('abcdefgh')", "abcdefgh", c_bi),
    ]:
        ids = cv.encode(tokenize_chars(txt))
        f_lp = m.bayesian_sequence_log_prob(ids, adaptive=False, include_eos=False)
        a_lp = m.bayesian_sequence_log_prob(ids, adaptive=True, include_eos=False)
        examples.append({"case": label, "frozen_logp": f_lp, "adaptive_logp": a_lp, "delta_logp": a_lp - f_lp})
    return rows, examples, bigram_diffs["character"], bigram_diffs["word"]


def plot_results(prior_rows, size_rows, rare_rows, char_diffs, word_diffs):
    """Save the 4 Section 2 plots."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, tok in zip(axes, ("character", "word")):
        for order in (1, 2, 3):
            sub = [r for r in prior_rows if r["tokenizer"] == tok and r["order"] == order]
            ax.plot([r["alpha"] for r in sub], [r["mean_nll"] for r in sub], "o-", label=f"{order}-gram")
        ax.set_xscale("log")
        ax.set(xlabel="Dirichlet prior alpha", ylabel="Validation NLL (nats/token)", title=f"{tok.capitalize()} Bayesian Models")
        ax.legend()
    save_fig(fig, OUT_DIR / "prior_sensitivity.png")

    fig, (ax_nll, ax_unseen) = plt.subplots(1, 2, figsize=(10, 4))
    for tok in ("character", "word"):
        for order in (2, 3):
            sub = [r for r in size_rows if r["tokenizer"] == tok and r["order"] == order]
            fracs = [r["fraction"] * 100 for r in sub]
            ax_nll.plot(fracs, [r["bayes_nll"] for r in sub], "o-", label=f"{tok[:4]} {order}-gram")
            ax_unseen.plot(fracs, [r["unseen_context_rate"] * 100 for r in sub], "o-", label=f"{tok[:4]} {order}-gram")
    ax_nll.set(xlabel="Training set size (%)", ylabel="Bayesian Validation NLL (alpha=1)", title="Validation NLL vs. Data Size")
    ax_unseen.set(xlabel="Training set size (%)", ylabel="Unseen-context rate (%)", title="Unseen Contexts vs. Data Size")
    ax_nll.legend()
    ax_unseen.legend()
    save_fig(fig, OUT_DIR / "data_size_effect.png")

    buckets = ["unseen (0 / UNK)", "rare (1-5)", "medium (6-50)", "frequent (>50)"]
    x, w = np.arange(len(buckets)), 0.25
    fig, ax = plt.subplots(figsize=(8, 4))
    for idx, est in enumerate(("mle", "map", "bayesian")):
        vals = [next(r["mean_prob"] for r in rare_rows if r["estimator"] == est and r["bucket"] == b) for b in buckets]
        ax.bar(x + (idx - 1) * w, vals, w, label=est.upper())
    ax.set_yscale("log")
    ax.set(xticks=x, xticklabels=buckets, ylabel="Mean assigned probability (log scale)", title="Word Bigram Probabilities by Training Frequency")
    ax.legend()
    save_fig(fig, OUT_DIR / "rare_tokens.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, diffs, title in [(axes[0], char_diffs, "Character Bigram (alpha=1)"), (axes[1], word_diffs, "Word Bigram (alpha=1)")]:
        arr = np.array(diffs)
        lo, hi = np.percentile(arr, [2, 98])
        ax.hist(arr[(arr >= lo) & (arr <= hi)], bins=30, alpha=0.8, edgecolor="black")
        ax.axvline(0.0, color="red", linestyle="--", label="Zero")
        ax.axvline(arr.mean(), color="green", label=f"Mean = {arr.mean():+.2f}")
        ax.set(xlabel="log P(adaptive) - log P(frozen) per passage", ylabel="Validation passages", title=title)
        ax.legend()
    save_fig(fig, OUT_DIR / "frozen_vs_adaptive.png")


def main():
    data = load_shakespeare()
    combos = run_18_combinations(data)
    prior_rows = run_prior_sweep(data)
    size_rows = run_data_size_study(data)
    rare_rows = run_rare_token_study(data["word"])
    adaptive_rows, adaptive_examples, char_diffs, word_diffs = run_frozen_vs_adaptive(data)

    for fname, rows in [
        ("combos_18.csv", combos), ("prior_sweep.csv", prior_rows),
        ("data_size.csv", size_rows), ("rare_tokens.csv", rare_rows),
        ("frozen_vs_adaptive.csv", adaptive_rows),
    ]:
        save_csv(OUT_DIR / fname, rows)

    plot_results(prior_rows, size_rows, rare_rows, char_diffs, word_diffs)

    save_json(OUT_DIR / "summary.json", {
        "default_alpha": DEFAULT_ALPHA,
        "combos_18": combos,
        "best_bayesian_alphas": {
            f"{tok}_{order}gram": min(
                [r for r in prior_rows if r["tokenizer"] == tok and r["order"] == order],
                key=lambda r: r["mean_nll"],
            )
            for tok in ("character", "word") for order in (1, 2, 3)
        },
        "rare_tokens": rare_rows,
        "frozen_vs_adaptive_validation": adaptive_rows,
        "frozen_vs_adaptive_examples": adaptive_examples,
    })

    print("=== 18-Combination Summary (Validation Split) ===")
    for r in combos:
        nll = "inf" if math.isinf(r["mean_nll"]) else f"{r['mean_nll']:.4f}"
        ppl = "inf" if math.isinf(r["perplexity"]) else f"{r['perplexity']:.2f}"
        print(f"{r['tokenizer']:9s} {r['order']}-gram {r['estimator']:8s} | NLL={nll:>7s} PPL={ppl:>8s} | zero={r['zero_prob_rate']*100:5.2f}% unseen={r['unseen_context_rate']*100:5.2f}%")


if __name__ == "__main__":
    main()
