"""Section 2: Statistical n-gram models (18 combos, priors, data size, rare tokens, adaptive Bayes)."""

from collections import Counter
import math
from pathlib import Path
import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.tokenization import EOS_ID, UNK_ID, add_boundaries, tokenize_chars

OUT_DIR = Path("results/section2")
DEFAULT_ALPHA = 2.0  # Shared prior: MAP uses alpha - 1 = 1, Bayesian uses alpha = 2.
PRIOR_ALPHAS = [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
DATA_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
DATA_SIZE_ALPHA = 1.0
ADAPTIVE_ALPHA = 1.0
FREQ_BUCKETS = ["unseen (0 / UNK)", "rare (1-5)", "medium (6-50)", "frequent (>50)"]


def evaluate_model(model, val_passages):
    ctx_len = model.order - 1
    total = zeros = unseen = 0
    nll_sum = 0.0
    for passage in val_passages:
        seq = add_boundaries(passage, model.order)
        for i in range(ctx_len, len(seq)):
            history, target = seq[i - ctx_len : i], seq[i]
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
    # Count only full (order - 1)-length contexts so MLE backoff suffixes aren't double-counted.
    full_contexts = sum(1 for c in model.context_totals if len(c) == ctx_len)
    return {
        "num_targets": total, "num_contexts": full_contexts, "mean_nll": mean_nll,
        "perplexity": math.inf if math.isinf(mean_nll) else math.exp(mean_nll),
        "nonzero_mean_nll": nonzero_nll, "zero_prob_rate": zeros / total,
        "unseen_context_rate": unseen / total,
    }


def main():
    data = load_shakespeare()

    # 1. All 18 combinations (2 tokenizers x 3 orders x 3 estimators)
    combos = []
    for tok in ("character", "word"):
        vocab_size = len(data[tok]["vocab"])
        for order in (1, 2, 3):
            for est in ("mle", "map", "bayesian"):
                alpha = None if est == "mle" else DEFAULT_ALPHA
                model = NGramModel(order, vocab_size, estimator=est, alpha=alpha).fit(data[tok]["train"])
                combos.append({"tokenizer": tok, "order": order, "estimator": est, "alpha": alpha, **evaluate_model(model, data[tok]["val"])})
    save_csv(OUT_DIR / "combos_18.csv", combos)

    print("=== 18-Combination Summary (Validation Split) ===")
    for r in combos:
        nll = "inf" if math.isinf(r["mean_nll"]) else f"{r['mean_nll']:.4f}"
        ppl = "inf" if math.isinf(r["perplexity"]) else f"{r['perplexity']:.2f}"
        print(
            f"{r['tokenizer']:9s} {r['order']}-gram {r['estimator']:8s} | "
            f"NLL={nll:>7s} PPL={ppl:>8s} | zero={r['zero_prob_rate']*100:5.2f}% unseen={r['unseen_context_rate']*100:5.2f}%"
        )

    # 2. Dirichlet prior sensitivity sweep (reuse fitted counts per tokenizer and order)
    prior_rows, best_alphas = [], {}
    for tok in ("character", "word"):
        vocab_size = len(data[tok]["vocab"])
        for order in (1, 2, 3):
            model = NGramModel(order, vocab_size, estimator="bayesian", alpha=1.0).fit(data[tok]["train"])
            group = []
            for alpha in PRIOR_ALPHAS:
                model.alpha = model.pseudocount = alpha
                m = evaluate_model(model, data[tok]["val"])
                row = {"tokenizer": tok, "order": order, "alpha": alpha, "mean_nll": m["mean_nll"], "perplexity": m["perplexity"]}
                prior_rows.append(row)
                group.append(row)
            best_alphas[f"{tok}_{order}gram"] = min(group, key=lambda r: r["mean_nll"])
    save_csv(OUT_DIR / "prior_sweep.csv", prior_rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, tok in zip(axes, ("character", "word")):
        unit = "char" if tok == "character" else "word"
        for order in (1, 2, 3):
            sub = [r for r in prior_rows if r["tokenizer"] == tok and r["order"] == order]
            ax.plot([r["alpha"] for r in sub], [r["mean_nll"] for r in sub], "o-", label=f"{order}-gram")
        ax.set(xscale="log", xlabel=r"Dirichlet prior $\alpha$", ylabel=f"Validation NLL (nats/{unit})", title=f"{tok.capitalize()} Bayesian Models")
        ax.legend()
    save_fig(fig, OUT_DIR / "prior_sensitivity.png")

    # 3. Training data-size effect (2-gram and 3-gram)
    size_rows = []
    for tok in ("character", "word"):
        train_all, val_all = data[tok]["train"], data[tok]["val"]
        vocab_size = len(data[tok]["vocab"])
        for frac in DATA_FRACTIONS:
            n_passages = max(1, int(len(train_all) * frac))
            subset = train_all[:n_passages]
            for order in (2, 3):
                mle_m = evaluate_model(NGramModel(order, vocab_size, "mle").fit(subset), val_all)
                bayes_m = evaluate_model(NGramModel(order, vocab_size, "bayesian", alpha=DATA_SIZE_ALPHA).fit(subset), val_all)
                size_rows.append({
                    "tokenizer": tok, "order": order, "fraction": frac, "train_passages": n_passages,
                    "bayes_nll": bayes_m["mean_nll"], "bayes_ppl": bayes_m["perplexity"],
                    "mle_zero_prob_rate": mle_m["zero_prob_rate"], "unseen_context_rate": bayes_m["unseen_context_rate"],
                })
    save_csv(OUT_DIR / "data_size.csv", size_rows)

    fig, (ax_char, ax_word, ax_unseen) = plt.subplots(1, 3, figsize=(13, 4))
    colors = {("character", 2): "tab:blue", ("character", 3): "tab:orange", ("word", 2): "tab:green", ("word", 3): "tab:red"}
    for tok, ax_nll, unit in (("character", ax_char, "char"), ("word", ax_word, "word")):
        for order in (2, 3):
            sub = [r for r in size_rows if r["tokenizer"] == tok and r["order"] == order]
            fracs = [r["fraction"] * 100 for r in sub]
            c = colors[(tok, order)]
            ax_nll.plot(fracs, [r["bayes_nll"] for r in sub], "o-", color=c, label=f"{order}-gram")
            ax_unseen.plot(fracs, [r["unseen_context_rate"] * 100 for r in sub], "o-", color=c, label=f"{tok[:4]} {order}-gram")
        ax_nll.set(xlabel="Training set size (%)", ylabel=f"Validation NLL (nats/{unit})", title=f"{tok.capitalize()} NLL ($\\alpha = {DATA_SIZE_ALPHA:g}$)")
        ax_nll.legend()
    ax_unseen.set(xlabel="Training set size (%)", ylabel="Unseen-context rate (%)", title="Unseen Contexts vs. Data Size")
    ax_unseen.legend()
    save_fig(fig, OUT_DIR / "data_size_effect.png")

    # 4. Rare-token probability buckets (word bigram)
    word_data = data["word"]
    train_counts = Counter()
    for passage in word_data["train"]:
        train_counts.update(passage)
        train_counts[EOS_ID] += 1

    rare_rows = []
    vocab_size = len(word_data["vocab"])
    for est in ("mle", "map", "bayesian"):
        alpha = None if est == "mle" else DEFAULT_ALPHA
        model = NGramModel(2, vocab_size, est, alpha=alpha).fit(word_data["train"])
        prob_sum, zero_count, total_count = Counter(), Counter(), Counter()
        for passage in word_data["val"]:
            seq = add_boundaries(passage, order=2)
            for i in range(1, len(seq)):
                tid = seq[i]
                cnt = 0 if tid == UNK_ID else train_counts[tid]
                if cnt == 0:
                    bucket = FREQ_BUCKETS[0]
                elif cnt <= 5:
                    bucket = FREQ_BUCKETS[1]
                elif cnt <= 50:
                    bucket = FREQ_BUCKETS[2]
                else:
                    bucket = FREQ_BUCKETS[3]
                p = model.prob(tid, [seq[i - 1]])
                prob_sum[bucket] += p
                total_count[bucket] += 1
                if p == 0.0:
                    zero_count[bucket] += 1
        for bucket in FREQ_BUCKETS:
            n = total_count[bucket]
            rare_rows.append({
                "estimator": est, "bucket": bucket, "count": n,
                "mean_prob": prob_sum[bucket] / n if n else 0.0,
                "zero_prob_rate": zero_count[bucket] / n if n else 0.0,
            })
    save_csv(OUT_DIR / "rare_tokens.csv", rare_rows)

    prob_lookup = {(r["estimator"], r["bucket"]): r["mean_prob"] for r in rare_rows}
    x, width = np.arange(len(FREQ_BUCKETS)), 0.25
    fig, ax = plt.subplots(figsize=(8, 4))
    for idx, (est, label) in enumerate((("mle", "MLE"), ("map", "MAP"), ("bayesian", "Bayesian"))):
        ax.bar(x + (idx - 1) * width, [prob_lookup[(est, b)] for b in FREQ_BUCKETS], width, label=label)
    ax.set(yscale="log", xticks=x, xticklabels=FREQ_BUCKETS, ylabel="Mean assigned probability (log scale)",
           title=rf"Word Bigram Mean Probability by Training Frequency ($\alpha = {DEFAULT_ALPHA:g}$)")
    ax.text(x[0] - width, ax.get_ylim()[0] * 1.4, "MLE=0", ha="center", va="bottom", fontsize=7.5, color="tab:blue")
    ax.legend()
    save_fig(fig, OUT_DIR / "rare_tokens.png")

    # 5. Frozen vs. posterior-updated (adaptive) Bayesian sequence scoring
    adaptive_rows, bigram_diffs = [], {}
    for tok in ("character", "word"):
        vocab_size = len(data[tok]["vocab"])
        val_passages = data[tok]["val"]
        total_tokens = sum(len(p) + 1 for p in val_passages)
        for order in (1, 2, 3):
            model = NGramModel(order, vocab_size, "bayesian", alpha=ADAPTIVE_ALPHA).fit(data[tok]["train"])
            diffs = [model.bayesian_sequence_log_prob(p, adaptive=True) - model.bayesian_sequence_log_prob(p, adaptive=False) for p in val_passages]
            if order == 2:
                bigram_diffs[tok] = diffs
            arr = np.array(diffs)
            adaptive_rows.append({
                "tokenizer": tok, "order": order, "alpha": ADAPTIVE_ALPHA,
                "mean_delta_logp_per_passage": float(arr.mean()),
                "median_delta_logp_per_passage": float(np.median(arr)),
                "delta_nll_per_token": float(-arr.sum() / total_tokens),
                "frac_adaptive_higher": float(np.mean(arr > 0)),
            })
    save_csv(OUT_DIR / "frozen_vs_adaptive.csv", adaptive_rows)

    cv = data["character"]["vocab"]
    char_uni = NGramModel(1, len(cv), "bayesian", alpha=ADAPTIVE_ALPHA).fit(data["character"]["train"])
    char_bi = NGramModel(2, len(cv), "bayesian", alpha=ADAPTIVE_ALPHA).fit(data["character"]["train"])
    controlled = [
        ("char unigram repetitive ('zzzzzzzz')", "zzzzzzzz", char_uni),
        ("char unigram diverse ('abcdefgh')", "abcdefgh", char_uni),
        ("char bigram repetitive ('abababab')", "abababab", char_bi),
        ("char bigram diverse ('abcdefgh')", "abcdefgh", char_bi),
    ]
    adaptive_examples = []
    for label, text, model in controlled:
        ids = cv.encode(tokenize_chars(text))
        frozen_lp = model.bayesian_sequence_log_prob(ids, adaptive=False, include_eos=False)
        adaptive_lp = model.bayesian_sequence_log_prob(ids, adaptive=True, include_eos=False)
        adaptive_examples.append({"case": label, "frozen_logp": frozen_lp, "adaptive_logp": adaptive_lp, "delta_logp": adaptive_lp - frozen_lp})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tok in zip(axes, ("character", "word")):
        arr = np.array(bigram_diffs[tok])
        ax.hist(arr, bins=30, alpha=0.8, edgecolor="black")
        ax.axvline(0.0, color="red", linestyle="--", label="Zero")
        ax.axvline(arr.mean(), color="green", label=f"Mean = {arr.mean():+.2f}")
        ax.set(yscale="log", xlabel=r"$\log P(\mathrm{adaptive}) - \log P(\mathrm{frozen})$ per passage",
               ylabel="Validation passages (log scale)",
               title=rf"{tok.capitalize()} Bigram ($\alpha = {ADAPTIVE_ALPHA:g}$, {len(arr)} passages)")
        ax.legend()
    save_fig(fig, OUT_DIR / "frozen_vs_adaptive.png")

    save_json(OUT_DIR / "summary.json", {
        "default_alpha": DEFAULT_ALPHA, "prior_alphas": PRIOR_ALPHAS, "data_size_alpha": DATA_SIZE_ALPHA,
        "vocab_target_sizes": {"character": len(data["character"]["vocab"]) - 1, "word": len(data["word"]["vocab"]) - 1},
        "combos_18": combos, "best_bayesian_alphas": best_alphas, "rare_tokens": rare_rows,
        "frozen_vs_adaptive_validation": adaptive_rows, "frozen_vs_adaptive_examples": adaptive_examples,
    })


if __name__ == "__main__":
    main()
