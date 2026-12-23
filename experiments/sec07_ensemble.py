"""Section 7: Weighted n-gram ensemble, total variance, calibration, accept/reject, and shift."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.data import load_gutenberg_text, split_passages
from probabilistic_lm.ensemble import (
    WeightedNGramEnsemble,
    accept_reject_metrics,
    bayes_accept_threshold,
    calibration_metrics,
    collect_component_probs,
    compare_step_vs_sequence,
    corpus_indicator_variance,
    fit_weights_em,
    indicator_variance_decomposition,
)
from probabilistic_lm.evaluation import is_lossless, make_prob_fn, nll_from_prob, perplexity
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID, tokenize_chars, tokenize_words

MODEL_NAMES = ("unigram", "bigram", "trigram", "ensemble")
OUT_DIR = Path("results/section7")
GUTENBERG_PATH = Path("data/raw/pride-and-prejudice.txt")
SEED = 42
TOP_K = 5
NUM_BINS = 10
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
COST_ERROR = 1.0
COST_REJECT = 0.35
INDICATORS = {"char": "e", "word": "the"}
CHAR_CONTEXTS = [
    ("th", "seen common"),
    ("qu", "disagreement"),
    ("t ", "seen low-prob"),
    ("xz", "unseen trigram"),
]
# Trailing space makes " " the shared bigram context while the trigram sees (word, " ").
WORD_CONTEXTS = [
    ("of ", "seen common"),
    ("in ", "seen common"),
    ("ROMEO:", "seen low-prob"),
    ("Pride ", "OOD unseen"),
]


def score_model(model, passages, seed):
    """Score the fitted Bayesian n-grams and their mixture with one pass per split."""
    prob_fn = make_prob_fn(model)
    rng = np.random.default_rng(seed)
    ctx_len = model.order - 1
    is_ngram = isinstance(model, NGramModel)
    cache_size = 4096 if model.vocab_size <= 256 else 2048

    @lru_cache(maxsize=cache_size)
    def context_scores(ctx):
        # An unseen Bayesian context has the same uniform distribution for every spelling.
        if ctx is None:
            probs = np.zeros(model.vocab_size)
            probs[EOS_ID:] = 1.0 / model.num_targets
        else:
            probs = prob_fn(ctx)
        confidence = float(probs.max())
        best = np.flatnonzero(probs == confidence)
        targets = probs[EOS_ID:]
        floor = targets.min()
        above_floor = targets[targets > floor]
        if len(above_floor) < TOP_K:
            kth = floor
            n_higher = len(above_floor)
            n_tied = len(targets) - n_higher
        else:
            # If five tokens have at least 1% mass, only those tokens can make the top five.
            likely = above_floor[above_floor >= 0.01]
            if len(likely) >= TOP_K:
                above_floor = likely
            kth = np.partition(above_floor, len(above_floor) - TOP_K)[-TOP_K]
            n_higher = np.count_nonzero(above_floor > kth)
            n_tied = np.count_nonzero(above_floor == kth)
        kth_credit = min(1.0, (TOP_K - n_higher) / n_tied)
        return probs, confidence, best, kth, kth_credit, float(np.sum(probs * probs))

    doc_nlls, confidences, correct = [], [], []
    total_nll = total_top1 = total_top5 = total_brier = unseen = 0.0
    for passage in passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage) + [EOS_ID]
        nll = top1 = top5 = brier = 0.0
        for i in range(ctx_len, len(seq)):
            ctx = tuple(seq[i - ctx_len : i])
            if is_ngram and ctx not in model.context_totals:
                unseen += 1
                ctx = None
            probs, confidence, best, kth, kth_credit, sum_p2 = context_scores(ctx)
            target = seq[i]
            p_y = float(probs[target])
            nll += nll_from_prob(p_y)
            brier += sum_p2 - 2.0 * p_y + 1.0
            if p_y == confidence:
                top1 += 1.0 / len(best)
            if p_y > kth:
                top5 += 1.0
            elif p_y == kth:
                top5 += kth_credit
            # Calibration uses one sampled tie-break. Top-k gives expected credit over ties.
            prediction = best[0] if len(best) == 1 else rng.choice(best)
            confidences.append(confidence)
            correct.append(float(prediction == target))
        doc_nlls.append(nll / (len(passage) + 1))
        total_nll += nll
        total_top1 += top1
        total_top5 += top5
        total_brier += brier

    count = len(correct)
    tok_nll = total_nll / count
    cal = calibration_metrics(confidences, correct, num_bins=NUM_BINS)
    return {
        "unseen_ctx_rate": unseen / count if is_ngram else None,
        "tok_nll": tok_nll, "doc_nll": float(np.mean(doc_nlls)), "tok_ppl": perplexity(tok_nll),
        "tok_top1": total_top1 / count, "tok_top5": total_top5 / count,
        "tok_brier": total_brier / count, "mean_conf": cal["mean_confidence"], "ece": cal["ece"],
    }, cal, confidences, correct


def main():
    data = load_shakespeare()
    val_raw = data["splits"]["validation"]
    gut_raw = split_passages(load_gutenberg_text(GUTENBERG_PATH))

    specs = [
        ("char", data["character"], tokenize_chars, CHAR_ALPHAS, CHAR_CONTEXTS),
        ("word", data["word"], tokenize_words, WORD_ALPHAS, WORD_CONTEXTS),
    ]
    tokenizers, models = {}, {}
    for tok, cfg, tokenize, alphas, contexts in specs:
        vocab = cfg["vocab"]
        tokenizers[tok] = {
            "vocab": vocab, "tokenize": tokenize, "contexts": contexts, "val": cfg["val"],
            "gutenberg": [vocab.encode(tokenize(p)) for p in gut_raw],
        }
        models[tok] = []
        for order in (1, 2, 3):
            model = NGramModel(order, len(vocab), "bayesian", alphas[order])
            models[tok].append(model.fit(cfg["train"]))

    # 1. Validation weight tuning via EM
    weight_rows, weights, ensembles = [], {}, {}
    for tok in ("char", "word"):
        p_val = collect_component_probs(models[tok], tokenizers[tok]["val"])
        w_em, nll_em = fit_weights_em(p_val)
        nll_eq = float(-np.mean(np.log(p_val @ np.full(3, 1.0 / 3.0))))
        indiv = [float(-np.mean(np.log(p_val[:, m]))) for m in range(3)]
        weights[tok] = w_em
        ensembles[tok] = WeightedNGramEnsemble(models[tok], w_em)
        weight_rows.append({
            "tokenizer": tok, "w1_em": float(w_em[0]), "w2_em": float(w_em[1]),
            "w3_em": float(w_em[2]), "val_nll_em": nll_em, "val_nll_equal": nll_eq,
            "val_nll_uni": indiv[0], "val_nll_bi": indiv[1], "val_nll_tri": indiv[2],
        })
    save_csv(OUT_DIR / "weights_tuning.csv", weight_rows)

    fig, (ax_nll, ax_w) = plt.subplots(1, 2, figsize=(10, 4))
    nll_labels = ["Unigram", "Bigram", "Trigram", "Equal", "EM\nEnsemble"]
    nll_keys = ["val_nll_uni", "val_nll_bi", "val_nll_tri", "val_nll_equal", "val_nll_em"]
    bar_w = 0.35
    for idx, row in enumerate(weight_rows):
        label = ["Character", "Word"][idx]
        offset = (idx - 0.5) * bar_w
        vals = [row[k] for k in nll_keys]
        ax_nll.bar(np.arange(5) + offset, vals, bar_w, label=label)
        w = weights[row["tokenizer"]]
        bars = ax_w.bar(np.arange(3) + offset, w, bar_w, label=label)
        ax_w.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax_nll.set(xticks=np.arange(5), xticklabels=nll_labels,
               ylabel="Validation NLL (nats/token)", title="Validation NLL by Model")
    ax_w.set(xticks=np.arange(3), xticklabels=["Unigram", "Bigram", "Trigram"], ylim=(0, 1.12),
             ylabel="EM weight", title="Learned Validation EM Weights")
    for ax in (ax_nll, ax_w):
        ax.grid(alpha=0.3)
        ax.legend()
    save_fig(fig, OUT_DIR / "ensemble_weights.png")

    # 2. Law of Total Expectation and Law of Total Variance
    var_examples = []
    var_corpus = {}
    for tok in ("char", "word"):
        cfg = tokenizers[tok]
        ind_tok = INDICATORS[tok]
        tok_id = cfg["vocab"].token_to_id[ind_tok]
        for ctx_text, note in cfg["contexts"]:
            history = cfg["vocab"].encode(cfg["tokenize"](ctx_text))
            probs = [m.prob(tok_id, history) for m in models[tok]]
            dec = indicator_variance_decomposition(probs, weights[tok])
            var_examples.append({
                "tokenizer": tok, "target_token": ind_tok, "context": repr(ctx_text), "note": note,
                "p1_uni": probs[0], "p2_bi": probs[1], "p3_tri": probs[2], "mean_p": dec["mean"],
                "total_var": dec["total_var"], "within_var": dec["within_var"],
                "between_var": dec["between_var"], "between_share": dec["between_share"],
            })
        for split in ("val", "gutenberg"):
            cv = corpus_indicator_variance(models[tok], weights[tok], cfg[split], tok_id)
            var_corpus[f"{tok}_{split}"] = {"target_token": ind_tok, **cv}
    save_csv(OUT_DIR / "variance_examples.csv", var_examples)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tok in zip(axes, ("char", "word")):
        sub = [r for r in var_examples if r["tokenizer"] == tok]
        xs = np.arange(len(sub))
        within = [r["within_var"] for r in sub]
        between = [r["between_var"] for r in sub]
        ymax = max(r["total_var"] for r in sub)
        ax.bar(xs, within, color="tab:blue", label="Within model")
        ax.bar(xs, between, bottom=within, color="tab:orange", label="Between models")
        for idx, row in enumerate(sub):
            share = 100 * row["between_share"]
            ax.text(idx, row["total_var"] + 0.02 * ymax, f"{share:.1f}%", ha="center", fontsize=8)
        ax.set(xticks=xs, ylabel="Variance", ylim=(0, 1.18 * ymax),
               title=f"{tok.title()} indicator for {INDICATORS[tok]!r}")
        ax.set_xticklabels([f"{r['context']}\n({r['note']})" for r in sub], fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    save_fig(fig, OUT_DIR / "total_variance.png")

    # 3. Step-level vs. Sequence-level model selection
    step_seq_rows, gaps = [], {}
    for tok in ("char", "word"):
        for split in ("val", "gutenberg"):
            enc = tokenizers[tok][split]
            res = compare_step_vs_sequence(models[tok], weights[tok], enc)
            if tok == "word":
                gaps[split] = [d["gap_seq_minus_step"] for d in res["per_doc"]]
            step_seq_rows.append({
                "tokenizer": tok, "split": split,
                "best_single_tok_nll": res["best_single_tok_nll"],
                "seq_tok_nll": res["seq_tok_nll"], "step_tok_nll": res["step_tok_nll"],
                "mean_post_uni": res["mean_posterior"][0], "mean_post_bi": res["mean_posterior"][1],
                "mean_post_tri": res["mean_posterior"][2],
                "mean_max_post": res["mean_max_posterior"],
                "step_beats_seq_doc_rate": res["step_beats_seq_doc_rate"],
            })
    save_csv(OUT_DIR / "step_vs_sequence.csv", step_seq_rows)

    fig, (ax_bar, ax_hist) = plt.subplots(1, 2, figsize=(11, 4))
    groups = ["Char\nVal", "Char\nGutenberg", "Word\nVal", "Word\nGutenberg"]
    xs, bw = np.arange(len(groups)), 0.25
    keys = ["best_single_tok_nll", "seq_tok_nll", "step_tok_nll"]
    labels = ["Best single", "Seq mixture", "Step mixture"]
    for i, (key, label) in enumerate(zip(keys, labels)):
        ax_bar.bar(xs + (i - 1) * bw, [r[key] for r in step_seq_rows], bw, label=label)
    ax_bar.set(xticks=xs, xticklabels=groups, ylabel="Token-level NLL (nats)",
               title="Step-Level vs. Sequence-Level Mixture")
    # Use common bins so both word splits are on the same scale.
    lo, hi = np.percentile(gaps["val"] + gaps["gutenberg"], [0.5, 99.5])
    hist_bins = np.linspace(min(-0.2, lo), hi, 35)
    for split, label in [("val", "Word Val"), ("gutenberg", "Word Gutenberg")]:
        ax_hist.hist(gaps[split], bins=hist_bins, density=True, alpha=0.55, label=label)
    ax_hist.axvline(0, color="black", ls="--", lw=1, label="No difference")
    ax_hist.set(xlabel="Seq NLL − Step NLL (nats/token)", ylabel="Density",
                title="Per-Passage Step Advantage (Word)")
    for ax in (ax_bar, ax_hist):
        ax.grid(alpha=0.3)
        ax.legend()
    save_fig(fig, OUT_DIR / "step_vs_sequence.png")

    # 4 and 5. Calibration, accept/reject, and distribution shift
    thresholds = np.linspace(0.0, 1.0, 101)
    tau_star = bayes_accept_threshold(COST_ERROR, COST_REJECT)
    shift_rows, ar_rows, corpus_stats = [], [], {}
    reliability_examples = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, tok in enumerate(("char", "word")):
        cfg = tokenizers[tok]
        ax_cal, ax_ar = axes[:, col]
        ax_cal.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        named_models = list(zip(MODEL_NAMES, [*models[tok], ensembles[tok]]))
        for split, raw, color, label in [
            ("val", val_raw, "tab:blue", "Val"), ("gutenberg", gut_raw, "tab:red", "Gutenberg"),
        ]:
            enc = cfg[split]
            num_docs = sum(bool(p) for p in enc)
            num_tokens = sum(len(p) for p in enc) + num_docs
            unk_rate = sum(p.count(UNK_ID) for p in enc) / (num_tokens - num_docs)
            corpus_stats[f"{tok}_{split}"] = {
                "num_docs": num_docs, "num_tokens": num_tokens, "unk_rate": unk_rate,
                "bpb_valid": is_lossless(enc, raw, cfg["vocab"]),
            }
            for idx, (name, model) in enumerate(named_models):
                scores, cal, confs, hits = score_model(model, enc, SEED + idx)
                shift_rows.append({
                    "tokenizer": tok, "split": split, "model": name, "unk_rate": unk_rate, **scores,
                })
            # The ensemble is last in MODEL_NAMES and supplies the reliability and cost curves.
            confs, hits = np.asarray(confs), np.asarray(hits)
            bayes = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, COST_REJECT)
            sweep = [accept_reject_metrics(confs, hits, t, COST_ERROR, COST_REJECT)
                     for t in thresholds]
            best = min(sweep, key=lambda r: r["expected_cost"])
            ar_rows.append({
                "tokenizer": tok, "split": split, "model": "ensemble", "cost_error": COST_ERROR,
                "cost_reject": COST_REJECT, "tau_star": tau_star,
                "always_accept_cost": bayes["always_accept_cost"],
                "always_reject_cost": COST_REJECT,
                "bayes_coverage": bayes["coverage"], "bayes_sel_acc": bayes["selective_acc"],
                "bayes_cost": bayes["expected_cost"], "emp_best_tau": best["threshold"],
                "emp_best_cost": best["expected_cost"],
                "miscalibration_penalty": bayes["expected_cost"] - best["expected_cost"],
            })
            if split == "gutenberg":
                example_bins = [0, 8] if tok == "char" else [4]
                reliability_examples[tok] = [cal["bins"][b] for b in example_bins]
            bins = [b for b in cal["bins"] if b["count"] > 0]
            xs = [b["mean_conf"] for b in bins]
            ys = [b["mean_acc"] for b in bins]
            ax_cal.plot(xs, ys, "o-", ms=4, color=color, label=f"{label} (ECE={cal['ece']:.3f})")
            ax_ar.plot(thresholds, [r["expected_cost"] for r in sweep], color=color, label=label)
            ax_ar.scatter(best["threshold"], best["expected_cost"], color=color, s=50, zorder=5)
            ax_ar.scatter(tau_star, bayes["expected_cost"], color=color, marker="*", s=110,
                          edgecolor="black", zorder=6)
        ax_cal.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence",
                   ylabel="Empirical accuracy", title=f"{tok.title()} Ensemble Reliability")
        ax_ar.axvline(tau_star, color="black", ls="--", lw=1)
        ax_ar.axhline(COST_REJECT, color="gray", ls=":", lw=1)
        ax_ar.set(xlabel=r"Confidence threshold $\tau$", ylabel="Expected cost per token",
                  title=f"{tok.title()} Accept/Reject (reject cost {COST_REJECT:g})")
        for ax in (ax_cal, ax_ar):
            ax.grid(alpha=0.3)
            ax.legend()
    save_fig(fig, OUT_DIR / "calibration_accept_reject.png")
    save_csv(OUT_DIR / "accept_reject.csv", ar_rows)
    save_csv(OUT_DIR / "domain_shift.csv", shift_rows)

    shift_lookup = {(r["tokenizer"], r["split"], r["model"]): r for r in shift_rows}
    fig, (ax_nll, ax_ece) = plt.subplots(1, 2, figsize=(11, 4))
    xs, bw = np.arange(len(MODEL_NAMES)), 0.19
    series = [
        ("char", "val", "tab:blue", "Char Val"),
        ("char", "gutenberg", "tab:cyan", "Char Gutenberg"),
        ("word", "val", "tab:orange", "Word Val"),
        ("word", "gutenberg", "tab:red", "Word Gutenberg"),
    ]
    for i, (tok, split, color, label) in enumerate(series):
        offset = (i - 1.5) * bw
        nll = [shift_lookup[(tok, split, m)]["tok_nll"] for m in MODEL_NAMES]
        ece = [shift_lookup[(tok, split, m)]["ece"] for m in MODEL_NAMES]
        ax_nll.bar(xs + offset, nll, bw, color=color, label=label)
        ax_ece.bar(xs + offset, ece, bw, color=color, label=label)
    ax_nll.set(ylabel="Token-level NLL (nats)", title="In-Domain vs. Gutenberg Shift (NLL)")
    ax_ece.set(ylabel="Expected Calibration Error (ECE)", title="Calibration Under Shift")
    for ax in (ax_nll, ax_ece):
        ax.set(xticks=xs, xticklabels=[m.title() for m in MODEL_NAMES])
        ax.grid(alpha=0.3)
    ax_nll.set_ylim(0, 7)
    ax_nll.legend(loc="upper left", ncol=2)
    ax_ece.legend(loc="upper left")
    save_fig(fig, OUT_DIR / "domain_shift.png")

    step_summary = {}
    for r in step_seq_rows:
        step_summary[f"{r['tokenizer']}_{r['split']}"] = {
            "step": r["step_tok_nll"], "seq": r["seq_tok_nll"],
            "wins": r["step_beats_seq_doc_rate"],
        }
    shift_summary = {}
    for (tok, split, model), row in shift_lookup.items():
        if model == "ensemble":
            shift_summary[f"{tok}_{split}"] = {k: row[k] for k in ("tok_nll", "tok_ppl", "ece")}
    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "validation vs. Project Gutenberg Pride and Prejudice (test untouched)",
            "seed": SEED, "top_k": TOP_K, "num_bins": NUM_BINS,
            "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS,
            "cost_error": COST_ERROR, "cost_reject": COST_REJECT, "indicators": INDICATORS,
        },
        "gutenberg_corpus": {
            "num_passages": len(gut_raw),
            "total_bytes": sum(len(p.encode("utf-8")) for p in gut_raw),
        },
        "corpus_stats": corpus_stats,
        "em_weights": {tok: weights[tok].tolist() for tok in weights},
        "corpus_variance": var_corpus,
        "highlights": {
            "val_nll_em": {r["tokenizer"]: r["val_nll_em"] for r in weight_rows},
            "step_vs_seq_nll": step_summary, "ensemble_shift": shift_summary,
            "gutenberg_reliability": reliability_examples,
        },
    })

    for r in weight_rows:
        tok = r["tokenizer"]
        print(f"{tok.title()} EM weights {weights[tok].round(4)}, Val NLL {r['val_nll_em']:.4f}")
    for r in ar_rows:
        print(f"{r['tokenizer']:4s} {r['split']:9s} Bayes reject-rule cost {r['bayes_cost']:.4f}")
    print(f"Saved Section 7 results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
