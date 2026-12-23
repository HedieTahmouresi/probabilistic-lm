"""Section 7: Weighted n-gram ensemble, total variance, calibration, accept/reject, and shift."""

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
    collect_top1_predictions,
    compare_step_vs_sequence,
    corpus_indicator_variance,
    fit_weights_em,
    grid_search_weights,
    indicator_variance_decomposition,
    sweep_thresholds,
)
from probabilistic_lm.evaluation import evaluate_passages
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID, tokenize_chars, tokenize_words

OUT_DIR = Path("results/section7")
GUTENBERG_PATH = Path("data/raw/pride-and-prejudice.txt")
SEED = 42
TOP_K = 5
NUM_BINS = 10
GRID_STEP = 0.05
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
COST_ERROR = 1.0
COST_REJECTS = [0.20, 0.35, 0.50]
PLOT_COST_REJECT = 0.35

INDICATORS = {"char": "e", "word": "the"}
CHAR_CONTEXTS = [
    ("th", "seen common"),
    ("qu", "disagreement"),
    ("ROMEO:\n", "seen low-prob"),
    ("xz", "unseen trigram"),
]
# Trailing space makes " " the shared bigram context while the trigram sees (word, " ").
WORD_CONTEXTS = [
    ("of ", "seen common"),
    ("in ", "seen common"),
    ("ROMEO:", "seen low-prob"),
    ("Pride ", "OOD unseen"),
]


def unseen_context_rate(model, encoded_passages):
    """Fraction of predicted positions whose full (order - 1)-gram context was unseen."""
    if model.order == 1:
        return 0.0
    ctx_len = model.order - 1
    unseen = 0
    total = 0
    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage) + [EOS_ID]
        for i in range(ctx_len, len(seq)):
            total += 1
            if not model.is_context_seen(seq[i - ctx_len : i]):
                unseen += 1
    return unseen / total


def plot_weights(grid_data, weights, gut_diag_weights):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    titles = ("Character Ensemble (Validation NLL)", "Word Ensemble (Validation NLL)")
    for ax, tok, title in zip(axes, ("char", "word"), titles):
        rows = grid_data[tok]
        sc = ax.tricontourf(
            [r["w1"] for r in rows],
            [r["w2"] for r in rows],
            [r["nll"] for r in rows],
            levels=18,
            cmap="viridis_r",
        )
        fig.colorbar(sc, ax=ax, label="Validation NLL (nats)")
        w_em = weights[tok]
        gut_weights = gut_diag_weights[tok]
        ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=1.0)
        ax.scatter([1 / 3], [1 / 3], c="white", edgecolor="black", s=55, zorder=5,
                   label="Equal (1/3, 1/3, 1/3)")
        ax.scatter([w_em[0]], [w_em[1]], c="tab:red", marker="*", s=160, zorder=6,
                   label=f"Val EM ({w_em[0]:.2f}, {w_em[1]:.2f}, {w_em[2]:.2f})")
        ax.scatter([gut_weights[0]], [gut_weights[1]], c="tab:orange", marker="^", s=85, zorder=6,
                   label=f"Gutenberg diag ({gut_weights[0]:.2f}, {gut_weights[1]:.2f}, {gut_weights[2]:.2f})")
        ax.set(
            xlabel="Unigram weight $w_1$",
            ylabel="Bigram weight $w_2$ ($w_3 = 1 - w_1 - w_2$)",
            xlim=(-0.03, 1.03),
            ylim=(-0.03, 1.03),
            title=title,
        )
        ax.legend(fontsize=7.5, loc="upper right")
    save_fig(fig, OUT_DIR / "ensemble_weights.png")


def plot_variance(var_examples, var_corpus):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    char_ex = [r for r in var_examples if r["tokenizer"] == "char"]
    x1 = np.arange(len(char_ex))
    within1 = [r["within_var"] for r in char_ex]
    between1 = [r["between_var"] for r in char_ex]
    ax1.bar(x1, within1, color="tab:blue", label=r"Within-model $E[\mathrm{Var}(X|M)]$")
    ax1.bar(x1, between1, bottom=within1, color="tab:orange", label=r"Between-model $\mathrm{Var}(E[X|M])$")
    for idx, row in enumerate(char_ex):
        ax1.text(idx, row["total_var"] + 0.004, f"{100 * row['between_share']:.1f}%",
                 ha="center", va="bottom", fontsize=8)
    ax1.set(
        xticks=x1,
        ylabel="Variance",
        title=r'Indicator $X = \mathbf{1}[x_t = \text{"e"}]$ (Concrete Contexts)',
    )
    ax1.set_ylim(0, max(r["total_var"] for r in char_ex) * 1.14)
    ax1.set_xticklabels([f"{r['context']}\n({r['note']})" for r in char_ex], fontsize=7.5)
    ax1.legend(fontsize=8)

    x2 = np.arange(len(var_corpus))
    within2 = [r["mean_within_var"] for r in var_corpus]
    between2 = [r["mean_between_var"] for r in var_corpus]
    ax2.bar(x2, within2, color="tab:blue", label="Within-model")
    ax2.bar(x2, between2, bottom=within2, color="tab:orange", label="Between-model")
    for idx, row in enumerate(var_corpus):
        ax2.text(idx, row["mean_total_var"] + 0.0015, f"{100 * row['between_share']:.1f}%",
                 ha="center", va="bottom", fontsize=8)
    ax2.set(
        xticks=x2,
        ylabel="Mean variance across positions",
        title="Corpus-Mean Indicator Variance (Between %)",
    )
    ax2.set_ylim(0, max(r["mean_total_var"] for r in var_corpus) * 1.16)
    labels = [f"{r['tokenizer'].title()} '{r['target_token']}'\n{r['split'].title()}" for r in var_corpus]
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "total_variance.png")


def plot_step_vs_sequence(rows, full_results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    groups = [
        ("char", "val", "Char\nVal"),
        ("char", "gutenberg", "Char\nGutenberg"),
        ("word", "val", "Word\nVal"),
        ("word", "gutenberg", "Word\nGutenberg"),
    ]
    bars = [
        ("uni_tok_nll", "Unigram", "tab:gray"),
        ("bi_tok_nll", "Bigram", "tab:cyan"),
        ("tri_tok_nll", "Trigram", "tab:blue"),
        ("seq_tok_nll", "Seq mixture", "tab:orange"),
        ("step_tok_nll", "Step mixture", "tab:green"),
    ]
    x_groups = np.arange(len(groups))
    bar_width = 0.16
    lookup = {(r["tokenizer"], r["split"]): r for r in rows}
    for i, (key, label, color) in enumerate(bars):
        vals = [lookup[(t, s)][key] for t, s, _ in groups]
        ax1.bar(x_groups + (i - 2) * bar_width, vals, bar_width, label=label, color=color)
    ax1.set(xticks=x_groups, ylabel="Token-level NLL (nats)", title="Step-Level vs. Sequence-Level Mixture")
    ax1.set_xticklabels([g[2] for g in groups], fontsize=8.5)
    ax1.legend(fontsize=7.5, ncol=2)

    for split, color, label in [("val", "tab:blue", "Shakespeare Val"), ("gutenberg", "tab:red", "Pride & Prejudice")]:
        docs = full_results[("word", split)]["per_doc"]
        ax2.scatter(
            [d["num_tokens"] for d in docs],
            [d["gap_seq_minus_step"] for d in docs],
            s=10,
            alpha=0.35,
            color=color,
            label=label,
        )
    ax2.axhline(0.0, color="black", ls="--", lw=1.0)
    ax2.set(
        xscale="log",
        xlabel="Passage length (word tokens, log scale)",
        ylabel="Seq NLL - Step NLL (nats/token)",
        title="Per-Passage Advantage of Step-Level Selection (Word)",
    )
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "step_vs_sequence.png")


def plot_calibration_and_ar(cal_store, pred_store, thresholds):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    tau_star = bayes_accept_threshold(COST_ERROR, PLOT_COST_REJECT)
    cal_lines = [
        ("val", "ensemble", "tab:blue", "-", "Ensemble (Val)"),
        ("gutenberg", "ensemble", "tab:red", "-", "Ensemble (Gutenberg)"),
        ("val", "trigram", "tab:blue", ":", "Trigram (Val)"),
        ("gutenberg", "trigram", "tab:red", ":", "Trigram (Gutenberg)"),
    ]
    for col, tok in enumerate(("char", "word")):
        ax_cal = axes[0, col]
        ax_ar = axes[1, col]
        ax_cal.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
        for split, model_name, color, ls, label in cal_lines:
            cal = cal_store[(tok, split, model_name)]
            xs = [b["mean_conf"] for b in cal["bins"] if b["count"] > 0]
            ys = [b["mean_acc"] for b in cal["bins"] if b["count"] > 0]
            ax_cal.plot(xs, ys, marker="o", ms=4, color=color, ls=ls, label=f"{label} (ECE={cal['ece']:.3f})")
        ax_cal.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean predicted confidence",
            ylabel="Empirical accuracy",
            title=f"{tok.title()} Reliability ({NUM_BINS} bins)",
        )
        ax_cal.grid(alpha=0.25)
        ax_cal.legend(fontsize=7.5)

        for split, color, label in [("val", "tab:blue", "Ensemble (Val)"), ("gutenberg", "tab:red", "Ensemble (Gutenberg)")]:
            confs, hits = pred_store[(tok, split, "ensemble")]
            sweep_rows, best_row = sweep_thresholds(confs, hits, thresholds, COST_ERROR, PLOT_COST_REJECT)
            bayes_row = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, PLOT_COST_REJECT)
            ax_ar.plot([r["threshold"] for r in sweep_rows], [r["expected_cost"] for r in sweep_rows],
                       color=color, lw=1.8, label=label)
            ax_ar.scatter([best_row["threshold"]], [best_row["expected_cost"]],
                          color=color, marker="o", s=50, zorder=5)
            ax_ar.scatter([tau_star], [bayes_row["expected_cost"]],
                          color=color, marker="*", s=110, edgecolor="black", zorder=6)
        ax_ar.scatter([], [], color="gray", marker="*", s=90, edgecolor="black", label=r"Cost at Bayes $\tau^*$")
        ax_ar.scatter([], [], color="gray", marker="o", s=45, label=r"Empirical best $\hat{\tau}$")
        ax_ar.axvline(tau_star, color="black", ls="--", lw=1.0, label=f"Bayes $\\tau^* = {tau_star:.2f}$")
        ax_ar.axhline(PLOT_COST_REJECT, color="gray", ls=":", lw=1.0, label=f"Always reject ({PLOT_COST_REJECT:.2f})")
        ax_ar.set(
            xlabel=r"Confidence threshold $\tau$",
            ylabel="Expected cost per token",
            title=f"{tok.title()} Accept/Reject ($C_{{err}}=1, C_{{rej}}={PLOT_COST_REJECT}$)",
        )
        ax_ar.grid(alpha=0.25)
        ax_ar.legend(fontsize=7.2)
    save_fig(fig, OUT_DIR / "calibration_accept_reject.png")


def plot_domain_shift(shift_lookup):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    model_order = ["unigram", "bigram", "trigram", "ensemble"]
    x_models = np.arange(len(model_order))
    bar_width = 0.19
    series = [
        ("char", "val", "tab:blue", "Char Val"),
        ("char", "gutenberg", "tab:cyan", "Char Gutenberg"),
        ("word", "val", "tab:orange", "Word Val"),
        ("word", "gutenberg", "tab:red", "Word Gutenberg"),
    ]
    for i, (tok, split, color, label) in enumerate(series):
        ax1.bar(x_models + (i - 1.5) * bar_width, [shift_lookup[(tok, split, m)]["tok_nll"] for m in model_order],
                bar_width, color=color, label=label)
        ax2.bar(x_models + (i - 1.5) * bar_width, [shift_lookup[(tok, split, m)]["ece"] for m in model_order],
                bar_width, color=color, label=label)
    for ax, ylabel, title in [
        (ax1, "Token-level NLL (nats)", "In-Domain vs. Gutenberg Shift (NLL)"),
        (ax2, "Expected Calibration Error (ECE)", "Calibration Under Shift"),
    ]:
        ax.set(xticks=x_models, ylabel=ylabel, title=title)
        ax.set_xticklabels([m.title() for m in model_order])
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "domain_shift.png")


def main():
    data = load_shakespeare()
    val_raw = data["splits"]["validation"]
    gut_raw = split_passages(load_gutenberg_text(GUTENBERG_PATH))

    vocabs = {"char": data["character"]["vocab"], "word": data["word"]["vocab"]}
    tokenizers = {"char": tokenize_chars, "word": tokenize_words}
    alphas = {"char": CHAR_ALPHAS, "word": WORD_ALPHAS}
    contexts = {"char": CHAR_CONTEXTS, "word": WORD_CONTEXTS}
    encoded_splits = {
        "char": {
            "train": data["character"]["train"],
            "val": data["character"]["val"],
            "gutenberg": [vocabs["char"].encode(tokenize_chars(p)) for p in gut_raw],
        },
        "word": {
            "train": data["word"]["train"],
            "val": data["word"]["val"],
            "gutenberg": [vocabs["word"].encode(tokenize_words(p)) for p in gut_raw],
        },
    }
    models = {
        tok: [
            NGramModel(order, len(vocabs[tok]), "bayesian", alphas[tok][order]).fit(encoded_splits[tok]["train"])
            for order in (1, 2, 3)
        ]
        for tok in ("char", "word")
    }

    # 1. Validation weight tuning via EM (cross-checked with 0.05 simplex grid)
    weight_rows = []
    grid_data = {}
    weights = {}
    ensembles = {}
    gut_diag_weights = {}

    for tok in ("char", "word"):
        p_val = collect_component_probs(models[tok], encoded_splits[tok]["val"], include_eos=True)
        p_gut = collect_component_probs(models[tok], encoded_splits[tok]["gutenberg"], include_eos=True)
        w_em, nll_em = fit_weights_em(p_val)
        w_grid, nll_grid, grid_rows = grid_search_weights(p_val, step=GRID_STEP)
        nll_equal = float(-np.mean(np.log(p_val @ np.full(3, 1.0 / 3.0))))
        # Diagnostic-only Gutenberg refit (never used to evaluate Gutenberg).
        gut_weights, gut_nll = fit_weights_em(p_gut)
        weights[tok] = w_em
        gut_diag_weights[tok] = gut_weights
        grid_data[tok] = grid_rows
        ensembles[tok] = WeightedNGramEnsemble(models[tok], w_em)
        indiv_nlls = [float(-np.mean(np.log(p_val[:, m]))) for m in range(3)]
        weight_rows.append({
            "tokenizer": tok,
            "w1_em": round(float(w_em[0]), 6),
            "w2_em": round(float(w_em[1]), 6),
            "w3_em": round(float(w_em[2]), 6),
            "val_nll_em": round(nll_em, 6),
            "w1_grid": round(float(w_grid[0]), 4),
            "w2_grid": round(float(w_grid[1]), 4),
            "w3_grid": round(float(w_grid[2]), 4),
            "val_nll_grid": round(nll_grid, 6),
            "val_nll_equal": round(nll_equal, 6),
            "val_nll_uni": round(indiv_nlls[0], 6),
            "val_nll_bi": round(indiv_nlls[1], 6),
            "val_nll_tri": round(indiv_nlls[2], 6),
            "gut_diag_w1": round(float(gut_weights[0]), 6),
            "gut_diag_w2": round(float(gut_weights[1]), 6),
            "gut_diag_w3": round(float(gut_weights[2]), 6),
            "gut_diag_nll": round(gut_nll, 6),
            "gut_nll_val_weights": round(float(-np.mean(np.log(p_gut @ w_em))), 6),
        })
    save_csv(OUT_DIR / "weights_tuning.csv", weight_rows)
    plot_weights(grid_data, weights, gut_diag_weights)

    # 2. Law of Total Expectation & Law of Total Variance
    var_examples = []
    var_corpus = []
    for tok in ("char", "word"):
        ind_tok = INDICATORS[tok]
        tok_id = vocabs[tok].token_to_id[ind_tok]
        for ctx_text, note in contexts[tok]:
            history = vocabs[tok].encode(tokenizers[tok](ctx_text))
            probs = [m.prob(tok_id, history) for m in models[tok]]
            dec = indicator_variance_decomposition(probs, weights[tok])
            var_examples.append({
                "tokenizer": tok,
                "target_token": ind_tok,
                "context": repr(ctx_text),
                "note": note,
                "p1_uni": round(probs[0], 6),
                "p2_bi": round(probs[1], 6),
                "p3_tri": round(probs[2], 6),
                "mean_p": round(dec["mean"], 6),
                "total_var": round(dec["total_var"], 6),
                "within_var": round(dec["within_var"], 6),
                "between_var": round(dec["between_var"], 6),
                "between_share": round(dec["between_share"], 4),
            })
        for split in ("val", "gutenberg"):
            corpus_var = corpus_indicator_variance(
                models[tok], weights[tok], encoded_splits[tok][split], tok_id, include_eos=True
            )
            var_corpus.append({
                "tokenizer": tok,
                "split": split,
                "target_token": ind_tok,
                "num_tokens": corpus_var["num_tokens"],
                "mean_p": round(corpus_var["mean_p"], 6),
                "mean_total_var": round(corpus_var["mean_total_var"], 6),
                "mean_within_var": round(corpus_var["mean_within_var"], 6),
                "mean_between_var": round(corpus_var["mean_between_var"], 6),
                "between_share": round(corpus_var["between_share"], 4),
            })
    save_csv(OUT_DIR / "variance_examples.csv", var_examples)
    save_csv(OUT_DIR / "variance_summary.csv", var_corpus)
    plot_variance(var_examples, var_corpus)

    # 3. Sequence-level vs. Step-level model selection
    step_seq_rows = []
    step_seq_full = {}
    for tok in ("char", "word"):
        for split in ("val", "gutenberg"):
            res = compare_step_vs_sequence(models[tok], weights[tok], encoded_splits[tok][split])
            step_seq_full[(tok, split)] = res
            step_seq_rows.append({
                "tokenizer": tok,
                "split": split,
                "num_docs": res["num_docs"],
                "num_tokens": res["num_tokens"],
                "uni_tok_nll": round(res["model_tok_nlls"][0], 6),
                "bi_tok_nll": round(res["model_tok_nlls"][1], 6),
                "tri_tok_nll": round(res["model_tok_nlls"][2], 6),
                "seq_tok_nll": round(res["seq_tok_nll"], 6),
                "step_tok_nll": round(res["step_tok_nll"], 6),
                "oracle_tok_nll": round(res["oracle_tok_nll"], 6),
                "seq_doc_nll": round(res["seq_doc_nll"], 6),
                "step_doc_nll": round(res["step_doc_nll"], 6),
                "mean_post_uni": round(res["mean_posterior"][0], 4),
                "mean_post_bi": round(res["mean_posterior"][1], 4),
                "mean_post_tri": round(res["mean_posterior"][2], 4),
                "mean_max_post": round(res["mean_max_posterior"], 4),
                "step_beats_seq_doc_rate": round(res["step_beats_seq_doc_rate"], 4),
            })
    save_csv(OUT_DIR / "step_vs_sequence.csv", step_seq_rows)
    plot_step_vs_sequence(step_seq_rows, step_seq_full)

    # 4 & 5. Full metrics, 10-bin calibration, accept/reject (0.01 grid), and Gutenberg shift
    shift_rows = []
    bin_rows = []
    ar_rows = []
    cal_store = {}
    pred_store = {}
    thresholds = np.linspace(0.0, 1.0, 101)

    for tok in ("char", "word"):
        named_models = [
            ("unigram", models[tok][0]),
            ("bigram", models[tok][1]),
            ("trigram", models[tok][2]),
            ("ensemble", ensembles[tok]),
        ]
        for split, raw_passages in [("val", val_raw), ("gutenberg", gut_raw)]:
            enc = encoded_splits[tok][split]
            for model_idx, (model_name, model) in enumerate(named_models):
                ev = evaluate_passages(
                    model, enc, raw_passages=raw_passages, vocab=vocabs[tok],
                    top_k=TOP_K, include_eos=True,
                )
                confs, hits = collect_top1_predictions(
                    model, enc, include_eos=True, seed=SEED + model_idx
                )
                cal = calibration_metrics(confs, hits, num_bins=NUM_BINS)
                cal_store[(tok, split, model_name)] = cal
                pred_store[(tok, split, model_name)] = (confs, hits)
                tok_metrics = ev["token_level"]
                doc_metrics = ev["doc_level"]
                unseen_rate = None if model_name == "ensemble" else unseen_context_rate(model, enc)
                shift_rows.append({
                    "tokenizer": tok,
                    "split": split,
                    "model": model_name,
                    "num_docs": ev["num_docs"],
                    "num_tokens": ev["num_tokens"],
                    "unk_rate": round(ev["unk_tokens"] / (ev["num_tokens"] - ev["num_docs"]), 6),
                    "unseen_ctx_rate": round(unseen_rate, 6) if unseen_rate is not None else None,
                    "bpb_valid": ev["bpb_valid"],
                    "tok_nll": round(tok_metrics["nll"], 6),
                    "doc_nll": round(doc_metrics["nll"], 6),
                    "tok_ppl": round(tok_metrics["perplexity"], 4),
                    "tok_bpb": round(tok_metrics["bpb"], 6) if tok_metrics["bpb"] is not None else None,
                    "tok_top1": round(tok_metrics["top1_acc"], 6),
                    "tok_top5": round(tok_metrics["topk_acc"], 6),
                    "tok_brier": round(tok_metrics["brier"], 6),
                    "mean_conf": round(cal["mean_confidence"], 6),
                    "greedy_acc": round(cal["accuracy"], 6),
                    "ece": round(cal["ece"], 6),
                    "mce": round(cal["mce"], 6),
                })
                for b in cal["bins"]:
                    bin_rows.append({
                        "tokenizer": tok,
                        "split": split,
                        "model": model_name,
                        "bin_low": round(b["bin_low"], 2),
                        "bin_high": round(b["bin_high"], 2),
                        "count": b["count"],
                        "mean_conf": round(b["mean_conf"], 6) if b["mean_conf"] is not None else None,
                        "mean_acc": round(b["mean_acc"], 6) if b["mean_acc"] is not None else None,
                        "gap": round(b["gap"], 6) if b["gap"] is not None else None,
                    })
                if model_name in ("trigram", "ensemble"):
                    for c_rej in COST_REJECTS:
                        tau_star = bayes_accept_threshold(COST_ERROR, c_rej)
                        bayes_row = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, c_rej)
                        _, best_row = sweep_thresholds(confs, hits, thresholds, COST_ERROR, c_rej)
                        ar_rows.append({
                            "tokenizer": tok,
                            "split": split,
                            "model": model_name,
                            "cost_error": COST_ERROR,
                            "cost_reject": c_rej,
                            "tau_star": round(tau_star, 4),
                            "always_accept_cost": round(bayes_row["always_accept_cost"], 6),
                            "always_reject_cost": round(bayes_row["always_reject_cost"], 6),
                            "bayes_coverage": round(bayes_row["coverage"], 6),
                            "bayes_sel_acc": (
                                round(bayes_row["selective_acc"], 6)
                                if bayes_row["selective_acc"] is not None
                                else None
                            ),
                            "bayes_cost": round(bayes_row["expected_cost"], 6),
                            "emp_best_tau": round(best_row["threshold"], 4),
                            "emp_best_cost": round(best_row["expected_cost"], 6),
                            "miscalibration_penalty": round(
                                bayes_row["expected_cost"] - best_row["expected_cost"], 6
                            ),
                        })

    save_csv(OUT_DIR / "domain_shift.csv", shift_rows)
    save_csv(OUT_DIR / "calibration_bins.csv", bin_rows)
    save_csv(OUT_DIR / "accept_reject.csv", ar_rows)

    # Secondary zero-<UNK> lossless char subset BPB check on Gutenberg
    gut_char_enc = encoded_splits["char"]["gutenberg"]
    keep_gut = [i for i, p in enumerate(gut_char_enc) if UNK_ID not in p]
    gut_sub_raw = [gut_raw[i] for i in keep_gut]
    gut_sub_enc = [gut_char_enc[i] for i in keep_gut]
    gut_total_bytes = sum(len(p.encode("utf-8")) for p in gut_raw)
    gut_lossless_bytes = sum(len(p.encode("utf-8")) for p in gut_sub_raw)

    shift_lookup = {(r["tokenizer"], r["split"], r["model"]): r for r in shift_rows}
    bpb_rows = []
    for model_name, model in [
        ("unigram", models["char"][0]),
        ("bigram", models["char"][1]),
        ("trigram", models["char"][2]),
        ("ensemble", ensembles["char"]),
    ]:
        val_bpb = shift_lookup[("char", "val", model_name)]["tok_bpb"]
        ev_gut = evaluate_passages(
            model, gut_sub_enc, raw_passages=gut_sub_raw, vocab=vocabs["char"],
            top_k=TOP_K, include_eos=True, require_bpb=True,
        )
        gut_bpb = ev_gut["token_level"]["bpb"]
        bpb_rows.append({
            "model": model_name,
            "val_docs": len(val_raw),
            "val_tok_bpb": round(val_bpb, 6),
            "gut_lossless_docs": ev_gut["num_docs"],
            "gut_lossless_bytes": ev_gut["total_bytes"],
            "gut_lossless_tok_bpb": round(gut_bpb, 6),
            "bpb_increase": round(gut_bpb - val_bpb, 6),
        })
    save_csv(OUT_DIR / "domain_shift_bpb.csv", bpb_rows)
    plot_calibration_and_ar(cal_store, pred_store, thresholds)
    plot_domain_shift(shift_lookup)

    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "validation vs. Project Gutenberg Pride and Prejudice (test untouched)",
            "seed": SEED,
            "top_k": TOP_K,
            "num_bins": NUM_BINS,
            "grid_step": GRID_STEP,
            "char_alphas": CHAR_ALPHAS,
            "word_alphas": WORD_ALPHAS,
            "cost_error": COST_ERROR,
            "cost_rejects": COST_REJECTS,
            "threshold_grid_step": 0.01,
            "indicators": INDICATORS,
        },
        "gutenberg_corpus": {
            "num_passages": len(gut_raw),
            "total_bytes": gut_total_bytes,
            "lossless_char_passages": len(keep_gut),
            "lossless_char_passage_share": len(keep_gut) / len(gut_raw),
            "lossless_char_bytes": gut_lossless_bytes,
            "lossless_char_byte_share": gut_lossless_bytes / gut_total_bytes,
        },
        "weights_tuning": weight_rows,
        "variance_examples": var_examples,
        "variance_summary": var_corpus,
        "step_vs_sequence": step_seq_rows,
        "domain_shift": shift_rows,
        "domain_shift_bpb": bpb_rows,
        "accept_reject": ar_rows,
    })

    print("\n1) Validation-tuned EM weights (and diagnostic Gutenberg refit):")
    for r in weight_rows:
        w = f"({r['w1_em']:.3f}, {r['w2_em']:.3f}, {r['w3_em']:.3f})"
        gd = f"({r['gut_diag_w1']:.3f}, {r['gut_diag_w2']:.3f}, {r['gut_diag_w3']:.3f})"
        print(f"  {r['tokenizer']:<4} | EM w={w} val_nll={r['val_nll_em']:.4f} | gut_diag={gd}")
    print("\n2) Law of Total Variance (corpus averages):")
    for r in var_corpus:
        print(f"  {r['tokenizer']:<4} '{r['target_token']}' {r['split']:<9} | "
              f"tot={r['mean_total_var']:.5f} between={100 * r['between_share']:.1f}%")
    print("\n3) Step-level vs. Sequence-level selection:")
    for r in step_seq_rows:
        print(f"  {r['tokenizer']:<4} {r['split']:<9} | step={r['step_tok_nll']:.4f} "
              f"seq={r['seq_tok_nll']:.4f} oracle={r['oracle_tok_nll']:.4f} "
              f"wins={100 * r['step_beats_seq_doc_rate']:.1f}%")
    print("\n4) Domain shift & calibration:")
    for r in shift_rows:
        unseen_str = f"{r['unseen_ctx_rate']:.3f}" if r["unseen_ctx_rate"] is not None else "  -  "
        print(f"  {r['tokenizer']:<4} {r['split']:<9} {r['model']:<8} | nll={r['tok_nll']:.4f} "
              f"ppl={r['tok_ppl']:6.2f} top1={r['tok_top1']:.3f} ece={r['ece']:.4f} unseen={unseen_str}")
    print("\n5) Accept/reject summary (ensemble, C_err=1.0):")
    for r in ar_rows:
        if r["model"] == "ensemble":
            print(f"  {r['tokenizer']:<4} {r['split']:<9} C_rej={r['cost_reject']:.2f} | "
                  f"cov={r['bayes_coverage']:.3f} cost={r['bayes_cost']:.4f} "
                  f"best={r['emp_best_cost']:.4f} @ {r['emp_best_tau']:.2f}")
    print(f"\nSaved all Section 7 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
