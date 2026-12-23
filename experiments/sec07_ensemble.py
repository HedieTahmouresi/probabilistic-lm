"""Section 7: Weighted n-gram ensemble, total variance, calibration, accept/reject, and shift."""

from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.data import load_gutenberg_text, split_passages
from probabilistic_lm.ensemble import (
    WeightedNGramEnsemble, accept_reject_metrics, bayes_accept_threshold, calibration_metrics,
    collect_component_probs, compare_step_vs_sequence, fit_weights_em, grid_search_weights,
    indicator_variance_decomposition, sweep_thresholds,
)
from probabilistic_lm.evaluation import evaluate_passages
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID, tokenize_chars, tokenize_words

OUT_DIR = Path("results/section7")
GUTENBERG_PATH = Path("data/raw/pride-and-prejudice.txt")
SEED, TOP_K, NUM_BINS, GRID_STEP = 42, 5, 10, 0.05
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
COST_ERROR, COST_REJECTS, PLOT_COST_REJECT = 1.0, [0.20, 0.35, 0.50], 0.35

INDICATORS = {"char": "e", "word": "the"}
CHAR_CONTEXTS = [
    ("th", "seen common"), ("qu", "disagreement"),
    ("ROMEO:\n", "seen low-prob"), ("xz", "unseen trigram"),
]
# Trailing space makes " " the shared bigram context while the trigram sees (word, " ").
WORD_CONTEXTS = [
    ("of ", "seen common"), ("in ", "seen common"),
    ("ROMEO:", "seen low-prob"), ("Pride ", "OOD unseen"),
]


def unseen_context_rate(model, encoded_passages):
    """Fraction of predicted positions whose full (order - 1)-gram context was unseen."""
    if model.order == 1:
        return 0.0
    ctx_len = model.order - 1
    unseen = total = 0
    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage) + [EOS_ID]
        for i in range(ctx_len, len(seq)):
            total += 1
            if not model.is_context_seen(seq[i - ctx_len : i]):
                unseen += 1
    return unseen / total


def corpus_indicator_variance(models, weights, encoded_passages, token_id):
    """Average Law of Total Variance decomposition for indicator X = 1[x_t == token_id]."""
    ctx_len = max(m.order for m in models) - 1
    rows = []
    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage) + [EOS_ID]
        for i in range(ctx_len, len(seq)):
            hist = seq[i - ctx_len : i]
            rows.append([m.prob(token_id, hist) for m in models])
    P = np.asarray(rows, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean_p = P @ w
    tot_v = mean_p * (1.0 - mean_p)
    within_v = (P * (1.0 - P)) @ w
    between_v = ((P - mean_p[:, None]) ** 2) @ w
    tot_m, bet_m = float(np.mean(tot_v)), float(np.mean(between_v))
    return {
        "num_tokens": len(P), "mean_p": float(np.mean(mean_p)), "mean_total_var": tot_m,
        "mean_within_var": float(np.mean(within_v)), "mean_between_var": bet_m,
        "between_share": bet_m / tot_m if tot_m > 0.0 else 0.0,
    }


def _r(val, digits=6):
    return None if val is None else round(float(val), digits)


def plot_weights(grid_data, weights, gut_diag_w):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    titles = ("Character Ensemble (Validation NLL)", "Word Ensemble (Validation NLL)")
    for ax, tok, title in zip(axes, ("char", "word"), titles):
        rows = grid_data[tok]
        sc = ax.tricontourf(
            [r["w1"] for r in rows], [r["w2"] for r in rows], [r["nll"] for r in rows],
            levels=18, cmap="viridis_r",
        )
        fig.colorbar(sc, ax=ax, label="Validation NLL (nats)")
        w_em, w_gd = weights[tok], gut_diag_w[tok]
        ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=1.0)
        ax.scatter([1 / 3], [1 / 3], c="white", edgecolor="black", s=55, zorder=5,
                   label="Equal (1/3, 1/3, 1/3)")
        ax.scatter([w_em[0]], [w_em[1]], c="tab:red", marker="*", s=160, zorder=6,
                   label=f"Val EM ({w_em[0]:.2f}, {w_em[1]:.2f}, {w_em[2]:.2f})")
        ax.scatter([w_gd[0]], [w_gd[1]], c="tab:orange", marker="^", s=85, zorder=6,
                   label=f"Gutenberg diag ({w_gd[0]:.2f}, {w_gd[1]:.2f}, {w_gd[2]:.2f})")
        ax.set(xlabel="Unigram weight $w_1$", ylabel="Bigram weight $w_2$ ($w_3 = 1 - w_1 - w_2$)",
               xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), title=title)
        ax.legend(fontsize=7.5, loc="upper right")
    save_fig(fig, OUT_DIR / "ensemble_weights.png")


def plot_variance(var_examples, var_corpus):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    char_ex = [r for r in var_examples if r["tokenizer"] == "char"]
    x1 = np.arange(len(char_ex))
    w1, b1 = [r["within_var"] for r in char_ex], [r["between_var"] for r in char_ex]
    ax1.bar(x1, w1, color="tab:blue", label=r"Within-model $E[\mathrm{Var}(X|M)]$")
    ax1.bar(x1, b1, bottom=w1, color="tab:orange", label=r"Between-model $\mathrm{Var}(E[X|M])$")
    for idx, r in enumerate(char_ex):
        ax1.text(idx, r["total_var"] + 0.004, f"{100 * r['between_share']:.1f}%",
                 ha="center", va="bottom", fontsize=8)
    ax1.set(xticks=x1, ylabel="Variance",
            title=r'Indicator $X = \mathbf{1}[x_t = \text{"e"}]$ (Concrete Contexts)')
    ax1.set_ylim(0, max(r["total_var"] for r in char_ex) * 1.14)
    ax1.set_xticklabels([f"{r['context']}\n({r['note']})" for r in char_ex], fontsize=7.5)
    ax1.legend(fontsize=8)

    x2 = np.arange(len(var_corpus))
    w2 = [r["mean_within_var"] for r in var_corpus]
    b2 = [r["mean_between_var"] for r in var_corpus]
    ax2.bar(x2, w2, color="tab:blue", label="Within-model")
    ax2.bar(x2, b2, bottom=w2, color="tab:orange", label="Between-model")
    for idx, r in enumerate(var_corpus):
        ax2.text(idx, r["mean_total_var"] + 0.0015, f"{100 * r['between_share']:.1f}%",
                 ha="center", va="bottom", fontsize=8)
    ax2.set(xticks=x2, ylabel="Mean variance across positions",
            title="Corpus-Mean Indicator Variance (Between %)")
    ax2.set_ylim(0, max(r["mean_total_var"] for r in var_corpus) * 1.16)
    lbls = [f"{r['tokenizer'].title()} '{r['target_token']}'\n{r['split'].title()}"
            for r in var_corpus]
    ax2.set_xticklabels(lbls, fontsize=8)
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "total_variance.png")


def plot_step_vs_sequence(rows, full_res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    groups = [("char", "val", "Char\nVal"), ("char", "gutenberg", "Char\nGutenberg"),
              ("word", "val", "Word\nVal"), ("word", "gutenberg", "Word\nGutenberg")]
    bars = [("uni_tok_nll", "Unigram", "tab:gray"), ("bi_tok_nll", "Bigram", "tab:cyan"),
            ("tri_tok_nll", "Trigram", "tab:blue"), ("seq_tok_nll", "Seq mixture", "tab:orange"),
            ("step_tok_nll", "Step mixture", "tab:green")]
    xg, bw = np.arange(len(groups)), 0.16
    lookup = {(r["tokenizer"], r["split"]): r for r in rows}
    for i, (key, lbl, color) in enumerate(bars):
        vals = [lookup[(t, s)][key] for t, s, _ in groups]
        ax1.bar(xg + (i - 2) * bw, vals, bw, label=lbl, color=color)
    ax1.set(xticks=xg, ylabel="Token-level NLL (nats)", title="Step-Level vs. Sequence-Level Mixture")
    ax1.set_xticklabels([g[2] for g in groups], fontsize=8.5)
    ax1.legend(fontsize=7.5, ncol=2)

    for split, color, lbl in [("val", "tab:blue", "Shakespeare Val"),
                              ("gutenberg", "tab:red", "Pride & Prejudice")]:
        docs = full_res[("word", split)]["per_doc"]
        ax2.scatter([d["num_tokens"] for d in docs], [d["gap_seq_minus_step"] for d in docs],
                    s=10, alpha=0.35, color=color, label=lbl)
    ax2.axhline(0.0, color="black", ls="--", lw=1.0)
    ax2.set(xscale="log", xlabel="Passage length (word tokens, log scale)",
            ylabel="Seq NLL - Step NLL (nats/token)",
            title="Per-Passage Advantage of Step-Level Selection (Word)")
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
        ax_cal, ax_ar = axes[0, col], axes[1, col]
        ax_cal.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
        for split, model, color, ls, lbl in cal_lines:
            cal = cal_store[(tok, split, model)]
            xs = [b["mean_conf"] for b in cal["bins"] if b["count"] > 0]
            ys = [b["mean_acc"] for b in cal["bins"] if b["count"] > 0]
            ax_cal.plot(xs, ys, marker="o", ms=4, color=color, ls=ls,
                        label=f"{lbl} (ECE={cal['ece']:.3f})")
        ax_cal.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence",
                   ylabel="Empirical accuracy", title=f"{tok.title()} Reliability ({NUM_BINS} bins)")
        ax_cal.grid(alpha=0.25)
        ax_cal.legend(fontsize=7.5)

        for split, color, lbl in [("val", "tab:blue", "Ensemble (Val)"),
                                  ("gutenberg", "tab:red", "Ensemble (Gutenberg)")]:
            confs, hits = pred_store[(tok, split, "ensemble")]
            s_rows, best_r = sweep_thresholds(confs, hits, thresholds, COST_ERROR, PLOT_COST_REJECT)
            at_star = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, PLOT_COST_REJECT)
            ax_ar.plot([r["threshold"] for r in s_rows], [r["expected_cost"] for r in s_rows],
                       color=color, lw=1.8, label=lbl)
            ax_ar.scatter([best_r["threshold"]], [best_r["expected_cost"]],
                          color=color, marker="o", s=50, zorder=5)
            ax_ar.scatter([tau_star], [at_star["expected_cost"]],
                          color=color, marker="*", s=110, edgecolor="black", zorder=6)
        ax_ar.scatter([], [], color="gray", marker="*", s=90, edgecolor="black",
                      label=r"Cost at Bayes $\tau^*$")
        ax_ar.scatter([], [], color="gray", marker="o", s=45, label=r"Empirical best $\hat{\tau}$")
        ax_ar.axvline(tau_star, color="black", ls="--", lw=1.0,
                      label=f"Bayes $\\tau^* = {tau_star:.2f}$")
        ax_ar.axhline(PLOT_COST_REJECT, color="gray", ls=":", lw=1.0,
                      label=f"Always reject ({PLOT_COST_REJECT:.2f})")
        ax_ar.set(xlabel=r"Confidence threshold $\tau$", ylabel="Expected cost per token",
                  title=f"{tok.title()} Accept/Reject ($C_{{err}}=1, C_{{rej}}={PLOT_COST_REJECT}$)")
        ax_ar.grid(alpha=0.25)
        ax_ar.legend(fontsize=7.2)
    save_fig(fig, OUT_DIR / "calibration_accept_reject.png")


def plot_domain_shift(shift_lookup):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    m_order = ["unigram", "bigram", "trigram", "ensemble"]
    xm, wm = np.arange(len(m_order)), 0.19
    series = [("char", "val", "tab:blue", "Char Val"),
              ("char", "gutenberg", "tab:cyan", "Char Gutenberg"),
              ("word", "val", "tab:orange", "Word Val"),
              ("word", "gutenberg", "tab:red", "Word Gutenberg")]
    for i, (t, s, color, lbl) in enumerate(series):
        ax1.bar(xm + (i - 1.5) * wm, [shift_lookup[(t, s, m)]["tok_nll"] for m in m_order],
                wm, color=color, label=lbl)
        ax2.bar(xm + (i - 1.5) * wm, [shift_lookup[(t, s, m)]["ece"] for m in m_order],
                wm, color=color, label=lbl)
    for ax, ylabel, title in [(ax1, "Token-level NLL (nats)", "In-Domain vs. Gutenberg Shift (NLL)"),
                              (ax2, "Expected Calibration Error (ECE)", "Calibration Under Shift")]:
        ax.set(xticks=xm, ylabel=ylabel, title=title)
        ax.set_xticklabels([m.title() for m in m_order])
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "domain_shift.png")


def main():
    data = load_shakespeare()
    val_raw = data["splits"]["validation"]
    gut_raw = split_passages(load_gutenberg_text(GUTENBERG_PATH))

    vocabs = {"char": data["character"]["vocab"], "word": data["word"]["vocab"]}
    tok_fns = {"char": tokenize_chars, "word": tokenize_words}
    alphas = {"char": CHAR_ALPHAS, "word": WORD_ALPHAS}
    contexts = {"char": CHAR_CONTEXTS, "word": WORD_CONTEXTS}
    sets = {
        "char": {"train": data["character"]["train"], "val": data["character"]["val"],
                 "gutenberg": [vocabs["char"].encode(tokenize_chars(p)) for p in gut_raw]},
        "word": {"train": data["word"]["train"], "val": data["word"]["val"],
                 "gutenberg": [vocabs["word"].encode(tokenize_words(p)) for p in gut_raw]},
    }
    models = {
        tok: [NGramModel(o, len(vocabs[tok]), "bayesian", alphas[tok][o]).fit(sets[tok]["train"])
              for o in (1, 2, 3)]
        for tok in ("char", "word")
    }

    # 1. Validation weight tuning via EM (cross-checked with 0.05 simplex grid)
    weight_rows, grid_data, weights, ensembles, gut_diag_w = [], {}, {}, {}, {}
    for tok in ("char", "word"):
        p_val = collect_component_probs(models[tok], sets[tok]["val"], include_eos=True)
        p_gut = collect_component_probs(models[tok], sets[tok]["gutenberg"], include_eos=True)
        w_em, nll_em = fit_weights_em(p_val)
        w_grid, nll_grid, grid_rows = grid_search_weights(p_val, step=GRID_STEP)
        nll_eq = float(-np.mean(np.log(p_val @ np.full(3, 1 / 3))))
        # Diagnostic-only Gutenberg refit (never used to evaluate Gutenberg).
        w_gd, nll_gd = fit_weights_em(p_gut)
        weights[tok], gut_diag_w[tok], grid_data[tok] = w_em, w_gd, grid_rows
        ensembles[tok] = WeightedNGramEnsemble(models[tok], w_em)
        indiv = [float(-np.mean(np.log(p_val[:, m]))) for m in range(3)]
        weight_rows.append({
            "tokenizer": tok,
            "w1_em": _r(w_em[0]), "w2_em": _r(w_em[1]), "w3_em": _r(w_em[2]),
            "val_nll_em": _r(nll_em),
            "w1_grid": _r(w_grid[0], 4), "w2_grid": _r(w_grid[1], 4), "w3_grid": _r(w_grid[2], 4),
            "val_nll_grid": _r(nll_grid), "val_nll_equal": _r(nll_eq),
            "val_nll_uni": _r(indiv[0]), "val_nll_bi": _r(indiv[1]), "val_nll_tri": _r(indiv[2]),
            "gut_diag_w1": _r(w_gd[0]), "gut_diag_w2": _r(w_gd[1]), "gut_diag_w3": _r(w_gd[2]),
            "gut_diag_nll": _r(nll_gd),
            "gut_nll_val_weights": _r(-np.mean(np.log(p_gut @ w_em))),
        })
    save_csv(OUT_DIR / "weights_tuning.csv", weight_rows)
    plot_weights(grid_data, weights, gut_diag_w)

    # 2. Law of Total Expectation & Law of Total Variance
    var_examples, var_corpus = [], []
    for tok in ("char", "word"):
        ind_tok = INDICATORS[tok]
        tok_id = vocabs[tok].token_to_id[ind_tok]
        for ctx_text, note in contexts[tok]:
            hist = vocabs[tok].encode(tok_fns[tok](ctx_text))
            ps = [m.prob(tok_id, hist) for m in models[tok]]
            dec = indicator_variance_decomposition(ps, weights[tok])
            var_examples.append({
                "tokenizer": tok, "target_token": ind_tok, "context": repr(ctx_text), "note": note,
                "p1_uni": _r(ps[0]), "p2_bi": _r(ps[1]), "p3_tri": _r(ps[2]),
                "mean_p": _r(dec["mean"]), "total_var": _r(dec["total_var"]),
                "within_var": _r(dec["within_var"]), "between_var": _r(dec["between_var"]),
                "between_share": _r(dec["between_share"], 4),
            })
        for split in ("val", "gutenberg"):
            cdec = corpus_indicator_variance(models[tok], weights[tok], sets[tok][split], tok_id)
            var_corpus.append({
                "tokenizer": tok, "split": split, "target_token": ind_tok,
                "num_tokens": cdec["num_tokens"], "mean_p": _r(cdec["mean_p"]),
                "mean_total_var": _r(cdec["mean_total_var"]),
                "mean_within_var": _r(cdec["mean_within_var"]),
                "mean_between_var": _r(cdec["mean_between_var"]),
                "between_share": _r(cdec["between_share"], 4),
            })
    save_csv(OUT_DIR / "variance_examples.csv", var_examples)
    save_csv(OUT_DIR / "variance_summary.csv", var_corpus)
    plot_variance(var_examples, var_corpus)

    # 3. Sequence-level vs. Step-level model selection
    step_seq_rows, step_seq_full = [], {}
    for tok in ("char", "word"):
        for split in ("val", "gutenberg"):
            res = compare_step_vs_sequence(models[tok], weights[tok], sets[tok][split])
            step_seq_full[(tok, split)] = res
            step_seq_rows.append({
                "tokenizer": tok, "split": split,
                "num_docs": res["num_docs"], "num_tokens": res["num_tokens"],
                "uni_tok_nll": _r(res["model_tok_nlls"][0]),
                "bi_tok_nll": _r(res["model_tok_nlls"][1]),
                "tri_tok_nll": _r(res["model_tok_nlls"][2]),
                "seq_tok_nll": _r(res["seq_tok_nll"]), "step_tok_nll": _r(res["step_tok_nll"]),
                "oracle_tok_nll": _r(res["oracle_tok_nll"]),
                "seq_doc_nll": _r(res["seq_doc_nll"]), "step_doc_nll": _r(res["step_doc_nll"]),
                "mean_post_uni": _r(res["mean_posterior"][0], 4),
                "mean_post_bi": _r(res["mean_posterior"][1], 4),
                "mean_post_tri": _r(res["mean_posterior"][2], 4),
                "mean_max_post": _r(res["mean_max_posterior"], 4),
                "step_beats_seq_doc_rate": _r(res["step_beats_seq_doc_rate"], 4),
            })
    save_csv(OUT_DIR / "step_vs_sequence.csv", step_seq_rows)
    plot_step_vs_sequence(step_seq_rows, step_seq_full)

    # 4 & 5. Full metrics, 10-bin calibration, accept/reject (0.01 grid), and Gutenberg shift
    shift_rows, bin_rows, ar_rows, cal_store, pred_store = [], [], [], {}, {}
    thresholds = np.linspace(0.0, 1.0, 101)
    for tok in ("char", "word"):
        named = [("unigram", models[tok][0]), ("bigram", models[tok][1]),
                 ("trigram", models[tok][2]), ("ensemble", ensembles[tok])]
        for split, raw_p in [("val", val_raw), ("gutenberg", gut_raw)]:
            enc = sets[tok][split]
            for m_idx, (m_name, model) in enumerate(named):
                ev = evaluate_passages(model, enc, raw_passages=raw_p, vocab=vocabs[tok],
                                       top_k=TOP_K, include_eos=True, top1_seed=SEED + m_idx)
                confs, hits = ev["top1_confidences"], ev["top1_correct"]
                cal = calibration_metrics(confs, hits, num_bins=NUM_BINS)
                cal_store[(tok, split, m_name)] = cal
                pred_store[(tok, split, m_name)] = (confs, hits)
                tl, dl = ev["token_level"], ev["doc_level"]
                u_rate = None if m_name == "ensemble" else unseen_context_rate(model, enc)
                shift_rows.append({
                    "tokenizer": tok, "split": split, "model": m_name,
                    "num_docs": ev["num_docs"], "num_tokens": ev["num_tokens"],
                    "unk_rate": _r(ev["unk_tokens"] / (ev["num_tokens"] - ev["num_docs"])),
                    "unseen_ctx_rate": _r(u_rate), "bpb_valid": ev["bpb_valid"],
                    "tok_nll": _r(tl["nll"]), "doc_nll": _r(dl["nll"]),
                    "tok_ppl": _r(tl["perplexity"], 4), "tok_bpb": _r(tl["bpb"]),
                    "tok_top1": _r(tl["top1_acc"]), "tok_top5": _r(tl["topk_acc"]),
                    "tok_brier": _r(tl["brier"]), "mean_conf": _r(cal["mean_confidence"]),
                    "greedy_acc": _r(cal["accuracy"]), "ece": _r(cal["ece"]), "mce": _r(cal["mce"]),
                })
                for b in cal["bins"]:
                    bin_rows.append({
                        "tokenizer": tok, "split": split, "model": m_name,
                        "bin_low": _r(b["bin_low"], 2), "bin_high": _r(b["bin_high"], 2),
                        "count": b["count"], "mean_conf": _r(b["mean_conf"]),
                        "mean_acc": _r(b["mean_acc"]), "gap": _r(b["gap"]),
                    })
                if m_name in ("trigram", "ensemble"):
                    for c_rej in COST_REJECTS:
                        tau_star = bayes_accept_threshold(COST_ERROR, c_rej)
                        at_star = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, c_rej)
                        _, best = sweep_thresholds(confs, hits, thresholds, COST_ERROR, c_rej)
                        ar_rows.append({
                            "tokenizer": tok, "split": split, "model": m_name,
                            "cost_error": COST_ERROR, "cost_reject": c_rej,
                            "tau_star": _r(tau_star, 4),
                            "always_accept_cost": _r(at_star["always_accept_cost"]),
                            "always_reject_cost": _r(at_star["always_reject_cost"]),
                            "bayes_coverage": _r(at_star["coverage"]),
                            "bayes_sel_acc": _r(at_star["selective_acc"]),
                            "bayes_cost": _r(at_star["expected_cost"]),
                            "emp_best_tau": _r(best["threshold"], 4),
                            "emp_best_cost": _r(best["expected_cost"]),
                            "miscalibration_penalty": _r(
                                at_star["expected_cost"] - best["expected_cost"]
                            ),
                        })

    save_csv(OUT_DIR / "domain_shift.csv", shift_rows)
    save_csv(OUT_DIR / "calibration_bins.csv", bin_rows)
    save_csv(OUT_DIR / "accept_reject.csv", ar_rows)

    # Secondary zero-<UNK> lossless char subset BPB check on Gutenberg
    gut_char_enc = sets["char"]["gutenberg"]
    keep_gut = [i for i, p in enumerate(gut_char_enc) if UNK_ID not in p]
    gut_sub_raw = [gut_raw[i] for i in keep_gut]
    gut_sub_enc = [gut_char_enc[i] for i in keep_gut]
    gut_total_bytes = sum(len(p.encode("utf-8")) for p in gut_raw)
    gut_lossless_bytes = sum(len(p.encode("utf-8")) for p in gut_sub_raw)

    shift_lookup = {(r["tokenizer"], r["split"], r["model"]): r for r in shift_rows}
    bpb_rows = []
    for m_name, model in [("unigram", models["char"][0]), ("bigram", models["char"][1]),
                          ("trigram", models["char"][2]), ("ensemble", ensembles["char"])]:
        val_bpb = shift_lookup[("char", "val", m_name)]["tok_bpb"]
        ev_gut = evaluate_passages(model, gut_sub_enc, raw_passages=gut_sub_raw,
                                   vocab=vocabs["char"], top_k=TOP_K, include_eos=True,
                                   require_bpb=True)
        bpb_rows.append({
            "model": m_name, "val_docs": len(val_raw), "val_tok_bpb": _r(val_bpb),
            "gut_lossless_docs": ev_gut["num_docs"], "gut_lossless_bytes": ev_gut["total_bytes"],
            "gut_lossless_tok_bpb": _r(ev_gut["token_level"]["bpb"]),
            "bpb_increase": _r(ev_gut["token_level"]["bpb"] - val_bpb),
        })
    save_csv(OUT_DIR / "domain_shift_bpb.csv", bpb_rows)
    plot_calibration_and_ar(cal_store, pred_store, thresholds)
    plot_domain_shift(shift_lookup)

    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "validation vs. Project Gutenberg Pride and Prejudice (test untouched)",
            "seed": SEED, "top_k": TOP_K, "num_bins": NUM_BINS, "grid_step": GRID_STEP,
            "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS, "cost_error": COST_ERROR,
            "cost_rejects": COST_REJECTS, "threshold_grid_step": 0.01, "indicators": INDICATORS,
        },
        "gutenberg_corpus": {
            "num_passages": len(gut_raw), "total_bytes": gut_total_bytes,
            "lossless_char_passages": len(keep_gut),
            "lossless_char_passage_share": len(keep_gut) / len(gut_raw),
            "lossless_char_bytes": gut_lossless_bytes,
            "lossless_char_byte_share": gut_lossless_bytes / gut_total_bytes,
        },
        "weights_tuning": weight_rows, "variance_examples": var_examples,
        "variance_summary": var_corpus, "step_vs_sequence": step_seq_rows,
        "domain_shift": shift_rows, "domain_shift_bpb": bpb_rows, "accept_reject": ar_rows,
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
        u = f"{r['unseen_ctx_rate']:.3f}" if r["unseen_ctx_rate"] is not None else "  -  "
        print(f"  {r['tokenizer']:<4} {r['split']:<9} {r['model']:<8} | nll={r['tok_nll']:.4f} "
              f"ppl={r['tok_ppl']:6.2f} top1={r['tok_top1']:.3f} ece={r['ece']:.4f} unseen={u}")
    print("\n5) Accept/reject summary (ensemble, C_err=1.0):")
    for r in ar_rows:
        if r["model"] == "ensemble":
            print(f"  {r['tokenizer']:<4} {r['split']:<9} C_rej={r['cost_reject']:.2f} | "
                  f"cov={r['bayes_coverage']:.3f} cost={r['bayes_cost']:.4f} "
                  f"best={r['emp_best_cost']:.4f} @ {r['emp_best_tau']:.2f}")
    print(f"\nSaved all Section 7 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
