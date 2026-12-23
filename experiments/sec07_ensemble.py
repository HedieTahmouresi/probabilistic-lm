"""Section 7: Weighted n-gram ensemble, total variance, calibration, accept/reject, and Gutenberg shift."""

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

CHAR_INDICATOR = "e"
WORD_INDICATOR = "the"
CHAR_CONTEXTS = [("th", "seen common"), ("qu", "disagreement"), ("ROMEO:\n", "seen low-prob"), ("xz", "unseen trigram")]
WORD_CONTEXTS = [("of ", "seen common"), ("in ", "seen common"), ("ROMEO:", "seen low-prob"), ("Pride ", "OOD unseen")]


def unseen_context_rate(model, encoded_passages, include_eos=True):
    """Fraction of predicted positions whose full (order - 1)-gram context was unseen in training."""
    if model.order == 1:
        return 0.0
    ctx_len = model.order - 1
    unseen = total = 0
    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage)
        if include_eos:
            seq.append(EOS_ID)
        for i in range(ctx_len, len(seq)):
            total += 1
            if not model.is_context_seen(seq[:i]):
                unseen += 1
    return unseen / total


def corpus_indicator_variance(models, weights, encoded_passages, token_id, include_eos=True):
    """Average Law of Total Variance decomposition for indicator X = 1[x_t == token_id]."""
    ctx_len = max(m.order for m in models) - 1
    tot_v = within_v = between_v = mean_p = 0.0
    n_steps = 0
    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage)
        if include_eos:
            seq.append(EOS_ID)
        for i in range(ctx_len, len(seq)):
            history = seq[:i]
            probs = [m.prob(token_id, history) for m in models]
            dec = indicator_variance_decomposition(probs, weights)
            mean_p += dec["mean"]
            tot_v += dec["total_var"]
            within_v += dec["within_var"]
            between_v += dec["between_var"]
            n_steps += 1
    return {
        "num_tokens": n_steps,
        "mean_p": mean_p / n_steps,
        "mean_total_var": tot_v / n_steps,
        "mean_within_var": within_v / n_steps,
        "mean_between_var": between_v / n_steps,
        "between_share": between_v / tot_v if tot_v > 0.0 else 0.0,
    }


def main():
    data = load_shakespeare()
    val_raw = data["splits"]["validation"]
    gut_raw = split_passages(load_gutenberg_text(GUTENBERG_PATH))

    cv, wv = data["character"]["vocab"], data["word"]["vocab"]
    char_sets = {
        "train": data["character"]["train"],
        "val": data["character"]["val"],
        "gutenberg": [cv.encode(tokenize_chars(p)) for p in gut_raw],
    }
    word_sets = {
        "train": data["word"]["train"],
        "val": data["word"]["val"],
        "gutenberg": [wv.encode(tokenize_words(p)) for p in gut_raw],
    }

    # Fit base Bayesian models on Tiny Shakespeare training split only
    specs = {
        "char": {
            "vocab": cv, "tok_fn": tokenize_chars, "sets": char_sets, "alphas": CHAR_ALPHAS,
            "indicator": CHAR_INDICATOR, "contexts": CHAR_CONTEXTS,
        },
        "word": {
            "vocab": wv, "tok_fn": tokenize_words, "sets": word_sets, "alphas": WORD_ALPHAS,
            "indicator": WORD_INDICATOR, "contexts": WORD_CONTEXTS,
        },
    }
    for tok_name, sp in specs.items():
        v_size = len(sp["vocab"])
        sp["models"] = [
            NGramModel(order, v_size, "bayesian", sp["alphas"][order]).fit(sp["sets"]["train"])
            for order in (1, 2, 3)
        ]

    # 1. Tune weighted ensemble on validation via EM (cross-checked with 0.05 simplex grid)
    weight_rows = []
    grid_data = {}
    for tok_name, sp in specs.items():
        p_val = collect_component_probs(sp["models"], sp["sets"]["val"], include_eos=True)
        p_gut = collect_component_probs(sp["models"], sp["sets"]["gutenberg"], include_eos=True)

        w_em, nll_em = fit_weights_em(p_val)
        w_grid, nll_grid, grid_rows = grid_search_weights(p_val, step=GRID_STEP)
        w_eq = np.array([1 / 3, 1 / 3, 1 / 3])
        nll_eq = float(-np.mean(np.log(p_val @ w_eq)))
        # Diagnostic-only Gutenberg refit (never used to evaluate Gutenberg).
        w_gut_diag, nll_gut_diag = fit_weights_em(p_gut)

        sp["weights"] = w_em
        sp["ensemble"] = WeightedNGramEnsemble(sp["models"], w_em)
        sp["w_gut_diag"] = w_gut_diag
        grid_data[tok_name] = grid_rows

        indiv_nlls = [float(-np.mean(np.log(p_val[:, m]))) for m in range(3)]
        weight_rows.append({
            "tokenizer": tok_name,
            "w1_em": round(float(w_em[0]), 6), "w2_em": round(float(w_em[1]), 6), "w3_em": round(float(w_em[2]), 6),
            "val_nll_em": round(nll_em, 6),
            "w1_grid": round(float(w_grid[0]), 4), "w2_grid": round(float(w_grid[1]), 4), "w3_grid": round(float(w_grid[2]), 4),
            "val_nll_grid": round(nll_grid, 6), "val_nll_equal": round(nll_eq, 6),
            "val_nll_uni": round(indiv_nlls[0], 6), "val_nll_bi": round(indiv_nlls[1], 6), "val_nll_tri": round(indiv_nlls[2], 6),
            "gut_diag_w1": round(float(w_gut_diag[0]), 6), "gut_diag_w2": round(float(w_gut_diag[1]), 6),
            "gut_diag_w3": round(float(w_gut_diag[2]), 6), "gut_diag_nll": round(nll_gut_diag, 6),
            "gut_nll_val_weights": round(float(-np.mean(np.log(p_gut @ w_em))), 6),
        })
    save_csv(OUT_DIR / "weights_tuning.csv", weight_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, tok_name, title in zip(axes, ("char", "word"), ("Character Ensemble (Validation NLL)", "Word Ensemble (Validation NLL)")):
        rows = grid_data[tok_name]
        w1s = np.array([r["w1"] for r in rows])
        w2s = np.array([r["w2"] for r in rows])
        nlls = np.array([r["nll"] for r in rows])
        sc = ax.tricontourf(w1s, w2s, nlls, levels=18, cmap="viridis_r")
        fig.colorbar(sc, ax=ax, label="Validation NLL (nats)")
        w_em = specs[tok_name]["weights"]
        w_gd = specs[tok_name]["w_gut_diag"]
        ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=1.0)
        ax.scatter([1 / 3], [1 / 3], c="white", edgecolor="black", s=55, zorder=5, label="Equal (1/3, 1/3, 1/3)")
        ax.scatter([w_em[0]], [w_em[1]], c="tab:red", marker="*", s=160, zorder=6, label=f"Val EM ({w_em[0]:.2f}, {w_em[1]:.2f}, {w_em[2]:.2f})")
        ax.scatter([w_gd[0]], [w_gd[1]], c="tab:orange", marker="^", s=85, zorder=6, label=f"Gutenberg diag ({w_gd[0]:.2f}, {w_gd[1]:.2f}, {w_gd[2]:.2f})")
        ax.set(xlabel="Unigram weight $w_1$", ylabel="Bigram weight $w_2$  ($w_3 = 1 - w_1 - w_2$)", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), title=title)
        ax.legend(fontsize=7.5, loc="upper right")
    save_fig(fig, OUT_DIR / "ensemble_weights.png")

    # 2. Law of Total Expectation & Law of Total Variance (within- vs. between-model uncertainty)
    var_example_rows, var_corpus_rows = [], []
    for tok_name, sp in specs.items():
        tok_id = sp["vocab"].token_to_id[sp["indicator"]]
        w_em = sp["weights"]
        for ctx_text, note in sp["contexts"]:
            hist = sp["vocab"].encode(sp["tok_fn"](ctx_text))
            ps = [m.prob(tok_id, hist) for m in sp["models"]]
            dec = indicator_variance_decomposition(ps, w_em)
            var_example_rows.append({
                "tokenizer": tok_name, "target_token": sp["indicator"], "context": repr(ctx_text), "note": note,
                "p1_uni": round(ps[0], 6), "p2_bi": round(ps[1], 6), "p3_tri": round(ps[2], 6),
                "mean_p": round(dec["mean"], 6), "total_var": round(dec["total_var"], 6),
                "within_var": round(dec["within_var"], 6), "between_var": round(dec["between_var"], 6),
                "between_share": round(dec["between_share"], 4),
            })
        for split_name in ("val", "gutenberg"):
            cdec = corpus_indicator_variance(sp["models"], w_em, sp["sets"][split_name], tok_id, include_eos=True)
            var_corpus_rows.append({
                "tokenizer": tok_name, "split": split_name, "target_token": sp["indicator"],
                "num_tokens": cdec["num_tokens"], "mean_p": round(cdec["mean_p"], 6),
                "mean_total_var": round(cdec["mean_total_var"], 6),
                "mean_within_var": round(cdec["mean_within_var"], 6),
                "mean_between_var": round(cdec["mean_between_var"], 6),
                "between_share": round(cdec["between_share"], 4),
            })
    save_csv(OUT_DIR / "variance_examples.csv", var_example_rows)
    save_csv(OUT_DIR / "variance_summary.csv", var_corpus_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    char_ex = [r for r in var_example_rows if r["tokenizer"] == "char"]
    x1 = np.arange(len(char_ex))
    w_bars = [r["within_var"] for r in char_ex]
    b_bars = [r["between_var"] for r in char_ex]
    ax1.bar(x1, w_bars, color="tab:blue", label="Within-model $E[\\mathrm{Var}(X|M)]$")
    ax1.bar(x1, b_bars, bottom=w_bars, color="tab:orange", label="Between-model $\\mathrm{Var}(E[X|M])$")
    for idx, r in enumerate(char_ex):
        ax1.text(idx, r["total_var"] + 0.004, f"{100 * r['between_share']:.1f}%", ha="center", va="bottom", fontsize=8)
    ax1.set(xticks=x1, ylabel="Variance", title='Indicator $X = \\mathbf{1}[x_t = \\text{"e"}]$ (Concrete Contexts)')
    ax1.set_xticklabels([f"{r['context']}\n({r['note']})" for r in char_ex], fontsize=7.5)
    ax1.legend(fontsize=8)

    x2 = np.arange(len(var_corpus_rows))
    cw = [r["mean_within_var"] for r in var_corpus_rows]
    cb = [r["mean_between_var"] for r in var_corpus_rows]
    ax2.bar(x2, cw, color="tab:blue", label="Within-model")
    ax2.bar(x2, cb, bottom=cw, color="tab:orange", label="Between-model")
    for idx, r in enumerate(var_corpus_rows):
        ax2.text(idx, r["mean_total_var"] + 0.0015, f"{100 * r['between_share']:.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.set(xticks=x2, ylabel="Mean variance across positions", title="Corpus-Mean Indicator Variance (Between %)")
    ax2.set_xticklabels([f"{r['tokenizer'].title()} '{r['target_token']}'\n{r['split'].title()}" for r in var_corpus_rows], fontsize=8)
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "total_variance.png")

    # 3. Sequence-level vs. Step-level model selection
    step_seq_rows, step_seq_full = [], {}
    for tok_name, sp in specs.items():
        for split_name in ("val", "gutenberg"):
            res = compare_step_vs_sequence(sp["models"], sp["weights"], sp["sets"][split_name], include_eos=True)
            step_seq_full[(tok_name, split_name)] = res
            step_seq_rows.append({
                "tokenizer": tok_name, "split": split_name, "num_docs": res["num_docs"], "num_tokens": res["num_tokens"],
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    groups = [("char", "val", "Char\nVal"), ("char", "gutenberg", "Char\nGutenberg"),
              ("word", "val", "Word\nVal"), ("word", "gutenberg", "Word\nGutenberg")]
    xg, bw = np.arange(len(groups)), 0.16
    bar_specs = [
        ("uni_tok_nll", "Unigram", "tab:gray"),
        ("bi_tok_nll", "Bigram", "tab:cyan"),
        ("tri_tok_nll", "Trigram", "tab:blue"),
        ("seq_tok_nll", "Seq mixture", "tab:orange"),
        ("step_tok_nll", "Step mixture", "tab:green"),
    ]
    lookup_ss = {(r["tokenizer"], r["split"]): r for r in step_seq_rows}
    for i, (key, lbl, color) in enumerate(bar_specs):
        vals = [lookup_ss[(t, s)][key] for t, s, _ in groups]
        ax1.bar(xg + (i - 2) * bw, vals, bw, label=lbl, color=color)
    ax1.set(xticks=xg, ylabel="Token-level NLL (nats)", title="Step-Level vs. Sequence-Level Mixture")
    ax1.set_xticklabels([g[2] for g in groups], fontsize=8.5)
    ax1.legend(fontsize=7.5, ncol=2)

    for split_name, color, lbl in [("val", "tab:blue", "Shakespeare Val"), ("gutenberg", "tab:red", "Pride & Prejudice")]:
        docs = step_seq_full[("word", split_name)]["per_doc"]
        ax2.scatter([d["num_tokens"] for d in docs], [d["gap_seq_minus_step"] for d in docs], s=10, alpha=0.35, color=color, label=lbl)
    ax2.axhline(0.0, color="black", ls="--", lw=1.0)
    ax2.set(xscale="log", xlabel="Passage length (word tokens, log scale)", ylabel="Seq NLL − Step NLL (nats/token)",
            title="Per-Passage Advantage of Step-Level Selection (Word)")
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "step_vs_sequence.png")

    # 4 & 5. Full metrics, calibration, cost-sensitive accept/reject, and Gutenberg domain shift
    shift_rows, cal_rows, ar_rows = [], [], []
    cal_store, pred_store = {}, {}
    thresholds = np.linspace(0.0, 1.0, 51)

    for tok_name, sp in specs.items():
        named_models = [
            ("unigram", sp["models"][0]),
            ("bigram", sp["models"][1]),
            ("trigram", sp["models"][2]),
            ("ensemble", sp["ensemble"]),
        ]
        for split_name, raw_passages in [("val", val_raw), ("gutenberg", gut_raw)]:
            enc = sp["sets"][split_name]
            for m_idx, (m_name, model) in enumerate(named_models):
                ev = evaluate_passages(model, enc, raw_passages=raw_passages, vocab=sp["vocab"], top_k=TOP_K, include_eos=True)
                confs, hits = collect_top1_predictions(model, enc, include_eos=True, seed=SEED + m_idx)
                cal = calibration_metrics(confs, hits, num_bins=NUM_BINS)
                cal_store[(tok_name, split_name, m_name)] = cal
                pred_store[(tok_name, split_name, m_name)] = (confs, hits)

                tl, dl = ev["token_level"], ev["doc_level"]
                non_eos = ev["num_tokens"] - ev["num_docs"]
                unseen_rate = None if m_name == "ensemble" else unseen_context_rate(model, enc, include_eos=True)
                shift_rows.append({
                    "tokenizer": tok_name, "split": split_name, "model": m_name,
                    "num_docs": ev["num_docs"], "num_tokens": ev["num_tokens"],
                    "unk_rate": round(ev["unk_tokens"] / non_eos, 6),
                    "unseen_ctx_rate": round(unseen_rate, 6) if unseen_rate is not None else None,
                    "bpb_valid": ev["bpb_valid"],
                    "tok_nll": round(tl["nll"], 6), "doc_nll": round(dl["nll"], 6),
                    "tok_ppl": round(tl["perplexity"], 4),
                    "tok_bpb": round(tl["bpb"], 6) if tl["bpb"] is not None else None,
                    "tok_top1": round(tl["top1_acc"], 6), "tok_top5": round(tl["topk_acc"], 6),
                    "tok_brier": round(tl["brier"], 6),
                    "mean_conf": round(cal["mean_confidence"], 6), "greedy_acc": round(cal["accuracy"], 6),
                    "ece": round(cal["ece"], 6), "mce": round(cal["mce"], 6),
                })
                cal_rows.append({
                    "tokenizer": tok_name, "split": split_name, "model": m_name,
                    "mean_conf": round(cal["mean_confidence"], 6), "accuracy": round(cal["accuracy"], 6),
                    "overconf_gap": round(cal["mean_confidence"] - cal["accuracy"], 6),
                    "ece": round(cal["ece"], 6), "mce": round(cal["mce"], 6),
                })

                if m_name in ("trigram", "ensemble"):
                    for c_rej in COST_REJECTS:
                        tau_star = bayes_accept_threshold(COST_ERROR, c_rej)
                        at_star = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, c_rej)
                        _, best_emp = sweep_thresholds(confs, hits, thresholds, COST_ERROR, c_rej)
                        ar_rows.append({
                            "tokenizer": tok_name, "split": split_name, "model": m_name,
                            "cost_error": COST_ERROR, "cost_reject": c_rej, "tau_star": round(tau_star, 4),
                            "always_accept_cost": round(at_star["always_accept_cost"], 6),
                            "always_reject_cost": round(at_star["always_reject_cost"], 6),
                            "bayes_coverage": round(at_star["coverage"], 6),
                            "bayes_sel_acc": round(at_star["selective_acc"], 6) if at_star["selective_acc"] is not None else None,
                            "bayes_cost": round(at_star["expected_cost"], 6),
                            "emp_best_tau": round(best_emp["threshold"], 4),
                            "emp_best_cost": round(best_emp["expected_cost"], 6),
                            "miscalibration_penalty": round(at_star["expected_cost"] - best_emp["expected_cost"], 6),
                        })

    save_csv(OUT_DIR / "domain_shift.csv", shift_rows)
    save_csv(OUT_DIR / "calibration_summary.csv", cal_rows)
    save_csv(OUT_DIR / "accept_reject.csv", ar_rows)

    # Secondary zero-<UNK> lossless char subset BPB check on Gutenberg (honoring Section 5's rule)
    gut_char_enc = char_sets["gutenberg"]
    keep_gut = [i for i, p in enumerate(gut_char_enc) if UNK_ID not in p]
    gut_sub_raw = [gut_raw[i] for i in keep_gut]
    gut_sub_enc = [gut_char_enc[i] for i in keep_gut]
    shift_lookup = {(r["tokenizer"], r["split"], r["model"]): r for r in shift_rows}
    bpb_rows = []
    for m_name, model in [("unigram", specs["char"]["models"][0]), ("bigram", specs["char"]["models"][1]),
                          ("trigram", specs["char"]["models"][2]), ("ensemble", specs["char"]["ensemble"])]:
        val_bpb = shift_lookup[("char", "val", m_name)]["tok_bpb"]
        ev_gut = evaluate_passages(model, gut_sub_enc, raw_passages=gut_sub_raw, vocab=cv, top_k=TOP_K, include_eos=True, require_bpb=True)
        bpb_rows.append({
            "model": m_name,
            "val_docs": len(val_raw), "val_tok_bpb": round(val_bpb, 6),
            "gut_lossless_docs": ev_gut["num_docs"], "gut_lossless_tok_bpb": round(ev_gut["token_level"]["bpb"], 6),
            "bpb_increase": round(ev_gut["token_level"]["bpb"] - val_bpb, 6),
        })
    save_csv(OUT_DIR / "domain_shift_bpb.csv", bpb_rows)

    # Plot calibration reliability diagrams + accept/reject cost curves
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    for col, tok_name in enumerate(("char", "word")):
        ax_cal = axes[0, col]
        ax_cal.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
        for split_name, m_name, color, ls, lbl in [
            ("val", "ensemble", "tab:blue", "-", "Ensemble (Val)"),
            ("gutenberg", "ensemble", "tab:red", "-", "Ensemble (Gutenberg)"),
            ("val", "trigram", "tab:blue", ":", "Trigram (Val)"),
            ("gutenberg", "trigram", "tab:red", ":", "Trigram (Gutenberg)"),
        ]:
            cal = cal_store[(tok_name, split_name, m_name)]
            xs = [b["mean_conf"] for b in cal["bins"] if b["count"] > 0]
            ys = [b["mean_acc"] for b in cal["bins"] if b["count"] > 0]
            ax_cal.plot(xs, ys, marker="o", ms=4, color=color, ls=ls, label=f"{lbl} (ECE={cal['ece']:.3f})")
        ax_cal.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Empirical accuracy",
                   title=f"{tok_name.title()} Reliability Diagram (10 bins)")
        ax_cal.grid(alpha=0.25)
        ax_cal.legend(fontsize=7.5)

        ax_ar = axes[1, col]
        tau_star = bayes_accept_threshold(COST_ERROR, PLOT_COST_REJECT)
        for split_name, color, lbl in [("val", "tab:blue", "Ensemble (Val)"), ("gutenberg", "tab:red", "Ensemble (Gutenberg)")]:
            confs, hits = pred_store[(tok_name, split_name, "ensemble")]
            sweep_rows, best_r = sweep_thresholds(confs, hits, thresholds, COST_ERROR, PLOT_COST_REJECT)
            at_star = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, PLOT_COST_REJECT)
            ax_ar.plot([r["threshold"] for r in sweep_rows], [r["expected_cost"] for r in sweep_rows], color=color, lw=1.8, label=lbl)
            ax_ar.scatter([best_r["threshold"]], [best_r["expected_cost"]], color=color, marker="o", s=50, zorder=5)
            ax_ar.scatter([tau_star], [at_star["expected_cost"]], color=color, marker="*", s=110, edgecolor="black", zorder=6)
        ax_ar.axvline(tau_star, color="black", ls="--", lw=1.0, label=f"Bayes $\\tau^* = {tau_star:.2f}$")
        ax_ar.axhline(PLOT_COST_REJECT, color="gray", ls=":", lw=1.0, label=f"Always reject ({PLOT_COST_REJECT:.2f})")
        ax_ar.set(xlabel="Confidence threshold $\\tau$", ylabel="Expected cost per token",
                  title=f"{tok_name.title()} Cost-Sensitive Accept/Reject ($C_{{err}}=1, C_{{rej}}={PLOT_COST_REJECT}$)")
        ax_ar.grid(alpha=0.25)
        ax_ar.legend(fontsize=7.5)
    save_fig(fig, OUT_DIR / "calibration_accept_reject.png")

    # Plot distribution shift summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    m_order = ["unigram", "bigram", "trigram", "ensemble"]
    xm, wm = np.arange(len(m_order)), 0.19
    for i, (t, s, color, lbl) in enumerate([
        ("char", "val", "tab:blue", "Char Val"),
        ("char", "gutenberg", "tab:cyan", "Char Gutenberg"),
        ("word", "val", "tab:orange", "Word Val"),
        ("word", "gutenberg", "tab:red", "Word Gutenberg"),
    ]):
        ax1.bar(xm + (i - 1.5) * wm, [shift_lookup[(t, s, m)]["tok_nll"] for m in m_order], wm, color=color, label=lbl)
        ax2.bar(xm + (i - 1.5) * wm, [shift_lookup[(t, s, m)]["ece"] for m in m_order], wm, color=color, label=lbl)
    ax1.set(xticks=xm, ylabel="Token-level NLL (nats)", title="In-Domain vs. Gutenberg Shift (NLL)")
    ax1.set_xticklabels([m.title() for m in m_order])
    ax1.legend(fontsize=8)
    ax2.set(xticks=xm, ylabel="Expected Calibration Error (ECE)", title="Calibration Shift Under Domain Change")
    ax2.set_xticklabels([m.title() for m in m_order])
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "domain_shift.png")

    # Save summary JSON and print compact tables
    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "validation vs. Project Gutenberg Pride and Prejudice (test kept untouched)",
            "seed": SEED, "top_k": TOP_K, "num_bins": NUM_BINS, "grid_step": GRID_STEP,
            "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS,
            "cost_error": COST_ERROR, "cost_rejects": COST_REJECTS,
            "char_indicator": CHAR_INDICATOR, "word_indicator": WORD_INDICATOR,
        },
        "gutenberg_corpus": {
            "num_passages": len(gut_raw),
            "lossless_char_passages": len(keep_gut),
            "lossless_char_passage_share": len(keep_gut) / len(gut_raw),
        },
        "weights_tuning": weight_rows,
        "variance_examples": var_example_rows,
        "variance_summary": var_corpus_rows,
        "step_vs_sequence": step_seq_rows,
        "domain_shift": shift_rows,
        "domain_shift_bpb": bpb_rows,
        "accept_reject": ar_rows,
    })

    print("\n1) Validation-tuned EM weights (and diagnostic Gutenberg refit):")
    for r in weight_rows:
        print(f"  {r['tokenizer']:<4} | EM w=({r['w1_em']:.3f}, {r['w2_em']:.3f}, {r['w3_em']:.3f}) val_nll={r['val_nll_em']:.4f} (tri={r['val_nll_tri']:.4f}, bi={r['val_nll_bi']:.4f}) | gut_diag w=({r['gut_diag_w1']:.3f}, {r['gut_diag_w2']:.3f}, {r['gut_diag_w3']:.3f})")
    print("\n2) Law of Total Variance (corpus averages):")
    for r in var_corpus_rows:
        print(f"  {r['tokenizer']:<4} '{r['target_token']}' {r['split']:<9} | mean_p={r['mean_p']:.4f} tot={r['mean_total_var']:.5f} within={r['mean_within_var']:.5f} between={r['mean_between_var']:.5f} ({100*r['between_share']:.1f}%)")
    print("\n3) Step-level vs. Sequence-level selection:")
    for r in step_seq_rows:
        print(f"  {r['tokenizer']:<4} {r['split']:<9} | step={r['step_tok_nll']:.4f} seq={r['seq_tok_nll']:.4f} oracle={r['oracle_tok_nll']:.4f} | post=({r['mean_post_uni']:.2f},{r['mean_post_bi']:.2f},{r['mean_post_tri']:.2f}) step_wins={100*r['step_beats_seq_doc_rate']:.1f}%")
    print("\n4) Domain shift & calibration (Shakespeare Val vs. Pride & Prejudice):")
    for r in shift_rows:
        u_str = f"{r['unseen_ctx_rate']:.3f}" if r["unseen_ctx_rate"] is not None else "  -  "
        print(f"  {r['tokenizer']:<4} {r['split']:<9} {r['model']:<8} | nll={r['tok_nll']:.4f} ppl={r['tok_ppl']:7.2f} top1={r['tok_top1']:.3f} brier={r['tok_brier']:.4f} ece={r['ece']:.4f} unk={r['unk_rate']:.4f} unseen={u_str}")
    print("\n5) Accept/reject summary (ensemble, C_err=1.0):")
    for r in ar_rows:
        if r["model"] == "ensemble":
            print(f"  {r['tokenizer']:<4} {r['split']:<9} C_rej={r['cost_reject']:.2f} (tau*={r['tau_star']:.2f}) | cov={r['bayes_coverage']:.3f} sel_acc={r['bayes_sel_acc']:.3f} cost={r['bayes_cost']:.4f} (always_acc={r['always_accept_cost']:.4f}, emp_best={r['emp_best_cost']:.4f} @ {r['emp_best_tau']:.2f})")
    print(f"\nSaved all Section 7 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
