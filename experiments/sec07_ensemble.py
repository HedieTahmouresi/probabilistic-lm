"""Section 7: Weighted n-gram ensemble, total variance, calibration, accept/reject, and shift."""

from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.data import load_gutenberg_text, split_passages
from probabilistic_lm.ensemble import (
    WeightedNGramEnsemble, accept_reject_metrics, bayes_accept_threshold, calibration_metrics,
    collect_component_probs, collect_top1_predictions, compare_step_vs_sequence,
    corpus_indicator_variance, fit_weights_em, indicator_variance_decomposition,
)
from probabilistic_lm.evaluation import evaluate_passages
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, tokenize_chars, tokenize_words

OUT_DIR = Path("results/section7")
GUTENBERG_PATH = Path("data/raw/pride-and-prejudice.txt")
SEED = 42
TOP_K = 5
NUM_BINS = 10
GRID_STEPS = 20
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
COST_ERROR = 1.0
COST_REJECTS = [0.20, 0.35, 0.50]
PLOT_COST_REJECT = 0.35
INDICATORS = {"char": "e", "word": "the"}
CHAR_CONTEXTS = [("th", "seen common"), ("qu", "disagreement"), ("t ", "seen low-prob"), ("xz", "unseen trigram")]
# Trailing space makes " " the shared bigram context while the trigram sees (word, " ").
WORD_CONTEXTS = [("of ", "seen common"), ("in ", "seen common"), ("ROMEO:", "seen low-prob"), ("Pride ", "OOD unseen")]


def unseen_context_rate(model, encoded_passages):
    if model.order == 1:
        return 0.0
    k = model.order - 1
    seqs = [[BOS_ID] * k + list(p) + [EOS_ID] for p in encoded_passages if p]
    flags = [not model.is_context_seen(s[i - k : i]) for s in seqs for i in range(k, len(s))]
    return sum(flags) / len(flags)


def round_row(row, digits=6):
    return {k: round(v, digits) if isinstance(v, float) else v for k, v in row.items()}


def main():
    data = load_shakespeare()
    val_raw = data["splits"]["validation"]
    gut_raw = split_passages(load_gutenberg_text(GUTENBERG_PATH))

    specs = {"char": (data["character"], tokenize_chars, CHAR_ALPHAS, CHAR_CONTEXTS),
             "word": (data["word"], tokenize_words, WORD_ALPHAS, WORD_CONTEXTS)}
    vocabs = {tok: cfg[0]["vocab"] for tok, cfg in specs.items()}
    encoded_splits = {tok: {"train": cfg[0]["train"], "val": cfg[0]["val"], "gutenberg": [vocabs[tok].encode(cfg[1](p)) for p in gut_raw]}
                      for tok, cfg in specs.items()}
    models = {tok: [NGramModel(o, len(vocabs[tok]), "bayesian", specs[tok][2][o]).fit(encoded_splits[tok]["train"]) for o in (1, 2, 3)]
              for tok in ("char", "word")}

    # 1. Validation weight tuning via EM and 2D simplex contour
    weight_rows, weights, ensembles = [], {}, {}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, tok, title in zip(axes, ("char", "word"), ("Character Ensemble (Validation NLL)", "Word Ensemble (Validation NLL)")):
        p_val = collect_component_probs(models[tok], encoded_splits[tok]["val"])
        w_em, nll_em = fit_weights_em(p_val)
        nll_eq = float(-np.mean(np.log(p_val @ np.full(3, 1.0 / 3.0))))
        indiv = [float(-np.mean(np.log(p_val[:, m]))) for m in range(3)]
        weights[tok] = w_em
        ensembles[tok] = WeightedNGramEnsemble(models[tok], w_em)
        weight_rows.append(round_row({
            "tokenizer": tok, "w1_em": float(w_em[0]), "w2_em": float(w_em[1]), "w3_em": float(w_em[2]),
            "val_nll_em": nll_em, "val_nll_equal": nll_eq,
            "val_nll_uni": indiv[0], "val_nll_bi": indiv[1], "val_nll_tri": indiv[2],
        }))

        grid = [(i / GRID_STEPS, j / GRID_STEPS, (GRID_STEPS - i - j) / GRID_STEPS)
                for i in range(GRID_STEPS + 1) for j in range(GRID_STEPS + 1 - i)]
        grid_nll = [float(-np.mean(np.log(p_val @ np.array(g)))) for g in grid]
        sc = ax.tricontourf([g[0] for g in grid], [g[1] for g in grid], grid_nll, levels=18, cmap="viridis_r")
        fig.colorbar(sc, ax=ax, label="Validation NLL (nats)")
        ax.plot([0, 1, 0, 0], [0, 0, 1, 0], "k-", lw=1.0)
        ax.scatter([1 / 3], [1 / 3], c="white", edgecolor="black", s=55, zorder=5, label="Equal (1/3, 1/3, 1/3)")
        ax.scatter([w_em[0]], [w_em[1]], c="tab:red", marker="*", s=160, zorder=6,
                   label=f"Val EM ({w_em[0]:.2f}, {w_em[1]:.2f}, {w_em[2]:.2f})")
        ax.set(xlabel="Unigram weight $w_1$", ylabel="Bigram weight $w_2$ ($w_3 = 1 - w_1 - w_2$)",
               xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), title=title)
        ax.legend(fontsize=8, loc="upper right")
    save_csv(OUT_DIR / "weights_tuning.csv", weight_rows)
    save_fig(fig, OUT_DIR / "ensemble_weights.png")

    # 2. Law of Total Expectation and Law of Total Variance
    var_examples, var_corpus = [], []
    for tok in ("char", "word"):
        ind_tok = INDICATORS[tok]
        tok_id = vocabs[tok].token_to_id[ind_tok]
        for ctx_text, note in specs[tok][3]:
            history = vocabs[tok].encode(specs[tok][1](ctx_text))
            probs = [m.prob(tok_id, history) for m in models[tok]]
            dec = indicator_variance_decomposition(probs, weights[tok])
            var_examples.append(round_row({
                "tokenizer": tok, "target_token": ind_tok, "context": repr(ctx_text), "note": note,
                "p1_uni": probs[0], "p2_bi": probs[1], "p3_tri": probs[2], "mean_p": dec["mean"],
                "total_var": dec["total_var"], "within_var": dec["within_var"],
                "between_var": dec["between_var"], "between_share": round(dec["between_share"], 4),
            }))
        for split in ("val", "gutenberg"):
            cv = corpus_indicator_variance(models[tok], weights[tok], encoded_splits[tok][split], tok_id)
            var_corpus.append(round_row({"tokenizer": tok, "split": split, "target_token": ind_tok, **cv}))
    save_csv(OUT_DIR / "variance_examples.csv", var_examples)
    save_csv(OUT_DIR / "variance_summary.csv", var_corpus)

    corpus_share = {(r["tokenizer"], r["split"]): 100 * r["between_share"] for r in var_corpus}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    for ax, tok in zip(axes, ("char", "word")):
        sub = [r for r in var_examples if r["tokenizer"] == tok]
        xs = np.arange(len(sub))
        within = [r["within_var"] for r in sub]
        between = [r["between_var"] for r in sub]
        ymax = max(r["total_var"] for r in sub)
        ax.bar(xs, within, color="tab:blue", label=r"Within-model $E[\mathrm{Var}(X|M)]$")
        ax.bar(xs, between, bottom=within, color="tab:orange", label=r"Between-model $\mathrm{Var}(E[X|M])$")
        for idx, row in enumerate(sub):
            ax.text(idx, row["total_var"] + 0.02 * ymax, f"{100 * row['between_share']:.1f}%", ha="center", va="bottom", fontsize=8)
        sub_note = f"corpus mean between: Val {corpus_share[(tok, 'val')]:.1f}%, Gut {corpus_share[(tok, 'gutenberg')]:.1f}%"
        ax.set(xticks=xs, ylabel="Variance", ylim=(0, ymax * 1.18),
               title=f"{tok.title()} $X = \\mathbf{{1}}[x_t = \\text{{'{INDICATORS[tok]}'}}]$\n({sub_note})")
        ax.set_xticklabels([f"{r['context']}\n({r['note']})" for r in sub], fontsize=8)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "total_variance.png")

    # 3. Step-level vs. Sequence-level model selection
    step_seq_rows, step_seq_full, single_nlls = [], {}, {}
    for tok in ("char", "word"):
        for split in ("val", "gutenberg"):
            enc = encoded_splits[tok][split]
            res = compare_step_vs_sequence(models[tok], weights[tok], enc)
            step_seq_full[(tok, split)] = res
            nlls = [-sum(m.sequence_log_prob(p) for p in enc if p) / res["num_tokens"] for m in models[tok]]
            single_nlls[(tok, split)] = nlls
            step_seq_rows.append(round_row({
                "tokenizer": tok, "split": split, "num_docs": res["num_docs"], "num_tokens": res["num_tokens"],
                "best_single_tok_nll": min(nlls), "seq_tok_nll": res["seq_tok_nll"],
                "step_tok_nll": res["step_tok_nll"], "oracle_tok_nll": res["oracle_tok_nll"],
                "seq_doc_nll": res["seq_doc_nll"], "step_doc_nll": res["step_doc_nll"],
                "mean_post_uni": round(res["mean_posterior"][0], 4), "mean_post_bi": round(res["mean_posterior"][1], 4),
                "mean_post_tri": round(res["mean_posterior"][2], 4), "mean_max_post": round(res["mean_max_posterior"], 4),
                "step_beats_seq_doc_rate": round(res["step_beats_seq_doc_rate"], 4),
            }))
    save_csv(OUT_DIR / "step_vs_sequence.csv", step_seq_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    groups = [("char", "val", "Char\nVal"), ("char", "gutenberg", "Char\nGutenberg"),
              ("word", "val", "Word\nVal"), ("word", "gutenberg", "Word\nGutenberg")]
    xg, bw = np.arange(len(groups)), 0.16
    bar_series = [
        ("Unigram", "tab:gray", [single_nlls[(t, s)][0] for t, s, _ in groups]),
        ("Bigram", "tab:cyan", [single_nlls[(t, s)][1] for t, s, _ in groups]),
        ("Trigram", "tab:blue", [single_nlls[(t, s)][2] for t, s, _ in groups]),
        ("Seq mixture", "tab:orange", [step_seq_full[(t, s)]["seq_tok_nll"] for t, s, _ in groups]),
        ("Step mixture", "tab:green", [step_seq_full[(t, s)]["step_tok_nll"] for t, s, _ in groups]),
    ]
    for i, (label, color, vals) in enumerate(bar_series):
        ax1.bar(xg + (i - 2) * bw, vals, bw, label=label, color=color)
    ax1.set(xticks=xg, xticklabels=[g[2] for g in groups], ylabel="Token-level NLL (nats)", title="Step-Level vs. Sequence-Level Mixture")
    ax1.legend(fontsize=7.5, ncol=2)
    for split, color, label, size, alpha, z in [("gutenberg", "tab:red", "Pride & Prejudice", 7, 0.22, 2),
                                                ("val", "tab:blue", "Shakespeare Val", 10, 0.45, 3)]:
        docs = step_seq_full[("word", split)]["per_doc"]
        ax2.scatter([d["num_tokens"] for d in docs], [d["gap_seq_minus_step"] for d in docs], s=size, alpha=alpha, color=color, zorder=z, label=label)
    ax2.axhline(0.0, color="black", ls="--", lw=1.0)
    ax2.set(xscale="log", xlabel="Passage length (word tokens, log scale)", ylabel="Seq NLL - Step NLL (nats/token)",
            title="Per-Passage Advantage of Step-Level Selection (Word)")
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "step_vs_sequence.png")

    # 4 & 5. Full metrics, 10-bin calibration, accept/reject, and Gutenberg shift
    shift_rows, bin_rows, ar_rows, cal_store, pred_store = [], [], [], {}, {}
    thresholds = np.linspace(0.0, 1.0, 101)
    for tok in ("char", "word"):
        named = [("unigram", models[tok][0]), ("bigram", models[tok][1]), ("trigram", models[tok][2]), ("ensemble", ensembles[tok])]
        for split, raw_passages in [("val", val_raw), ("gutenberg", gut_raw)]:
            enc = encoded_splits[tok][split]
            for model_idx, (model_name, model) in enumerate(named):
                ev = evaluate_passages(model, enc, raw_passages=raw_passages, vocab=vocabs[tok], top_k=TOP_K)
                confs, hits = collect_top1_predictions(model, enc, seed=SEED + model_idx)
                cal = calibration_metrics(confs, hits, num_bins=NUM_BINS)
                cal_store[(tok, split, model_name)] = cal
                pred_store[(tok, split, model_name)] = (confs, hits)
                tl, dl = ev["token_level"], ev["doc_level"]
                unseen = None if model_name == "ensemble" else unseen_context_rate(model, enc)
                shift_rows.append(round_row({
                    "tokenizer": tok, "split": split, "model": model_name, "num_docs": ev["num_docs"],
                    "num_tokens": ev["num_tokens"], "unk_rate": ev["unk_tokens"] / (ev["num_tokens"] - ev["num_docs"]),
                    "unseen_ctx_rate": unseen, "bpb_valid": ev["bpb_valid"], "tok_nll": tl["nll"], "doc_nll": dl["nll"],
                    "tok_ppl": round(tl["perplexity"], 4), "tok_bpb": tl["bpb"], "tok_top1": tl["top1_acc"],
                    "tok_top5": tl["topk_acc"], "tok_brier": tl["brier"], "mean_conf": cal["mean_confidence"],
                    "greedy_acc": cal["accuracy"], "ece": cal["ece"], "mce": cal["mce"],
                }))
                if model_name in ("trigram", "ensemble"):
                    for b in cal["bins"]:
                        bin_rows.append(round_row({"tokenizer": tok, "split": split, "model": model_name, **b}))
                if model_name == "ensemble":
                    for c_rej in COST_REJECTS:
                        tau_star = bayes_accept_threshold(COST_ERROR, c_rej)
                        br = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, c_rej)
                        best = min((accept_reject_metrics(confs, hits, t, COST_ERROR, c_rej) for t in thresholds),
                                   key=lambda r: r["expected_cost"])
                        ar_rows.append(round_row({
                            "tokenizer": tok, "split": split, "model": model_name, "cost_error": COST_ERROR,
                            "cost_reject": c_rej, "tau_star": round(tau_star, 4),
                            "always_accept_cost": br["always_accept_cost"], "always_reject_cost": c_rej,
                            "bayes_coverage": br["coverage"], "bayes_sel_acc": br["selective_acc"],
                            "bayes_cost": br["expected_cost"], "emp_best_tau": round(best["threshold"], 4),
                            "emp_best_cost": best["expected_cost"],
                            "miscalibration_penalty": br["expected_cost"] - best["expected_cost"],
                        }))
    save_csv(OUT_DIR / "domain_shift.csv", shift_rows)
    save_csv(OUT_DIR / "calibration_bins.csv", bin_rows)
    save_csv(OUT_DIR / "accept_reject.csv", ar_rows)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    tau_star = bayes_accept_threshold(COST_ERROR, PLOT_COST_REJECT)
    cal_lines = [("val", "ensemble", "tab:blue", "-", "Ensemble (Val)"), ("gutenberg", "ensemble", "tab:red", "-", "Ensemble (Gutenberg)"),
                 ("val", "trigram", "tab:blue", ":", "Trigram (Val)"), ("gutenberg", "trigram", "tab:red", ":", "Trigram (Gutenberg)")]
    for col, tok in enumerate(("char", "word")):
        ax_cal, ax_ar = axes[0, col], axes[1, col]
        ax_cal.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
        for split, m_name, color, ls, label in cal_lines:
            cal = cal_store[(tok, split, m_name)]
            bins = [b for b in cal["bins"] if b["count"] > 0]
            ax_cal.plot([b["mean_conf"] for b in bins], [b["mean_acc"] for b in bins], marker="o", ms=4, color=color, ls=ls, label=f"{label} (ECE={cal['ece']:.3f})")
        ax_cal.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Empirical accuracy", title=f"{tok.title()} Reliability ({NUM_BINS} bins)")
        ax_cal.grid(alpha=0.25)
        ax_cal.legend(fontsize=7.5)

        for idx, (split, color, label) in enumerate([("val", "tab:blue", "Ensemble (Val)"), ("gutenberg", "tab:red", "Ensemble (Gutenberg)")]):
            confs, hits = pred_store[(tok, split, "ensemble")]
            sweep = [accept_reject_metrics(confs, hits, t, COST_ERROR, PLOT_COST_REJECT) for t in thresholds]
            best = min(sweep, key=lambda r: r["expected_cost"])
            br = accept_reject_metrics(confs, hits, tau_star, COST_ERROR, PLOT_COST_REJECT)
            ax_ar.plot([r["threshold"] for r in sweep], [r["expected_cost"] for r in sweep], color=color, lw=1.8, label=label)
            ax_ar.scatter([best["threshold"]], [best["expected_cost"]], color=color, marker="o", s=50, zorder=5, label=r"Empirical best $\hat{\tau}$" if idx == 0 else None)
            ax_ar.scatter([tau_star], [br["expected_cost"]], color=color, marker="*", s=110, edgecolor="black", zorder=6, label=r"Cost at Bayes $\tau^*$" if idx == 0 else None)
        ax_ar.axvline(tau_star, color="black", ls="--", lw=1.0, label=f"Bayes $\\tau^* = {tau_star:.2f}$")
        ax_ar.axhline(PLOT_COST_REJECT, color="gray", ls=":", lw=1.0, label=f"Always reject ({PLOT_COST_REJECT:.2f})")
        ax_ar.set(xlabel=r"Confidence threshold $\tau$", ylabel="Expected cost per token",
                  title=f"{tok.title()} Accept/Reject ($C_{{\\mathrm{{err}}}}=1, C_{{\\mathrm{{rej}}}}={PLOT_COST_REJECT}$)")
        ax_ar.grid(alpha=0.25)
        ax_ar.legend(fontsize=7.2)
    save_fig(fig, OUT_DIR / "calibration_accept_reject.png")

    shift_lookup = {(r["tokenizer"], r["split"], r["model"]): r for r in shift_rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    model_order = ["unigram", "bigram", "trigram", "ensemble"]
    xm, bmw = np.arange(len(model_order)), 0.19
    series = [("char", "val", "tab:blue", "Char Val"), ("char", "gutenberg", "tab:cyan", "Char Gutenberg"),
              ("word", "val", "tab:orange", "Word Val"), ("word", "gutenberg", "tab:red", "Word Gutenberg")]
    for i, (tok, split, color, label) in enumerate(series):
        ax1.bar(xm + (i - 1.5) * bmw, [shift_lookup[(tok, split, m)]["tok_nll"] for m in model_order], bmw, color=color, label=label)
        ax2.bar(xm + (i - 1.5) * bmw, [shift_lookup[(tok, split, m)]["ece"] for m in model_order], bmw, color=color, label=label)
    for ax, ylabel, title in [(ax1, "Token-level NLL (nats)", "In-Domain vs. Gutenberg Shift (NLL)"),
                              (ax2, "Expected Calibration Error (ECE)", "Calibration Under Shift")]:
        ax.set(xticks=xm, xticklabels=[m.title() for m in model_order], ylabel=ylabel, title=title)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "domain_shift.png")

    save_json(OUT_DIR / "summary.json", {
        "config": {"split": "validation vs. Project Gutenberg Pride and Prejudice (test untouched)", "seed": SEED, "top_k": TOP_K,
                   "num_bins": NUM_BINS, "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS, "cost_error": COST_ERROR,
                   "cost_rejects": COST_REJECTS, "indicators": INDICATORS},
        "gutenberg_corpus": {"num_passages": len(gut_raw), "total_bytes": sum(len(p.encode("utf-8")) for p in gut_raw)},
        "em_weights": {r["tokenizer"]: [r["w1_em"], r["w2_em"], r["w3_em"]] for r in weight_rows},
        "highlights": {
            "val_nll_em": {r["tokenizer"]: r["val_nll_em"] for r in weight_rows},
            "corpus_between_share": {f"{r['tokenizer']}_{r['split']}": r["between_share"] for r in var_corpus},
            "step_vs_seq_nll": {f"{r['tokenizer']}_{r['split']}": {"step": r["step_tok_nll"], "seq": r["seq_tok_nll"], "wins": r["step_beats_seq_doc_rate"]} for r in step_seq_rows},
            "ensemble_shift": {f"{t}_{s}": {k: shift_lookup[(t, s, "ensemble")][k] for k in ("tok_nll", "tok_ppl", "ece")} for t in ("char", "word") for s in ("val", "gutenberg")},
        },
    })
    print("EM weights:", [(r["tokenizer"], r["w1_em"], r["w2_em"], r["w3_em"], r["val_nll_em"]) for r in weight_rows])
    print("Step vs. Seq:", [(r["tokenizer"], r["split"], r["step_tok_nll"], r["seq_tok_nll"], r["step_beats_seq_doc_rate"]) for r in step_seq_rows])
    print("Ensemble shift:", [(t, s, shift_lookup[(t, s, "ensemble")]["tok_nll"], shift_lookup[(t, s, "ensemble")]["ece"]) for t in ("char", "word") for s in ("val", "gutenberg")])
    print(f"Saved all Section 7 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
