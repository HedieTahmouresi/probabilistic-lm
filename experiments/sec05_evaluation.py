"""Section 5: Evaluation metrics, doc vs. token averages, lossless BPB, and TF vs. AR context shift."""

from pathlib import Path
import time
import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.evaluation import compare_tf_vs_ar, evaluate_passages
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel, bigram_count_matrix, extract_bigram_pairs
from probabilistic_lm.tokenization import UNK_ID

OUT_DIR = Path("results/section5")
SEED = 42
TOP_K = 5
CHAR_ALPHA, WORD_ALPHA = 0.1, 0.001
CHAR_GD_LR, CHAR_GD_STEPS = 20.0, 1000
CHAR_PROMPT_LEN, CHAR_HORIZON = 20, 30
WORD_PROMPT_LEN, WORD_HORIZON = 10, 20
TOP_P = 0.9


def fmt_opt(val, digits=6):
    return round(val, digits) if val is not None else "N/A"


def format_full_row(name, tok_name, res):
    tl, dl = res["token_level"], res["doc_level"]
    return {
        "model": name, "tokenizer": tok_name,
        "num_docs": res["num_docs"], "num_tokens": res["num_tokens"], "total_bytes": res["total_bytes"],
        "unk_tokens": res["unk_tokens"], "bpb_valid": res["bpb_valid"],
        "tok_nll": round(tl["nll"], 6), "tok_ce_bits": round(tl["cross_entropy"], 6),
        "tok_ppl": round(tl["perplexity"], 4), "tok_bpb": fmt_opt(tl["bpb"]),
        "tok_top1": round(tl["top1_acc"], 6), "tok_top5": round(tl["topk_acc"], 6), "tok_brier": round(tl["brier"], 6),
        "doc_nll": round(dl["nll"], 6), "doc_ce_bits": round(dl["cross_entropy"], 6),
        "doc_ppl_geom": round(dl["perplexity"], 4), "doc_ppl_arith": round(dl["perplexity_arith_mean"], 4),
        "doc_ppl_median": round(dl["perplexity_median"], 4), "doc_bpb": fmt_opt(dl["bpb"]),
        "doc_top1": round(dl["top1_acc"], 6), "doc_top5": round(dl["topk_acc"], 6), "doc_brier": round(dl["brier"], 6),
    }


def plot_results(full_rows, subset_rows, full_results, tf_ar, n_sub, n_tot):
    """Save the 4 Section 5 figures."""
    labels = [r["model"].replace("_bayes", "").replace("_", "\n") for r in full_rows]
    x, w = np.arange(len(labels)), 0.36

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    for ax, tk, dk, ylabel, title in [
        (axes[0, 0], "tok_nll", "doc_nll", "NLL (nats)", "Token- vs. Document-level NLL"),
        (axes[1, 0], "tok_brier", "doc_brier", "Brier score", "Multi-class Brier Score"),
    ]:
        ax.bar(x - w / 2, [r[tk] for r in full_rows], w, label="Token-level")
        ax.bar(x + w / 2, [r[dk] for r in full_rows], w, label="Document-level")
        ax.set(ylabel=ylabel, title=title, xticks=x, xticklabels=labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.bar(x - w / 2, [r["tok_top1"] for r in full_rows], w, label="Top-1 (token)")
    ax.bar(x + w / 2, [r["tok_top5"] for r in full_rows], w, label="Top-5 (token)", alpha=0.75)
    ax.plot(x - w / 2, [r["doc_top1"] for r in full_rows], "ko", ms=4, label="Doc mean")
    ax.plot(x + w / 2, [r["doc_top5"] for r in full_rows], "ko", ms=4)
    ax.set(ylabel="Accuracy", title="Top-1 and Top-5 Accuracy", xticks=x, xticklabels=labels)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for m_name, lbl in [("char_trigram_bayes", "Char trigram"), ("word_bigram_bayes", "Word bigram")]:
        docs = full_results[m_name]["per_doc"]
        ax.scatter([d["num_tokens"] for d in docs], [d["nll"] for d in docs], s=12, alpha=0.4, label=lbl)
    ax.set_xscale("log")
    ax.set(xlabel="Passage length (tokens, log scale)", ylabel="Document NLL (nats)", title="Per-Document NLL vs. Length")
    ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "doc_vs_token_metrics.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    c_full = [r for r in full_rows if r["tokenizer"] == "char"]
    ax1.bar([r["model"].replace("char_", "").replace("_bayes", "") for r in c_full], [r["tok_bpb"] for r in c_full])
    ax1.set(ylabel="Bits per Byte (BPB)", title=f"Full val ({n_tot} docs): lossless char only")
    colors = ["tab:blue" if r["tokenizer"] == "char" else "tab:orange" for r in subset_rows]
    ax2.bar([r["model"].replace("_bayes", "").replace("_", "\n") for r in subset_rows], [r["tok_bpb"] for r in subset_rows], color=colors)
    ax2.set(ylabel="Bits per Byte (BPB)", title=f"Zero-<UNK> subset ({n_sub}/{n_tot} docs): char vs. word")
    ax2.tick_params(axis="x", labelsize=7.5)
    save_fig(fig, OUT_DIR / "bpb_comparison.png")

    model_names = list(tf_ar.keys())
    styles = {"tf": ("TF", "black", "-"), "greedy": ("AR Greedy", "tab:red", "--"), "top_p": ("AR Top-p", "tab:blue", "-."), "random": ("AR Random", "tab:orange", ":")}
    fig, axes = plt.subplots(2, len(model_names), figsize=(3.8 * len(model_names), 6.5), sharex="col")
    for col, name in enumerate(model_names):
        res = tf_ar[name]
        steps = np.arange(1, res["horizon"] + 1)
        for mode, (lbl, c, ls) in styles.items():
            ps = res["modes"][mode]["per_step"]
            axes[0, col].plot(steps, ps["true_nll"], label=lbl, color=c, ls=ls)
            axes[1, col].plot(steps, ps["true_top1"], label=lbl, color=c, ls=ls)
        axes[0, col].set_title(f"{name}\n(n={res['num_passages']}, m={res['prompt_len']})", fontsize=9)
        axes[1, col].set_xlabel("Horizon step t")
    axes[0, 0].set_ylabel("True-token NLL (nats)")
    axes[1, 0].set_ylabel("True-token Top-1 acc")
    axes[0, 0].legend(fontsize=7.5)
    save_fig(fig, OUT_DIR / "tf_vs_ar_horizon.png")

    ar_modes = ["greedy", "top_p", "random"]
    mx, mw = np.arange(len(model_names)), 0.25
    m_labels = [m.replace("_bayes", "").replace("_", "\n") for m in model_names]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    panels = [
        ("overall_unseen_rate", "overall_unseen_rate", "Unseen-context rate", "Shift into Unseen Contexts"),
        ("jsd_bits_vs_tf", None, "JSD vs. TF contexts (bits)", "Context Distribution Shift"),
        ("overall_self_nll", "overall_true_nll", "Mean NLL (nats)", "AR Self-NLL vs. TF True NLL"),
    ]
    for ax, (key, tf_key, ylabel, title) in zip(axes, panels):
        for i, mode in enumerate(ar_modes):
            ax.bar(mx + (i - 1) * mw, [tf_ar[m]["modes"][mode][key] for m in model_names], mw, label=mode)
        if tf_key:
            ax.plot(mx, [tf_ar[m]["modes"]["tf"][tf_key] for m in model_names], "kD", ms=5, label="TF")
        ax.set(ylabel=ylabel, title=title, xticks=mx, xticklabels=m_labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "context_shift.png")


def main():
    t0 = time.time()
    data = load_shakespeare()
    val_raw = data["splits"]["validation"]
    cv, wv = data["character"]["vocab"], data["word"]["vocab"]
    c_tr, c_va = data["character"]["train"], data["character"]["val"]
    w_tr, w_va = data["word"]["train"], data["word"]["val"]

    char_models = {
        "char_unigram_bayes": NGramModel(1, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr),
        "char_bigram_bayes": NGramModel(2, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr),
        "char_trigram_bayes": NGramModel(3, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr),
    }
    tx, ty = extract_bigram_pairs(c_tr)
    char_sm = SoftmaxBigramModel(len(cv))
    char_sm.fit_gd(bigram_count_matrix(tx, ty, len(cv)), lr=CHAR_GD_LR, num_steps=CHAR_GD_STEPS)
    char_models["char_softmax_bigram"] = char_sm
    char_seen = set(int(c) for c in tx)

    word_models = {
        "word_unigram_bayes": NGramModel(1, len(wv), "bayesian", WORD_ALPHA).fit(w_tr),
        "word_bigram_bayes": NGramModel(2, len(wv), "bayesian", WORD_ALPHA).fit(w_tr),
        "word_trigram_bayes": NGramModel(3, len(wv), "bayesian", WORD_ALPHA).fit(w_tr),
    }

    # 1. Full validation evaluation (722 passages).
    full_rows, full_results = [], {}
    for tok_name, models, enc, vocab in [("char", char_models, c_va, cv), ("word", word_models, w_va, wv)]:
        for name, m in models.items():
            res = evaluate_passages(m, enc, raw_passages=val_raw, vocab=vocab, top_k=TOP_K, include_eos=True)
            full_results[name] = res
            full_rows.append(format_full_row(name, tok_name, res))
    save_csv(OUT_DIR / "metrics_full_val.csv", full_rows)

    bpb_guard_error = None
    try:
        evaluate_passages(word_models["word_bigram_bayes"], w_va, raw_passages=val_raw, vocab=wv, require_bpb=True)
    except ValueError as exc:
        bpb_guard_error = str(exc)

    # 2. Secondary zero-UNK lossless subset (identical raw bytes).
    keep = [i for i, p in enumerate(w_va) if UNK_ID not in p]
    sub_raw = [val_raw[i] for i in keep]
    subset_rows = []
    for tok_name, models, enc, vocab in [
        ("char", char_models, [c_va[i] for i in keep], cv),
        ("word", word_models, [w_va[i] for i in keep], wv),
    ]:
        for name, m in models.items():
            res = evaluate_passages(m, enc, raw_passages=sub_raw, vocab=vocab, top_k=TOP_K, include_eos=True, require_bpb=True)
            tl, dl = res["token_level"], res["doc_level"]
            subset_rows.append({
                "model": name, "tokenizer": tok_name, "num_docs": res["num_docs"],
                "num_tokens": res["num_tokens"], "total_bytes": res["total_bytes"],
                "tok_nll": round(tl["nll"], 6), "tok_ce_bits": round(tl["cross_entropy"], 6),
                "tok_ppl": round(tl["perplexity"], 4), "tok_bpb": round(tl["bpb"], 6), "doc_bpb": round(dl["bpb"], 6),
            })
    save_csv(OUT_DIR / "bpb_lossless_subset.csv", subset_rows)

    all_b = [len(p.encode("utf-8")) for p in val_raw]
    sub_b = [len(p.encode("utf-8")) for p in sub_raw]
    subset_stats = {
        "num_docs": len(sub_raw), "total_val_docs": len(val_raw), "doc_share": len(sub_raw) / len(val_raw),
        "total_bytes": sum(sub_b), "total_val_bytes": sum(all_b), "byte_share": sum(sub_b) / sum(all_b),
        "mean_bytes_subset": float(np.mean(sub_b)), "mean_bytes_all_val": float(np.mean(all_b)),
        "median_bytes_subset": float(np.median(sub_b)), "median_bytes_all_val": float(np.median(all_b)),
    }

    # 3. Teacher Forcing vs. Autoregressive context shift.
    specs = [
        ("char_trigram_bayes", char_models["char_trigram_bayes"], c_va, CHAR_PROMPT_LEN, CHAR_HORIZON, None),
        ("char_softmax_bigram", char_models["char_softmax_bigram"], c_va, CHAR_PROMPT_LEN, CHAR_HORIZON, char_seen),
        ("word_bigram_bayes", word_models["word_bigram_bayes"], w_va, WORD_PROMPT_LEN, WORD_HORIZON, None),
        ("word_trigram_bayes", word_models["word_trigram_bayes"], w_va, WORD_PROMPT_LEN, WORD_HORIZON, None),
    ]
    tf_ar, tf_summary_rows, tf_horizon_rows = {}, [], []
    for name, m, enc, p_len, hor, seen in specs:
        res = compare_tf_vs_ar(m, enc, p_len, hor, top_p=TOP_P, top_k=TOP_K, seed=SEED, seen_contexts=seen)
        tf_ar[name] = res
        for mode, mr in res["modes"].items():
            tf_summary_rows.append({
                "model": name, "mode": mode, "num_passages": res["num_passages"], "prompt_len": p_len, "horizon": hor,
                "overall_true_nll": round(mr["overall_true_nll"], 6), "overall_self_nll": round(mr["overall_self_nll"], 6),
                "overall_true_top1": round(mr["overall_true_top1"], 6), "overall_true_top5": round(mr["overall_true_topk"], 6),
                "overall_true_brier": round(mr["overall_true_brier"], 6), "overall_exact_match": round(mr["overall_exact_match"], 6),
                "overall_unseen_rate": round(mr["overall_unseen_rate"], 6), "unique_contexts": mr["unique_contexts"],
                "context_entropy_bits": round(mr["context_entropy_bits"], 4),
                "tv_vs_tf": round(mr["tv_vs_tf"], 6), "jsd_bits_vs_tf": round(mr["jsd_bits_vs_tf"], 6),
            })
            ps = mr["per_step"]
            for s in range(hor):
                tf_horizon_rows.append({
                    "model": name, "mode": mode, "step": s + 1,
                    "true_nll": round(ps["true_nll"][s], 6), "self_nll": round(ps["self_nll"][s], 6),
                    "true_top1": round(ps["true_top1"][s], 6), "true_top5": round(ps["true_topk"][s], 6),
                    "true_brier": round(ps["true_brier"][s], 6), "exact_match": round(ps["exact_match"][s], 6),
                    "unseen_rate": round(ps["unseen_rate"][s], 6),
                })

    save_csv(OUT_DIR / "tf_vs_ar_summary.csv", tf_summary_rows)
    save_csv(OUT_DIR / "tf_vs_ar_horizon.csv", tf_horizon_rows)
    plot_results(full_rows, subset_rows, full_results, tf_ar, len(sub_raw), len(val_raw))

    save_json(OUT_DIR / "summary.json", {
        "config": {"split": "validation (test kept untouched)", "seed": SEED, "top_k": TOP_K, "char_alpha": CHAR_ALPHA, "word_alpha": WORD_ALPHA, "char_gd_lr": CHAR_GD_LR, "char_gd_steps": CHAR_GD_STEPS, "char_prompt_len": CHAR_PROMPT_LEN, "char_horizon": CHAR_HORIZON, "word_prompt_len": WORD_PROMPT_LEN, "word_horizon": WORD_HORIZON, "top_p": TOP_P},
        "vocab_sizes": {"char": len(cv), "word": len(wv)},
        "bpb_guard_error": bpb_guard_error,
        "lossless_subset_stats": subset_stats,
        "full_validation": full_rows,
        "lossless_subset": subset_rows,
        "tf_vs_ar": tf_summary_rows,
        "runtime_seconds": round(time.time() - t0, 2),
    })
    print(f"Section 5 finished in {time.time() - t0:.2f}s | BPB guard: {bpb_guard_error}")


if __name__ == "__main__":
    main()
