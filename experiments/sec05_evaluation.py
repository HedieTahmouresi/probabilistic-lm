"""Section 5: Evaluation metrics, doc vs. token averages, lossless BPB, and TF vs. AR context shift."""

from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.context_shift import compare_tf_vs_ar
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.evaluation import evaluate_passages
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel, bigram_count_matrix, extract_bigram_pairs
from probabilistic_lm.tokenization import UNK_ID

OUT_DIR = Path("results/section5")
SEED = 42
TOP_K = 5
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
CHAR_GD_LR, CHAR_GD_STEPS = 20.0, 1000
CHAR_PROMPT_LEN, CHAR_HORIZON = 20, 30
WORD_PROMPT_LEN, WORD_HORIZON = 10, 20
TOP_P = 0.9

MODE_STYLES = {
    "tf": ("TF", "black", "-"),
    "greedy": ("AR Greedy", "tab:red", "--"),
    "top_p": ("AR Top-p", "tab:blue", "-."),
    "random": ("AR Random", "tab:orange", ":"),
}

MODEL_LABELS = {
    "char_unigram_bayes": "Char unigram", "char_bigram_bayes": "Char bigram",
    "char_trigram_bayes": "Char trigram", "char_softmax_bigram": "Char softmax bigram",
    "word_unigram_bayes": "Word unigram", "word_bigram_bayes": "Word bigram",
    "word_trigram_bayes": "Word trigram",
}


def main():
    data = load_shakespeare()
    val_raw = data["splits"]["validation"]
    cv, wv = data["character"]["vocab"], data["word"]["vocab"]
    c_tr, c_va = data["character"]["train"], data["character"]["val"]
    w_tr, w_va = data["word"]["train"], data["word"]["val"]

    # Fit all 7 models on the training split only
    char_models = {
        "char_unigram_bayes": NGramModel(1, len(cv), "bayesian", CHAR_ALPHAS[1]).fit(c_tr),
        "char_bigram_bayes": NGramModel(2, len(cv), "bayesian", CHAR_ALPHAS[2]).fit(c_tr),
        "char_trigram_bayes": NGramModel(3, len(cv), "bayesian", CHAR_ALPHAS[3]).fit(c_tr),
    }
    tx, ty = extract_bigram_pairs(c_tr)
    char_sm = SoftmaxBigramModel(len(cv))
    char_sm.fit_gd(bigram_count_matrix(tx, ty, len(cv)), lr=CHAR_GD_LR, num_steps=CHAR_GD_STEPS)
    char_models["char_softmax_bigram"] = char_sm
    char_seen = {(int(c),) for c in tx}

    word_models = {
        "word_unigram_bayes": NGramModel(1, len(wv), "bayesian", WORD_ALPHAS[1]).fit(w_tr),
        "word_bigram_bayes": NGramModel(2, len(wv), "bayesian", WORD_ALPHAS[2]).fit(w_tr),
        "word_trigram_bayes": NGramModel(3, len(wv), "bayesian", WORD_ALPHAS[3]).fit(w_tr),
    }

    # 1. Full 722-passage validation evaluation for all 7 models
    full_rows, full_results = [], {}
    for tok_name, models, enc, vocab in [("char", char_models, c_va, cv), ("word", word_models, w_va, wv)]:
        for name, model in models.items():
            res = evaluate_passages(model, enc, raw_passages=val_raw, vocab=vocab, top_k=TOP_K, include_eos=True)
            full_results[name] = res
            tl, dl = res["token_level"], res["doc_level"]
            lengths = [d["num_tokens"] for d in res["per_doc"]]
            doc_nlls = [d["nll"] for d in res["per_doc"]]
            non_eos = res["num_tokens"] - res["num_docs"]
            full_rows.append({
                "model": name, "tokenizer": tok_name,
                "num_docs": res["num_docs"], "num_tokens": res["num_tokens"],
                "non_eos_tokens": non_eos, "total_bytes": res["total_bytes"],
                "unk_tokens": res["unk_tokens"], "unk_docs": res["unk_docs"],
                "unk_token_rate": round(res["unk_tokens"] / non_eos, 6), "bpb_valid": res["bpb_valid"],
                "len_nll_corr": round(float(np.corrcoef(lengths, doc_nlls)[0, 1]), 6),
                "tok_nll": round(tl["nll"], 6), "tok_ce_bits": round(tl["cross_entropy"], 6),
                "tok_ppl": round(tl["perplexity"], 4),
                "tok_bpb": round(tl["bpb"], 6) if tl["bpb"] is not None else None,
                "tok_top1": round(tl["top1_acc"], 6), "tok_top5": round(tl["topk_acc"], 6),
                "tok_brier": round(tl["brier"], 6),
                "doc_nll": round(dl["nll"], 6), "doc_ce_bits": round(dl["cross_entropy"], 6),
                "doc_ppl_geom": round(dl["perplexity"], 4),
                "doc_ppl_arith": round(dl["perplexity_arith_mean"], 4),
                "doc_ppl_median": round(dl["perplexity_median"], 4),
                "doc_bpb": round(dl["bpb"], 6) if dl["bpb"] is not None else None,
                "doc_top1": round(dl["top1_acc"], 6), "doc_top5": round(dl["topk_acc"], 6),
                "doc_brier": round(dl["brier"], 6),
            })
    save_csv(OUT_DIR / "metrics_full_val.csv", full_rows)

    labels = [MODEL_LABELS[r["model"]].replace(" ", "\n") for r in full_rows]
    x, w = np.arange(len(labels)), 0.36
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    for ax, tok_k, doc_k, ylabel, title in [
        (axes[0, 0], "tok_nll", "doc_nll", "NLL (nats)", "Token- vs. Document-level NLL"),
        (axes[1, 0], "tok_brier", "doc_brier", "Brier score", "Multi-class Brier Score"),
    ]:
        ax.bar(x - w / 2, [r[tok_k] for r in full_rows], w, label="Token-level")
        ax.bar(x + w / 2, [r[doc_k] for r in full_rows], w, label="Document-level")
        ax.set(ylabel=ylabel, title=title, xticks=x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.bar(x - w / 2, [r["tok_top1"] for r in full_rows], w, label="Top-1 (token)")
    ax.bar(x + w / 2, [r["tok_top5"] for r in full_rows], w, label="Top-5 (token)", alpha=0.75)
    ax.plot(x - w / 2, [r["doc_top1"] for r in full_rows], "ko", ms=4, label="Doc mean")
    ax.plot(x + w / 2, [r["doc_top5"] for r in full_rows], "ko", ms=4)
    ax.set(ylabel="Accuracy", title="Top-1 and Top-5 Accuracy", xticks=x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for m_name in ("char_trigram_bayes", "word_bigram_bayes"):
        docs = full_results[m_name]["per_doc"]
        ax.scatter([d["num_tokens"] for d in docs], [d["nll"] for d in docs], s=12, alpha=0.4, label=MODEL_LABELS[m_name])
    ax.set(xscale="log", xlabel="Passage length (tokens, log scale)", ylabel="Document NLL (nats)", title="Per-Document NLL vs. Length")
    ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "doc_vs_token_metrics.png")

    # 2. Secondary zero-<UNK> lossless subset BPB comparison
    keep = [i for i, p in enumerate(w_va) if UNK_ID not in p]
    sub_raw = [val_raw[i] for i in keep]
    subset_rows = []
    for tok_name, models, enc, vocab in [("char", char_models, [c_va[i] for i in keep], cv), ("word", word_models, [w_va[i] for i in keep], wv)]:
        for name, model in models.items():
            res = evaluate_passages(model, enc, raw_passages=sub_raw, vocab=vocab, top_k=TOP_K, include_eos=True, require_bpb=True)
            tl, dl = res["token_level"], res["doc_level"]
            subset_rows.append({
                "model": name, "tokenizer": tok_name,
                "num_docs": res["num_docs"], "num_tokens": res["num_tokens"], "total_bytes": res["total_bytes"],
                "tok_nll": round(tl["nll"], 6), "tok_ce_bits": round(tl["cross_entropy"], 6),
                "tok_ppl": round(tl["perplexity"], 4), "tok_bpb": round(tl["bpb"], 6), "doc_bpb": round(dl["bpb"], 6),
            })
    save_csv(OUT_DIR / "bpb_lossless_subset.csv", subset_rows)

    all_bytes = [len(p.encode("utf-8")) for p in val_raw]
    sub_bytes = [len(p.encode("utf-8")) for p in sub_raw]
    subset_stats = {
        "num_docs": len(sub_raw), "total_val_docs": len(val_raw), "doc_share": len(sub_raw) / len(val_raw),
        "total_bytes": sum(sub_bytes), "total_val_bytes": sum(all_bytes), "byte_share": sum(sub_bytes) / sum(all_bytes),
        "mean_bytes_subset": float(np.mean(sub_bytes)), "mean_bytes_all_val": float(np.mean(all_bytes)),
        "median_bytes_subset": float(np.median(sub_bytes)), "median_bytes_all_val": float(np.median(all_bytes)),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    char_full = [r for r in full_rows if r["tokenizer"] == "char"]
    ax1.bar([MODEL_LABELS[r["model"]].replace("Char ", "").replace(" ", "\n").capitalize() for r in char_full], [r["tok_bpb"] for r in char_full], color="tab:blue")
    ax1.set(ylabel="Bits per Byte (BPB)", title=f"Full validation ({len(val_raw)} docs): lossless char only")
    char_idx = [i for i, r in enumerate(subset_rows) if r["tokenizer"] == "char"]
    word_idx = [i for i, r in enumerate(subset_rows) if r["tokenizer"] == "word"]
    ax2.bar(char_idx, [subset_rows[i]["tok_bpb"] for i in char_idx], color="tab:blue", label="Character")
    ax2.bar(word_idx, [subset_rows[i]["tok_bpb"] for i in word_idx], color="tab:orange", label="Word")
    ax2.set(xticks=range(len(subset_rows)), title=f"Zero-<UNK> subset ({len(sub_raw)}/{len(val_raw)} docs): char vs. word")
    ax2.set_xticklabels([MODEL_LABELS[r["model"]].replace(" ", "\n") for r in subset_rows], fontsize=7.5)
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "bpb_comparison.png")

    # 3. Teacher Forcing vs. Autoregressive rollouts (4 models x 4 modes)
    rollout_specs = [
        ("char_trigram_bayes", char_models["char_trigram_bayes"], c_va, CHAR_PROMPT_LEN, CHAR_HORIZON, None),
        ("char_softmax_bigram", char_models["char_softmax_bigram"], c_va, CHAR_PROMPT_LEN, CHAR_HORIZON, char_seen),
        ("word_bigram_bayes", word_models["word_bigram_bayes"], w_va, WORD_PROMPT_LEN, WORD_HORIZON, None),
        ("word_trigram_bayes", word_models["word_trigram_bayes"], w_va, WORD_PROMPT_LEN, WORD_HORIZON, None),
    ]
    tf_ar, tf_summary_rows, tf_horizon_rows = {}, [], []
    for name, model, enc, prompt_len, horizon, seen in rollout_specs:
        res = compare_tf_vs_ar(model, enc, prompt_len, horizon, top_p=TOP_P, top_k=TOP_K, seed=SEED, seen_contexts=seen)
        tf_ar[name] = res
        for mode, mr in res["modes"].items():
            tf_summary_rows.append({
                "model": name, "mode": mode, "num_passages": res["num_passages"],
                "prompt_len": prompt_len, "horizon": horizon,
                "overall_true_nll": round(mr["overall_true_nll"], 6), "overall_self_nll": round(mr["overall_self_nll"], 6),
                "overall_true_top1": round(mr["overall_true_top1"], 6), "overall_true_top5": round(mr["overall_true_topk"], 6),
                "overall_true_brier": round(mr["overall_true_brier"], 6), "overall_exact_match": round(mr["overall_exact_match"], 6),
                "overall_unseen_rate": round(mr["overall_unseen_rate"], 6), "unique_contexts": mr["unique_contexts"],
                "context_entropy_bits": round(mr["context_entropy_bits"], 4),
                "tv_vs_tf": round(mr["tv_vs_tf"], 6), "jsd_bits_vs_tf": round(mr["jsd_bits_vs_tf"], 6),
            })
            ps = mr["per_step"]
            for s in range(horizon):
                tf_horizon_rows.append({
                    "model": name, "mode": mode, "step": s + 1,
                    "true_nll": round(ps["true_nll"][s], 6), "self_nll": round(ps["self_nll"][s], 6),
                    "true_top1": round(ps["true_top1"][s], 6), "true_top5": round(ps["true_topk"][s], 6),
                    "true_brier": round(ps["true_brier"][s], 6), "exact_match": round(ps["exact_match"][s], 6),
                    "unseen_rate": round(ps["unseen_rate"][s], 6),
                })
    save_csv(OUT_DIR / "tf_vs_ar_summary.csv", tf_summary_rows)
    save_csv(OUT_DIR / "tf_vs_ar_horizon.csv", tf_horizon_rows)

    m_names = list(tf_ar.keys())
    fig, axes = plt.subplots(2, len(m_names), figsize=(3.8 * len(m_names), 6.5), sharex="col")
    for col, name in enumerate(m_names):
        res = tf_ar[name]
        steps = np.arange(1, res["horizon"] + 1)
        for mode, (lbl, color, ls) in MODE_STYLES.items():
            ps = res["modes"][mode]["per_step"]
            axes[0, col].plot(steps, ps["true_nll"], label=lbl, color=color, ls=ls)
            axes[1, col].plot(steps, ps["true_top1"], label=lbl, color=color, ls=ls)
        axes[0, col].set_title(f"{MODEL_LABELS[name]}\n(n={res['num_passages']}, m={res['prompt_len']})", fontsize=9)
        axes[1, col].set_xlabel("Horizon step t")
    axes[0, 0].set_ylabel("True-token NLL (nats)")
    axes[1, 0].set_ylabel("True-token Top-1 acc")
    axes[0, 0].legend(fontsize=7.5)
    save_fig(fig, OUT_DIR / "tf_vs_ar_horizon.png")

    x_m, w_m = np.arange(len(m_names)), 0.25
    m_labels = [MODEL_LABELS[m].replace(" ", "\n") for m in m_names]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    panels = [
        ("overall_unseen_rate", "overall_unseen_rate", "Unseen-context rate", "Shift into Unseen Contexts"),
        ("jsd_bits_vs_tf", None, "JSD vs. TF contexts (bits)", "Context Distribution Shift"),
        ("overall_self_nll", "overall_true_nll", "Mean NLL (nats)", "AR Self-NLL vs. TF True NLL"),
    ]
    for ax, (key, tf_key, ylabel, title) in zip(axes, panels):
        for i, mode in enumerate(("greedy", "top_p", "random")):
            lbl, color, _ = MODE_STYLES[mode]
            ax.bar(x_m + (i - 1) * w_m, [tf_ar[m]["modes"][mode][key] for m in m_names], w_m, label=lbl, color=color)
        if tf_key is not None:
            ax.plot(x_m, [tf_ar[m]["modes"]["tf"][tf_key] for m in m_names], "kD", ms=5, label="TF")
        ax.set(ylabel=ylabel, title=title, xticks=x_m)
        ax.set_xticklabels(m_labels, fontsize=8)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "context_shift.png")

    # 4. Save summary and print compact tables
    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "validation (test kept untouched)", "seed": SEED, "top_k": TOP_K,
            "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS,
            "char_gd_lr": CHAR_GD_LR, "char_gd_steps": CHAR_GD_STEPS,
            "char_prompt_len": CHAR_PROMPT_LEN, "char_horizon": CHAR_HORIZON,
            "word_prompt_len": WORD_PROMPT_LEN, "word_horizon": WORD_HORIZON, "top_p": TOP_P,
        },
        "vocab_sizes": {"char": len(cv), "word": len(wv)},
        "lossless_subset_stats": subset_stats, "full_validation": full_rows,
        "lossless_subset": subset_rows, "tf_vs_ar": tf_summary_rows,
    })

    print(f"\nFull validation ({len(val_raw)} passages):")
    print(f"{'Model':<22} {'TokNLL':>7} {'DocNLL':>7} {'TokPPL':>7} {'BPB':>7} {'Top1':>6} {'Top5':>6} {'Brier':>7} {'r(len)':>7}")
    for r in full_rows:
        bpb_str = f"{r['tok_bpb']:.4f}" if r["tok_bpb"] is not None else "N/A"
        print(f"{MODEL_LABELS[r['model']]:<22} {r['tok_nll']:7.4f} {r['doc_nll']:7.4f} {r['tok_ppl']:7.2f} {bpb_str:>7} {r['tok_top1']:6.3f} {r['tok_top5']:6.3f} {r['tok_brier']:7.4f} {r['len_nll_corr']:+7.3f}")

    print(f"\nZero-<UNK> subset ({len(sub_raw)} passages):")
    print(f"{'Model':<22} {'TokPPL':>7} {'TokBPB':>7} {'DocBPB':>7}")
    for r in subset_rows:
        print(f"{MODEL_LABELS[r['model']]:<22} {r['tok_ppl']:7.2f} {r['tok_bpb']:7.4f} {r['doc_bpb']:7.4f}")

    print("\nTeacher Forcing vs. Autoregressive rollout:")
    print(f"{'Model':<20} {'Mode':<8} {'TrueNLL':>8} {'SelfNLL':>8} {'Top1':>6} {'Top5':>6} {'Unseen':>7} {'JSD':>6}")
    for r in tf_summary_rows:
        print(f"{MODEL_LABELS[r['model']]:<20} {r['mode']:<8} {r['overall_true_nll']:8.3f} {r['overall_self_nll']:8.3f} {r['overall_true_top1']:6.3f} {r['overall_true_top5']:6.3f} {r['overall_unseen_rate']:7.3f} {r['jsd_bits_vs_tf']:6.3f}")
    print(f"\nSaved all Section 5 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
