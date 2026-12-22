"""Section 5: Evaluation metrics, doc vs. token averages, lossless BPB, and TF vs. AR context shift."""

from pathlib import Path
import time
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
CHAR_ALPHA = 0.1
WORD_ALPHA = 0.001
CHAR_GD_LR = 20.0
CHAR_GD_STEPS = 1000
CHAR_PROMPT_LEN = 20
CHAR_HORIZON = 30
WORD_PROMPT_LEN = 10
WORD_HORIZON = 20
TOP_P = 0.9

MODE_STYLES = {
    "tf": ("TF", "black", "-"),
    "greedy": ("AR Greedy", "tab:red", "--"),
    "top_p": ("AR Top-p", "tab:blue", "-."),
    "random": ("AR Random", "tab:orange", ":"),
}

MODEL_LABELS = {
    "char_unigram_bayes": "Char unigram",
    "char_bigram_bayes": "Char bigram",
    "char_trigram_bayes": "Char trigram",
    "char_softmax_bigram": "Char softmax bigram",
    "word_unigram_bayes": "Word unigram",
    "word_bigram_bayes": "Word bigram",
    "word_trigram_bayes": "Word trigram",
}


def round_opt(val, digits=6):
    return round(val, digits) if val is not None else None


def fit_models(data):
    """Fit all 4 character models and 3 word models on the training split only."""
    cv = data["character"]["vocab"]
    wv = data["word"]["vocab"]
    c_tr = data["character"]["train"]
    w_tr = data["word"]["train"]

    char_models = {
        "char_unigram_bayes": NGramModel(1, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr),
        "char_bigram_bayes": NGramModel(2, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr),
        "char_trigram_bayes": NGramModel(3, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr),
    }
    tx, ty = extract_bigram_pairs(c_tr)
    char_sm = SoftmaxBigramModel(len(cv))
    char_sm.fit_gd(bigram_count_matrix(tx, ty, len(cv)), lr=CHAR_GD_LR, num_steps=CHAR_GD_STEPS)
    char_models["char_softmax_bigram"] = char_sm
    char_seen = {(int(c),) for c in tx}

    word_models = {
        "word_unigram_bayes": NGramModel(1, len(wv), "bayesian", WORD_ALPHA).fit(w_tr),
        "word_bigram_bayes": NGramModel(2, len(wv), "bayesian", WORD_ALPHA).fit(w_tr),
        "word_trigram_bayes": NGramModel(3, len(wv), "bayesian", WORD_ALPHA).fit(w_tr),
    }
    return char_models, word_models, char_seen


def build_full_row(name, tok_name, res):
    """Pack token-level, document-level, UNK, and length-correlation metrics into one row."""
    tl = res["token_level"]
    dl = res["doc_level"]
    lengths = [d["num_tokens"] for d in res["per_doc"]]
    doc_nlls = [d["nll"] for d in res["per_doc"]]
    len_nll_corr = float(np.corrcoef(lengths, doc_nlls)[0, 1])
    non_eos_tokens = res["num_tokens"] - res["num_docs"]

    return {
        "model": name,
        "tokenizer": tok_name,
        "num_docs": res["num_docs"],
        "num_tokens": res["num_tokens"],
        "non_eos_tokens": non_eos_tokens,
        "total_bytes": res["total_bytes"],
        "unk_tokens": res["unk_tokens"],
        "unk_docs": res["unk_docs"],
        "unk_token_rate": round(res["unk_tokens"] / non_eos_tokens, 6),
        "bpb_valid": res["bpb_valid"],
        "len_nll_corr": round(len_nll_corr, 6),
        "tok_nll": round(tl["nll"], 6),
        "tok_ce_bits": round(tl["cross_entropy"], 6),
        "tok_ppl": round(tl["perplexity"], 4),
        "tok_bpb": round_opt(tl["bpb"]),
        "tok_top1": round(tl["top1_acc"], 6),
        "tok_top5": round(tl["topk_acc"], 6),
        "tok_brier": round(tl["brier"], 6),
        "doc_nll": round(dl["nll"], 6),
        "doc_ce_bits": round(dl["cross_entropy"], 6),
        "doc_ppl_geom": round(dl["perplexity"], 4),
        "doc_ppl_arith": round(dl["perplexity_arith_mean"], 4),
        "doc_ppl_median": round(dl["perplexity_median"], 4),
        "doc_bpb": round_opt(dl["bpb"]),
        "doc_top1": round(dl["top1_acc"], 6),
        "doc_top5": round(dl["topk_acc"], 6),
        "doc_brier": round(dl["brier"], 6),
    }


def run_full_validation(data, char_models, word_models):
    """Evaluate all 7 models on the full 722-passage validation split and check the BPB guard."""
    val_raw = data["splits"]["validation"]
    cv, wv = data["character"]["vocab"], data["word"]["vocab"]
    c_va, w_va = data["character"]["val"], data["word"]["val"]

    full_rows = []
    full_results = {}
    groups = [("char", char_models, c_va, cv), ("word", word_models, w_va, wv)]
    for tok_name, models, enc, vocab in groups:
        for name, model in models.items():
            res = evaluate_passages(model, enc, raw_passages=val_raw, vocab=vocab, top_k=TOP_K, include_eos=True)
            full_results[name] = res
            full_rows.append(build_full_row(name, tok_name, res))

    bpb_guard_error = None
    try:
        evaluate_passages(word_models["word_bigram_bayes"], w_va, raw_passages=val_raw, vocab=wv, require_bpb=True)
    except ValueError as exc:
        bpb_guard_error = str(exc)

    return full_rows, full_results, bpb_guard_error


def run_lossless_subset(data, char_models, word_models):
    """Compare char vs. word BPB on the secondary zero-UNK subset of validation passages."""
    val_raw = data["splits"]["validation"]
    cv, wv = data["character"]["vocab"], data["word"]["vocab"]
    c_va, w_va = data["character"]["val"], data["word"]["val"]

    keep = [i for i, p in enumerate(w_va) if UNK_ID not in p]
    sub_raw = [val_raw[i] for i in keep]
    groups = [
        ("char", char_models, [c_va[i] for i in keep], cv),
        ("word", word_models, [w_va[i] for i in keep], wv),
    ]

    subset_rows = []
    for tok_name, models, enc, vocab in groups:
        for name, model in models.items():
            res = evaluate_passages(
                model, enc, raw_passages=sub_raw, vocab=vocab,
                top_k=TOP_K, include_eos=True, require_bpb=True,
            )
            tl = res["token_level"]
            dl = res["doc_level"]
            subset_rows.append({
                "model": name,
                "tokenizer": tok_name,
                "num_docs": res["num_docs"],
                "num_tokens": res["num_tokens"],
                "total_bytes": res["total_bytes"],
                "tok_nll": round(tl["nll"], 6),
                "tok_ce_bits": round(tl["cross_entropy"], 6),
                "tok_ppl": round(tl["perplexity"], 4),
                "tok_bpb": round(tl["bpb"], 6),
                "doc_bpb": round(dl["bpb"], 6),
            })

    all_bytes = [len(p.encode("utf-8")) for p in val_raw]
    sub_bytes = [len(p.encode("utf-8")) for p in sub_raw]
    subset_stats = {
        "num_docs": len(sub_raw),
        "total_val_docs": len(val_raw),
        "doc_share": len(sub_raw) / len(val_raw),
        "total_bytes": sum(sub_bytes),
        "total_val_bytes": sum(all_bytes),
        "byte_share": sum(sub_bytes) / sum(all_bytes),
        "mean_bytes_subset": float(np.mean(sub_bytes)),
        "mean_bytes_all_val": float(np.mean(all_bytes)),
        "median_bytes_subset": float(np.median(sub_bytes)),
        "median_bytes_all_val": float(np.median(all_bytes)),
    }
    return subset_rows, subset_stats


def run_tf_vs_ar_study(data, char_models, word_models, char_seen):
    """Compare Teacher Forcing against Greedy, Random, and Top-p autoregressive rollouts."""
    c_va = data["character"]["val"]
    w_va = data["word"]["val"]
    specs = [
        ("char_trigram_bayes", char_models["char_trigram_bayes"], c_va, CHAR_PROMPT_LEN, CHAR_HORIZON, None),
        ("char_softmax_bigram", char_models["char_softmax_bigram"], c_va, CHAR_PROMPT_LEN, CHAR_HORIZON, char_seen),
        ("word_bigram_bayes", word_models["word_bigram_bayes"], w_va, WORD_PROMPT_LEN, WORD_HORIZON, None),
        ("word_trigram_bayes", word_models["word_trigram_bayes"], w_va, WORD_PROMPT_LEN, WORD_HORIZON, None),
    ]

    tf_ar = {}
    summary_rows = []
    horizon_rows = []
    for name, model, enc, prompt_len, horizon, seen in specs:
        res = compare_tf_vs_ar(
            model, enc, prompt_len, horizon,
            top_p=TOP_P, top_k=TOP_K, seed=SEED, seen_contexts=seen,
        )
        tf_ar[name] = res
        for mode, mr in res["modes"].items():
            summary_rows.append({
                "model": name,
                "mode": mode,
                "num_passages": res["num_passages"],
                "prompt_len": prompt_len,
                "horizon": horizon,
                "overall_true_nll": round(mr["overall_true_nll"], 6),
                "overall_self_nll": round(mr["overall_self_nll"], 6),
                "overall_true_top1": round(mr["overall_true_top1"], 6),
                "overall_true_top5": round(mr["overall_true_topk"], 6),
                "overall_true_brier": round(mr["overall_true_brier"], 6),
                "overall_exact_match": round(mr["overall_exact_match"], 6),
                "overall_unseen_rate": round(mr["overall_unseen_rate"], 6),
                "unique_contexts": mr["unique_contexts"],
                "context_entropy_bits": round(mr["context_entropy_bits"], 4),
                "tv_vs_tf": round(mr["tv_vs_tf"], 6),
                "jsd_bits_vs_tf": round(mr["jsd_bits_vs_tf"], 6),
            })
            ps = mr["per_step"]
            for s in range(horizon):
                horizon_rows.append({
                    "model": name,
                    "mode": mode,
                    "step": s + 1,
                    "true_nll": round(ps["true_nll"][s], 6),
                    "self_nll": round(ps["self_nll"][s], 6),
                    "true_top1": round(ps["true_top1"][s], 6),
                    "true_top5": round(ps["true_topk"][s], 6),
                    "true_brier": round(ps["true_brier"][s], 6),
                    "exact_match": round(ps["exact_match"][s], 6),
                    "unseen_rate": round(ps["unseen_rate"][s], 6),
                })

    return tf_ar, summary_rows, horizon_rows


def plot_doc_vs_token(full_rows, full_results):
    labels = [MODEL_LABELS[r["model"]].replace(" ", "\n") for r in full_rows]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))

    # Top-left: NLL
    ax = axes[0, 0]
    ax.bar(x - width / 2, [r["tok_nll"] for r in full_rows], width, label="Token-level")
    ax.bar(x + width / 2, [r["doc_nll"] for r in full_rows], width, label="Document-level")
    ax.set_ylabel("NLL (nats)")
    ax.set_title("Token- vs. Document-level NLL")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)

    # Bottom-left: Brier
    ax = axes[1, 0]
    ax.bar(x - width / 2, [r["tok_brier"] for r in full_rows], width, label="Token-level")
    ax.bar(x + width / 2, [r["doc_brier"] for r in full_rows], width, label="Document-level")
    ax.set_ylabel("Brier score")
    ax.set_title("Multi-class Brier Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)

    # Top-right: Top-1 and Top-5
    ax = axes[0, 1]
    ax.bar(x - width / 2, [r["tok_top1"] for r in full_rows], width, label="Top-1 (token)")
    ax.bar(x + width / 2, [r["tok_top5"] for r in full_rows], width, label="Top-5 (token)", alpha=0.75)
    ax.plot(x - width / 2, [r["doc_top1"] for r in full_rows], "ko", ms=4, label="Doc mean")
    ax.plot(x + width / 2, [r["doc_top5"] for r in full_rows], "ko", ms=4)
    ax.set_ylabel("Accuracy")
    ax.set_title("Top-1 and Top-5 Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)

    # Bottom-right: Per-doc NLL vs length
    ax = axes[1, 1]
    for m_name in ("char_trigram_bayes", "word_bigram_bayes"):
        docs = full_results[m_name]["per_doc"]
        ax.scatter([d["num_tokens"] for d in docs], [d["nll"] for d in docs], s=12, alpha=0.4, label=MODEL_LABELS[m_name])
    ax.set_xscale("log")
    ax.set_xlabel("Passage length (tokens, log scale)")
    ax.set_ylabel("Document NLL (nats)")
    ax.set_title("Per-Document NLL vs. Length")
    ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "doc_vs_token_metrics.png")


def plot_bpb_comparison(full_rows, subset_rows, n_sub, n_tot):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    char_full = [r for r in full_rows if r["tokenizer"] == "char"]
    char_labels = [MODEL_LABELS[r["model"]].replace("Char ", "").replace(" ", "\n").capitalize() for r in char_full]
    ax1.bar(char_labels, [r["tok_bpb"] for r in char_full], color="tab:blue")
    ax1.set_ylabel("Bits per Byte (BPB)")
    ax1.set_title(f"Full validation ({n_tot} docs): lossless char only")

    char_idx = [i for i, r in enumerate(subset_rows) if r["tokenizer"] == "char"]
    word_idx = [i for i, r in enumerate(subset_rows) if r["tokenizer"] == "word"]
    sub_labels = [MODEL_LABELS[r["model"]].replace(" ", "\n") for r in subset_rows]
    ax2.bar(char_idx, [subset_rows[i]["tok_bpb"] for i in char_idx], color="tab:blue", label="Character")
    ax2.bar(word_idx, [subset_rows[i]["tok_bpb"] for i in word_idx], color="tab:orange", label="Word")
    ax2.set_xticks(range(len(subset_rows)))
    ax2.set_xticklabels(sub_labels, fontsize=7.5)
    ax2.set_title(f"Zero-<UNK> subset ({n_sub}/{n_tot} docs): char vs. word")
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "bpb_comparison.png")


def plot_tf_vs_ar_horizon(tf_ar):
    model_names = list(tf_ar.keys())
    fig, axes = plt.subplots(2, len(model_names), figsize=(3.8 * len(model_names), 6.5), sharex="col")
    for col, name in enumerate(model_names):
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


def plot_context_shift(tf_ar):
    model_names = list(tf_ar.keys())
    ar_modes = ["greedy", "top_p", "random"]
    x = np.arange(len(model_names))
    width = 0.25
    labels = [MODEL_LABELS[m].replace(" ", "\n") for m in model_names]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    panels = [
        ("overall_unseen_rate", "overall_unseen_rate", "Unseen-context rate", "Shift into Unseen Contexts"),
        ("jsd_bits_vs_tf", None, "JSD vs. TF contexts (bits)", "Context Distribution Shift"),
        ("overall_self_nll", "overall_true_nll", "Mean NLL (nats)", "AR Self-NLL vs. TF True NLL"),
    ]
    for panel_idx, (ax, (key, tf_key, ylabel, title)) in enumerate(zip(axes, panels)):
        for i, mode in enumerate(ar_modes):
            lbl, color, _ = MODE_STYLES[mode]
            vals = [tf_ar[m]["modes"][mode][key] for m in model_names]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=lbl, color=color)
            if panel_idx == 0:
                for m_idx, (bar, val) in enumerate(zip(bars, vals)):
                    if 0.0005 <= val < 0.05:
                        tf_val = tf_ar[model_names[m_idx]]["modes"]["tf"][tf_key]
                        y_pos = val + 0.015
                        if i == 1 and abs(y_pos - tf_val) < 0.03:
                            y_pos = tf_val + 0.035
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            y_pos,
                            f"{val * 100:.1f}%",
                            ha="center",
                            va="bottom",
                            fontsize=6.5,
                            color=color,
                        )
        if tf_key is not None:
            tf_vals = [tf_ar[m]["modes"]["tf"][tf_key] for m in model_names]
            ax.plot(x, tf_vals, "kD", ms=5, label="TF")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "context_shift.png")


def print_summary(full_rows, subset_rows, tf_summary_rows):
    """Print compact summary tables so live defense tweaks can be checked directly in stdout."""
    print("\nFull validation (722 passages):")
    print(f"{'Model':<22} {'TokNLL':>7} {'DocNLL':>7} {'TokPPL':>7} {'BPB':>7} {'Top1':>6} {'Top5':>6} {'Brier':>7} {'r(len)':>7}")
    for r in full_rows:
        bpb_str = f"{r['tok_bpb']:.4f}" if r["tok_bpb"] is not None else "N/A"
        print(
            f"{MODEL_LABELS[r['model']]:<22} {r['tok_nll']:7.4f} {r['doc_nll']:7.4f} "
            f"{r['tok_ppl']:7.2f} {bpb_str:>7} {r['tok_top1']:6.3f} {r['tok_top5']:6.3f} "
            f"{r['tok_brier']:7.4f} {r['len_nll_corr']:+7.3f}"
        )

    print("\nZero-<UNK> subset (181 passages):")
    print(f"{'Model':<22} {'TokPPL':>7} {'TokBPB':>7} {'DocBPB':>7}")
    for r in subset_rows:
        print(f"{MODEL_LABELS[r['model']]:<22} {r['tok_ppl']:7.2f} {r['tok_bpb']:7.4f} {r['doc_bpb']:7.4f}")

    print("\nTeacher Forcing vs. Autoregressive rollout:")
    print(f"{'Model':<20} {'Mode':<8} {'TrueNLL':>8} {'SelfNLL':>8} {'Top1':>6} {'Top5':>6} {'Unseen':>7} {'JSD':>6}")
    for r in tf_summary_rows:
        print(
            f"{MODEL_LABELS[r['model']]:<20} {r['mode']:<8} {r['overall_true_nll']:8.3f} "
            f"{r['overall_self_nll']:8.3f} {r['overall_true_top1']:6.3f} {r['overall_true_top5']:6.3f} "
            f"{r['overall_unseen_rate']:7.3f} {r['jsd_bits_vs_tf']:6.3f}"
        )


def main():
    t0 = time.time()
    data = load_shakespeare()
    char_models, word_models, char_seen = fit_models(data)

    full_rows, full_results, bpb_guard_error = run_full_validation(data, char_models, word_models)
    subset_rows, subset_stats = run_lossless_subset(data, char_models, word_models)
    tf_ar, tf_summary_rows, tf_horizon_rows = run_tf_vs_ar_study(data, char_models, word_models, char_seen)

    save_csv(OUT_DIR / "metrics_full_val.csv", full_rows)
    save_csv(OUT_DIR / "bpb_lossless_subset.csv", subset_rows)
    save_csv(OUT_DIR / "tf_vs_ar_summary.csv", tf_summary_rows)
    save_csv(OUT_DIR / "tf_vs_ar_horizon.csv", tf_horizon_rows)

    plot_doc_vs_token(full_rows, full_results)
    plot_bpb_comparison(full_rows, subset_rows, subset_stats["num_docs"], subset_stats["total_val_docs"])
    plot_tf_vs_ar_horizon(tf_ar)
    plot_context_shift(tf_ar)

    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "validation (test kept untouched)",
            "seed": SEED,
            "top_k": TOP_K,
            "char_alpha": CHAR_ALPHA,
            "word_alpha": WORD_ALPHA,
            "char_gd_lr": CHAR_GD_LR,
            "char_gd_steps": CHAR_GD_STEPS,
            "char_prompt_len": CHAR_PROMPT_LEN,
            "char_horizon": CHAR_HORIZON,
            "word_prompt_len": WORD_PROMPT_LEN,
            "word_horizon": WORD_HORIZON,
            "top_p": TOP_P,
        },
        "vocab_sizes": {
            "char": len(data["character"]["vocab"]),
            "word": len(data["word"]["vocab"]),
        },
        "bpb_guard_error": bpb_guard_error,
        "lossless_subset_stats": subset_stats,
        "full_validation": full_rows,
        "lossless_subset": subset_rows,
        "tf_vs_ar": tf_summary_rows,
        "runtime_seconds": round(time.time() - t0, 2),
    })
    print_summary(full_rows, subset_rows, tf_summary_rows)
    print(f"\nSection 5 finished in {time.time() - t0:.2f}s | BPB guard: {bpb_guard_error}")


if __name__ == "__main__":
    main()
