"""Section 5: Evaluation metrics, doc vs. token averages, lossless BPB, and TF vs. AR context shift."""

import csv
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.data import load_text, split_passages, split_train_val_test
from probabilistic_lm.evaluation import compare_tf_vs_ar, evaluate_passages
from probabilistic_lm.softmax_bigram import (
    SoftmaxBigramModel,
    bigram_count_matrix,
    extract_bigram_pairs,
)
from probabilistic_lm.tokenization import (
    UNK_ID,
    Vocabulary,
    tokenize_chars,
    tokenize_words,
)

DATA_PATH = Path("data/raw/tiny-shakespeare.txt")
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


def write_csv(path, rows):
    """Write a list of dicts with consistent keys to CSV."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt_opt(val, digits=4):
    return round(val, digits) if val is not None else "N/A"


def plot_doc_vs_token(metrics_rows, char_tri_per_doc, word_bi_per_doc):
    """Plot token- vs. document-level metrics and per-document NLL vs. passage length."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    labels = [r["model"].replace("_bayes", "").replace("_", "\n") for r in metrics_rows]
    x = np.arange(len(labels))
    w = 0.36

    # Top-left: NLL (token vs doc)
    ax = axes[0, 0]
    ax.bar(x - w / 2, [r["tok_nll"] for r in metrics_rows], w, label="Token-level")
    ax.bar(x + w / 2, [r["doc_nll"] for r in metrics_rows], w, label="Document-level")
    ax.set_ylabel("NLL (nats)")
    ax.set_title("Token-level vs. document-level NLL")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Top-right: Top-1 and Top-5 accuracy (token-level vs doc-level)
    ax = axes[0, 1]
    ax.bar(x - w / 2, [r["tok_top1"] for r in metrics_rows], w, label="Top-1 (token)")
    ax.bar(x + w / 2, [r["tok_top5"] for r in metrics_rows], w, label="Top-5 (token)", alpha=0.75)
    ax.plot(x - w / 2, [r["doc_top1"] for r in metrics_rows], "ko", markersize=4, label="Doc mean")
    ax.plot(x + w / 2, [r["doc_top5"] for r in metrics_rows], "ko", markersize=4)
    ax.set_ylabel("Accuracy")
    ax.set_title("Top-1 and Top-5 accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Bottom-left: Brier score (token vs doc)
    ax = axes[1, 0]
    ax.bar(x - w / 2, [r["tok_brier"] for r in metrics_rows], w, label="Token-level")
    ax.bar(x + w / 2, [r["doc_brier"] for r in metrics_rows], w, label="Document-level")
    ax.set_ylabel("Multi-class Brier score")
    ax.set_title("Brier score (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Bottom-right: Per-document NLL vs passage length (char trigram vs word bigram)
    ax = axes[1, 1]
    c_len = [d["num_tokens"] for d in char_tri_per_doc]
    c_nll = [d["nll"] for d in char_tri_per_doc]
    w_len = [d["num_tokens"] for d in word_bi_per_doc]
    w_nll = [d["nll"] for d in word_bi_per_doc]
    ax.scatter(c_len, c_nll, s=12, alpha=0.45, label="Char trigram (n=722)")
    ax.scatter(w_len, w_nll, s=12, alpha=0.35, label="Word bigram (n=722)")
    ax.set_xscale("log")
    ax.set_xlabel("Passage length (predicted tokens, log scale)")
    ax.set_ylabel("Document NLL (nats/token)")
    ax.set_title("Short passages have higher variance and pull doc averages")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "doc_vs_token_metrics.png", dpi=150)
    plt.close(fig)


def plot_bpb_comparison(full_rows, subset_rows, subset_count, total_count):
    """Compare full-validation char BPB and zero-UNK subset char-vs-word BPB."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left: Full validation (char only; word rejected by lossless guard)
    ax = axes[0]
    char_full = [r for r in full_rows if r["tokenizer"] == "char"]
    c_labels = [r["model"].replace("char_", "").replace("_bayes", "") for r in char_full]
    c_vals = [r["tok_bpb"] for r in char_full]
    bars = ax.bar(c_labels, c_vals, color="#2b6cb0")
    for bar, val in zip(bars, c_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.3f}", ha="center", fontsize=8.5)
    ax.set_ylabel("Bits per Byte (BPB)")
    ax.set_title(f"Full validation ({total_count} passages): lossless char only\n(word models rejected: 3.51% <UNK>)")
    ax.set_ylim(0, max(c_vals) * 1.18)
    ax.grid(axis="y", alpha=0.3)

    # Right: Secondary zero-UNK subset (char vs word on identical raw bytes)
    ax = axes[1]
    s_labels = [r["model"].replace("_bayes", "").replace("_", "\n") for r in subset_rows]
    s_vals = [r["tok_bpb"] for r in subset_rows]
    colors = ["#2b6cb0" if r["tokenizer"] == "char" else "#dd6b20" for r in subset_rows]
    bars = ax.bar(s_labels, s_vals, color=colors)
    for bar, val in zip(bars, s_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.2f}", ha="center", fontsize=7.5)
    ax.set_ylabel("Bits per Byte (BPB)")
    ax.set_title(f"Zero-<UNK> subset ({subset_count}/{total_count} passages): char vs. word\n(selection-biased: shorter/easier passages)")
    ax.set_ylim(0, max(s_vals) * 1.18)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "bpb_comparison.png", dpi=150)
    plt.close(fig)


def plot_tf_vs_ar_horizon(tf_ar_results):
    """Plot true-token NLL and Top-1 accuracy across rollout horizon steps."""
    model_names = list(tf_ar_results.keys())
    fig, axes = plt.subplots(2, len(model_names), figsize=(3.9 * len(model_names), 6.8), sharex="col")
    mode_styles = {
        "tf": ("Teacher Forcing", "black", "-", 2.0),
        "greedy": ("AR Greedy", "#c53030", "--", 1.7),
        "top_p": ("AR Top-p (0.9)", "#2b6cb0", "-.", 1.6),
        "random": ("AR Random (T=1)", "#dd6b20", ":", 1.8),
    }

    for col, name in enumerate(model_names):
        res = tf_ar_results[name]
        steps = np.arange(1, res["horizon"] + 1)
        ax_nll = axes[0, col]
        ax_acc = axes[1, col]

        for mode, (label, color, ls, lw) in mode_styles.items():
            ps = res["modes"][mode]["per_step"]
            ax_nll.plot(steps, ps["true_nll"], label=label, color=color, linestyle=ls, linewidth=lw)
            ax_acc.plot(steps, ps["true_top1"], label=label, color=color, linestyle=ls, linewidth=lw)

        title = f"{name}\n(n={res['num_passages']}, m={res['prompt_len']})"
        ax_nll.set_title(title, fontsize=9.5)
        ax_nll.grid(alpha=0.3)
        ax_acc.set_xlabel("Horizon step t")
        ax_acc.grid(alpha=0.3)
        if col == 0:
            ax_nll.set_ylabel("True-token NLL (nats)")
            ax_acc.set_ylabel("True-token Top-1 acc")
            ax_nll.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "tf_vs_ar_horizon.png", dpi=150)
    plt.close(fig)


def plot_context_shift(tf_ar_results):
    """Plot unseen-context rate, TV/JSD shift vs. TF, and self-NLL vs. TF NLL."""
    model_names = list(tf_ar_results.keys())
    ar_modes = ["greedy", "top_p", "random"]
    mode_labels = {"greedy": "Greedy", "top_p": "Top-p", "random": "Random"}
    colors = {"greedy": "#c53030", "top_p": "#2b6cb0", "random": "#dd6b20"}

    x = np.arange(len(model_names))
    w = 0.25
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # Left: Unseen-context rate
    ax = axes[0]
    for i, mode in enumerate(ar_modes):
        vals = [tf_ar_results[m]["modes"][mode]["overall_unseen_rate"] for m in model_names]
        ax.bar(x + (i - 1) * w, vals, w, label=mode_labels[mode], color=colors[mode])
    tf_vals = [tf_ar_results[m]["modes"]["tf"]["overall_unseen_rate"] for m in model_names]
    ax.plot(x, tf_vals, "kD", markersize=5, label="TF baseline")
    ax.set_ylabel("Unseen-context rate")
    ax.set_title("Shift into unseen training contexts")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_bayes", "").replace("_", "\n") for m in model_names], fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Middle: Context distribution divergence (JSD in bits vs TF)
    ax = axes[1]
    for i, mode in enumerate(ar_modes):
        vals = [tf_ar_results[m]["modes"][mode]["jsd_bits_vs_tf"] for m in model_names]
        ax.bar(x + (i - 1) * w, vals, w, label=mode_labels[mode], color=colors[mode])
    ax.set_ylabel("JSD vs. TF contexts (bits)")
    ax.set_title("Visited context divergence from TF")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_bayes", "").replace("_", "\n") for m in model_names], fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Right: Self-NLL vs TF NLL (exposure-bias gap / greedy confidence trap)
    ax = axes[2]
    for i, mode in enumerate(ar_modes):
        vals = [tf_ar_results[m]["modes"][mode]["overall_self_nll"] for m in model_names]
        ax.bar(x + (i - 1) * w, vals, w, label=mode_labels[mode], color=colors[mode])
    tf_nll = [tf_ar_results[m]["modes"]["tf"]["overall_true_nll"] for m in model_names]
    ax.plot(x, tf_nll, "kD", markersize=5, label="TF true NLL")
    ax.set_ylabel("Mean NLL (nats/token)")
    ax.set_title("AR self-NLL vs. TF true-token NLL")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_bayes", "").replace("_", "\n") for m in model_names], fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "context_shift.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    text = load_text(DATA_PATH)
    splits = split_train_val_test(split_passages(text))
    train_raw = splits["train"]
    val_raw = splits["validation"]

    # Tokenize and build training-only vocabularies.
    char_train_tok = [tokenize_chars(p) for p in train_raw]
    char_val_tok = [tokenize_chars(p) for p in val_raw]
    char_vocab = Vocabulary.from_passages(char_train_tok)
    char_train_enc = [char_vocab.encode(p) for p in char_train_tok]
    char_val_enc = [char_vocab.encode(p) for p in char_val_tok]

    word_train_tok = [tokenize_words(p) for p in train_raw]
    word_val_tok = [tokenize_words(p) for p in val_raw]
    word_vocab = Vocabulary.from_passages(word_train_tok)
    word_train_enc = [word_vocab.encode(p) for p in word_train_tok]
    word_val_enc = [word_vocab.encode(p) for p in word_val_tok]

    # Fit models on training split only.
    char_models = {
        "char_unigram_bayes": NGramModel(1, len(char_vocab), "bayesian", CHAR_ALPHA).fit(char_train_enc),
        "char_bigram_bayes": NGramModel(2, len(char_vocab), "bayesian", CHAR_ALPHA).fit(char_train_enc),
        "char_trigram_bayes": NGramModel(3, len(char_vocab), "bayesian", CHAR_ALPHA).fit(char_train_enc),
    }

    train_x, train_y = extract_bigram_pairs(char_train_enc)
    char_counts = bigram_count_matrix(train_x, train_y, len(char_vocab))
    char_softmax = SoftmaxBigramModel(len(char_vocab))
    char_softmax.fit_gd(char_counts, lr=CHAR_GD_LR, num_steps=CHAR_GD_STEPS)
    char_models["char_softmax_bigram"] = char_softmax
    char_seen_contexts = set(int(c) for c in train_x)

    word_models = {
        "word_unigram_bayes": NGramModel(1, len(word_vocab), "bayesian", WORD_ALPHA).fit(word_train_enc),
        "word_bigram_bayes": NGramModel(2, len(word_vocab), "bayesian", WORD_ALPHA).fit(word_train_enc),
        "word_trigram_bayes": NGramModel(3, len(word_vocab), "bayesian", WORD_ALPHA).fit(word_train_enc),
    }

    # 1. Full validation evaluation (722 passages).
    full_rows = []
    full_results = {}
    for tok_name, models, enc, vocab in [
        ("char", char_models, char_val_enc, char_vocab),
        ("word", word_models, word_val_enc, word_vocab),
    ]:
        for name, model in models.items():
            res = evaluate_passages(
                model, enc, raw_passages=val_raw, vocab=vocab, top_k=TOP_K, include_eos=True
            )
            full_results[name] = res
            tl = res["token_level"]
            dl = res["doc_level"]
            full_rows.append({
                "model": name,
                "tokenizer": tok_name,
                "num_docs": res["num_docs"],
                "num_tokens": res["num_tokens"],
                "total_bytes": res["total_bytes"],
                "unk_tokens": res["unk_tokens"],
                "bpb_valid": res["bpb_valid"],
                "tok_nll": round(tl["nll"], 6),
                "tok_ce_bits": round(tl["cross_entropy"], 6),
                "tok_ppl": round(tl["perplexity"], 4),
                "tok_bpb": fmt_opt(tl["bpb"], 6),
                "tok_top1": round(tl["top1_acc"], 6),
                "tok_top5": round(tl["topk_acc"], 6),
                "tok_brier": round(tl["brier"], 6),
                "doc_nll": round(dl["nll"], 6),
                "doc_ce_bits": round(dl["cross_entropy"], 6),
                "doc_ppl_geom": round(dl["perplexity"], 4),
                "doc_ppl_arith": round(dl["perplexity_arith_mean"], 4),
                "doc_ppl_median": round(dl["perplexity_median"], 4),
                "doc_bpb": fmt_opt(dl["bpb"], 6),
                "doc_top1": round(dl["top1_acc"], 6),
                "doc_top5": round(dl["topk_acc"], 6),
                "doc_brier": round(dl["brier"], 6),
            })

    write_csv(OUT_DIR / "metrics_full_val.csv", full_rows)

    # Verify strict BPB guard rejects word models on full validation.
    bpb_guard_message = None
    try:
        evaluate_passages(
            word_models["word_bigram_bayes"],
            word_val_enc,
            raw_passages=val_raw,
            vocab=word_vocab,
            require_bpb=True,
        )
    except ValueError as exc:
        bpb_guard_message = str(exc)

    # 2. Secondary zero-UNK lossless subset (identical raw bytes for char and word).
    keep_idx = [i for i, p in enumerate(word_val_enc) if UNK_ID not in p]
    sub_raw = [val_raw[i] for i in keep_idx]
    sub_char_enc = [char_val_enc[i] for i in keep_idx]
    sub_word_enc = [word_val_enc[i] for i in keep_idx]

    subset_rows = []
    for tok_name, models, enc, vocab in [
        ("char", char_models, sub_char_enc, char_vocab),
        ("word", word_models, sub_word_enc, word_vocab),
    ]:
        for name, model in models.items():
            res = evaluate_passages(
                model,
                enc,
                raw_passages=sub_raw,
                vocab=vocab,
                top_k=TOP_K,
                include_eos=True,
                require_bpb=True,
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

    write_csv(OUT_DIR / "bpb_lossless_subset.csv", subset_rows)

    all_byte_lens = [len(p.encode("utf-8")) for p in val_raw]
    sub_byte_lens = [len(p.encode("utf-8")) for p in sub_raw]
    subset_stats = {
        "num_docs": len(sub_raw),
        "total_val_docs": len(val_raw),
        "doc_share": len(sub_raw) / len(val_raw),
        "total_bytes": sum(sub_byte_lens),
        "total_val_bytes": sum(all_byte_lens),
        "byte_share": sum(sub_byte_lens) / sum(all_byte_lens),
        "mean_bytes_subset": float(np.mean(sub_byte_lens)),
        "mean_bytes_all_val": float(np.mean(all_byte_lens)),
        "median_bytes_subset": float(np.median(sub_byte_lens)),
        "median_bytes_all_val": float(np.median(all_byte_lens)),
    }

    # 3. Teacher Forcing vs. Autoregressive rollouts & context shift.
    rollout_specs = [
        ("char_trigram_bayes", char_models["char_trigram_bayes"], char_val_enc, CHAR_PROMPT_LEN, CHAR_HORIZON, None),
        ("char_softmax_bigram", char_models["char_softmax_bigram"], char_val_enc, CHAR_PROMPT_LEN, CHAR_HORIZON, char_seen_contexts),
        ("word_bigram_bayes", word_models["word_bigram_bayes"], word_val_enc, WORD_PROMPT_LEN, WORD_HORIZON, None),
        ("word_trigram_bayes", word_models["word_trigram_bayes"], word_val_enc, WORD_PROMPT_LEN, WORD_HORIZON, None),
    ]

    tf_ar_results = {}
    tf_ar_summary_rows = []
    tf_ar_horizon_rows = []
    for name, model, enc, prompt_len, horizon, seen_ctx in rollout_specs:
        res = compare_tf_vs_ar(
            model,
            enc,
            prompt_len=prompt_len,
            horizon=horizon,
            modes=("greedy", "random", "top_p"),
            top_p=TOP_P,
            top_k=TOP_K,
            seed=SEED,
            seen_contexts=seen_ctx,
        )
        tf_ar_results[name] = res
        for mode, mres in res["modes"].items():
            tf_ar_summary_rows.append({
                "model": name,
                "mode": mode,
                "num_passages": res["num_passages"],
                "prompt_len": prompt_len,
                "horizon": horizon,
                "overall_true_nll": round(mres["overall_true_nll"], 6),
                "overall_self_nll": round(mres["overall_self_nll"], 6),
                "overall_true_top1": round(mres["overall_true_top1"], 6),
                "overall_true_top5": round(mres["overall_true_topk"], 6),
                "overall_true_brier": round(mres["overall_true_brier"], 6),
                "overall_exact_match": round(mres["overall_exact_match"], 6),
                "overall_unseen_rate": round(mres["overall_unseen_rate"], 6),
                "unique_contexts": mres["unique_contexts"],
                "context_entropy_bits": round(mres["context_entropy_bits"], 4),
                "tv_vs_tf": round(mres["tv_vs_tf"], 6),
                "jsd_bits_vs_tf": round(mres["jsd_bits_vs_tf"], 6),
            })
            ps = mres["per_step"]
            for step in range(horizon):
                tf_ar_horizon_rows.append({
                    "model": name,
                    "mode": mode,
                    "step": step + 1,
                    "true_nll": round(ps["true_nll"][step], 6),
                    "self_nll": round(ps["self_nll"][step], 6),
                    "true_top1": round(ps["true_top1"][step], 6),
                    "true_top5": round(ps["true_topk"][step], 6),
                    "true_brier": round(ps["true_brier"][step], 6),
                    "exact_match": round(ps["exact_match"][step], 6),
                    "unseen_rate": round(ps["unseen_rate"][step], 6),
                })

    write_csv(OUT_DIR / "tf_vs_ar_summary.csv", tf_ar_summary_rows)
    write_csv(OUT_DIR / "tf_vs_ar_horizon.csv", tf_ar_horizon_rows)

    # 4. Generate plots.
    plot_doc_vs_token(
        full_rows,
        full_results["char_trigram_bayes"]["per_doc"],
        full_results["word_bigram_bayes"]["per_doc"],
    )
    plot_bpb_comparison(full_rows, subset_rows, len(sub_raw), len(val_raw))
    plot_tf_vs_ar_horizon(tf_ar_results)
    plot_context_shift(tf_ar_results)

    summary = {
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
        "vocab_sizes": {"char": len(char_vocab), "word": len(word_vocab)},
        "bpb_guard_error": bpb_guard_message,
        "lossless_subset_stats": subset_stats,
        "full_validation": full_rows,
        "lossless_subset": subset_rows,
        "tf_vs_ar": tf_ar_summary_rows,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print concise summary.
    print(f"Section 5 finished in {summary['runtime_seconds']:.2f}s")
    print(f"BPB guard triggered on word model: {bpb_guard_message}")
    print(
        f"Zero-UNK subset: {subset_stats['num_docs']}/{subset_stats['total_val_docs']} docs "
        f"({subset_stats['byte_share']:.1%} of bytes), "
        f"mean bytes {subset_stats['mean_bytes_subset']:.1f} vs {subset_stats['mean_bytes_all_val']:.1f} all val"
    )
    print("\n--- Full Validation (722 passages) ---")
    for r in full_rows:
        print(
            f"{r['model']:20s} | tok_nll={r['tok_nll']:.4f} doc_nll={r['doc_nll']:.4f} "
            f"| tok_ppl={r['tok_ppl']:7.2f} doc_geom={r['doc_ppl_geom']:7.2f} doc_arith={r['doc_ppl_arith']:8.2f} "
            f"| bpb={str(r['tok_bpb']):>8s} | top1={r['tok_top1']:.3f} top5={r['tok_top5']:.3f} brier={r['tok_brier']:.4f}"
        )
    print("\n--- Zero-UNK Lossless Subset (181 passages) ---")
    for r in subset_rows:
        print(f"{r['model']:20s} | tok_bpb={r['tok_bpb']:.4f} doc_bpb={r['doc_bpb']:.4f} | tok_ppl={r['tok_ppl']:.2f}")
    print("\n--- TF vs. AR Context Shift ---")
    for r in tf_ar_summary_rows:
        print(
            f"{r['model']:20s} {r['mode']:6s} | true_nll={r['overall_true_nll']:.3f} self_nll={r['overall_self_nll']:.3f} "
            f"| top1={r['overall_true_top1']:.3f} unseen={r['overall_unseen_rate']:.3f} "
            f"| tv={r['tv_vs_tf']:.3f} jsd={r['jsd_bits_vs_tf']:.3f} ctx={r['unique_contexts']}"
        )


if __name__ == "__main__":
    main()
