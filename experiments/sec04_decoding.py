"""Section 4: Text generation, decoding strategies, brute-force counterexample, and EOS length bias."""

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.data import load_text, split_passages, split_train_val_test
from probabilistic_lm.decoding import (
    beam_search_decode,
    brute_force_decode,
    build_counterexample_model,
    distinct_ngram_ratio,
    greedy_decode,
    make_logit_fn,
    random_sample_decode,
    temperature_sample_decode,
    top_k_decode,
    top_p_decode,
)
from probabilistic_lm.softmax_bigram import log_softmax
from probabilistic_lm.tokenization import (
    BOS_ID,
    EOS_ID,
    UNK_ID,
    Vocabulary,
    tokenize_chars,
    tokenize_words,
)

DATA_PATH = Path("data/raw/tiny-shakespeare.txt")
OUT_DIR = Path("results/section4")

SEED = 42
NUM_TRIALS = 20
PROMPT = "ROMEO:\n"

CHAR_ORDER = 3
CHAR_ALPHA = 0.1
CHAR_GEN_LEN = 160

WORD_ORDER = 2
WORD_ALPHA = 0.001
WORD_GEN_LEN = 50

BEAM_WIDTHS = [2, 3, 5]
TEMPERATURES = [0.3, 0.5, 0.8, 1.2, 1.5]
CHAR_TOP_KS = [3, 5, 10, 20]
WORD_TOP_KS = [5, 10, 20, 50]
TOP_PS = [0.5, 0.8, 0.9, 0.95]


def write_csv(path, rows):
    """Write a list of dicts with consistent keys to CSV."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def ids_to_text(ids, vocab):
    """Join token strings for generated IDs."""
    return "".join(vocab.id_to_token[tid] for tid in ids)


def run_counterexample():
    """Verify Greedy < Beam(2) < Beam(3) == Brute-Force on the 3-token, 2-step model."""
    model, tokens = build_counterexample_model()
    bf_seq, bf_log_p, all_results = brute_force_decode(model, [], length=2)
    greedy_seq, greedy_log_p = greedy_decode(
        model, [], max_new_tokens=2, stop_on_eos=False, ban_bos=False, ban_unk=False
    )
    beam2_seq, beam2_log_p = beam_search_decode(
        model, [], max_new_tokens=2, beam_width=2, stop_on_eos=False, ban_bos=False, ban_unk=False
    )
    beam3_seq, beam3_log_p = beam_search_decode(
        model, [], max_new_tokens=2, beam_width=3, stop_on_eos=False, ban_bos=False, ban_unk=False
    )

    label = lambda seq: "".join(tokens[i] for i in seq)
    rows = []
    for seq, lp in all_results:
        seq_str = label(seq)
        found_by = []
        if seq == greedy_seq:
            found_by.append("Greedy")
        if seq == beam2_seq:
            found_by.append("Beam(2)")
        if seq == beam3_seq:
            found_by.append("Beam(3)")
        if seq == bf_seq:
            found_by.append("Brute-force")
        rows.append({
            "sequence": seq_str,
            "prob": round(math.exp(lp), 6),
            "log_prob": round(lp, 6),
            "found_by": ", ".join(found_by) if found_by else "-",
        })

    write_csv(OUT_DIR / "counterexample.csv", rows)

    summary = {
        "greedy": {"sequence": label(greedy_seq), "prob": math.exp(greedy_log_p), "log_prob": greedy_log_p},
        "beam_2": {"sequence": label(beam2_seq), "prob": math.exp(beam2_log_p), "log_prob": beam2_log_p},
        "beam_3": {"sequence": label(beam3_seq), "prob": math.exp(beam3_log_p), "log_prob": beam3_log_p},
        "brute_force": {"sequence": label(bf_seq), "prob": math.exp(bf_log_p), "log_prob": bf_log_p},
        "prob_sum": sum(math.exp(lp) for _, lp in all_results),
    }
    return rows, summary


def plot_counterexample(rows):
    """Plot all 9 enumerated sequences, highlighting Greedy, Beam(2), and Global Optimum."""
    seqs = [r["sequence"] for r in rows]
    probs = [r["prob"] for r in rows]
    colors = []
    for r in rows:
        if "Brute-force" in r["found_by"]:
            colors.append("#2ca02c")
        elif "Beam(2)" in r["found_by"]:
            colors.append("#ff7f0e")
        elif "Greedy" in r["found_by"]:
            colors.append("#1f77b4")
        else:
            colors.append("#c7c7c7")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(seqs, probs, color=colors, edgecolor="#333333", linewidth=0.6)
    for bar, r in zip(bars, rows):
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + 0.005, f"{y:.3f}", ha="center", va="bottom", fontsize=8.5)
        if r["sequence"] == "ca":
            note = "Global opt & Beam(3)"
        elif r["sequence"] == "ba":
            note = "Beam(2)"
        elif r["sequence"] == "aa":
            note = "Greedy"
        else:
            note = ""
        if note:
            ax.text(bar.get_x() + bar.get_width() / 2, y + 0.022, note, ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xlabel("2-token sequence")
    ax.set_ylabel("Exact sequence probability P(w1, w2)")
    ax.set_title("Brute-Force Enumeration: Greedy < Beam(2) < Global Optimum")
    ax.set_ylim(0, 0.29)
    ax.set_xlim(-0.7, len(seqs) - 0.3)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "counterexample.png", dpi=150)
    plt.close(fig)


def compute_real_baseline(model, val_passages, length):
    """Score the first `length` tokens of all validation passages with len >= length."""
    logit_fn = make_logit_fn(model)
    nlls = []
    d1s, d2s, d3s = [], [], []

    for passage in val_passages:
        if len(passage) < length:
            continue
        target = passage[:length]
        history = []
        total_log_p = 0.0
        for tid in target:
            raw_log_p = log_softmax(logit_fn(history))
            total_log_p += float(raw_log_p[tid])
            history.append(tid)
        nlls.append(-total_log_p / length)
        d1s.append(distinct_ngram_ratio(target, 1))
        d2s.append(distinct_ngram_ratio(target, 2))
        d3s.append(distinct_ngram_ratio(target, 3))

    return {
        "num_passages": len(nlls),
        "mean_nll": float(np.mean(nlls)),
        "std_nll": float(np.std(nlls)),
        "distinct_1": float(np.mean(d1s)),
        "distinct_2": float(np.mean(d2s)),
        "distinct_3": float(np.mean(d3s)),
    }


def evaluate_strategy(model_name, strategy_name, family, param_val, model, prompt_ids, vocab, length, run_fn, deterministic):
    """Run one decoding strategy once (deterministic) or NUM_TRIALS times (stochastic)."""
    seeds = [SEED] if deterministic else list(range(SEED, SEED + NUM_TRIALS))
    total_lps = []
    mean_nlls = []
    d1s, d2s, d3s = [], [], []
    first_sample = ""

    for idx, seed in enumerate(seeds):
        gen_ids, log_p = run_fn(seed)
        if len(gen_ids) != length:
            raise AssertionError(f"{strategy_name} generated {len(gen_ids)} != {length}")
        for special in (BOS_ID, EOS_ID, UNK_ID):
            if special in gen_ids:
                raise AssertionError(f"{strategy_name} emitted disallowed special token {special}")

        total_lps.append(log_p)
        mean_nlls.append(-log_p / length)
        d1s.append(distinct_ngram_ratio(gen_ids, 1))
        d2s.append(distinct_ngram_ratio(gen_ids, 2))
        d3s.append(distinct_ngram_ratio(gen_ids, 3))
        if idx == 0:
            first_sample = ids_to_text(gen_ids, vocab)

    metrics = {
        "model": model_name,
        "strategy": strategy_name,
        "family": family,
        "param": "" if param_val is None else param_val,
        "num_trials": len(seeds),
        "length": length,
        "mean_total_log_prob": float(np.mean(total_lps)),
        "std_total_log_prob": float(np.std(total_lps)),
        "mean_nll": float(np.mean(mean_nlls)),
        "std_nll": float(np.std(mean_nlls)),
        "distinct_1": float(np.mean(d1s)),
        "std_distinct_1": float(np.std(d1s)),
        "distinct_2": float(np.mean(d2s)),
        "std_distinct_2": float(np.std(d2s)),
        "distinct_3": float(np.mean(d3s)),
        "std_distinct_3": float(np.std(d3s)),
    }
    return metrics, first_sample


def run_model_comparison(model_name, model, prompt_ids, vocab, length, top_ks):
    """Run all 6 decoding families + sweeps at fixed output length."""
    fixed_kw = {"min_new_tokens": length, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
    specs = [
        ("greedy", "greedy", None, True, lambda _s: greedy_decode(model, prompt_ids, length, **fixed_kw)),
    ]
    for b in BEAM_WIDTHS:
        specs.append((
            f"beam_b{b}", "beam", b, True,
            lambda _s, bw=b: beam_search_decode(model, prompt_ids, length, beam_width=bw, **fixed_kw),
        ))
    specs.append((
        "random", "random", 1.0, False,
        lambda s: random_sample_decode(model, prompt_ids, length, seed=s, **fixed_kw),
    ))
    for temp in TEMPERATURES:
        specs.append((
            f"temp_{temp}", "temperature", temp, False,
            lambda s, t=temp: temperature_sample_decode(model, prompt_ids, length, temperature=t, seed=s, **fixed_kw),
        ))
    for k in top_ks:
        specs.append((
            f"top_k_{k}", "top_k", k, False,
            lambda s, kv=k: top_k_decode(model, prompt_ids, length, k=kv, seed=s, **fixed_kw),
        ))
    for p in TOP_PS:
        specs.append((
            f"top_p_{p}", "top_p", p, False,
            lambda s, pv=p: top_p_decode(model, prompt_ids, length, p=pv, seed=s, **fixed_kw),
        ))

    rows = []
    samples = {}
    for name, family, param, det, fn in specs:
        metrics, sample = evaluate_strategy(
            model_name, name, family, param, model, prompt_ids, vocab, length, fn, det
        )
        rows.append(metrics)
        samples[name] = sample
    return rows, samples


def run_eos_length_bias(model_name, model, prompt_ids, vocab, max_len):
    """Compare unconstrained stop_on_eos=True decoding (no min_new_tokens)."""
    open_kw = {"min_new_tokens": 0, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
    rows = []

    det_specs = [
        ("greedy", lambda: greedy_decode(model, prompt_ids, max_len, **open_kw)),
        ("beam_b5_unnorm", lambda: beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=0.0, **open_kw)),
        ("beam_b5_len_norm", lambda: beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=1.0, **open_kw)),
    ]
    for name, fn in det_specs:
        gen_ids, log_p = fn()
        hit_eos = len(gen_ids) > 0 and gen_ids[-1] == EOS_ID
        rows.append({
            "model": model_name,
            "strategy": name,
            "num_trials": 1,
            "mean_length": len(gen_ids),
            "eos_hit_rate": 1.0 if hit_eos else 0.0,
            "mean_total_log_prob": round(log_p, 4),
            "mean_nll": round(-log_p / len(gen_ids), 4) if gen_ids else 0.0,
            "sample_preview": ids_to_text(gen_ids, vocab).replace("\n", "\\n")[:100],
        })

    lengths, eos_hits, total_lps, nlls = [], [], [], []
    preview = ""
    for idx in range(NUM_TRIALS):
        gen_ids, log_p = random_sample_decode(model, prompt_ids, max_len, seed=SEED + idx, **open_kw)
        lengths.append(len(gen_ids))
        eos_hits.append(1.0 if (gen_ids and gen_ids[-1] == EOS_ID) else 0.0)
        total_lps.append(log_p)
        nlls.append(-log_p / len(gen_ids) if gen_ids else 0.0)
        if idx == 0:
            preview = ids_to_text(gen_ids, vocab).replace("\n", "\\n")[:100]
    rows.append({
        "model": model_name,
        "strategy": "random",
        "num_trials": NUM_TRIALS,
        "mean_length": round(float(np.mean(lengths)), 2),
        "eos_hit_rate": round(float(np.mean(eos_hits)), 2),
        "mean_total_log_prob": round(float(np.mean(total_lps)), 4),
        "mean_nll": round(float(np.mean(nlls)), 4),
        "sample_preview": preview,
    })
    return rows


def plot_prob_vs_diversity(all_rows, baselines):
    """Scatter Mean NLL per token vs. Distinct-3 for both models against real Shakespeare."""
    family_style = {
        "greedy": ("#1f77b4", "s", "Greedy"),
        "beam": ("#ff7f0e", "D", "Beam (B=2,3,5)"),
        "random": ("#7f7f7f", "o", "Random (T=1)"),
        "temperature": ("#d62728", "^", "Temperature"),
        "top_k": ("#9467bd", "v", "Top-k"),
        "top_p": ("#2ca02c", "P", "Top-p"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    panels = [
        ("char_trigram", f"Char Trigram (alpha={CHAR_ALPHA}, L={CHAR_GEN_LEN})"),
        ("word_bigram", f"Word Bigram (alpha={WORD_ALPHA}, L={WORD_GEN_LEN})"),
    ]

    for ax, (model_name, title) in zip(axes, panels):
        rows = [r for r in all_rows if r["model"] == model_name]
        for fam, (color, marker, label) in family_style.items():
            sub = [r for r in rows if r["family"] == fam]
            xs = [r["mean_nll"] for r in sub]
            ys = [r["distinct_3"] for r in sub]
            ax.scatter(xs, ys, c=color, marker=marker, s=55, label=label, zorder=3, edgecolors="white", linewidth=0.5)
            for r in sub:
                offset = (4, 3)
                if fam == "beam":
                    if model_name == "char_trigram":
                        tag = f"B={r['param']}" if r["param"] in (2, 5) else ""
                        offset = (5, 7) if r["param"] == 2 else (5, -10)
                    else:
                        tag = "B=2,3,5" if r["param"] == 2 else ""
                        offset = (6, -3)
                elif fam == "temperature":
                    tag = f"T={r['param']}"
                    offset = (4, -10) if r["param"] in (0.5, 0.8) else (4, 3)
                elif fam == "top_k":
                    tag = f"k={r['param']}"
                    offset = (4, -10) if model_name == "char_trigram" and r["param"] == 10 else (4, 3)
                elif fam == "top_p":
                    tag = f"p={r['param']}"
                    offset = (-26, 6) if r["param"] in (0.8, 0.9) else (4, -9)
                else:
                    tag = ""
                if tag:
                    ax.annotate(tag, (r["mean_nll"], r["distinct_3"]), xytext=offset, textcoords="offset points", fontsize=6.5, alpha=0.85)

        base = baselines[model_name]
        ax.scatter(
            [base["mean_nll"]], [base["distinct_3"]],
            c="black", marker="*", s=160, label=f"Real val (n={base['num_passages']})", zorder=4,
        )
        ax.set_xlabel("Mean NLL per token (nats; lower = higher probability)")
        ax.set_ylabel("Distinct-3 ratio (higher = more diverse)")
        ax.set_title(title)
        ax.grid(alpha=0.25)

    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "prob_vs_diversity.png", dpi=150)
    plt.close(fig)


def plot_parameter_sweeps(all_rows):
    """Plot how T, k, and p affect Mean NLL and Distinct-3 (mean +/- 1 std)."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    models = [("char_trigram", "Char Trigram"), ("word_bigram", "Word Bigram")]
    sweeps = [
        ("temperature", "Temperature T", [1.0]),
        ("top_k", "Top-k cutoff", []),
        ("top_p", "Top-p (nucleus) threshold", []),
    ]

    for row_idx, (model_name, model_label) in enumerate(models):
        model_rows = [r for r in all_rows if r["model"] == model_name]
        random_row = next(r for r in model_rows if r["strategy"] == "random")

        for col_idx, (fam, xlabel, _) in enumerate(sweeps):
            ax = axes[row_idx, col_idx]
            sub = [r for r in model_rows if r["family"] == fam]
            if fam == "temperature":
                sub = sub + [{**random_row, "param": 1.0}]
            sub.sort(key=lambda r: float(r["param"]))

            xs = np.array([float(r["param"]) for r in sub])
            nll = np.array([r["mean_nll"] for r in sub])
            nll_std = np.array([r["std_nll"] for r in sub])
            d3 = np.array([r["distinct_3"] for r in sub])
            d3_std = np.array([r["std_distinct_3"] for r in sub])

            ax.plot(xs, d3, marker="o", color="#2ca02c", label="Distinct-3")
            ax.fill_between(xs, d3 - d3_std, d3 + d3_std, color="#2ca02c", alpha=0.15)
            ax.set_ylabel("Distinct-3", color="#2ca02c", fontsize=9)
            ax.tick_params(axis="y", labelcolor="#2ca02c")
            ax.set_ylim(0, 1.05)
            ax.set_xlabel(xlabel)
            ax.set_title(f"{model_label}: {fam}")
            ax.grid(alpha=0.25)

            ax2 = ax.twinx()
            ax2.plot(xs, nll, marker="s", linestyle="--", color="#d62728", label="Mean NLL")
            ax2.fill_between(xs, nll - nll_std, nll + nll_std, color="#d62728", alpha=0.12)
            ax2.set_ylabel("Mean NLL (nats)", color="#d62728", fontsize=9)
            ax2.tick_params(axis="y", labelcolor="#d62728")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "parameter_sweeps.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    text = load_text(DATA_PATH)
    splits = split_train_val_test(split_passages(text))

    # Build vocabularies and fit Bayesian models on training split only.
    char_train = [tokenize_chars(p) for p in splits["train"]]
    char_val = [tokenize_chars(p) for p in splits["validation"]]
    char_vocab = Vocabulary.from_passages(char_train)
    char_model = NGramModel(CHAR_ORDER, len(char_vocab), estimator="bayesian", alpha=CHAR_ALPHA)
    char_model.fit([char_vocab.encode(p) for p in char_train])
    char_val_ids = [char_vocab.encode(p) for p in char_val]
    char_prompt_ids = char_vocab.encode(tokenize_chars(PROMPT))

    word_train = [tokenize_words(p) for p in splits["train"]]
    word_val = [tokenize_words(p) for p in splits["validation"]]
    word_vocab = Vocabulary.from_passages(word_train)
    word_model = NGramModel(WORD_ORDER, len(word_vocab), estimator="bayesian", alpha=WORD_ALPHA)
    word_model.fit([word_vocab.encode(p) for p in word_train])
    word_val_ids = [word_vocab.encode(p) for p in word_val]
    word_prompt_ids = word_vocab.encode(tokenize_words(PROMPT))

    assert UNK_ID not in char_prompt_ids and UNK_ID not in word_prompt_ids

    # 1. Brute-force optimality counterexample
    ce_rows, ce_summary = run_counterexample()
    plot_counterexample(ce_rows)
    print("=== Brute-force counterexample ===")
    for k in ("greedy", "beam_2", "beam_3", "brute_force"):
        item = ce_summary[k]
        print(f"  {k:12s}: {item['sequence']}  P={item['prob']:.3f}  logP={item['log_prob']:.4f}")

    # 2. Fixed-length 6-strategy comparison
    char_rows, char_samples = run_model_comparison(
        "char_trigram", char_model, char_prompt_ids, char_vocab, CHAR_GEN_LEN, CHAR_TOP_KS
    )
    word_rows, word_samples = run_model_comparison(
        "word_bigram", word_model, word_prompt_ids, word_vocab, WORD_GEN_LEN, WORD_TOP_KS
    )
    all_rows = char_rows + word_rows
    write_csv(OUT_DIR / "comparison.csv", all_rows)

    baselines = {
        "char_trigram": compute_real_baseline(char_model, char_val_ids, CHAR_GEN_LEN),
        "word_bigram": compute_real_baseline(word_model, word_val_ids, WORD_GEN_LEN),
    }

    samples_out = {
        "prompt": PROMPT,
        "seed": SEED,
        "char_trigram": char_samples,
        "word_bigram": word_samples,
    }
    (OUT_DIR / "samples.json").write_text(json.dumps(samples_out, indent=2), encoding="utf-8")

    plot_prob_vs_diversity(all_rows, baselines)
    plot_parameter_sweeps(all_rows)

    # 3. Unconstrained EOS & Beam length-bias diagnostic
    eos_rows = (
        run_eos_length_bias("char_trigram", char_model, char_prompt_ids, char_vocab, CHAR_GEN_LEN)
        + run_eos_length_bias("word_bigram", word_model, word_prompt_ids, word_vocab, WORD_GEN_LEN)
    )
    write_csv(OUT_DIR / "eos_length_bias.csv", eos_rows)

    summary = {
        "seed": SEED,
        "num_trials": NUM_TRIALS,
        "prompt": PROMPT,
        "char_model": {"order": CHAR_ORDER, "alpha": CHAR_ALPHA, "length": CHAR_GEN_LEN, "vocab_size": len(char_vocab)},
        "word_model": {"order": WORD_ORDER, "alpha": WORD_ALPHA, "length": WORD_GEN_LEN, "vocab_size": len(word_vocab)},
        "counterexample": ce_summary,
        "real_val_baselines": baselines,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Real Shakespeare validation baselines ===")
    for name, base in baselines.items():
        print(f"  {name:14s}: n={base['num_passages']}  mean_nll={base['mean_nll']:.4f}  d1={base['distinct_1']:.3f}  d3={base['distinct_3']:.3f}")

    print("\n=== Fixed-length comparison (key rows) ===")
    key_strats = {"greedy", "beam_b3", "beam_b5", "random", "temp_0.5", "temp_1.5", "top_k_5", "top_k_20", "top_p_0.8", "top_p_0.9"}
    for r in all_rows:
        if r["strategy"] in key_strats:
            print(f"  {r['model']:12s} {r['strategy']:10s} nll={r['mean_nll']:.4f} d1={r['distinct_1']:.3f} d2={r['distinct_2']:.3f} d3={r['distinct_3']:.3f}")

    print("\n=== Unconstrained EOS length bias ===")
    for r in eos_rows:
        print(f"  {r['model']:12s} {r['strategy']:17s} len={r['mean_length']:>6} eos={r['eos_hit_rate']:.2f} totLP={r['mean_total_log_prob']:>9} nll={r['mean_nll']:.4f}")


if __name__ == "__main__":
    main()
