"""Section 4: Text generation, decoding strategies, brute-force counterexample, and EOS length bias."""

import math
from pathlib import Path
import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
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
from probabilistic_lm.tokenization import EOS_ID, UNK_ID, tokenize_chars, tokenize_words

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
EOS_CONTEXTS = ["\n\n", ":\n", "the "]


def ids_to_text(ids, vocab):
    return "".join(vocab.id_to_token[tid] for tid in ids)


def run_counterexample():
    """Verify Greedy < Beam(2) < Beam(3) == Brute-Force on the 3-token, 2-step model."""
    model, tokens = build_counterexample_model()
    opts = {"stop_on_eos": False, "ban_bos": False, "ban_unk": False}
    bf_seq, bf_lp, all_results = brute_force_decode(model, [], length=2)

    picks = [
        ("greedy", "Greedy", greedy_decode(model, [], 2, **opts)),
        ("beam_2", "Beam(2)", beam_search_decode(model, [], 2, beam_width=2, **opts)),
        ("beam_3", "Beam(3)", beam_search_decode(model, [], 2, beam_width=3, **opts)),
        ("brute_force", "Brute-force", (bf_seq, bf_lp)),
    ]

    rows = []
    for seq, lp in all_results:
        found = [label for _, label, (s, _) in picks if s == seq]
        rows.append({
            "sequence": "".join(tokens[i] for i in seq),
            "prob": round(math.exp(lp), 6),
            "log_prob": round(lp, 6),
            "found_by": ", ".join(found) if found else "-",
        })
    save_csv(OUT_DIR / "counterexample.csv", rows)

    summary = {}
    for key, _, (seq, lp) in picks:
        summary[key] = {
            "sequence": "".join(tokens[i] for i in seq),
            "prob": math.exp(lp),
            "log_prob": lp,
        }
    summary["prob_sum"] = sum(math.exp(lp) for _, lp in all_results)
    return rows, summary


def compute_real_baseline(model, val_passages, length):
    """Score the first `length` tokens of validation passages long enough for `length`."""
    logit_fn = make_logit_fn(model)
    nlls, d1s, d2s, d3s = [], [], [], []

    for passage in val_passages:
        if len(passage) < length:
            continue
        target = passage[:length]
        history = []
        total_lp = 0.0
        for tid in target:
            total_lp += float(log_softmax(logit_fn(history))[tid])
            history.append(tid)
        nlls.append(-total_lp / length)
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


def _score_strategy(model_name, strategy_name, family, param, length, vocab, runs):
    """Summarize (generated_ids, log_prob) trials for one decoding setting."""
    lps, nlls, d1s, d2s, d3s = [], [], [], [], []
    for gen, lp in runs:
        lps.append(lp)
        nlls.append(-lp / length)
        d1s.append(distinct_ngram_ratio(gen, 1))
        d2s.append(distinct_ngram_ratio(gen, 2))
        d3s.append(distinct_ngram_ratio(gen, 3))

    row = {
        "model": model_name,
        "strategy": strategy_name,
        "family": family,
        "param": param,
        "num_trials": len(runs),
        "length": length,
        "mean_total_log_prob": float(np.mean(lps)),
        "mean_nll": float(np.mean(nlls)),
        "distinct_1": float(np.mean(d1s)),
        "distinct_2": float(np.mean(d2s)),
        "distinct_3": float(np.mean(d3s)),
    }
    first_sample = ids_to_text(runs[0][0], vocab)
    return row, first_sample


def run_model_comparison(model_name, model, prompt_ids, vocab, length, top_ks):
    """Run all 6 decoding families at fixed output length."""
    opts = {"min_new_tokens": length, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
    trial_seeds = range(SEED, SEED + NUM_TRIALS)

    strategies = [("greedy", "greedy", "", [greedy_decode(model, prompt_ids, length, **opts)])]
    for b in BEAM_WIDTHS:
        run = beam_search_decode(model, prompt_ids, length, beam_width=b, **opts)
        strategies.append((f"beam_b{b}", "beam", b, [run]))

    rand_runs = [random_sample_decode(model, prompt_ids, length, seed=s, **opts) for s in trial_seeds]
    strategies.append(("random", "random", 1.0, rand_runs))

    for temp in TEMPERATURES:
        runs = [temperature_sample_decode(model, prompt_ids, length, temperature=temp, seed=s, **opts) for s in trial_seeds]
        strategies.append((f"temp_{temp}", "temperature", temp, runs))

    for k in top_ks:
        runs = [top_k_decode(model, prompt_ids, length, k=k, seed=s, **opts) for s in trial_seeds]
        strategies.append((f"top_k_{k}", "top_k", k, runs))

    for p in TOP_PS:
        runs = [top_p_decode(model, prompt_ids, length, p=p, seed=s, **opts) for s in trial_seeds]
        strategies.append((f"top_p_{p}", "top_p", p, runs))

    rows = []
    samples = {}
    for name, family, param, runs in strategies:
        row, sample = _score_strategy(model_name, name, family, param, length, vocab, runs)
        rows.append(row)
        samples[name] = sample
    return rows, samples


def run_eos_length_bias(model_name, model, prompt_ids, vocab, max_len):
    """Compare unconstrained stop_on_eos=True decoding (min_new_tokens=0)."""
    opts = {"min_new_tokens": 0, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
    trial_seeds = range(SEED, SEED + NUM_TRIALS)

    cases = [
        ("greedy", [greedy_decode(model, prompt_ids, max_len, **opts)]),
        ("beam_b5_unnorm", [beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=0.0, **opts)]),
        ("beam_b5_len_norm", [beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=1.0, **opts)]),
        ("random", [random_sample_decode(model, prompt_ids, max_len, seed=s, **opts) for s in trial_seeds]),
    ]

    rows = []
    for name, runs in cases:
        lens = [len(gen) for gen, _ in runs]
        eos_hits = [float(bool(gen) and gen[-1] == EOS_ID) for gen, _ in runs]
        lps = [lp for _, lp in runs]
        nlls = [-lp / len(gen) if gen else 0.0 for gen, lp in runs]
        preview = ids_to_text(runs[0][0], vocab).replace("\n", "\\n")[:100]
        rows.append({
            "model": model_name,
            "strategy": name,
            "num_trials": len(runs),
            "mean_length": round(float(np.mean(lens)), 2),
            "eos_hit_rate": round(float(np.mean(eos_hits)), 2),
            "mean_total_log_prob": round(float(np.mean(lps)), 4),
            "mean_nll": round(float(np.mean(nlls)), 4),
            "sample_preview": preview,
        })
    return rows


def compute_eos_diagnostics(char_model, cv, word_model, wv):
    """Record P(<EOS> | context) for key contexts that explain unconstrained stopping."""
    diag = {"char_trigram": {}, "word_bigram": {}}
    for ctx in EOS_CONTEXTS:
        char_ids = cv.encode(tokenize_chars(ctx))
        word_ids = wv.encode(tokenize_words(ctx))
        diag["char_trigram"][ctx] = float(char_model.prob(EOS_ID, char_ids))
        diag["word_bigram"][ctx] = float(word_model.prob(EOS_ID, word_ids))
    return diag


def plot_counterexample(ce_rows):
    colors = []
    for r in ce_rows:
        if "Brute-force" in r["found_by"]:
            colors.append("#2ca02c")
        elif "Beam(2)" in r["found_by"]:
            colors.append("#ff7f0e")
        elif "Greedy" in r["found_by"]:
            colors.append("#1f77b4")
        else:
            colors.append("#cccccc")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar([r["sequence"] for r in ce_rows], [r["prob"] for r in ce_rows], color=colors, edgecolor="#333333")
    for bar, r in zip(bars, ce_rows):
        tag = f"{r['prob']:.4f}"
        if r["found_by"] != "-":
            tag += f"\n{r['found_by']}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, tag, ha="center", va="bottom", fontsize=7.5)
    ax.set_xlabel("2-token sequence")
    ax.set_ylabel("Exact sequence probability")
    ax.set_title("Brute-Force Enumeration: Greedy < Beam(2) < Global Optimum")
    ax.set_ylim(0, 0.30)
    save_fig(fig, OUT_DIR / "counterexample.png")


def plot_prob_vs_diversity(all_rows, baselines):
    styles = {
        "beam": ("D", "tab:orange", "Beam"),
        "random": ("o", "tab:green", "Random"),
        "temperature": ("^", "tab:red", "Temperature"),
        "top_k": ("v", "tab:purple", "Top-k"),
        "top_p": ("P", "tab:brown", "Top-p"),
    }
    prefixes = {"temperature": "T=", "top_k": "k=", "top_p": "p="}
    label_offsets = {
        "char_trigram": {
            "temp_0.3": (6, -3),
            "top_p_0.5": (-32, -3),
            "top_k_3": (6, -3),
            "temp_0.5": (6, -2),
            "top_k_5": (6, -3),
            "top_p_0.8": (-34, 3),
            "top_p_0.9": (-32, 6),
            "temp_0.8": (-10, -14),
            "top_k_10": (8, -7),
            "top_p_0.95": (-16, 8),
            "top_k_20": (-6, 9),
            "temp_1.2": (6, -3),
            "temp_1.5": (-34, -10),
        },
        "word_bigram": {
            "temp_0.3": (6, 2),
            "top_k_5": (6, -5),
            "top_k_10": (6, -4),
            "temp_0.5": (6, -2),
            "top_k_20": (6, -3),
            "top_p_0.5": (-34, 2),
            "top_k_50": (6, -7),
            "temp_0.8": (-26, -12),
            "top_p_0.8": (-6, 8),
            "top_p_0.9": (4, -13),
            "top_p_0.95": (-16, 8),
            "temp_1.2": (-16, -13),
            "temp_1.5": (-26, -13),
        },
    }
    panels = [
        ("char_trigram", f"Char Trigram (L={CHAR_GEN_LEN})"),
        ("word_bigram", f"Word Bigram (L={WORD_GEN_LEN})"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    for ax, (m_name, title) in zip(axes, panels):
        rows = [r for r in all_rows if r["model"] == m_name]

        # Hollow blue square keeps Greedy visible even when Beam lands on the same point.
        greedy_row = next(r for r in rows if r["family"] == "greedy")
        ax.scatter(
            [greedy_row["mean_nll"]], [greedy_row["distinct_3"]],
            marker="s", s=110, facecolors="none", edgecolors="tab:blue",
            linewidths=1.8, zorder=6, label="Greedy",
        )

        for fam, (marker, color, label) in styles.items():
            sub = [r for r in rows if r["family"] == fam]
            size = 45 if fam == "beam" else 55
            ax.scatter(
                [r["mean_nll"] for r in sub], [r["distinct_3"] for r in sub],
                marker=marker, color=color, s=size, label=label, zorder=5,
            )
            if fam in prefixes:
                for r in sub:
                    dx, dy = label_offsets[m_name].get(r["strategy"], (5, 3))
                    text = f"{prefixes[fam]}{r['param']}"
                    ax.annotate(text, (r["mean_nll"], r["distinct_3"]), xytext=(dx, dy), textcoords="offset points", fontsize=7)

        base = baselines[m_name]
        ax.scatter([base["mean_nll"]], [base["distinct_3"]], c="black", marker="*", s=160, zorder=7, label="Real val")
        ax.set_xlabel("Mean NLL per token (nats)")
        ax.set_ylabel("Distinct-3 ratio")
        ax.set_ylim(-0.02, 1.08)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="lower right")
    save_fig(fig, OUT_DIR / "prob_vs_diversity.png")


def plot_parameter_sweeps(all_rows):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    models = [("char_trigram", "Char Trigram"), ("word_bigram", "Word Bigram")]
    families = [
        ("temperature", "Temperature", "Temperature T"),
        ("top_k", "Top-k", "Top-k"),
        ("top_p", "Top-p", "Top-p"),
    ]

    for r_idx, (m_name, model_label) in enumerate(models):
        m_rows = [r for r in all_rows if r["model"] == m_name]
        rand_row = next(r for r in m_rows if r["strategy"] == "random")
        for c_idx, (fam, fam_title, xlabel) in enumerate(families):
            ax = axes[r_idx, c_idx]
            sub = [r for r in m_rows if r["family"] == fam]
            if fam == "temperature":
                t1_row = dict(rand_row)
                t1_row["param"] = 1.0
                sub.append(t1_row)
            sub.sort(key=lambda r: float(r["param"]))
            xs = [float(r["param"]) for r in sub]

            ax.plot(xs, [r["distinct_3"] for r in sub], "o-", color="tab:green", label="Distinct-3")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Distinct-3", color="tab:green")
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{model_label}: {fam_title}")
            ax.grid(alpha=0.25)

            ax2 = ax.twinx()
            ax2.plot(xs, [r["mean_nll"] for r in sub], "s--", color="tab:red", label="Mean NLL")
            ax2.set_ylabel("Mean NLL (nats)", color="tab:red")

            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
    save_fig(fig, OUT_DIR / "parameter_sweeps.png")


def main():
    data = load_shakespeare()
    cv = data["character"]["vocab"]
    wv = data["word"]["vocab"]

    char_model = NGramModel(CHAR_ORDER, len(cv), "bayesian", CHAR_ALPHA).fit(data["character"]["train"])
    word_model = NGramModel(WORD_ORDER, len(wv), "bayesian", WORD_ALPHA).fit(data["word"]["train"])

    char_prompt = cv.encode(tokenize_chars(PROMPT))
    word_prompt = wv.encode(tokenize_words(PROMPT))
    assert UNK_ID not in char_prompt and UNK_ID not in word_prompt

    ce_rows, ce_summary = run_counterexample()
    c_rows, c_samples = run_model_comparison("char_trigram", char_model, char_prompt, cv, CHAR_GEN_LEN, CHAR_TOP_KS)
    w_rows, w_samples = run_model_comparison("word_bigram", word_model, word_prompt, wv, WORD_GEN_LEN, WORD_TOP_KS)
    all_rows = c_rows + w_rows
    save_csv(OUT_DIR / "comparison.csv", all_rows)

    baselines = {
        "char_trigram": compute_real_baseline(char_model, data["character"]["val"], CHAR_GEN_LEN),
        "word_bigram": compute_real_baseline(word_model, data["word"]["val"], WORD_GEN_LEN),
    }
    eos_rows = (
        run_eos_length_bias("char_trigram", char_model, char_prompt, cv, CHAR_GEN_LEN)
        + run_eos_length_bias("word_bigram", word_model, word_prompt, wv, WORD_GEN_LEN)
    )
    save_csv(OUT_DIR / "eos_length_bias.csv", eos_rows)
    eos_diag = compute_eos_diagnostics(char_model, cv, word_model, wv)

    save_json(OUT_DIR / "samples.json", {
        "prompt": PROMPT,
        "seed": SEED,
        "char_trigram": c_samples,
        "word_bigram": w_samples,
    })
    save_json(OUT_DIR / "summary.json", {
        "seed": SEED,
        "num_trials": NUM_TRIALS,
        "prompt": PROMPT,
        "char_model": {"order": CHAR_ORDER, "alpha": CHAR_ALPHA, "length": CHAR_GEN_LEN, "vocab_size": len(cv)},
        "word_model": {"order": WORD_ORDER, "alpha": WORD_ALPHA, "length": WORD_GEN_LEN, "vocab_size": len(wv)},
        "counterexample": ce_summary,
        "real_val_baselines": baselines,
        "eos_diagnostics": eos_diag,
    })

    plot_counterexample(ce_rows)
    plot_prob_vs_diversity(all_rows, baselines)
    plot_parameter_sweeps(all_rows)

    print(
        f"Counterexample: greedy={ce_summary['greedy']['prob']:.4f} < "
        f"beam_2={ce_summary['beam_2']['prob']:.4f} < "
        f"brute_force={ce_summary['brute_force']['prob']:.4f}"
    )
    for m_name in ("char_trigram", "word_bigram"):
        sub = {r["strategy"]: r for r in all_rows if r["model"] == m_name}
        base = baselines[m_name]
        print(
            f"{m_name}: greedy NLL={sub['greedy']['mean_nll']:.4f} (d3={sub['greedy']['distinct_3']:.3f}) | "
            f"top_p_0.9 NLL={sub['top_p_0.9']['mean_nll']:.4f} (d3={sub['top_p_0.9']['distinct_3']:.3f}) | "
            f"real val NLL={base['mean_nll']:.4f} (d3={base['distinct_3']:.3f})"
        )
    print(f"EOS P(EOS | '\\n\\n'): char={eos_diag['char_trigram']['\n\n']:.4f}, word={eos_diag['word_bigram']['\n\n']:.4f}")
    print(f"Saved all Section 4 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
