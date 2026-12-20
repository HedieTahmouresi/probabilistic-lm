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

CHAR_ORDER, CHAR_ALPHA, CHAR_GEN_LEN = 3, 0.1, 160
WORD_ORDER, WORD_ALPHA, WORD_GEN_LEN = 2, 0.001, 50

BEAM_WIDTHS = [2, 3, 5]
TEMPERATURES = [0.3, 0.5, 0.8, 1.2, 1.5]
CHAR_TOP_KS = [3, 5, 10, 20]
WORD_TOP_KS = [5, 10, 20, 50]
TOP_PS = [0.5, 0.8, 0.9, 0.95]


def ids_to_text(ids, vocab):
    return "".join(vocab.id_to_token[tid] for tid in ids)


def run_counterexample():
    """Verify Greedy < Beam(2) < Beam(3) == Brute-Force on the 3-token, 2-step model."""
    model, tokens = build_counterexample_model()
    kw = {"stop_on_eos": False, "ban_bos": False, "ban_unk": False}
    bf_seq, bf_lp, all_res = brute_force_decode(model, [], length=2)
    picks = {
        "Greedy": greedy_decode(model, [], 2, **kw),
        "Beam(2)": beam_search_decode(model, [], 2, beam_width=2, **kw),
        "Beam(3)": beam_search_decode(model, [], 2, beam_width=3, **kw),
        "Brute-force": (bf_seq, bf_lp),
    }

    rows = []
    for seq, lp in all_res:
        found = [name for name, (s, _) in picks.items() if s == seq]
        rows.append({
            "sequence": "".join(tokens[i] for i in seq),
            "prob": round(math.exp(lp), 6),
            "log_prob": round(lp, 6),
            "found_by": ", ".join(found) if found else "-",
        })
    save_csv(OUT_DIR / "counterexample.csv", rows)

    summary = {
        k.lower().replace("(", "_").replace(")", "").replace("-", "_"): {
            "sequence": "".join(tokens[i] for i in seq), "prob": math.exp(lp), "log_prob": lp,
        }
        for k, (seq, lp) in picks.items()
    }
    summary["prob_sum"] = sum(math.exp(lp) for _, lp in all_res)
    return rows, summary


def compute_real_baseline(model, val_passages, length):
    """Score the first `length` tokens of validation passages long enough for `length`."""
    logit_fn = make_logit_fn(model)
    nlls, d1s, d2s, d3s = [], [], [], []
    for p in val_passages:
        if len(p) < length:
            continue
        target = p[:length]
        history, lp = [], 0.0
        for tid in target:
            lp += float(log_softmax(logit_fn(history))[tid])
            history.append(tid)
        nlls.append(-lp / length)
        d1s.append(distinct_ngram_ratio(target, 1))
        d2s.append(distinct_ngram_ratio(target, 2))
        d3s.append(distinct_ngram_ratio(target, 3))
    return {
        "num_passages": len(nlls), "mean_nll": float(np.mean(nlls)), "std_nll": float(np.std(nlls)),
        "distinct_1": float(np.mean(d1s)), "distinct_2": float(np.mean(d2s)), "distinct_3": float(np.mean(d3s)),
    }


def run_model_comparison(model_name, model, prompt_ids, vocab, length, top_ks):
    """Run all 6 decoding families at fixed output length."""
    kw = {"min_new_tokens": length, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
    specs = [("greedy", "greedy", "", True, lambda s: greedy_decode(model, prompt_ids, length, **kw))]
    for b in BEAM_WIDTHS:
        specs.append((f"beam_b{b}", "beam", b, True, lambda s, bw=b: beam_search_decode(model, prompt_ids, length, beam_width=bw, **kw)))
    specs.append(("random", "random", 1.0, False, lambda s: random_sample_decode(model, prompt_ids, length, seed=s, **kw)))
    for t in TEMPERATURES:
        specs.append((f"temp_{t}", "temperature", t, False, lambda s, tv=t: temperature_sample_decode(model, prompt_ids, length, temperature=tv, seed=s, **kw)))
    for k in top_ks:
        specs.append((f"top_k_{k}", "top_k", k, False, lambda s, kv=k: top_k_decode(model, prompt_ids, length, k=kv, seed=s, **kw)))
    for p in TOP_PS:
        specs.append((f"top_p_{p}", "top_p", p, False, lambda s, pv=p: top_p_decode(model, prompt_ids, length, p=pv, seed=s, **kw)))

    rows, samples = [], {}
    for name, family, param, det, fn in specs:
        seeds = [SEED] if det else range(SEED, SEED + NUM_TRIALS)
        lps, nlls, d1s, d2s, d3s = [], [], [], [], []
        for idx, s in enumerate(seeds):
            gen, lp = fn(s)
            lps.append(lp)
            nlls.append(-lp / length)
            d1s.append(distinct_ngram_ratio(gen, 1))
            d2s.append(distinct_ngram_ratio(gen, 2))
            d3s.append(distinct_ngram_ratio(gen, 3))
            if idx == 0:
                samples[name] = ids_to_text(gen, vocab)
        rows.append({
            "model": model_name, "strategy": name, "family": family, "param": param,
            "num_trials": len(seeds), "length": length,
            "mean_total_log_prob": float(np.mean(lps)), "std_total_log_prob": float(np.std(lps)),
            "mean_nll": float(np.mean(nlls)), "std_nll": float(np.std(nlls)),
            "distinct_1": float(np.mean(d1s)), "std_distinct_1": float(np.std(d1s)),
            "distinct_2": float(np.mean(d2s)), "std_distinct_2": float(np.std(d2s)),
            "distinct_3": float(np.mean(d3s)), "std_distinct_3": float(np.std(d3s)),
        })
    return rows, samples


def run_eos_length_bias(model_name, model, prompt_ids, vocab, max_len):
    """Compare unconstrained stop_on_eos=True decoding (min_new_tokens=0)."""
    kw = {"min_new_tokens": 0, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
    cases = [
        ("greedy", [SEED], lambda s: greedy_decode(model, prompt_ids, max_len, **kw)),
        ("beam_b5_unnorm", [SEED], lambda s: beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=0.0, **kw)),
        ("beam_b5_len_norm", [SEED], lambda s: beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=1.0, **kw)),
        ("random", range(SEED, SEED + NUM_TRIALS), lambda s: random_sample_decode(model, prompt_ids, max_len, seed=s, **kw)),
    ]
    rows = []
    for name, seeds, fn in cases:
        lens, eos_hits, lps, nlls, preview = [], [], [], [], ""
        for idx, s in enumerate(seeds):
            gen, lp = fn(s)
            lens.append(len(gen))
            eos_hits.append(float(bool(gen) and gen[-1] == EOS_ID))
            lps.append(lp)
            nlls.append(-lp / len(gen) if gen else 0.0)
            if idx == 0:
                preview = ids_to_text(gen, vocab).replace("\n", "\\n")[:100]
        rows.append({
            "model": model_name, "strategy": name, "num_trials": len(seeds),
            "mean_length": round(float(np.mean(lens)), 2), "eos_hit_rate": round(float(np.mean(eos_hits)), 2),
            "mean_total_log_prob": round(float(np.mean(lps)), 4), "mean_nll": round(float(np.mean(nlls)), 4),
            "sample_preview": preview,
        })
    return rows


def plot_results(ce_rows, all_rows, baselines):
    """Save counterexample, prob-vs-diversity, and parameter-sweep figures."""
    colors = ["#2ca02c" if "Brute-force" in r["found_by"] else "#ff7f0e" if "Beam(2)" in r["found_by"] else "#1f77b4" if "Greedy" in r["found_by"] else "#cccccc" for r in ce_rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar([r["sequence"] for r in ce_rows], [r["prob"] for r in ce_rows], color=colors, edgecolor="#333333")
    for bar, r in zip(bars, ce_rows):
        tag = f"{r['prob']:.3f}" + (f"\n{r['found_by']}" if r["found_by"] != "-" else "")
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, tag, ha="center", va="bottom", fontsize=7.5)
    ax.set(xlabel="2-token sequence", ylabel="Exact sequence probability", title="Brute-Force Enumeration: Greedy < Beam(2) < Global Optimum", ylim=(0, 0.30))
    save_fig(fig, OUT_DIR / "counterexample.png")

    styles = {"greedy": ("s", "Greedy"), "beam": ("D", "Beam"), "random": ("o", "Random"), "temperature": ("^", "Temperature"), "top_k": ("v", "Top-k"), "top_p": ("P", "Top-p")}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (m_name, title) in zip(axes, [("char_trigram", f"Char Trigram (L={CHAR_GEN_LEN})"), ("word_bigram", f"Word Bigram (L={WORD_GEN_LEN})")]):
        rows = [r for r in all_rows if r["model"] == m_name]
        for fam, (marker, label) in styles.items():
            sub = [r for r in rows if r["family"] == fam]
            ax.scatter([r["mean_nll"] for r in sub], [r["distinct_3"] for r in sub], marker=marker, s=55, label=label)
            for r in sub:
                if fam in ("temperature", "top_k", "top_p"):
                    ax.annotate(str(r["param"]), (r["mean_nll"], r["distinct_3"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
        base = baselines[m_name]
        ax.scatter([base["mean_nll"]], [base["distinct_3"]], c="black", marker="*", s=160, label="Real val")
        ax.set(xlabel="Mean NLL per token (nats)", ylabel="Distinct-3 ratio", title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="lower right")
    save_fig(fig, OUT_DIR / "prob_vs_diversity.png")

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    for r_idx, (m_name, label) in enumerate([("char_trigram", "Char Trigram"), ("word_bigram", "Word Bigram")]):
        m_rows = [r for r in all_rows if r["model"] == m_name]
        rand_row = next(r for r in m_rows if r["strategy"] == "random")
        for c_idx, (fam, xlabel) in enumerate([("temperature", "Temperature T"), ("top_k", "Top-k"), ("top_p", "Top-p")]):
            ax = axes[r_idx, c_idx]
            sub = [r for r in m_rows if r["family"] == fam] + ([{**rand_row, "param": 1.0}] if fam == "temperature" else [])
            sub.sort(key=lambda r: float(r["param"]))
            xs = [float(r["param"]) for r in sub]
            ax.plot(xs, [r["distinct_3"] for r in sub], "o-", color="tab:green", label="Distinct-3")
            ax.set(xlabel=xlabel, ylabel="Distinct-3", ylim=(0, 1.05), title=f"{label}: {fam}")
            ax.grid(alpha=0.25)
            ax2 = ax.twinx()
            ax2.plot(xs, [r["mean_nll"] for r in sub], "s--", color="tab:red", label="Mean NLL")
            ax2.set_ylabel("Mean NLL (nats)", color="tab:red")
    save_fig(fig, OUT_DIR / "parameter_sweeps.png")


def main():
    data = load_shakespeare()
    cv, wv = data["character"]["vocab"], data["word"]["vocab"]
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
    save_json(OUT_DIR / "samples.json", {"prompt": PROMPT, "seed": SEED, "char_trigram": c_samples, "word_bigram": w_samples})
    save_json(OUT_DIR / "summary.json", {
        "seed": SEED, "num_trials": NUM_TRIALS, "prompt": PROMPT,
        "char_model": {"order": CHAR_ORDER, "alpha": CHAR_ALPHA, "length": CHAR_GEN_LEN, "vocab_size": len(cv)},
        "word_model": {"order": WORD_ORDER, "alpha": WORD_ALPHA, "length": WORD_GEN_LEN, "vocab_size": len(wv)},
        "counterexample": ce_summary, "real_val_baselines": baselines,
    })

    plot_results(ce_rows, all_rows, baselines)
    print(f"Counterexample: greedy={ce_summary['greedy']['prob']:.3f} < beam_2={ce_summary['beam_2']['prob']:.3f} < brute_force={ce_summary['brute_force']['prob']:.3f}")
    print(f"Saved all Section 4 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
