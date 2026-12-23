"""Section 4: Text generation, decoding strategies, brute-force counterexample, and EOS length bias."""

import math
from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.decoding import (
    beam_search_decode, brute_force_decode, build_counterexample_model,
    distinct_ngram_ratio, greedy_decode, make_logit_fn,
    random_sample_decode, temperature_sample_decode, top_k_decode, top_p_decode,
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
EOS_CONTEXTS = ["\n\n", ":\n", "the "]


def ids_to_text(ids, vocab):
    return "".join(vocab.id_to_token[tid] for tid in ids)


def main():
    data = load_shakespeare()
    cv, wv = data["character"]["vocab"], data["word"]["vocab"]
    char_model = NGramModel(CHAR_ORDER, len(cv), "bayesian", CHAR_ALPHA).fit(data["character"]["train"])
    word_model = NGramModel(WORD_ORDER, len(wv), "bayesian", WORD_ALPHA).fit(data["word"]["train"])

    char_prompt = cv.encode(tokenize_chars(PROMPT))
    word_prompt = wv.encode(tokenize_words(PROMPT))
    assert UNK_ID not in char_prompt and UNK_ID not in word_prompt

    # 1. Brute-force counterexample: Greedy < Beam(2) < Beam(3) == Brute-force
    ce_model, ce_tokens = build_counterexample_model()
    ce_opts = {"stop_on_eos": False, "ban_bos": False, "ban_unk": False}
    bf_seq, bf_lp, all_ce = brute_force_decode(ce_model, [], length=2)
    ce_picks = [
        ("greedy", "Greedy", greedy_decode(ce_model, [], 2, **ce_opts)),
        ("beam_2", "Beam(2)", beam_search_decode(ce_model, [], 2, beam_width=2, **ce_opts)),
        ("beam_3", "Beam(3)", beam_search_decode(ce_model, [], 2, beam_width=3, **ce_opts)),
        ("brute_force", "Brute-force", (bf_seq, bf_lp)),
    ]

    ce_rows = []
    for seq, lp in all_ce:
        found = [label for _, label, (s, _) in ce_picks if s == seq]
        ce_rows.append({
            "sequence": "".join(ce_tokens[i] for i in seq),
            "prob": round(math.exp(lp), 6),
            "log_prob": round(lp, 6),
            "found_by": ", ".join(found) if found else "-",
        })
    save_csv(OUT_DIR / "counterexample.csv", ce_rows)

    ce_summary = {
        key: {"sequence": "".join(ce_tokens[i] for i in seq), "prob": math.exp(lp), "log_prob": lp}
        for key, _, (seq, lp) in ce_picks
    }
    ce_summary["prob_sum"] = sum(math.exp(lp) for _, lp in all_ce)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ce_colors = []
    for r in ce_rows:
        if "Brute-force" in r["found_by"]:
            ce_colors.append("#2ca02c")
        elif "Beam(2)" in r["found_by"]:
            ce_colors.append("#ff7f0e")
        elif "Greedy" in r["found_by"]:
            ce_colors.append("#1f77b4")
        else:
            ce_colors.append("#cccccc")
    bars = ax.bar([r["sequence"] for r in ce_rows], [r["prob"] for r in ce_rows], color=ce_colors, edgecolor="#333333")
    for bar, r in zip(bars, ce_rows):
        tag = f"{r['prob']:.4f}" if r["found_by"] == "-" else f"{r['prob']:.4f}\n{r['found_by']}"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, tag, ha="center", va="bottom", fontsize=7.5)
    ax.set(
        xlabel="2-token sequence", ylabel="Exact sequence probability",
        title="Brute-Force Enumeration: Greedy < Beam(2) < Global Optimum", ylim=(0, 0.30),
    )
    save_fig(fig, OUT_DIR / "counterexample.png")

    # 2. Six decoding strategies at fixed length L + real validation baselines
    trial_seeds = range(SEED, SEED + NUM_TRIALS)
    model_specs = [
        ("char_trigram", char_model, char_prompt, cv, data["character"]["val"], CHAR_GEN_LEN, CHAR_TOP_KS),
        ("word_bigram", word_model, word_prompt, wv, data["word"]["val"], WORD_GEN_LEN, WORD_TOP_KS),
    ]
    all_rows, samples, baselines = [], {}, {}

    for m_name, model, prompt_ids, vocab, val_passages, length, top_ks in model_specs:
        opts = {"min_new_tokens": length, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
        strategies = [("greedy", "greedy", "", [greedy_decode(model, prompt_ids, length, **opts)])]
        for b in BEAM_WIDTHS:
            strategies.append((f"beam_b{b}", "beam", b, [beam_search_decode(model, prompt_ids, length, beam_width=b, **opts)]))
        strategies.append(("random", "random", 1.0, [random_sample_decode(model, prompt_ids, length, seed=s, **opts) for s in trial_seeds]))
        for temp in TEMPERATURES:
            runs = [temperature_sample_decode(model, prompt_ids, length, temperature=temp, seed=s, **opts) for s in trial_seeds]
            strategies.append((f"temp_{temp}", "temperature", temp, runs))
        for k in top_ks:
            runs = [top_k_decode(model, prompt_ids, length, k=k, seed=s, **opts) for s in trial_seeds]
            strategies.append((f"top_k_{k}", "top_k", k, runs))
        for p in TOP_PS:
            runs = [top_p_decode(model, prompt_ids, length, p=p, seed=s, **opts) for s in trial_seeds]
            strategies.append((f"top_p_{p}", "top_p", p, runs))

        samples[m_name] = {}
        for strat_name, family, param, runs in strategies:
            lps = [lp for _, lp in runs]
            all_rows.append({
                "model": m_name, "strategy": strat_name, "family": family, "param": param,
                "num_trials": len(runs), "length": length,
                "mean_total_log_prob": float(np.mean(lps)),
                "mean_nll": float(np.mean([-lp / length for lp in lps])),
                "distinct_1": float(np.mean([distinct_ngram_ratio(g, 1) for g, _ in runs])),
                "distinct_2": float(np.mean([distinct_ngram_ratio(g, 2) for g, _ in runs])),
                "distinct_3": float(np.mean([distinct_ngram_ratio(g, 3) for g, _ in runs])),
            })
            samples[m_name][strat_name] = ids_to_text(runs[0][0], vocab)

        # Score the first `length` tokens of validation passages long enough for `length`.
        logit_fn = make_logit_fn(model)
        val_nlls, d1s, d2s, d3s = [], [], [], []
        for passage in val_passages:
            if len(passage) < length:
                continue
            target = passage[:length]
            history, total_lp = [], 0.0
            for tid in target:
                total_lp += float(log_softmax(logit_fn(history))[tid])
                history.append(tid)
            val_nlls.append(-total_lp / length)
            d1s.append(distinct_ngram_ratio(target, 1))
            d2s.append(distinct_ngram_ratio(target, 2))
            d3s.append(distinct_ngram_ratio(target, 3))
        baselines[m_name] = {
            "num_passages": len(val_nlls), "mean_nll": float(np.mean(val_nlls)), "std_nll": float(np.std(val_nlls)),
            "distinct_1": float(np.mean(d1s)), "distinct_2": float(np.mean(d2s)), "distinct_3": float(np.mean(d3s)),
        }

    save_csv(OUT_DIR / "comparison.csv", all_rows)
    save_json(OUT_DIR / "samples.json", {"prompt": PROMPT, "seed": SEED, **samples})

    styles = {
        "greedy": ("s", "tab:blue", "Greedy"), "beam": ("D", "tab:orange", "Beam"),
        "random": ("o", "tab:green", "Random"), "temperature": ("^", "tab:red", "Temperature"),
        "top_k": ("v", "tab:purple", "Top-k"), "top_p": ("P", "tab:brown", "Top-p"),
    }
    prefixes = {"temperature": "T=", "top_k": "k=", "top_p": "p="}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    panels = [("char_trigram", f"Char Trigram (L={CHAR_GEN_LEN})"), ("word_bigram", f"Word Bigram (L={WORD_GEN_LEN})")]
    for ax, (m_name, title) in zip(axes, panels):
        rows = [r for r in all_rows if r["model"] == m_name]
        for fam, (marker, color, label) in styles.items():
            sub = [r for r in rows if r["family"] == fam]
            ax.scatter([r["mean_nll"] for r in sub], [r["distinct_3"] for r in sub], marker=marker, color=color, s=55, alpha=0.85, label=label)
            if fam in prefixes:
                for r in sub:
                    ax.annotate(f"{prefixes[fam]}{r['param']}", (r["mean_nll"], r["distinct_3"]), xytext=(4, 2), textcoords="offset points", fontsize=7)
        base = baselines[m_name]
        ax.scatter([base["mean_nll"]], [base["distinct_3"]], c="black", marker="*", s=160, zorder=6, label="Real val")
        ax.set(xlabel="Mean NLL per token (nats)", ylabel="Distinct-3 ratio", ylim=(-0.02, 1.08), title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="lower right")
    save_fig(fig, OUT_DIR / "prob_vs_diversity.png")

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    sweeps = [("temperature", "Temperature", "Temperature T"), ("top_k", "Top-k", "Top-k"), ("top_p", "Top-p", "Top-p")]
    for r_idx, (m_name, model_label) in enumerate([("char_trigram", "Char Trigram"), ("word_bigram", "Word Bigram")]):
        m_rows = [r for r in all_rows if r["model"] == m_name]
        rand_row = next(r for r in m_rows if r["strategy"] == "random")
        for c_idx, (fam, fam_title, xlabel) in enumerate(sweeps):
            ax = axes[r_idx, c_idx]
            sub = [r for r in m_rows if r["family"] == fam]
            if fam == "temperature":
                sub.append({**rand_row, "param": 1.0})
            sub.sort(key=lambda r: float(r["param"]))
            xs = [float(r["param"]) for r in sub]
            ax.plot(xs, [r["distinct_3"] for r in sub], "o-", color="tab:green", label="Distinct-3")
            ax.set(xlabel=xlabel, ylim=(0, 1.05), title=f"{model_label}: {fam_title}")
            ax.set_ylabel("Distinct-3", color="tab:green")
            ax.grid(alpha=0.25)
            ax2 = ax.twinx()
            ax2.plot(xs, [r["mean_nll"] for r in sub], "s--", color="tab:red", label="Mean NLL")
            ax2.set_ylabel("Mean NLL (nats)", color="tab:red")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
    save_fig(fig, OUT_DIR / "parameter_sweeps.png")

    # 3. Unconstrained <EOS> length-bias check + context diagnostics
    eos_rows = []
    for m_name, model, prompt_ids, vocab, _, max_len, _ in model_specs:
        opts = {"min_new_tokens": 0, "stop_on_eos": True, "ban_bos": True, "ban_unk": True}
        cases = [
            ("greedy", [greedy_decode(model, prompt_ids, max_len, **opts)]),
            ("beam_b5_unnorm", [beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=0.0, **opts)]),
            ("beam_b5_len_norm", [beam_search_decode(model, prompt_ids, max_len, beam_width=5, length_penalty=1.0, **opts)]),
            ("random", [random_sample_decode(model, prompt_ids, max_len, seed=s, **opts) for s in trial_seeds]),
        ]
        for strat_name, runs in cases:
            lens = [len(g) for g, _ in runs]
            eos_hits = [float(bool(g) and g[-1] == EOS_ID) for g, _ in runs]
            lps = [lp for _, lp in runs]
            nlls = [-lp / len(g) if g else 0.0 for g, lp in runs]
            eos_rows.append({
                "model": m_name, "strategy": strat_name, "num_trials": len(runs),
                "mean_length": round(float(np.mean(lens)), 2),
                "eos_hit_rate": round(float(np.mean(eos_hits)), 2),
                "mean_total_log_prob": round(float(np.mean(lps)), 4),
                "mean_nll": round(float(np.mean(nlls)), 4),
                "sample_preview": ids_to_text(runs[0][0], vocab).replace("\n", "\\n")[:100],
            })
    save_csv(OUT_DIR / "eos_length_bias.csv", eos_rows)

    eos_diag = {
        "char_trigram": {ctx: float(char_model.prob(EOS_ID, cv.encode(tokenize_chars(ctx)))) for ctx in EOS_CONTEXTS},
        "word_bigram": {ctx: float(word_model.prob(EOS_ID, wv.encode(tokenize_words(ctx)))) for ctx in EOS_CONTEXTS},
    }

    # 4. Save summary and print key numbers
    save_json(OUT_DIR / "summary.json", {
        "seed": SEED, "num_trials": NUM_TRIALS, "prompt": PROMPT,
        "char_model": {"order": CHAR_ORDER, "alpha": CHAR_ALPHA, "length": CHAR_GEN_LEN, "vocab_size": len(cv)},
        "word_model": {"order": WORD_ORDER, "alpha": WORD_ALPHA, "length": WORD_GEN_LEN, "vocab_size": len(wv)},
        "counterexample": ce_summary, "real_val_baselines": baselines, "eos_diagnostics": eos_diag,
    })

    print(
        f"Counterexample: greedy={ce_summary['greedy']['prob']:.4f} < "
        f"beam_2={ce_summary['beam_2']['prob']:.4f} < brute_force={ce_summary['brute_force']['prob']:.4f}"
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
