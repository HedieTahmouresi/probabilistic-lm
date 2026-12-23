"""Section 8: Statistical validation on held-out test split."""

import math
from pathlib import Path
from statistics import NormalDist
import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.ensemble import WeightedNGramEnsemble, collect_component_probs, collect_top1_predictions, fit_weights_em
from probabilistic_lm.evaluation import evaluate_passages
from probabilistic_lm.validation import (
    block_se_and_vif, bonferroni_correction, collect_passage_nlls, lag_autocorrelation,
    mcnemar_test, paired_bootstrap_ci, paired_t_test, paired_test_power, required_blocks_for_power,
)

OUT_DIR = Path("results/section8")
SEED = 42
ALPHA = 0.05
NUM_BOOT = 10000
TOP_K = 5
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
PRACTICAL_THRESHOLD = 0.05  # nats/token (~5% relative perplexity change)
BLOCK_SIZES = [1, 10, 50, 200, 1000]
MAX_LAG = 20
POWER_EFFECTS = [0.01, 0.02, 0.05, 0.10]
SYNTH_TRIALS = 500
SYNTH_N = 1000
MARKOV_RHOS = [0.0, 0.3, 0.6, 0.8]

# Direction is always Delta = L_A - L_B (negative means Model A beats Model B).
PAIR_SPECS = [
    ("ensemble", "trigram"), ("ensemble", "bigram"), ("ensemble", "unigram"),
    ("trigram", "bigram"), ("trigram", "unigram"), ("bigram", "unigram"),
]
DEPENDENCE_SPECS = [
    ("char", "ensemble", "trigram", "Char: Ensemble - Trigram", "tab:blue", (-68, 8)),
    ("char", "trigram", "bigram", "Char: Trigram - Bigram", "tab:cyan", (8, 5)),
    ("word", "ensemble", "bigram", "Word: Ensemble - Bigram", "tab:orange", (-34, 10)),
]
MCNEMAR_PAIRS = [
    ("char", "ensemble", "trigram"), ("char", "trigram", "bigram"),
    ("word", "ensemble", "bigram"), ("word", "ensemble", "trigram"),
]


def simulate_markov_pairs(n, p11, p10, p01, rho, rng):
    probs = np.array([p11, p10, p01, 1.0 - (p11 + p10 + p01)], dtype=float)
    states = np.empty(n, dtype=np.int64)
    states[0] = rng.choice(4, p=probs)
    copy_mask = rng.random(n) < rho
    fresh = rng.choice(4, size=n, p=probs)
    for t in range(1, n):
        states[t] = states[t - 1] if copy_mask[t] else fresh[t]
    return (states == 0) | (states == 1), (states == 0) | (states == 2)


def main():
    data = load_shakespeare()
    test_raw = data["splits"]["test"]
    splits = {"char": data["character"], "word": data["word"]}
    alphas = {"char": CHAR_ALPHAS, "word": WORD_ALPHAS}
    n_family = 2 * len(PAIR_SPECS)
    bonf_alpha = ALPHA / n_family

    # 1. Fit frozen models on train + tune EM weights on validation, then evaluate held-out test.
    models = {}
    em_weights = {}
    test_nlls = {}
    summary_rows = []
    for tok in ("char", "word"):
        vocab = splits[tok]["vocab"]
        base = [NGramModel(o, len(vocab), "bayesian", alphas[tok][o]).fit(splits[tok]["train"]) for o in (1, 2, 3)]
        w_em, _ = fit_weights_em(collect_component_probs(base, splits[tok]["val"], include_eos=True))
        em_weights[tok] = w_em.tolist()
        tok_models = [("unigram", base[0]), ("bigram", base[1]), ("trigram", base[2]), ("ensemble", WeightedNGramEnsemble(base, w_em))]
        for name, model in tok_models:
            models[(tok, name)] = model
            test_nlls[(tok, name)] = collect_passage_nlls(model, splits[tok]["test"], include_eos=True)
            ev = evaluate_passages(model, splits[tok]["test"], raw_passages=test_raw, vocab=vocab, top_k=TOP_K, include_eos=True)
            tm = ev["token_level"]
            summary_rows.append({
                "tokenizer": tok, "model": name, "num_docs": ev["num_docs"], "num_tokens": ev["num_tokens"],
                "unk_rate": round(ev["unk_tokens"] / (ev["num_tokens"] - ev["num_docs"]), 6),
                "tok_nll": round(tm["nll"], 6), "doc_nll": round(ev["doc_level"]["nll"], 6),
                "tok_ppl": round(tm["perplexity"], 4), "tok_bpb": round(tm["bpb"], 6) if tm["bpb"] is not None else None,
                "tok_top1": round(tm["top1_acc"], 6), "tok_top5": round(tm["topk_acc"], 6), "tok_brier": round(tm["brier"], 6),
            })
    save_csv(OUT_DIR / "test_summary.csv", summary_rows)

    # 2. Pairwise comparisons: shared-seed Paired Bootstrap CI, Paired t-test, and Bonferroni (K=12).
    pair_rows = []
    n_blocks = len(test_nlls[("char", "unigram")])
    pair_idx = 0
    for tok in ("char", "word"):
        lengths = np.array([len(a) for a in test_nlls[(tok, "unigram")]], dtype=float)
        doc_means = {m: np.array([float(np.mean(a)) for a in test_nlls[(tok, m)]]) for m in ("unigram", "bigram", "trigram", "ensemble")}
        for m_a, m_b in PAIR_SPECS:
            pair_seed = SEED + pair_idx
            pair_idx += 1
            tt = paired_t_test(doc_means[m_a], doc_means[m_b], ALPHA)
            bt = paired_bootstrap_ci(doc_means[m_a], doc_means[m_b], NUM_BOOT, ALPHA, lengths, np.random.default_rng(pair_seed))
            bb = paired_bootstrap_ci(doc_means[m_a], doc_means[m_b], NUM_BOOT, bonf_alpha, lengths, np.random.default_rng(pair_seed))
            pair_rows.append({
                "tokenizer": tok, "model_a": m_a, "model_b": m_b, "num_blocks": len(lengths),
                "tok_diff": round(bt["diff"], 6), "rel_ppl_change": round(math.exp(bt["diff"]) - 1.0, 6),
                "boot_tok_se": round(bt["se"], 6), "boot_tok_ci95_lo": round(bt["ci_low"], 6),
                "boot_tok_ci95_hi": round(bt["ci_high"], 6), "boot_tok_bonf_lo": round(bb["ci_low"], 6),
                "boot_tok_bonf_hi": round(bb["ci_high"], 6), "doc_diff": round(tt["mean_diff"], 6),
                "doc_sd_diff": round(tt["sd_diff"], 6), "t_stat": round(tt["t_stat"], 4), "p_value": tt["p_value"],
                "cohen_d": round(tt["cohen_d"], 4), "practically_important": abs(bt["diff"]) >= PRACTICAL_THRESHOLD,
            })
    bonf = bonferroni_correction([r["p_value"] for r in pair_rows], ALPHA)
    for row, p_adj, rej in zip(pair_rows, bonf["p_adjusted"], bonf["reject"]):
        row["p_bonf"] = p_adj
        row["sig_bonf"] = rej
    pair_lookup = {(r["tokenizer"], r["model_a"], r["model_b"]): r for r in pair_rows}
    save_csv(OUT_DIR / "pairwise_comparisons.csv", pair_rows)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    for ax, tok, title in zip(axes, ("char", "word"), ("Character", "Word")):
        sub = [r for r in pair_rows if r["tokenizer"] == tok]
        y = np.arange(len(sub))
        diffs = np.array([r["tok_diff"] for r in sub])
        err95 = [diffs - [r["boot_tok_ci95_lo"] for r in sub], [r["boot_tok_ci95_hi"] for r in sub] - diffs]
        err_b = [diffs - [r["boot_tok_bonf_lo"] for r in sub], [r["boot_tok_bonf_hi"] for r in sub] - diffs]
        ax.axvspan(-PRACTICAL_THRESHOLD, PRACTICAL_THRESHOLD, color="tab:red", alpha=0.08, label=f"Practical band (±{PRACTICAL_THRESHOLD} nats)")
        ax.axvline(-PRACTICAL_THRESHOLD, color="tab:red", ls=":", lw=1.0)
        ax.axvline(PRACTICAL_THRESHOLD, color="tab:red", ls=":", lw=1.0)
        ax.errorbar(diffs, y, xerr=err_b, fmt="none", ecolor="tab:gray", elinewidth=1.4, capsize=3, label=f"Bonferroni CI (K={n_family})")
        ax.errorbar(diffs, y, xerr=err95, fmt="o", color="tab:blue", ecolor="tab:blue", elinewidth=2.4, ms=3.5, label=f"{int((1 - ALPHA) * 100)}% Paired Bootstrap CI")
        ax.axvline(0.0, color="black", ls="--", lw=1.0, label=r"Null ($\Delta = 0$)")
        ax.set(yticks=y, title=f"{title} Held-Out Test (B = {n_blocks})", xlabel=r"Corpus NLL difference $\Delta = L_A - L_B$ (nats/token, negative = A better)")
        ax.set_yticklabels([f"{r['model_a']} - {r['model_b']}" for r in sub], fontsize=8.5)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        if tok == "char":
            ins = ax.inset_axes([0.50, 0.06, 0.45, 0.22])
            ins.axvspan(-PRACTICAL_THRESHOLD, PRACTICAL_THRESHOLD, color="tab:red", alpha=0.08)
            ins.axvline(-PRACTICAL_THRESHOLD, color="tab:red", ls=":", lw=1.0)
            ins.axvline(0.0, color="black", ls="--", lw=1.0)
            ins.errorbar([diffs[0]], [0], xerr=[[err_b[0][0]], [err_b[1][0]]], fmt="none", ecolor="tab:gray", elinewidth=1.4, capsize=3)
            ins.errorbar([diffs[0]], [0], xerr=[[err95[0][0]], [err95[1][0]]], fmt="o", color="tab:blue", ecolor="tab:blue", elinewidth=2.4, ms=3.5)
            ins.set(xlim=(-0.06, 0.01), ylim=(-0.6, 0.6), yticks=[], xticks=[-0.05, -0.025, 0.0])
            ins.tick_params(labelsize=7.5)
            ins.set_title("Zoom: ensemble - trigram", fontsize=7.8, pad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8.5, frameon=True)
    save_fig(fig, OUT_DIR / "paired_bootstrap.png", rect=(0.0, 0.0, 1.0, 0.91))

    # 3. Token dependence: lag autocorrelation, fixed-block VIF, and Step-2 passage VIF.
    acf_rows = []
    dep_rows = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    for tok, m_a, m_b, label, color, offset in DEPENDENCE_SPECS:
        pass_diffs = [a - b for a, b in zip(test_nlls[(tok, m_a)], test_nlls[(tok, m_b)])]
        tok_diffs = np.concatenate(pass_diffs)
        rhos = lag_autocorrelation(tok_diffs, MAX_LAG)
        for lag, rho in enumerate(rhos, start=1):
            acf_rows.append({"pair": label, "lag": lag, "autocorr": round(rho, 6)})
        ax1.plot(range(1, MAX_LAG + 1), rhos, marker="o", ms=3.5, color=color, label=label)
        se_rows = block_se_and_vif(tok_diffs, BLOCK_SIZES)
        for sr in se_rows:
            dep_rows.append({"pair": label, "unit": "fixed_block", "block_size": sr["block_size"], "num_blocks": sr["num_blocks"],
                             "se": round(sr["se"], 6), "vif": round(sr["vif"], 4), "n_eff": round(sr["n_eff"], 1)})
        ax2.plot([sr["block_size"] for sr in se_rows], [sr["vif"] for sr in se_rows], marker="s", ms=5.5, color=color, zorder=4, label=label)
        se_pass = pair_lookup[(tok, m_a, m_b)]["boot_tok_se"]
        vif_pass = (se_pass / se_rows[0]["se"]) ** 2
        mean_m = round(float(np.mean([len(a) for a in pass_diffs])), 2)
        dep_rows.append({"pair": label, "unit": "passage", "block_size": mean_m, "num_blocks": len(pass_diffs),
                         "se": round(se_pass, 6), "vif": round(vif_pass, 4), "n_eff": round(len(tok_diffs) / vif_pass, 1)})
        ax2.scatter([mean_m], [vif_pass], marker="D", s=65, color=color, edgecolor="black", linewidths=0.9, zorder=6)
        tag = f"Passage ({vif_pass:.2f})" if label == "Char: Ensemble - Trigram" else f"{vif_pass:.2f}"
        ax2.annotate(tag, (mean_m, vif_pass), xytext=offset, textcoords="offset points", fontsize=8)
    save_csv(OUT_DIR / "autocorrelation.csv", acf_rows)
    save_csv(OUT_DIR / "token_dependence.csv", dep_rows)
    ax1.axhline(0.0, color="black", ls="--", lw=1.0)
    ax1.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    ax1.set(xlabel="Lag k (tokens)", ylabel=r"Autocorrelation $\hat{\rho}_k$ of $\delta_t$", title="Loss-Difference Autocorrelation Across Lags")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)
    ax2.scatter([], [], marker="D", s=55, color="white", edgecolor="black", linewidths=0.9, label="Passage blocks (mean length)")
    ax2.axhline(1.0, color="black", ls="--", lw=1.0, label="i.i.d. baseline (VIF = 1)")
    ax2.set(xscale="log", xlabel="Block size M (tokens, log scale)", ylabel=r"Variance Inflation Factor $(\mathrm{SE}_M / \mathrm{SE}_1)^2$", title="Block-Size SE Inflation vs. Naive Token SE")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=7.8, loc="upper left")
    save_fig(fig, OUT_DIR / "token_dependence.png")

    # 4. Statistical power curves and required block counts (alpha=0.05 vs. Bonferroni alpha/12).
    power_specs = [
        ("char_ens_vs_tri", pair_lookup[("char", "ensemble", "trigram")]["doc_sd_diff"], "Char: Ensemble vs. Trigram"),
        ("word_ens_vs_bi", pair_lookup[("word", "ensemble", "bigram")]["doc_sd_diff"], "Word: Ensemble vs. Bigram"),
    ]
    req_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9))
    n_grid = np.linspace(10, 1000, 200)
    palette = ["tab:blue", "tab:green", "tab:orange", "tab:red"]
    for ax, (sc, sd, title) in zip(axes, power_specs):
        for delta, color in zip(POWER_EFFECTS, palette):
            req_rows.append({
                "scenario": sc, "sd_diff": round(sd, 6), "effect_nats": delta, "cohen_d": round(delta / sd, 4),
                "req_blocks_unadj": required_blocks_for_power(delta, sd, 0.80, ALPHA),
                "req_blocks_bonf": required_blocks_for_power(delta, sd, 0.80, bonf_alpha),
                "power_at_test_unadj": round(paired_test_power(delta, sd, n_blocks, ALPHA), 4),
                "power_at_test_bonf": round(paired_test_power(delta, sd, n_blocks, bonf_alpha), 4),
            })
            ax.plot(n_grid, [paired_test_power(delta, sd, n, ALPHA) for n in n_grid], color=color, lw=1.8, label=rf"$\delta = {delta}$ nats")
            ax.plot(n_grid, [paired_test_power(delta, sd, n, bonf_alpha) for n in n_grid], color=color, lw=1.3, ls="--", alpha=0.8)
        ax.axhline(0.80, color="gray", ls=":", lw=1.1, label="80% target power")
        ax.axvline(n_blocks, color="black", ls="-.", lw=1.0, alpha=0.65, label=f"Test set (B = {n_blocks})")
        ax.plot([], [], "k-", lw=1.6, label=rf"$\alpha = {ALPHA}$ (solid)")
        ax.plot([], [], "k--", lw=1.3, label=rf"Bonferroni $\alpha/{n_family}$ (dashed)")
        ax.set(xlim=(0, 1020), ylim=(-0.02, 1.05), xlabel="Number of paired blocks B", ylabel="Statistical power", title=f"{title} (sd = {sd:.3f})")
        ax.grid(alpha=0.25)
    save_csv(OUT_DIR / "required_blocks.csv", req_rows)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8.3, frameon=True)
    save_fig(fig, OUT_DIR / "power_curves.png", rect=(0.0, 0.0, 1.0, 0.87))

    # 5. McNemar's test: synthetic Markov H0 / indep H1, plus real test (1/passage vs. naive all-token).
    synth_regimes = [("markov_h0", 0.15, 0.15, r) for r in MARKOV_RHOS] + [("indep_h1", 0.18, 0.12, 0.0)]
    rng_mc = np.random.default_rng(SEED + 3)
    synth_rows = []
    for regime, p10, p01, rho in synth_regimes:
        chi2s = []
        rej_c = 0
        rej_e = 0
        for _ in range(SYNTH_TRIALS):
            a_sim, b_sim = simulate_markov_pairs(SYNTH_N, 0.35, p10, p01, rho, rng_mc)
            res = mcnemar_test(a_sim, b_sim, continuity=True)
            chi2s.append(res["chi2"])
            rej_c += int(res["p_chi2"] < ALPHA)
            rej_e += int(res["p_exact"] < ALPHA)
        synth_rows.append({"regime": regime, "n_units": SYNTH_N, "p10": p10, "p01": p01, "rho": rho, "trials": SYNTH_TRIALS,
                           "mean_chi2": round(float(np.mean(chi2s)), 3), "reject_rate_chi2": round(rej_c / SYNTH_TRIALS, 4),
                           "reject_rate_exact": round(rej_e / SYNTH_TRIALS, 4)})
    save_csv(OUT_DIR / "mcnemar_synthetic.csv", synth_rows)

    rng_pos = np.random.default_rng(SEED + 4)
    indep_hits = {}
    all_hits = {}
    for tok in ("char", "word"):
        te = [p for p in splits[tok]["test"] if p]
        lengths = [len(p) + 1 for p in te]
        positions = [int(rng_pos.integers(0, ln)) for ln in lengths]
        split_idx = np.cumsum(lengths)[:-1]
        for name, off in (("bigram", 1), ("trigram", 2), ("ensemble", 3)):
            _, hits = collect_top1_predictions(models[(tok, name)], te, include_eos=True, seed=SEED + off)
            all_hits[(tok, name)] = hits.astype(bool)
            indep_hits[(tok, name)] = np.array([bool(h[pos]) for h, pos in zip(np.split(hits, split_idx), positions)], dtype=bool)
    real_rows = []
    for tok, m_a, m_b in MCNEMAR_PAIRS:
        ri = mcnemar_test(indep_hits[(tok, m_a)], indep_hits[(tok, m_b)], continuity=True)
        ra = mcnemar_test(all_hits[(tok, m_a)], all_hits[(tok, m_b)], continuity=True)
        n_ind = len(indep_hits[(tok, m_a)])
        n_all = len(all_hits[(tok, m_a)])
        real_rows.append({
            "tokenizer": tok, "model_a": m_a, "model_b": m_b, "indep_n": n_ind,
            "indep_n10": ri["n10"], "indep_n01": ri["n01"], "indep_chi2": round(ri["chi2"], 4),
            "indep_p_chi2": ri["p_chi2"], "indep_p_exact": ri["p_exact"], "naive_n": n_all,
            "n_ratio": round(n_all / n_ind, 2), "naive_n10": ra["n10"], "naive_n01": ra["n01"],
            "naive_chi2": round(ra["chi2"], 4), "naive_p_chi2": ra["p_chi2"],
        })
    save_csv(OUT_DIR / "mcnemar_real.csv", real_rows)

    z_crit = NormalDist().inv_cdf(1.0 - ALPHA / 2.0)
    chi2_crit = z_crit ** 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    h0 = [r for r in synth_rows if r["regime"] == "markov_h0"]
    rhos = [r["rho"] for r in h0]
    ax1.plot(rhos, [r["reject_rate_chi2"] for r in h0], "o-", color="tab:red", lw=2.0, label=r"Naive McNemar ($\chi^2$)")
    ax1.plot(rhos, [math.erfc(z_crit / math.sqrt(2.0 * (1.0 + r) / (1.0 - r))) for r in rhos], "k:", lw=1.5, label=r"Theory: $(1+\rho)/(1-\rho)$ inflation")
    ax1.axhline(ALPHA, color="tab:blue", ls="--", lw=1.2, label=rf"Nominal $\alpha = {ALPHA}$")
    ax1.set(xlabel=r"Markov persistence $\rho$ (under true $H_0: p_{10}=p_{01}=0.15$)", ylabel="False-positive rejection rate", ylim=(0.0, 0.62), title=f"McNemar Type-I Error Under Token Dependence (n={SYNTH_N})")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)
    x = np.arange(len(real_rows))
    w = 0.34
    ax2.bar(x - w / 2, [max(r["indep_chi2"], 0.25) for r in real_rows], w, color="tab:green", label=rf"Valid: 1 tok/passage McNemar $\chi^2$ (n={n_blocks})")
    ax2.bar(x + w / 2, [max(r["naive_chi2"], 0.25) for r in real_rows], w, color="tab:red", alpha=0.85, label=r"Invalid: All-token McNemar $\chi^2$")
    ax2.axhline(chi2_crit, color="black", ls="--", lw=1.0, label=rf"$\chi^2_{{1,{1 - ALPHA:.2f}}} = {chi2_crit:.2f}$")
    ax2.set(yscale="log", ylim=(0.2, 2e4), xticks=x, ylabel=r"McNemar $\chi^2$ statistic (log scale)", title="Real Test Set: Independent vs. Naive All-Token McNemar")
    ax2.set_xticklabels([f"{r['tokenizer'].title()}\n{r['model_a']} vs {r['model_b']}" for r in real_rows], fontsize=8.2)
    ax2.grid(axis="y", alpha=0.25, which="both")
    ax2.legend(fontsize=7.8, loc="upper right")
    save_fig(fig, OUT_DIR / "mcnemar_dependence.png")

    # 6. Save summary JSON and print compact summary tables.
    save_json(OUT_DIR / "summary.json", {
        "config": {"split": f"Tiny Shakespeare held-out test ({n_blocks} passages; models frozen on train/val)",
                   "seed": SEED, "alpha": ALPHA, "n_family": n_family, "bonferroni_alpha": bonf_alpha,
                   "num_boot": NUM_BOOT, "practical_threshold_nats": PRACTICAL_THRESHOLD,
                   "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS, "em_weights_from_val": em_weights},
        "headline": {"all_pairs_bonf_significant": all(r["sig_bonf"] for r in pair_rows),
                     "practically_important_pairs": sum(int(r["practically_important"]) for r in pair_rows),
                     "passage_vifs": {r["pair"]: r["vif"] for r in dep_rows if r["unit"] == "passage"},
                     "mcnemar_h0_reject_chi2": {str(r["rho"]): r["reject_rate_chi2"] for r in h0},
                     "mcnemar_real_summary": [{k: r[k] for k in ("tokenizer", "model_a", "model_b", "indep_n10", "indep_n01", "indep_chi2", "indep_p_exact", "n_ratio", "naive_chi2")} for r in real_rows]},
    })

    print(f"\nHeld-out test ({n_blocks} passages): Tok | Model | TokNLL | DocNLL | PPL | BPB | Top1")
    for r in summary_rows:
        bpb = f"{r['tok_bpb']:.4f}" if r["tok_bpb"] is not None else "   N/A"
        print(f"  {r['tokenizer']:<4} {r['model']:<8} {r['tok_nll']:7.4f} {r['doc_nll']:7.4f} {r['tok_ppl']:7.2f} {bpb:>7} {r['tok_top1']:6.4f}")
    print(f"\nPairwise (K={n_family}): Pair | TokΔ [95% CI] | DocΔ | t | p_bonf | Prac")
    for r in pair_rows:
        p_str = "<1e-300" if r["p_bonf"] == 0.0 else f"{r['p_bonf']:.1e}"
        print(f"  {r['tokenizer']}:{r['model_a']}-{r['model_b']:<16} {r['tok_diff']:+7.4f} [{r['boot_tok_ci95_lo']:+.4f}, {r['boot_tok_ci95_hi']:+.4f}] {r['doc_diff']:+7.4f} {r['t_stat']:+7.2f} {p_str:>8} {'Yes' if r['practically_important'] else 'No'}")
    print("\nPassage VIFs:")
    for r in dep_rows:
        if r["unit"] == "passage":
            print(f"  {r['pair']:<25} mean_M={r['block_size']:6.2f} SE={r['se']:.5f} VIF={r['vif']:.2f} T_eff={r['n_eff']:.0f}")
    print("\nMcNemar synthetic & real:")
    for r in synth_rows:
        print(f"  {r['regime']:<9} rho={r['rho']:.1f} mean_chi2={r['mean_chi2']:5.2f} rej_chi2={r['reject_rate_chi2']:.3f} rej_exact={r['reject_rate_exact']:.3f}")
    for r in real_rows:
        print(f"  {r['tokenizer']}:{r['model_a']}-{r['model_b']:<8} indep={r['indep_n10']}/{r['indep_n01']} chi2={r['indep_chi2']:.2f} (p={r['indep_p_exact']:.2e}) naive_chi2={r['naive_chi2']:.2f}")


if __name__ == "__main__":
    main()
