"""Section 8: Statistical validation on held-out test split."""

import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.decoding import pick_greedy_id
from probabilistic_lm.ensemble import (
    WeightedNGramEnsemble, collect_component_probs, collect_top1_predictions, fit_weights_em,
)
from probabilistic_lm.evaluation import evaluate_passages, make_prob_fn
from probabilistic_lm.tokenization import BOS_ID, EOS_ID
from probabilistic_lm.validation import (
    block_se_and_vif, bonferroni_correction, collect_passage_nlls, lag_autocorrelation,
    mcnemar_test, paired_bootstrap_ci, paired_t_test, paired_test_power, required_blocks_for_power,
)

OUT_DIR = Path("results/section8")
SEED, ALPHA, NUM_BOOT, TOP_K = 42, 0.05, 10000, 5
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
PRACTICAL_THRESHOLD = 0.05  # nats/token (~5% relative perplexity change)

# Direction is always Delta = L_A - L_B (negative means Model A beats Model B).
PAIR_SPECS = [("ensemble", "trigram"), ("ensemble", "bigram"), ("ensemble", "unigram"),
              ("trigram", "bigram"), ("trigram", "unigram"), ("bigram", "unigram")]
DEPENDENCE_PAIRS = [("char", "ensemble", "trigram", "Char: Ensemble - Trigram"),
                    ("char", "trigram", "bigram", "Char: Trigram - Bigram"),
                    ("word", "ensemble", "bigram", "Word: Ensemble - Bigram")]
MCNEMAR_PAIRS = [("char", "ensemble", "trigram"), ("char", "trigram", "bigram"),
                 ("word", "ensemble", "bigram"), ("word", "ensemble", "trigram")]
BLOCK_SIZES, MAX_LAG = [1, 10, 50, 200, 1000], 20
POWER_EFFECTS, POWER_BASE_NS = [0.005, 0.01, 0.02, 0.05, 0.10], [10, 25, 50, 100, 250, 500, 1000]
MC_POWER_TRIALS, SYNTH_TRIALS, SYNTH_N = 1000, 500, 1000
MARKOV_RHOS = [0.0, 0.3, 0.6, 0.8]
SYNTH_REGIMES = [("markov_h0", 0.15, 0.15, r) for r in MARKOV_RHOS] + [("indep_h1", 0.18, 0.12, 0.0)]


def one_token_per_passage_hits(model, passages, positions, seed):
    """Evaluate top-1 greedy correctness at one chosen position per passage."""
    prob_fn = make_prob_fn(model)
    ctx_len = model.order - 1 if hasattr(model, "order") else 1
    rng = np.random.default_rng(seed)
    hits = np.empty(len(positions), dtype=bool)
    for i, (p, pos) in enumerate(zip(passages, positions)):
        seq = [BOS_ID] * ctx_len + list(p) + [EOS_ID]
        probs = np.asarray(prob_fn(seq[pos : pos + ctx_len]), dtype=float)
        hits[i] = pick_greedy_id(probs, rng=rng) == seq[ctx_len + pos]
    return hits


def simulate_markov_pairs(n, p11, p10, p01, rho, rng):
    """Simulate paired binary outcomes (A, B) with lag-1 persistence rho and exact marginals."""
    probs = np.array([p11, p10, p01, 1.0 - (p11 + p10 + p01)], dtype=float)
    states = np.empty(n, dtype=np.int64)
    states[0] = rng.choice(4, p=probs)
    copy_mask, fresh = rng.random(n) < rho, rng.choice(4, size=n, p=probs)
    for t in range(1, n):
        states[t] = states[t - 1] if copy_mask[t] else fresh[t]
    return (states == 0) | (states == 1), (states == 0) | (states == 2)


def plot_paired_bootstrap(pair_rows, n_blocks, n_family):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    for ax, tok, title in zip(axes, ("char", "word"), ("Character", "Word")):
        sub = [r for r in pair_rows if r["tokenizer"] == tok]
        y, diffs = np.arange(len(sub)), np.array([r["tok_diff"] for r in sub])
        err95 = [diffs - [r["boot_tok_ci95_lo"] for r in sub], [r["boot_tok_ci95_hi"] for r in sub] - diffs]
        err_b = [diffs - [r["boot_tok_bonf_lo"] for r in sub], [r["boot_tok_bonf_hi"] for r in sub] - diffs]
        ax.axvspan(-PRACTICAL_THRESHOLD, PRACTICAL_THRESHOLD, color="tab:red", alpha=0.08,
                   label=f"Practical band (±{PRACTICAL_THRESHOLD} nats)")
        for sign in (-1.0, 1.0):
            ax.axvline(sign * PRACTICAL_THRESHOLD, color="tab:red", ls=":", lw=1.0)
        ax.errorbar(diffs, y, xerr=err_b, fmt="none", ecolor="tab:gray", elinewidth=1.4,
                    capsize=3, label=f"Bonferroni CI (K={n_family})")
        ax.errorbar(diffs, y, xerr=err95, fmt="o", color="tab:blue", ecolor="tab:blue",
                    elinewidth=2.6, markersize=5, label=f"{int((1 - ALPHA) * 100)}% Paired Bootstrap CI")
        ax.axvline(0.0, color="black", ls="--", lw=1.0, label="Null (Delta = 0)")
        ax.set(yticks=y, title=f"{title} Held-Out Test (B = {n_blocks})",
               xlabel=r"Corpus NLL difference $\Delta = L_A - L_B$ (nats/token, negative = A better)")
        ax.set_yticklabels([f"{r['model_a']} - {r['model_b']}" for r in sub], fontsize=8.5)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8.5, frameon=True)
    save_fig(fig, OUT_DIR / "paired_bootstrap.png", rect=(0.0, 0.0, 1.0, 0.91))


def plot_token_dependence(acf_rows, dep_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    colors = {"Char: Ensemble - Trigram": "tab:blue", "Char: Trigram - Bigram": "tab:cyan",
              "Word: Ensemble - Bigram": "tab:orange"}
    for _, _, _, label in DEPENDENCE_PAIRS:
        sub_acf = [r for r in acf_rows if r["pair"] == label]
        ax1.plot([r["lag"] for r in sub_acf], [r["autocorr"] for r in sub_acf],
                 marker="o", ms=3.5, color=colors[label], label=label)
        sub_dep = [r for r in dep_rows if r["pair"] == label and r["unit"] == "fixed_block"]
        ax2.plot([r["block_size"] for r in sub_dep], [r["vif"] for r in sub_dep],
                 marker="s", ms=6, color=colors[label], zorder=4, label=label)
        p_row = next(r for r in dep_rows if r["pair"] == label and r["unit"] == "passage")
        ax2.scatter([p_row["block_size"]], [p_row["vif"]], marker="*", s=180,
                    facecolors="none", edgecolors=colors[label], linewidths=1.8, zorder=6)

    ax1.axhline(0.0, color="black", ls="--", lw=1.0)
    ax1.set_xticks(range(2, MAX_LAG + 1, 2))
    ax1.set(xlabel="Lag k (tokens)", ylabel=r"Autocorrelation $\hat{\rho}_k$ of $\delta_t$",
            title="Loss-Difference Autocorrelation Across Lags")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.scatter([], [], marker="*", s=130, facecolors="none", edgecolors="black", linewidths=1.5,
                label="Passage blocks (mean length)")
    ax2.axhline(1.0, color="black", ls="--", lw=1.0, label="i.i.d. baseline (VIF = 1)")
    ax2.set(xscale="log", xlabel="Block size M (tokens, log scale)",
            ylabel=r"Variance Inflation Factor $(\mathrm{SE}_M / \mathrm{SE}_1)^2$",
            title="Block-Size SE Inflation vs. Naive Token SE")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=7.8)
    save_fig(fig, OUT_DIR / "token_dependence.png")


def plot_power_curves(mc_checks, sds, n_blocks, n_family):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    n_grid, bonf_alpha = np.linspace(10, 1000, 200), ALPHA / n_family
    palette = ["tab:purple", "tab:blue", "tab:green", "tab:orange", "tab:red"]
    specs = [("char_ens_vs_tri", f"Char: Ensemble vs. Trigram (sd = {sds['char_ens_vs_tri']:.3f})"),
             ("word_ens_vs_bi", f"Word: Ensemble vs. Bigram (sd = {sds['word_ens_vs_bi']:.3f})")]
    for ax, (key, title) in zip(axes, specs):
        sd = sds[key]
        for delta, color in zip(POWER_EFFECTS, palette):
            ax.plot(n_grid, [paired_test_power(delta, sd, n, ALPHA) for n in n_grid],
                    color=color, lw=1.8, label=rf"$\delta = {delta}$ nats")
            ax.plot(n_grid, [paired_test_power(delta, sd, n, bonf_alpha) for n in n_grid],
                    color=color, lw=1.2, ls="--", alpha=0.75)
        mc_u = [r for r in mc_checks if r["scenario"] == key and r["level"] == "unadj"]
        mc_b = [r for r in mc_checks if r["scenario"] == key and r["level"] == "bonf"]
        ax.scatter([r["n_blocks"] for r in mc_u], [r["mc_power"] for r in mc_u], color="black",
                   marker="x", s=44, zorder=6, label=rf"MC paired-$t$ ($\alpha={ALPHA}$)")
        ax.scatter([r["n_blocks"] for r in mc_b], [r["mc_power"] for r in mc_b], facecolors="none",
                   edgecolors="black", marker="D", linewidths=1.3, s=42, zorder=7,
                   label=rf"MC paired-$t$ ($\alpha/{n_family}$)")
        ax.axhline(0.80, color="gray", ls=":", lw=1.1, label="80% target power")
        ax.axvline(n_blocks, color="black", ls="-.", lw=1.0, alpha=0.6, label=f"Test set (B = {n_blocks})")
        ax.plot([], [], "k-", lw=1.5, label=rf"$\alpha = {ALPHA}$ (solid)")
        ax.plot([], [], "k--", lw=1.2, label=rf"Bonferroni $\alpha/{n_family}$ (dashed)")
        ax.set(xlim=(0, 1020), ylim=(-0.02, 1.05), xlabel="Number of paired blocks B",
               ylabel="Statistical power", title=title)
        ax.grid(alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=7.8, frameon=True)
    save_fig(fig, OUT_DIR / "power_curves.png", rect=(0.0, 0.0, 1.0, 0.86))


def plot_mcnemar(synth_rows, real_rows, n_blocks):
    z_crit = NormalDist().inv_cdf(1.0 - ALPHA / 2.0)
    chi2_crit = z_crit ** 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    h0 = [r for r in synth_rows if r["regime"] == "markov_h0"]
    rhos = [r["rho"] for r in h0]
    ax1.plot(rhos, [r["reject_rate_chi2"] for r in h0], "o-", color="tab:red", lw=2.0, label="Naive McNemar (chi2)")
    ax1.plot(rhos, [r["reject_rate_exact"] for r in h0], "s--", color="tab:orange", lw=1.6, label="Naive McNemar (exact)")
    ax1.plot(rhos, [math.erfc(z_crit / math.sqrt(2.0 * (1.0 + r) / (1.0 - r))) for r in rhos],
             "k:", lw=1.4, label=r"Theory: $(1+\rho)/(1-\rho)$ inflation")
    ax1.axhline(ALPHA, color="tab:blue", ls="--", lw=1.2, label=f"Nominal alpha = {ALPHA}")
    ax1.set(xlabel=r"Markov persistence $\rho$ (under true $H_0: p_{10}=p_{01}=0.15$)",
            ylabel="False-positive rejection rate", ylim=(0.0, 0.65),
            title=f"McNemar Type-I Error Under Token Dependence (n={SYNTH_N})")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8)

    labels = [f"{r['tokenizer'].title()}\n{r['model_a']} vs {r['model_b']}" for r in real_rows]
    x, w = np.arange(len(real_rows)), 0.26
    ax2.bar(x - w, [max(r["indep_chi2"], 1e-2) for r in real_rows], w, color="tab:green",
            label=f"1 tok/passage McNemar χ² (n={n_blocks}, valid)")
    ax2.bar(x, [max(r["passage_t2"], 1e-2) for r in real_rows], w, color="tab:blue",
            label=f"Passage paired-t t² (B={n_blocks}, full corpus, valid)")
    ax2.bar(x + w, [max(r["naive_chi2"], 1e-2) for r in real_rows], w, color="tab:red", alpha=0.85,
            label="All-token McNemar χ² (INVALID)")
    ax2.axhline(chi2_crit, color="black", ls="--", lw=1.0, label=rf"$\chi^2_{{1,{1 - ALPHA:.2f}}} = {chi2_crit:.2f}$")
    ax2.set(yscale="log", ylim=(1.0, 1.2e5), xticks=x, ylabel=r"Test statistic ($\chi^2$ or $t^2$, log scale)",
            title="Real Test Set: Valid vs. Naive All-Token Accuracy Tests")
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.grid(axis="y", alpha=0.25, which="both")
    ax2.legend(fontsize=7.3, loc="upper right")
    save_fig(fig, OUT_DIR / "mcnemar_dependence.png")


def main():
    data = load_shakespeare()
    test_raw = data["splits"]["test"]
    splits = {"char": data["character"], "word": data["word"]}
    alphas = {"char": CHAR_ALPHAS, "word": WORD_ALPHAS}
    n_family, bonf_alpha = 2 * len(PAIR_SPECS), ALPHA / (2 * len(PAIR_SPECS))

    # 1. Fit frozen models on train + tune ensemble weights on validation, then evaluate test.
    models, em_weights, test_nlls, summary_rows = {}, {}, {}, []
    for tok in ("char", "word"):
        tr, va, te, vocab = splits[tok]["train"], splits[tok]["val"], splits[tok]["test"], splits[tok]["vocab"]
        base = [NGramModel(o, len(vocab), "bayesian", alphas[tok][o]).fit(tr) for o in (1, 2, 3)]
        w_em, _ = fit_weights_em(collect_component_probs(base, va, include_eos=True))
        em_weights[tok] = w_em.tolist()
        models[tok] = {"unigram": base[0], "bigram": base[1], "trigram": base[2],
                       "ensemble": WeightedNGramEnsemble(base, w_em)}
        test_nlls[tok] = {}
        for name, model in models[tok].items():
            test_nlls[tok][name] = collect_passage_nlls(model, te, include_eos=True)
            ev = evaluate_passages(model, te, raw_passages=test_raw, vocab=vocab, top_k=TOP_K, include_eos=True)
            tm, dm = ev["token_level"], ev["doc_level"]
            summary_rows.append({
                "tokenizer": tok, "model": name, "num_docs": ev["num_docs"], "num_tokens": ev["num_tokens"],
                "unk_rate": round(ev["unk_tokens"] / (ev["num_tokens"] - ev["num_docs"]), 6),
                "tok_nll": round(tm["nll"], 6), "doc_nll": round(dm["nll"], 6),
                "tok_ppl": round(tm["perplexity"], 4),
                "tok_bpb": round(tm["bpb"], 6) if tm["bpb"] is not None else None,
                "tok_top1": round(tm["top1_acc"], 6), "tok_top5": round(tm["topk_acc"], 6),
                "tok_brier": round(tm["brier"], 6),
            })
    save_csv(OUT_DIR / "test_summary.csv", summary_rows)

    # 2. Pairwise comparisons: shared-draw Paired Bootstrap CI, Paired t-test, and Bonferroni.
    rng_boot = np.random.default_rng(SEED)
    pair_rows, diff_sds, boot_ses = [], {}, {}
    n_blocks = len(test_nlls["char"]["unigram"])
    for tok in ("char", "word"):
        lengths = np.array([len(a) for a in test_nlls[tok]["unigram"]], dtype=float)
        doc_means = {k: np.array([float(np.mean(a)) for a in v]) for k, v in test_nlls[tok].items()}
        for m_a, m_b in PAIR_SPECS:
            la, lb = doc_means[m_a], doc_means[m_b]
            tt = paired_t_test(la, lb, ALPHA)
            bt = paired_bootstrap_ci(la, lb, NUM_BOOT, ALPHA, lengths, rng_boot, extra_alphas=(bonf_alpha,))
            bd = paired_bootstrap_ci(la, lb, NUM_BOOT, ALPHA, None, rng_boot)
            b_lo, b_hi = bt["extra_cis"][bonf_alpha]
            diff_sds[(tok, m_a, m_b)], boot_ses[(tok, m_a, m_b)] = tt["sd_diff"], bt["se"]
            pair_rows.append({
                "tokenizer": tok, "model_a": m_a, "model_b": m_b, "num_blocks": len(lengths),
                "tok_diff": round(bt["diff"], 6), "rel_ppl_change": round(math.exp(bt["diff"]) - 1.0, 6),
                "boot_tok_se": round(bt["se"], 6),
                "boot_tok_ci95_lo": round(bt["ci_low"], 6), "boot_tok_ci95_hi": round(bt["ci_high"], 6),
                "boot_tok_bonf_lo": round(b_lo, 6), "boot_tok_bonf_hi": round(b_hi, 6),
                "doc_diff": round(tt["mean_diff"], 6), "doc_sd_diff": round(tt["sd_diff"], 6),
                "doc_se": round(tt["se"], 6),
                "boot_doc_ci95_lo": round(bd["ci_low"], 6), "boot_doc_ci95_hi": round(bd["ci_high"], 6),
                "t_ci95_lo": round(tt["ci_low"], 6), "t_ci95_hi": round(tt["ci_high"], 6),
                "t_stat": round(tt["t_stat"], 4), "df": tt["df"],
                "p_value": tt["p_value"], "cohen_d": round(tt["cohen_d"], 4),
                "practically_important": abs(bt["diff"]) >= PRACTICAL_THRESHOLD,
            })

    bonf_all = bonferroni_correction([r["p_value"] for r in pair_rows], ALPHA)
    for r, p_adj, rej in zip(pair_rows, bonf_all["p_adjusted"], bonf_all["reject"]):
        r["p_bonf_family"], r["sig_bonf_family"] = p_adj, rej
    for tok in ("char", "word"):
        sub = [r for r in pair_rows if r["tokenizer"] == tok]
        for r, p_adj in zip(sub, bonferroni_correction([r["p_value"] for r in sub], ALPHA)["p_adjusted"]):
            r["p_bonf_tok"] = p_adj
    save_csv(OUT_DIR / "pairwise_comparisons.csv", pair_rows)
    plot_paired_bootstrap(pair_rows, n_blocks, n_family)

    # 3. Token dependence: lag ACF, fixed-block VIF, reused Step-2 passage SE, and shuffled M=1000 check.
    acf_rows, dep_rows, shuffled_m1000_vifs = [], [], {}
    rng_shuf = np.random.default_rng(SEED + 1)
    for tok, m_a, m_b, label in DEPENDENCE_PAIRS:
        pass_diffs = [a - b for a, b in zip(test_nlls[tok][m_a], test_nlls[tok][m_b])]
        tok_diffs = np.concatenate(pass_diffs)
        for lag, rho in enumerate(lag_autocorrelation(tok_diffs, MAX_LAG), start=1):
            acf_rows.append({"pair": label, "lag": lag, "autocorr": round(rho, 6)})
        se_rows = block_se_and_vif(tok_diffs, BLOCK_SIZES)
        for sr in se_rows:
            dep_rows.append({"pair": label, "unit": "fixed_block", "block_size": sr["block_size"],
                             "num_blocks": sr["num_blocks"], "se": round(sr["se"], 6),
                             "vif": round(sr["vif"], 4), "n_eff": round(sr["n_eff"], 1)})
        se_pass = boot_ses[(tok, m_a, m_b)]
        vif_pass = (se_pass / se_rows[0]["se"]) ** 2
        lengths = [len(a) for a in pass_diffs]
        dep_rows.append({"pair": label, "unit": "passage", "block_size": round(float(np.mean(lengths)), 2),
                         "num_blocks": len(lengths), "se": round(se_pass, 6),
                         "vif": round(vif_pass, 4), "n_eff": round(len(tok_diffs) / vif_pass, 1)})
        shuf_vifs = [
            block_se_and_vif(np.concatenate([pass_diffs[i] for i in rng_shuf.permutation(len(pass_diffs))]), [1, 1000])[-1]["vif"]
            for _ in range(20)
        ]
        shuffled_m1000_vifs[label] = round(float(np.mean(shuf_vifs)), 4)
    save_csv(OUT_DIR / "autocorrelation.csv", acf_rows)
    save_csv(OUT_DIR / "token_dependence.csv", dep_rows)
    plot_token_dependence(acf_rows, dep_rows)

    # 4. Statistical power curves + Monte Carlo paired-t checks (unadjusted and Bonferroni).
    sds = {"char_ens_vs_tri": diff_sds[("char", "ensemble", "trigram")],
           "word_ens_vs_bi": diff_sds[("word", "ensemble", "bigram")]}
    power_rows, req_rows, mc_checks = [], [], []
    rng_pow = np.random.default_rng(SEED + 2)
    for sc, sd in sds.items():
        for d in POWER_EFFECTS:
            req_rows.append({"scenario": sc, "sd_diff": round(sd, 6), "effect_nats": d,
                             "cohen_d": round(d / sd, 4),
                             "req_blocks_unadj": required_blocks_for_power(d, sd, 0.80, ALPHA),
                             "req_blocks_bonf": required_blocks_for_power(d, sd, 0.80, bonf_alpha),
                             "power_at_test_unadj": round(paired_test_power(d, sd, n_blocks, ALPHA), 4),
                             "power_at_test_bonf": round(paired_test_power(d, sd, n_blocks, bonf_alpha), 4)})
            for n_b in sorted({*POWER_BASE_NS, n_blocks}):
                power_rows.append({"scenario": sc, "effect_nats": d, "n_blocks": n_b,
                                   "power_unadj": round(paired_test_power(d, sd, n_b, ALPHA), 4),
                                   "power_bonf": round(paired_test_power(d, sd, n_b, bonf_alpha), 4)})

    req_char_b = required_blocks_for_power(0.05, sds["char_ens_vs_tri"], 0.80, bonf_alpha)
    mc_specs = (
        [("char_ens_vs_tri", 0.01, b, "unadj", ALPHA) for b in (50, 250, n_blocks)]
        + [("word_ens_vs_bi", 0.05, b, "unadj", ALPHA) for b in (50, 250, n_blocks)]
        + [("char_ens_vs_tri", 0.05, req_char_b, "bonf", bonf_alpha),
           ("char_ens_vs_tri", 0.01, n_blocks, "bonf", bonf_alpha),
           ("word_ens_vs_bi", 0.05, 250, "bonf", bonf_alpha),
           ("word_ens_vs_bi", 0.05, n_blocks, "bonf", bonf_alpha)]
    )
    for sc, d, n_b, level, al in mc_specs:
        hits = sum(paired_t_test(rng_pow.normal(-d, sds[sc], n_b), np.zeros(n_b), al)["p_value"] <= al
                   for _ in range(MC_POWER_TRIALS))
        mc_checks.append({"scenario": sc, "level": level, "alpha": round(al, 6), "effect_nats": d,
                          "n_blocks": n_b, "theory_power": round(paired_test_power(d, sds[sc], n_b, al), 4),
                          "mc_power": round(hits / MC_POWER_TRIALS, 4)})
    save_csv(OUT_DIR / "power_analysis.csv", power_rows)
    save_csv(OUT_DIR / "required_blocks.csv", req_rows)
    plot_power_curves(mc_checks, sds, n_blocks, n_family)

    # 5. McNemar's test: synthetic Markov H0 / indep H1, plus real test (1/passage, passage-t, naive).
    rng_mc, synth_rows = np.random.default_rng(SEED + 3), []
    for regime, p10, p01, rho in SYNTH_REGIMES:
        chi2s, rej_c, rej_e = [], 0, 0
        for _ in range(SYNTH_TRIALS):
            res = mcnemar_test(*simulate_markov_pairs(SYNTH_N, 0.35, p10, p01, rho, rng_mc), continuity=True)
            chi2s.append(res["chi2"])
            rej_c += int(res["p_chi2"] < ALPHA)
            rej_e += int(res["p_exact"] < ALPHA)
        synth_rows.append({"regime": regime, "n_units": SYNTH_N, "p10": p10, "p01": p01, "rho": rho,
                           "trials": SYNTH_TRIALS, "mean_chi2": round(float(np.mean(chi2s)), 3),
                           "reject_rate_chi2": round(rej_c / SYNTH_TRIALS, 4),
                           "reject_rate_exact": round(rej_e / SYNTH_TRIALS, 4)})
    save_csv(OUT_DIR / "mcnemar_synthetic.csv", synth_rows)

    rng_pos, indep_hits, all_hits, pass_accs = np.random.default_rng(SEED + 4), {}, {}, {}
    for tok in ("char", "word"):
        te = [p for p in splits[tok]["test"] if p]
        lengths = [len(p) + 1 for p in te]
        positions = [int(rng_pos.integers(0, ln)) for ln in lengths]
        split_idx = np.cumsum(lengths)[:-1]
        indep_hits[tok], all_hits[tok], pass_accs[tok] = {}, {}, {}
        for name, off in (("bigram", 1), ("trigram", 2), ("ensemble", 3)):
            indep_hits[tok][name] = one_token_per_passage_hits(models[tok][name], te, positions, SEED + off)
            _, hits = collect_top1_predictions(models[tok][name], te, include_eos=True, seed=SEED + off)
            all_hits[tok][name] = hits.astype(bool)
            pass_accs[tok][name] = np.array([float(np.mean(h)) for h in np.split(hits, split_idx)])

    real_rows = []
    for tok, m_a, m_b in MCNEMAR_PAIRS:
        ri = mcnemar_test(indep_hits[tok][m_a], indep_hits[tok][m_b], continuity=True)
        ra = mcnemar_test(all_hits[tok][m_a], all_hits[tok][m_b], continuity=True)
        at = paired_t_test(pass_accs[tok][m_a], pass_accs[tok][m_b], ALPHA)
        n_ind, n_all = len(indep_hits[tok][m_a]), len(all_hits[tok][m_a])
        real_rows.append({
            "tokenizer": tok, "model_a": m_a, "model_b": m_b, "indep_n": n_ind,
            "indep_n10": ri["n10"], "indep_n01": ri["n01"], "indep_chi2": round(ri["chi2"], 4),
            "indep_p_chi2": ri["p_chi2"], "indep_p_exact": ri["p_exact"],
            "passage_acc_diff": round(at["mean_diff"], 6), "passage_t": round(at["t_stat"], 4),
            "passage_t2": round(at["t_stat"] ** 2, 4), "passage_p": at["p_value"],
            "naive_n": n_all, "n_ratio": round(n_all / n_ind, 2),
            "naive_n10": ra["n10"], "naive_n01": ra["n01"],
            "naive_chi2": round(ra["chi2"], 4), "naive_p_chi2": ra["p_chi2"],
        })
    save_csv(OUT_DIR / "mcnemar_real.csv", real_rows)
    plot_mcnemar(synth_rows, real_rows, n_blocks)

    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": f"Tiny Shakespeare held-out test ({n_blocks} passages; models frozen on train/val)",
            "seed": SEED, "alpha": ALPHA, "n_family": n_family, "bonferroni_alpha": bonf_alpha,
            "num_boot": NUM_BOOT, "practical_threshold_nats": PRACTICAL_THRESHOLD,
            "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS, "em_weights_from_val": em_weights,
        },
        "headline": {
            "all_pairs_bonf_significant": all(r["sig_bonf_family"] for r in pair_rows),
            "practically_important_pairs": sum(int(r["practically_important"]) for r in pair_rows),
            "passage_vifs": {r["pair"]: r["vif"] for r in dep_rows if r["unit"] == "passage"},
            "shuffled_m1000_vifs": shuffled_m1000_vifs,
            "mc_power_checks": mc_checks,
            "mcnemar_h0_reject_chi2": {str(r["rho"]): r["reject_rate_chi2"] for r in synth_rows if r["regime"] == "markov_h0"},
            "mcnemar_real_summary": [
                {k: r[k] for k in ("tokenizer", "model_a", "model_b", "indep_chi2", "indep_p_exact",
                                   "passage_t", "passage_t2", "passage_p", "n_ratio", "naive_chi2")}
                for r in real_rows
            ],
        },
    })
    print(f"Section 8 complete ({n_blocks} test passages, K={n_family}, NUM_BOOT={NUM_BOOT}).")
    print("Shuffled M=1000 VIFs:", shuffled_m1000_vifs)


if __name__ == "__main__":
    main()
