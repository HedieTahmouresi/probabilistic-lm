"""Section 8: Statistical validation on held-out test split."""

import math
from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.decoding import pick_greedy_id
from probabilistic_lm.ensemble import (
    WeightedNGramEnsemble,
    collect_component_probs,
    collect_top1_predictions,
    fit_weights_em,
)
from probabilistic_lm.evaluation import evaluate_passages, make_prob_fn
from probabilistic_lm.tokenization import BOS_ID, EOS_ID
from probabilistic_lm.validation import (
    block_se_and_vif,
    bonferroni_correction,
    collect_passage_nlls,
    lag_autocorrelation,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_t_test,
    paired_test_power,
    required_blocks_for_power,
)

OUT_DIR = Path("results/section8")
SEED = 42
ALPHA = 0.05
NUM_BOOT = 5000
TOP_K = 5
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
PRACTICAL_THRESHOLD = 0.05  # nats/token (~5% relative perplexity change)

# Direction is always Delta = L_A - L_B (negative means Model A beats Model B).
PAIR_SPECS = [
    ("ensemble", "trigram"),
    ("ensemble", "bigram"),
    ("ensemble", "unigram"),
    ("trigram", "bigram"),
    ("trigram", "unigram"),
    ("bigram", "unigram"),
]
DEPENDENCE_PAIRS = [
    ("char", "ensemble", "trigram", "Char: Ensemble - Trigram"),
    ("char", "trigram", "bigram", "Char: Trigram - Bigram"),
    ("word", "ensemble", "bigram", "Word: Ensemble - Bigram"),
]
MCNEMAR_PAIRS = [
    ("char", "ensemble", "trigram"),
    ("char", "trigram", "bigram"),
    ("word", "ensemble", "bigram"),
    ("word", "ensemble", "trigram"),
]
BLOCK_SIZES = [1, 10, 50, 200, 1000]
MAX_LAG = 20
POWER_EFFECTS = [0.005, 0.01, 0.02, 0.05, 0.10]
POWER_NS = [10, 25, 50, 100, 250, 500, 723, 1000]
MC_POWER_TRIALS = 1000
SYNTH_TRIALS = 500
SYNTH_N = 1000
MARKOV_RHOS = [0.0, 0.3, 0.6, 0.8]


def one_token_per_passage_hits(model, encoded_passages, positions, seed):
    """Evaluate top-1 greedy correctness at one chosen position per passage."""
    prob_fn = make_prob_fn(model)
    ctx_len = model.order - 1 if hasattr(model, "order") else 1
    rng = np.random.default_rng(seed)
    hits = np.empty(len(positions), dtype=bool)
    for idx, (passage, pos) in enumerate(zip(encoded_passages, positions)):
        seq = [BOS_ID] * ctx_len + list(passage) + [EOS_ID]
        target_idx = ctx_len + pos
        probs = np.asarray(prob_fn(seq[target_idx - ctx_len : target_idx]), dtype=float)
        hits[idx] = pick_greedy_id(probs, rng=rng) == seq[target_idx]
    return hits


def simulate_markov_pairs(n, p11, p10, p01, rho, rng):
    """Simulate paired binary outcomes (A, B) with lag-1 persistence rho and exact marginals."""
    p00 = 1.0 - (p11 + p10 + p01)
    probs = np.array([p11, p10, p01, p00], dtype=float)
    states = np.empty(n, dtype=np.int64)
    states[0] = rng.choice(4, p=probs)
    copy_mask = rng.random(n) < rho
    fresh = rng.choice(4, size=n, p=probs)
    for t in range(1, n):
        states[t] = states[t - 1] if copy_mask[t] else fresh[t]
    a = (states == 0) | (states == 1)
    b = (states == 0) | (states == 2)
    return a, b


def plot_paired_bootstrap(pair_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    titles = ("Character Held-Out Test (B = 723)", "Word Held-Out Test (B = 723)")
    for ax, tok, title in zip(axes, ("char", "word"), titles):
        sub = [r for r in pair_rows if r["tokenizer"] == tok]
        y = np.arange(len(sub))
        diffs = np.array([r["tok_diff"] for r in sub])
        lo95 = diffs - np.array([r["boot_tok_ci95_lo"] for r in sub])
        hi95 = np.array([r["boot_tok_ci95_hi"] for r in sub]) - diffs
        lo_bonf = diffs - np.array([r["boot_tok_bonf_lo"] for r in sub])
        hi_bonf = np.array([r["boot_tok_bonf_hi"] for r in sub]) - diffs

        ax.errorbar(diffs, y, xerr=[lo_bonf, hi_bonf], fmt="none", ecolor="tab:gray",
                    elinewidth=1.4, capsize=3, label="Bonferroni CI (K=12)")
        ax.errorbar(diffs, y, xerr=[lo95, hi95], fmt="o", color="tab:blue",
                    ecolor="tab:blue", elinewidth=2.6, markersize=5, label="95% Paired Bootstrap CI")
        ax.axvline(0.0, color="black", ls="--", lw=1.0, label="Null (Delta = 0)")
        ax.axvline(-PRACTICAL_THRESHOLD, color="tab:red", ls=":", lw=1.2,
                   label=f"Practical threshold (-{PRACTICAL_THRESHOLD} nats)")
        ax.set(
            yticks=y,
            xlabel=r"Corpus NLL difference $\Delta = L_A - L_B$ (nats/token, negative = A better)",
            title=title,
        )
        ax.set_yticklabels([f"{r['model_a']} - {r['model_b']}" for r in sub], fontsize=8.5)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5, frameon=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "paired_bootstrap.png", dpi=150)
    plt.close(fig)


def plot_token_dependence(acf_rows, dep_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    colors = {
        "Char: Ensemble - Trigram": "tab:blue",
        "Char: Trigram - Bigram": "tab:cyan",
        "Word: Ensemble - Bigram": "tab:orange",
    }
    for _, _, _, label in DEPENDENCE_PAIRS:
        sub_acf = [r for r in acf_rows if r["pair"] == label]
        ax1.plot([r["lag"] for r in sub_acf], [r["autocorr"] for r in sub_acf],
                 marker="o", ms=3.5, color=colors[label], label=label)
        sub_dep = [r for r in dep_rows if r["pair"] == label and r["unit"] == "fixed_block"]
        ax2.plot([r["block_size"] for r in sub_dep], [r["vif"] for r in sub_dep],
                 marker="s", ms=5, color=colors[label], label=label)
        pass_row = next(r for r in dep_rows if r["pair"] == label and r["unit"] == "passage")
        ax2.scatter([pass_row["block_size"]], [pass_row["vif"]], marker="*", s=130,
                    color=colors[label], edgecolor="black", zorder=6)

    ax1.axhline(0.0, color="black", ls="--", lw=1.0)
    ax1.set(xlabel="Lag k (tokens)", ylabel=r"Autocorrelation $\hat{\rho}_k$ of $\delta_t$",
            title="Loss-Difference Autocorrelation Across Lags")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.scatter([], [], marker="*", s=100, color="gray", edgecolor="black",
                label="Passage blocks (mean length)")
    ax2.axhline(1.0, color="black", ls="--", lw=1.0, label="i.i.d. baseline (VIF = 1)")
    ax2.set(xscale="log", xlabel="Block size M (tokens, log scale)",
            ylabel=r"Variance Inflation Factor $(\mathrm{SE}_M / \mathrm{SE}_1)^2$",
            title="Block-Size SE Inflation vs. Naive Token SE")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=7.8)
    save_fig(fig, OUT_DIR / "token_dependence.png")


def plot_power_curves(power_rows, mc_checks, sds):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.1))
    n_grid = np.linspace(10, 1000, 200)
    palette = ["tab:purple", "tab:blue", "tab:green", "tab:orange", "tab:red"]
    specs = [
        ("char_ens_vs_tri", f"Char: Ensemble vs. Trigram (sd = {sds['char_ens_vs_tri']:.3f})"),
        ("word_ens_vs_bi", f"Word: Ensemble vs. Bigram (sd = {sds['word_ens_vs_bi']:.3f})"),
    ]
    for ax, (key, title) in zip(axes, specs):
        sd = sds[key]
        for delta, color in zip(POWER_EFFECTS, palette):
            p_raw = [paired_test_power(delta, sd, n, alpha=ALPHA) for n in n_grid]
            p_bonf = [paired_test_power(delta, sd, n, alpha=ALPHA / 12) for n in n_grid]
            ax.plot(n_grid, p_raw, color=color, lw=1.8, label=rf"$\delta = {delta}$ nats")
            ax.plot(n_grid, p_bonf, color=color, lw=1.2, ls="--", alpha=0.75)
        sub_mc = [r for r in mc_checks if r["scenario"] == key]
        ax.scatter([r["n_blocks"] for r in sub_mc], [r["mc_power"] for r in sub_mc],
                   color="black", marker="x", s=42, zorder=6, label="MC paired t-test check")
        ax.axhline(0.80, color="gray", ls=":", lw=1.1, label="80% target power")
        ax.axvline(723, color="black", ls="-.", lw=1.0, alpha=0.6, label="Test set (B = 723)")
        ax.plot([], [], "k-", lw=1.5, label=r"$\alpha = 0.05$ (solid)")
        ax.plot([], [], "k--", lw=1.2, label=r"Bonferroni $\alpha/12$ (dashed)")
        ax.set(xlim=(0, 1020), ylim=(-0.02, 1.05), xlabel="Number of paired blocks B",
               ylabel="Statistical power", title=title)
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.0, frameon=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "power_curves.png", dpi=150)
    plt.close(fig)


def plot_mcnemar(synth_rows, real_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    h0_rows = [r for r in synth_rows if r["regime"] == "markov_h0"]
    rhos = [r["rho"] for r in h0_rows]
    ax1.plot(rhos, [r["reject_rate_chi2"] for r in h0_rows], "o-", color="tab:red", lw=2.0,
             label="Naive McNemar Type-I error (chi2)")
    ax1.plot(rhos, [r["reject_rate_exact"] for r in h0_rows], "s--", color="tab:orange", lw=1.6,
             label="Naive McNemar Type-I error (exact)")
    # Theoretical rejection rate when Var(n10 - n01) is inflated by (1+rho)/(1-rho).
    z_crit = 1.959963984540054
    theory_err = [math.erfc(z_crit / math.sqrt(2.0 * (1.0 + rho) / (1.0 - rho))) for rho in rhos]
    ax1.plot(rhos, theory_err, "k:", lw=1.4, label=r"Theory: $(1+\rho)/(1-\rho)$ inflation")
    ax1.axhline(ALPHA, color="tab:blue", ls="--", lw=1.2, label="Nominal alpha = 0.05")
    ax1.set(xlabel=r"Markov persistence $\rho$ (under true $H_0: p_{10}=p_{01}=0.15$)",
            ylabel="False-positive rejection rate", ylim=(0.0, 0.65),
            title=f"McNemar Type-I Error Under Token Dependence (n={SYNTH_N})")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8)

    labels = [f"{r['tokenizer'].title()}\n{r['model_a']} vs {r['model_b']}" for r in real_rows]
    x = np.arange(len(real_rows))
    w = 0.35
    ax2.bar(x - w / 2, [max(r["indep_chi2"], 1e-2) for r in real_rows], w,
            color="tab:green", label="1 token / passage (n = 723, valid)")
    ax2.bar(x + w / 2, [max(r["naive_chi2"], 1e-2) for r in real_rows], w,
            color="tab:red", alpha=0.85, label="All tokens (naive, INVALID)")
    ax2.axhline(3.8415, color="black", ls="--", lw=1.0, label=r"$\chi^2_{1,0.95} = 3.84$")
    ax2.set(yscale="log", ylim=(1.0, 2.5e4), xticks=x, ylabel=r"McNemar $\chi^2$ statistic (log scale)",
            title="Real Test Set: Independent vs. Naive All-Token McNemar")
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.grid(axis="y", alpha=0.25, which="both")
    ax2.legend(fontsize=7.8)
    save_fig(fig, OUT_DIR / "mcnemar_dependence.png")


def main():
    data = load_shakespeare()
    test_raw = data["splits"]["test"]
    vocabs = {"char": data["character"]["vocab"], "word": data["word"]["vocab"]}
    alphas = {"char": CHAR_ALPHAS, "word": WORD_ALPHAS}
    splits = {
        "char": data["character"],
        "word": data["word"],
    }

    # 1. Fit frozen models on train + tune ensemble weights strictly on validation, then evaluate test.
    models = {}
    em_weights = {}
    test_nlls = {}
    test_summary_rows = []

    for tok in ("char", "word"):
        tr, va, te = splits[tok]["train"], splits[tok]["val"], splits[tok]["test"]
        v_size = len(vocabs[tok])
        base = [NGramModel(order, v_size, "bayesian", alphas[tok][order]).fit(tr) for order in (1, 2, 3)]
        p_val = collect_component_probs(base, va, include_eos=True)
        w_em, _ = fit_weights_em(p_val)
        em_weights[tok] = w_em.tolist()

        named = {
            "unigram": base[0],
            "bigram": base[1],
            "trigram": base[2],
            "ensemble": WeightedNGramEnsemble(base, w_em),
        }
        models[tok] = named
        test_nlls[tok] = {}

        for name, model in named.items():
            test_nlls[tok][name] = collect_passage_nlls(model, te, include_eos=True)
            ev = evaluate_passages(model, te, raw_passages=test_raw, vocab=vocabs[tok],
                                   top_k=TOP_K, include_eos=True)
            tm, dm = ev["token_level"], ev["doc_level"]
            test_summary_rows.append({
                "tokenizer": tok,
                "model": name,
                "num_docs": ev["num_docs"],
                "num_tokens": ev["num_tokens"],
                "unk_rate": round(ev["unk_tokens"] / (ev["num_tokens"] - ev["num_docs"]), 6),
                "tok_nll": round(tm["nll"], 6),
                "doc_nll": round(dm["nll"], 6),
                "tok_ppl": round(tm["perplexity"], 4),
                "tok_bpb": round(tm["bpb"], 6) if tm["bpb"] is not None else None,
                "tok_top1": round(tm["top1_acc"], 6),
                "tok_top5": round(tm["topk_acc"], 6),
                "tok_brier": round(tm["brier"], 6),
            })
    save_csv(OUT_DIR / "test_summary.csv", test_summary_rows)

    # 2. All K=12 pairwise comparisons: Paired Bootstrap CI, Paired t-test, and Bonferroni.
    rng_boot = np.random.default_rng(SEED)
    pair_rows = []
    passage_diff_sds = {}

    for tok in ("char", "word"):
        lengths = np.array([len(arr) for arr in test_nlls[tok]["unigram"]], dtype=float)
        doc_means = {name: np.array([float(np.mean(arr)) for arr in arrs])
                     for name, arrs in test_nlls[tok].items()}

        for m_a, m_b in PAIR_SPECS:
            la, lb = doc_means[m_a], doc_means[m_b]
            tt = paired_t_test(la, lb, alpha=ALPHA)
            boot_tok = paired_bootstrap_ci(la, lb, num_resamples=NUM_BOOT, alpha=ALPHA,
                                           weights=lengths, rng=rng_boot)
            boot_tok_bonf = paired_bootstrap_ci(la, lb, num_resamples=NUM_BOOT, alpha=ALPHA / 12,
                                                weights=lengths, rng=rng_boot)
            boot_doc = paired_bootstrap_ci(la, lb, num_resamples=NUM_BOOT, alpha=ALPHA,
                                           weights=None, rng=rng_boot)
            passage_diff_sds[(tok, m_a, m_b)] = tt["sd_diff"]
            pair_rows.append({
                "tokenizer": tok,
                "model_a": m_a,
                "model_b": m_b,
                "num_blocks": len(lengths),
                "tok_diff": round(boot_tok["diff"], 6),
                "rel_ppl_change": round(math.exp(boot_tok["diff"]) - 1.0, 6),
                "boot_tok_se": round(boot_tok["se"], 6),
                "boot_tok_ci95_lo": round(boot_tok["ci_low"], 6),
                "boot_tok_ci95_hi": round(boot_tok["ci_high"], 6),
                "boot_tok_bonf_lo": round(boot_tok_bonf["ci_low"], 6),
                "boot_tok_bonf_hi": round(boot_tok_bonf["ci_high"], 6),
                "doc_diff": round(tt["mean_diff"], 6),
                "doc_sd_diff": round(tt["sd_diff"], 6),
                "doc_se": round(tt["se"], 6),
                "boot_doc_ci95_lo": round(boot_doc["ci_low"], 6),
                "boot_doc_ci95_hi": round(boot_doc["ci_high"], 6),
                "t_ci95_lo": round(tt["ci_low"], 6),
                "t_ci95_hi": round(tt["ci_high"], 6),
                "t_stat": round(tt["t_stat"], 4),
                "df": tt["df"],
                "p_value": tt["p_value"],
                "cohen_d": round(tt["cohen_d"], 4),
                "practically_important": abs(boot_tok["diff"]) >= PRACTICAL_THRESHOLD,
            })

    # Apply Bonferroni across the full K=12 family and also record per-tokenizer K=6.
    bonf_k12 = bonferroni_correction([r["p_value"] for r in pair_rows], alpha=ALPHA)
    for row, p_adj, rej in zip(pair_rows, bonf_k12["p_adjusted"], bonf_k12["reject"]):
        row["p_bonf_k12"] = p_adj
        row["sig_unadj_005"] = row["p_value"] < ALPHA
        row["sig_bonf_k12"] = rej

    for tok in ("char", "word"):
        sub = [r for r in pair_rows if r["tokenizer"] == tok]
        bonf_k6 = bonferroni_correction([r["p_value"] for r in sub], alpha=ALPHA)
        for row, p_adj, rej in zip(sub, bonf_k6["p_adjusted"], bonf_k6["reject"]):
            row["p_bonf_k6"] = p_adj
            row["sig_bonf_k6"] = rej

    save_csv(OUT_DIR / "pairwise_comparisons.csv", pair_rows)
    plot_paired_bootstrap(pair_rows)

    # 3. Token dependence: lag autocorrelation + block-size SE inflation (VIF) vs. passage blocks.
    acf_rows, dep_rows = [], []
    rng_dep = np.random.default_rng(SEED + 1)

    for tok, m_a, m_b, label in DEPENDENCE_PAIRS:
        tok_a = np.concatenate(test_nlls[tok][m_a])
        tok_b = np.concatenate(test_nlls[tok][m_b])
        tok_diffs = tok_a - tok_b
        acfs = lag_autocorrelation(tok_diffs, max_lag=MAX_LAG)
        for lag, rho in enumerate(acfs, start=1):
            acf_rows.append({"pair": label, "lag": lag, "autocorr": round(rho, 6)})

        se_rows = block_se_and_vif(tok_diffs, BLOCK_SIZES)
        se_naive = se_rows[0]["se"]
        for sr in se_rows:
            dep_rows.append({
                "pair": label,
                "unit": "fixed_block",
                "block_size": sr["block_size"],
                "num_blocks": sr["num_blocks"],
                "se": round(sr["se"], 6),
                "vif": round(sr["vif"], 4),
                "n_eff": round(sr["n_eff"], 1),
            })

        # Add natural passage blocks (weighted bootstrap SE for corpus NLL).
        lengths = np.array([len(arr) for arr in test_nlls[tok][m_a]], dtype=float)
        la = np.array([float(np.mean(arr)) for arr in test_nlls[tok][m_a]])
        lb = np.array([float(np.mean(arr)) for arr in test_nlls[tok][m_b]])
        boot_pass = paired_bootstrap_ci(la, lb, num_resamples=NUM_BOOT, alpha=ALPHA,
                                        weights=lengths, rng=rng_dep)
        vif_pass = (boot_pass["se"] / se_naive) ** 2
        dep_rows.append({
            "pair": label,
            "unit": "passage",
            "block_size": round(float(np.mean(lengths)), 2),
            "num_blocks": len(lengths),
            "se": round(boot_pass["se"], 6),
            "vif": round(vif_pass, 4),
            "n_eff": round(len(tok_diffs) / vif_pass, 1),
        })

    save_csv(OUT_DIR / "autocorrelation.csv", acf_rows)
    save_csv(OUT_DIR / "token_dependence.csv", dep_rows)
    plot_token_dependence(acf_rows, dep_rows)

    # 4. Statistical power curves + Monte Carlo verification + required blocks for 80% power.
    sds = {
        "char_ens_vs_tri": passage_diff_sds[("char", "ensemble", "trigram")],
        "word_ens_vs_bi": passage_diff_sds[("word", "ensemble", "bigram")],
    }
    power_rows, req_rows, mc_checks = [], [], []
    rng_pow = np.random.default_rng(SEED + 2)

    for scenario, sd in sds.items():
        for delta in POWER_EFFECTS:
            req_rows.append({
                "scenario": scenario,
                "sd_diff": round(sd, 6),
                "effect_nats": delta,
                "cohen_d": round(delta / sd, 4),
                "req_blocks_alpha005": required_blocks_for_power(delta, sd, 0.80, ALPHA),
                "req_blocks_bonf_k12": required_blocks_for_power(delta, sd, 0.80, ALPHA / 12),
                "power_at_723_alpha005": round(paired_test_power(delta, sd, 723, ALPHA), 4),
                "power_at_723_bonf_k12": round(paired_test_power(delta, sd, 723, ALPHA / 12), 4),
            })
            for n_b in POWER_NS:
                power_rows.append({
                    "scenario": scenario,
                    "effect_nats": delta,
                    "n_blocks": n_b,
                    "power_alpha005": round(paired_test_power(delta, sd, n_b, ALPHA), 4),
                    "power_bonf_k12": round(paired_test_power(delta, sd, n_b, ALPHA / 12), 4),
                })

        # Verify normal-approx power via Monte Carlo simulation of actual paired t-tests.
        check_delta = 0.01 if scenario == "char_ens_vs_tri" else 0.05
        for n_b in (50, 250, 723):
            hits = 0
            for _ in range(MC_POWER_TRIALS):
                diffs = rng_pow.normal(loc=-check_delta, scale=sd, size=n_b)
                if paired_t_test(diffs, np.zeros(n_b), alpha=ALPHA)["p_value"] < ALPHA:
                    hits += 1
            mc_checks.append({
                "scenario": scenario,
                "effect_nats": check_delta,
                "n_blocks": n_b,
                "theory_power": round(paired_test_power(check_delta, sd, n_b, ALPHA), 4),
                "mc_power": round(hits / MC_POWER_TRIALS, 4),
            })

    save_csv(OUT_DIR / "power_analysis.csv", power_rows)
    save_csv(OUT_DIR / "required_blocks.csv", req_rows)
    plot_power_curves(power_rows, mc_checks, sds)

    # 5. McNemar's test: (a) synthetic independent & Markov dependent, (b) real test 1/passage vs. naive.
    rng_mc = np.random.default_rng(SEED + 3)
    synth_rows = []
    for rho in MARKOV_RHOS:
        rej_chi2 = rej_exact = 0
        chi2_vals = []
        for _ in range(SYNTH_TRIALS):
            a, b = simulate_markov_pairs(SYNTH_N, 0.35, 0.15, 0.15, rho, rng_mc)
            res = mcnemar_test(a, b, continuity=True)
            chi2_vals.append(res["chi2"])
            rej_chi2 += int(res["p_chi2"] < ALPHA)
            rej_exact += int(res["p_exact"] < ALPHA)
        synth_rows.append({
            "regime": "markov_h0",
            "n_units": SYNTH_N,
            "p10": 0.15,
            "p01": 0.15,
            "rho": rho,
            "trials": SYNTH_TRIALS,
            "mean_chi2": round(float(np.mean(chi2_vals)), 3),
            "reject_rate_chi2": round(rej_chi2 / SYNTH_TRIALS, 4),
            "reject_rate_exact": round(rej_exact / SYNTH_TRIALS, 4),
        })

    # Independent H1 verification (p10=0.18 > p01=0.12).
    rej_chi2 = rej_exact = 0
    chi2_vals = []
    for _ in range(SYNTH_TRIALS):
        a, b = simulate_markov_pairs(SYNTH_N, 0.35, 0.18, 0.12, 0.0, rng_mc)
        res = mcnemar_test(a, b, continuity=True)
        chi2_vals.append(res["chi2"])
        rej_chi2 += int(res["p_chi2"] < ALPHA)
        rej_exact += int(res["p_exact"] < ALPHA)
    synth_rows.append({
        "regime": "indep_h1",
        "n_units": SYNTH_N,
        "p10": 0.18,
        "p01": 0.12,
        "rho": 0.0,
        "trials": SYNTH_TRIALS,
        "mean_chi2": round(float(np.mean(chi2_vals)), 3),
        "reject_rate_chi2": round(rej_chi2 / SYNTH_TRIALS, 4),
        "reject_rate_exact": round(rej_exact / SYNTH_TRIALS, 4),
    })
    save_csv(OUT_DIR / "mcnemar_synthetic.csv", synth_rows)

    # Real test set: 1 seeded token per passage (723 independent units) vs. naive all-token McNemar.
    rng_pos = np.random.default_rng(SEED + 4)
    sampled_pos = {
        tok: [int(rng_pos.integers(0, len(p) + 1)) for p in splits[tok]["test"] if p]
        for tok in ("char", "word")
    }
    indep_hits = {}
    all_hits = {}
    mcnemar_models = [("bigram", 1), ("trigram", 2), ("ensemble", 3)]
    for tok in ("char", "word"):
        te = [p for p in splits[tok]["test"] if p]
        indep_hits[tok] = {}
        all_hits[tok] = {}
        for name, seed_offset in mcnemar_models:
            indep_hits[tok][name] = one_token_per_passage_hits(
                models[tok][name], te, sampled_pos[tok], seed=SEED + seed_offset
            )
            _, hits = collect_top1_predictions(
                models[tok][name], te, include_eos=True, seed=SEED + seed_offset
            )
            all_hits[tok][name] = hits.astype(bool)

    real_mcnemar_rows = []
    for tok, m_a, m_b in MCNEMAR_PAIRS:
        res_ind = mcnemar_test(indep_hits[tok][m_a], indep_hits[tok][m_b], continuity=True)
        res_all = mcnemar_test(all_hits[tok][m_a], all_hits[tok][m_b], continuity=True)
        real_mcnemar_rows.append({
            "tokenizer": tok,
            "model_a": m_a,
            "model_b": m_b,
            "indep_n": len(indep_hits[tok][m_a]),
            "indep_n10": res_ind["n10"],
            "indep_n01": res_ind["n01"],
            "indep_chi2": round(res_ind["chi2"], 4),
            "indep_p_chi2": res_ind["p_chi2"],
            "indep_p_exact": res_ind["p_exact"],
            "naive_n": len(all_hits[tok][m_a]),
            "naive_n10": res_all["n10"],
            "naive_n01": res_all["n01"],
            "naive_chi2": round(res_all["chi2"], 4),
            "naive_p_chi2": res_all["p_chi2"],
            "chi2_inflation_ratio": (
                round(res_all["chi2"] / res_ind["chi2"], 2) if res_ind["chi2"] > 0 else None
            ),
        })
    save_csv(OUT_DIR / "mcnemar_real.csv", real_mcnemar_rows)
    plot_mcnemar(synth_rows, real_mcnemar_rows)

    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "Tiny Shakespeare held-out test (723 passages; models frozen on train/val)",
            "seed": SEED,
            "alpha": ALPHA,
            "bonferroni_k12_alpha": ALPHA / 12,
            "bonferroni_k6_alpha": ALPHA / 6,
            "num_boot": NUM_BOOT,
            "practical_threshold_nats": PRACTICAL_THRESHOLD,
            "char_alphas": CHAR_ALPHAS,
            "word_alphas": WORD_ALPHAS,
            "em_weights_from_val": em_weights,
        },
        "test_summary": test_summary_rows,
        "pairwise_comparisons": pair_rows,
        "token_dependence": dep_rows,
        "required_blocks": req_rows,
        "mc_power_checks": mc_checks,
        "mcnemar_synthetic": synth_rows,
        "mcnemar_real": real_mcnemar_rows,
    })

    print("\n1) Held-out Test Summary (723 passages, frozen models):")
    for r in test_summary_rows:
        bpb_str = f"{r['tok_bpb']:.4f}" if r["tok_bpb"] is not None else "  -   "
        print(f"  {r['tokenizer']:<4} {r['model']:<8} | nll={r['tok_nll']:.4f} ppl={r['tok_ppl']:6.2f} "
              f"bpb={bpb_str} top1={r['tok_top1']:.4f} brier={r['tok_brier']:.4f}")
    print("\n2) Pairwise Comparisons (Delta = L_A - L_B, Bonferroni K=12 alpha_adj=0.00417):")
    for r in pair_rows:
        print(f"  {r['tokenizer']:<4} {r['model_a']:<8} - {r['model_b']:<7} | "
              f"tok={r['tok_diff']:+.4f} [{r['boot_tok_ci95_lo']:+.4f}, {r['boot_tok_ci95_hi']:+.4f}] "
              f"t={r['t_stat']:+7.2f} p={r['p_value']:.2e} "
              f"bonf12={r['sig_bonf_k12']} prac={r['practically_important']}")
    print("\n3) Token Dependence (passage VIF vs. naive token M=1):")
    for r in dep_rows:
        if r["unit"] == "passage" or r["block_size"] in (1, 50, 200):
            print(f"  {r['pair']:<25} {r['unit']:<11} M={r['block_size']:<6} | "
                  f"se={r['se']:.5f} vif={r['vif']:5.2f} n_eff={r['n_eff']:8.1f}")
    print("\n4) Power MC checks (alpha=0.05):")
    for r in mc_checks:
        print(f"  {r['scenario']:<16} d={r['effect_nats']:.3f} B={r['n_blocks']:3d} | "
              f"theory={r['theory_power']:.3f} mc={r['mc_power']:.3f}")
    print("\n5) McNemar Synthetic (n=1000, 500 trials) & Real (723 indep vs. naive):")
    for r in synth_rows:
        print(f"  {r['regime']:<10} rho={r['rho']:.1f} | mean_chi2={r['mean_chi2']:5.2f} "
              f"rej_chi2={r['reject_rate_chi2']:.3f} rej_exact={r['reject_rate_exact']:.3f}")
    for r in real_mcnemar_rows:
        print(f"  {r['tokenizer']:<4} {r['model_a']:<8} vs {r['model_b']:<7} | "
              f"indep: n10={r['indep_n10']:3d} n01={r['indep_n01']:3d} "
              f"chi2={r['indep_chi2']:6.2f} p_ex={r['indep_p_exact']:.2e} | "
              f"naive_chi2={r['naive_chi2']:8.1f}")
    print(f"\nSaved all Section 8 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
