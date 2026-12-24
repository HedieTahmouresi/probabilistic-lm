"""Statistical validation of frozen models on the held-out Shakespeare split."""

import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from sec07_ensemble import score_model
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.ensemble import (
    WeightedNGramEnsemble, collect_component_probs, fit_weights_em,
)
from probabilistic_lm.evaluation import bits_per_byte, is_lossless
from probabilistic_lm.tokenization import UNK_ID
from probabilistic_lm.validation import (
    block_se_and_vif, bonferroni_correction, collect_passage_nlls, lag_autocorrelation,
    mcnemar_test, paired_bootstrap_ci, paired_t_test, paired_test_power, required_blocks_for_power,
)

OUT_DIR = Path("results/section8")
SEED = 42
ALPHA = 0.05
NUM_BOOT = 5000
CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}
WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}
PRACTICAL_THRESHOLD = 0.05  # nats per target
BLOCK_SIZES = [1, 10, 50, 200, 500]
MAX_LAG = 12
POWER_EFFECTS = [0.01, 0.02, 0.05]
TARGET_POWER = 0.80
SYNTH_TRIALS = 500
SYNTH_N = 1000
MARKOV_RHOS = [0.0, 0.3, 0.6, 0.8]

PAIR_SPECS = [
    ("char", "ensemble", "trigram"),
    ("char", "trigram", "bigram"),
    ("char", "bigram", "unigram"),
    ("word", "ensemble", "bigram"),
    ("word", "trigram", "bigram"),
    ("word", "trigram", "unigram"),
]
DEPENDENCE_SPECS = [("char", "ensemble", "trigram"), ("word", "ensemble", "bigram")]
MCNEMAR_PAIRS = [
    ("char", "ensemble", "trigram"),
    ("char", "trigram", "bigram"),
    ("word", "ensemble", "bigram"),
]


def simulate_markov_pairs(n, p11, p10, p01, rho, rng):
    probs = [p11, p10, p01, 1.0 - (p11 + p10 + p01)]
    states = np.empty(n, dtype=int)
    states[0] = rng.choice(4, p=probs)
    copy_mask = rng.random(n) < rho
    fresh = rng.choice(4, size=n, p=probs)
    for t in range(1, n):
        states[t] = states[t - 1] if copy_mask[t] else fresh[t]
    return (states == 0) | (states == 1), (states == 0) | (states == 2)


def evaluate_test_models(data):
    """Fit frozen models on train/val and score them once on the held-out test split."""
    splits = {"char": data["character"], "word": data["word"]}
    alphas = {"char": CHAR_ALPHAS, "word": WORD_ALPHAS}
    rng_pos = np.random.default_rng(SEED + 4)
    sampled_hits, em_weights, test_nlls, summary_rows = {}, {}, {}, []

    for tok, split in splits.items():
        vocab = split["vocab"]
        base = [
            NGramModel(order, len(vocab), "bayesian", alphas[tok][order]).fit(split["train"])
            for order in (1, 2, 3)
        ]
        val_probs = collect_component_probs(base, split["val"], include_eos=True)
        weights, _ = fit_weights_em(val_probs)
        em_weights[tok] = weights.tolist()

        test = split["test"]
        raw = [p for p, ids in zip(data["splits"]["test"], test) if ids]
        passages = [ids for ids in test if ids]
        sizes = [len(p) + 1 for p in passages]
        n_targets, n_passages = sum(sizes), len(passages)
        unk = sum(target == UNK_ID for p in passages for target in p)
        lossless = is_lossless(passages, raw, vocab)

        # Pick one common target (including EOS) per passage for all model pairs.
        slots = [rng_pos.integers(size) for size in sizes]
        indices = np.cumsum(sizes) - sizes + slots

        names = ("unigram", "bigram", "trigram", "ensemble")
        models = [*base, WeightedNGramEnsemble(base, weights)]
        for offset, (name, model) in enumerate(zip(names, models)):
            test_nlls[tok, name] = collect_passage_nlls(model, passages)
            metrics, _, _, hits = score_model(model, passages, SEED + offset)
            sampled_hits[tok, name] = np.asarray(hits)[indices]
            bpb = None
            if lossless:
                total_bits = metrics["tok_nll"] * n_targets / math.log(2)
                bpb = bits_per_byte(total_bits, raw, passages, vocab)
            summary_rows.append({
                "tokenizer": tok, "model": name, "num_docs": n_passages, "num_tokens": n_targets,
                "unk_rate": unk / (n_targets - n_passages),
                "tok_nll": metrics["tok_nll"], "doc_nll": metrics["doc_nll"],
                "tok_ppl": metrics["tok_ppl"], "tok_bpb": bpb,
                "tok_top1": metrics["tok_top1"], "tok_top5": metrics["tok_top5"],
                "tok_brier": metrics["tok_brier"],
            })
    return summary_rows, test_nlls, sampled_hits, em_weights


def run_pairwise_comparisons(test_nlls, bonf_alpha):
    """Run paired passage bootstrap CIs and paired t-tests with Bonferroni correction."""
    lengths = {tok: [len(loss) for loss in test_nlls[tok, "unigram"]] for tok in ("char", "word")}
    doc_means = {key: [float(np.mean(loss)) for loss in losses] for key, losses in test_nlls.items()}
    pair_rows, p_values, bootstrap_ses, doc_sds = [], [], {}, {}

    for pair_idx, (tok, a, b) in enumerate(PAIR_SPECS):
        a_means, b_means = doc_means[tok, a], doc_means[tok, b]
        seed = SEED + pair_idx
        # Both intervals use the same draws, with both models paired on each sampled passage.
        boot = paired_bootstrap_ci(
            a_means, b_means, NUM_BOOT, ALPHA, lengths[tok], np.random.default_rng(seed)
        )
        bonf_boot = paired_bootstrap_ci(
            a_means, b_means, NUM_BOOT, bonf_alpha, lengths[tok], np.random.default_rng(seed)
        )
        test = paired_t_test(a_means, b_means, ALPHA)
        bootstrap_ses[tok, a, b] = boot["se"]
        doc_sds[tok, a, b] = test["sd_diff"]
        p_values.append(test["p_value"])
        pair_rows.append({
            "tokenizer": tok, "model_a": a, "model_b": b,
            "tok_diff": boot["diff"], "boot_tok_ci95_lo": boot["ci_low"],
            "boot_tok_ci95_hi": boot["ci_high"], "boot_tok_bonf_lo": bonf_boot["ci_low"],
            "boot_tok_bonf_hi": bonf_boot["ci_high"], "doc_diff": test["mean_diff"],
            "t_stat": test["t_stat"],
            "practically_important": abs(boot["diff"]) >= PRACTICAL_THRESHOLD,
        })
    bonf = bonferroni_correction(p_values, ALPHA)
    for row, p in zip(pair_rows, bonf["p_adjusted"]):
        row["p_bonf"] = p
    return pair_rows, bonf, bootstrap_ses, doc_sds


def plot_pairwise_comparisons(pair_rows, n_blocks, n_family):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for tok, ax in zip(("char", "word"), axes):
        rows = [r for r in pair_rows if r["tokenizer"] == tok]
        y = np.arange(len(rows))
        diffs = np.array([r["tok_diff"] for r in rows])
        lo95 = [r["boot_tok_ci95_lo"] for r in rows]
        hi95 = [r["boot_tok_ci95_hi"] for r in rows]
        lo_bonf = [r["boot_tok_bonf_lo"] for r in rows]
        hi_bonf = [r["boot_tok_bonf_hi"] for r in rows]
        band = PRACTICAL_THRESHOLD
        ax.axvspan(-band, band, color="tab:red", alpha=0.12, label=f"Within ±{band:g} nats")
        ax.axvline(0, color="black", ls="--", lw=1, label="Zero difference")
        ax.errorbar(diffs, y, xerr=[diffs - lo_bonf, hi_bonf - diffs], fmt="none",
                    color="black", capsize=6, label=f"Bonferroni CI (K={n_family})")
        ax.errorbar(diffs, y, xerr=[diffs - lo95, hi95 - diffs], fmt="o",
                    color="tab:blue", capsize=3, ms=3, label=f"{1 - ALPHA:.0%} bootstrap CI")
        ax.set(yticks=y, yticklabels=[f"{r['model_a']} − {r['model_b']}" for r in rows],
               ylim=(len(rows) - 0.35, -0.45), title=f"{tok.title()} ({n_blocks} passages)",
               xlabel="Corpus NLL difference A − B (nats per target)")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "paired_bootstrap.png")


def run_token_dependence(test_nlls, bootstrap_ses, n_blocks):
    """Measure lag autocorrelation and variance inflation across block sizes and passages."""
    acf_rows, dep_rows = [], []
    fig, (ax_acf, ax_vif) = plt.subplots(1, 2, figsize=(11, 4))
    lags = range(1, MAX_LAG + 1)

    for (tok, a, b), color in zip(DEPENDENCE_SPECS, ("tab:blue", "tab:orange")):
        label = f"{tok.title()} {a.title()} − {b.title()}"
        diffs = np.concatenate(test_nlls[tok, a]) - np.concatenate(test_nlls[tok, b])
        rhos = lag_autocorrelation(diffs, MAX_LAG)
        for lag, rho in zip(lags, rhos):
            acf_rows.append({"pair": label, "lag": lag, "autocorr": rho})
        ax_acf.plot(lags, rhos, "o-", color=color, label=label)

        fixed = block_se_and_vif(diffs, BLOCK_SIZES)
        for row in fixed:
            dep_rows.append({
                "pair": label, "unit": "fixed_block", "block_size": row["block_size"],
                "num_blocks": row["num_blocks"], "se": row["se"],
                "vif": row["vif"], "n_eff": row["n_eff"],
            })
        ax_vif.plot(BLOCK_SIZES, [r["vif"] for r in fixed], "s-", color=color, label=label)

        passage_se = bootstrap_ses[tok, a, b]
        vif = (passage_se / fixed[0]["se"]) ** 2
        mean_size = len(diffs) / n_blocks
        dep_rows.append({
            "pair": label, "unit": "passage", "block_size": mean_size, "num_blocks": n_blocks,
            "se": passage_se, "vif": vif, "n_eff": len(diffs) / vif,
        })
        ax_vif.scatter(mean_size, vif, marker="D", s=55, color=color, edgecolor="black",
                       label=f"{tok.title()} passage")

    ax_acf.axhline(0, color="gray", lw=1)
    ax_acf.set(xticks=lags, xlabel="Lag (targets)", ylabel="Loss-difference autocorrelation")
    ax_vif.axhline(1, color="gray", ls="--", label="Independent-token reference")
    ax_vif.set(xscale="log", xlabel="Block size (mean size for passages)", ylabel="VIF")
    for ax in (ax_acf, ax_vif):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "token_dependence.png")
    return acf_rows, dep_rows


def run_power_analysis(doc_sds, n_blocks, n_family, bonf_alpha):
    """Compute required passage counts and plot paired t-test power curves."""
    req_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    n_grid = range(2, 801)
    scenarios = ("char_ens_vs_tri", "word_ens_vs_bi")

    for ax, (tok, a, b), scenario in zip(axes, DEPENDENCE_SPECS, scenarios):
        sd = doc_sds[tok, a, b]
        for delta, color in zip(POWER_EFFECTS, ("tab:blue", "tab:green", "tab:orange")):
            req_rows.append({
                "scenario": scenario, "sd_diff": sd, "effect_nats": delta, "cohen_d": delta / sd,
                "req_blocks_unadj": required_blocks_for_power(delta, sd, TARGET_POWER, ALPHA),
                "req_blocks_bonf": required_blocks_for_power(delta, sd, TARGET_POWER, bonf_alpha),
                "power_at_test_unadj": paired_test_power(delta, sd, n_blocks, ALPHA),
                "power_at_test_bonf": paired_test_power(delta, sd, n_blocks, bonf_alpha),
            })
            ax.plot(n_grid, [paired_test_power(delta, sd, n, ALPHA) for n in n_grid],
                    color=color, label=f"{delta} nats, α")
            ax.plot(n_grid, [paired_test_power(delta, sd, n, bonf_alpha) for n in n_grid],
                    "--", color=color, label=f"{delta} nats, α/{n_family}")
        ax.axhline(TARGET_POWER, color="gray", ls=":", label=f"{TARGET_POWER:.0%} power")
        ax.axvline(n_blocks, color="black", ls="-.", label=f"Test set: {n_blocks}")
        ax.set(xlim=(0, 800), ylim=(0, 1.02), xlabel="Number of paired passages", ylabel="Power",
               title=f"{tok.title()} {a.title()} − {b.title()} (Doc SD = {sd:.3f})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save_fig(fig, OUT_DIR / "power_curves.png")
    return req_rows


def run_mcnemar_experiments(sampled_hits):
    """Run synthetic Markov-dependence McNemar simulation and real one-target-per-passage tests."""
    rng_mc = np.random.default_rng(SEED + 3)
    regimes = [("markov_h0", 0.15, 0.15, rho) for rho in MARKOV_RHOS]
    regimes.append(("indep_h1", 0.18, 0.12, 0.0))

    synth_rows = []
    for regime, p10, p01, rho in regimes:
        stats = [
            mcnemar_test(*simulate_markov_pairs(SYNTH_N, 0.35, p10, p01, rho, rng_mc))
            for _ in range(SYNTH_TRIALS)
        ]
        synth_rows.append({
            "regime": regime, "n_units": SYNTH_N, "p10": p10, "p01": p01, "rho": rho,
            "trials": SYNTH_TRIALS, "mean_chi2": float(np.mean([r["chi2"] for r in stats])),
            "reject_rate_chi2": np.mean([r["p_chi2"] < ALPHA for r in stats]).item(),
            "reject_rate_exact": np.mean([r["p_exact"] < ALPHA for r in stats]).item(),
        })

    real_rows = []
    for tok, a, b in MCNEMAR_PAIRS:
        res = mcnemar_test(sampled_hits[tok, a], sampled_hits[tok, b])
        real_rows.append({
            "tokenizer": tok, "model_a": a, "model_b": b, "n_passages": len(sampled_hits[tok, a]),
            "n10": res["n10"], "n01": res["n01"], "chi2": res["chi2"],
            "p_chi2": res["p_chi2"], "p_exact": res["p_exact"],
        })
    return synth_rows, real_rows


def plot_mcnemar_dependence(synth_rows):
    h0 = [r for r in synth_rows if r["regime"] == "markov_h0"]
    rhos = [r["rho"] for r in h0]
    rho_grid = np.linspace(0, max(rhos), 200)
    # The null score has lag-k correlation rho**k, whose infinite sum gives this factor.
    inflation = (1 + rho_grid) / (1 - rho_grid)
    z_crit = NormalDist().inv_cdf(1 - ALPHA / 2)
    reject_theory = [math.erfc(z_crit / math.sqrt(2 * v)) for v in inflation]

    fig, (ax_reject, ax_chi2) = plt.subplots(1, 2, figsize=(11, 4))
    ax_reject.plot(rhos, [r["reject_rate_chi2"] for r in h0], "o-", label="McNemar rejection")
    ax_reject.plot(rho_grid, reject_theory, "k:", label="Asymptotic rejection")
    ax_reject.axhline(ALPHA, color="tab:red", ls="--", label=f"Nominal α = {ALPHA:g}")
    ax_reject.set(xticks=rhos, xlabel="Markov persistence ρ", ylabel="False-positive rate")
    ax_chi2.plot(rhos, [r["mean_chi2"] for r in h0], "o-", label="Observed mean χ²")
    ax_chi2.plot(rho_grid, inflation, "k:", label="Asymptotic (1 + ρ) / (1 − ρ)")
    ax_chi2.set(xticks=rhos, xlabel="Markov persistence ρ", ylabel="Mean McNemar χ²")
    for ax in (ax_reject, ax_chi2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "mcnemar_dependence.png")
    return h0


def print_summary(n_blocks, n_family, summary_rows, pair_rows, dep_rows, h0, real_rows):
    print(f"Held-out test ({n_blocks} passages)")
    for r in summary_rows:
        print(f"  {r['tokenizer']} {r['model']}: Tok NLL {r['tok_nll']:.4f}")
    print(f"Paired loss differences (K={n_family})")
    for r in pair_rows:
        lo, hi = r["boot_tok_ci95_lo"], r["boot_tok_ci95_hi"]
        print(f"  {r['tokenizer']} {r['model_a']} − {r['model_b']}: "
              f"Tok {r['tok_diff']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
              f"Doc {r['doc_diff']:+.4f}, adjusted p {r['p_bonf']:.2e}")
    print("Passage VIFs")
    for r in dep_rows:
        if r["unit"] == "passage":
            print(f"  {r['pair']}: {r['vif']:.2f}")
    print("McNemar")
    for r in h0:
        print(f"  Markov H0 ρ={r['rho']:.1f}: false-positive rate {r['reject_rate_chi2']:.1%}")
    for r in real_rows:
        print(f"  {r['tokenizer']} {r['model_a']} − {r['model_b']}: "
              f"discordant {r['n10']}/{r['n01']}, exact p {r['p_exact']:.2e}")


def main():
    data = load_shakespeare()
    summary_rows, test_nlls, sampled_hits, em_weights = evaluate_test_models(data)
    save_csv(OUT_DIR / "test_summary.csv", summary_rows)

    n_blocks = len(test_nlls["char", "unigram"])
    n_family = len(PAIR_SPECS)
    bonf_alpha = ALPHA / n_family

    pair_rows, bonf, bootstrap_ses, doc_sds = run_pairwise_comparisons(test_nlls, bonf_alpha)
    save_csv(OUT_DIR / "pairwise_comparisons.csv", pair_rows)
    plot_pairwise_comparisons(pair_rows, n_blocks, n_family)

    acf_rows, dep_rows = run_token_dependence(test_nlls, bootstrap_ses, n_blocks)
    save_csv(OUT_DIR / "autocorrelation.csv", acf_rows)
    save_csv(OUT_DIR / "token_dependence.csv", dep_rows)

    req_rows = run_power_analysis(doc_sds, n_blocks, n_family, bonf_alpha)
    save_csv(OUT_DIR / "required_blocks.csv", req_rows)

    synth_rows, real_rows = run_mcnemar_experiments(sampled_hits)
    save_csv(OUT_DIR / "mcnemar_synthetic.csv", synth_rows)
    save_csv(OUT_DIR / "mcnemar_real.csv", real_rows)
    h0 = plot_mcnemar_dependence(synth_rows)

    save_json(OUT_DIR / "summary.json", {
        "config": {
            "split": "Tiny Shakespeare held-out test", "num_passages": n_blocks, "seed": SEED,
            "alpha": ALPHA, "n_family": n_family, "bonferroni_alpha": bonf_alpha,
            "num_boot": NUM_BOOT, "practical_threshold_nats": PRACTICAL_THRESHOLD,
            "char_alphas": CHAR_ALPHAS, "word_alphas": WORD_ALPHAS,
            "em_weights_from_val": em_weights,
        },
        "headline": {
            "all_pairs_bonf_significant": all(bonf["reject"]),
            "practically_important_pairs": sum(r["practically_important"] for r in pair_rows),
            "passage_vifs": {r["pair"]: r["vif"] for r in dep_rows if r["unit"] == "passage"},
            "mcnemar_h0_reject_chi2": {str(r["rho"]): r["reject_rate_chi2"] for r in h0},
        },
    })
    print_summary(n_blocks, n_family, summary_rows, pair_rows, dep_rows, h0, real_rows)


if __name__ == "__main__":
    main()
