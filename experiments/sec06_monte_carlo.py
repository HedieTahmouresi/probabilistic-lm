"""Section 6: Monte Carlo convergence (LLN/CLT), Importance Sampling, and gradient variance."""

import math
from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.evaluation import make_prob_fn
from probabilistic_lm.monte_carlo import (
    effective_sample_size,
    exact_sequence_prob,
    importance_sampling_estimate,
    make_model_proposal,
    make_temp_proposal,
    make_tilted_proposal,
    minibatch_gradient,
    per_example_grad_norms,
    sample_sequences_with_weights,
    self_normalized_is_estimate,
    theoretical_grad_variance,
    trial_summary,
    weighted_gradient_estimate,
)
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel, bigram_count_matrix, extract_bigram_pairs
from probabilistic_lm.tokenization import tokenize_chars

OUT_DIR = Path("results/section6")
SEED = 42

# Sequence Monte Carlo & Importance Sampling settings (reusing Section 2/4/5 char trigram)
CHAR_ORDER, CHAR_ALPHA = 3, 0.1
PROMPT = "ROMEO:\n"
MOD_TARGET = "Th"
RARE_TARGET = "Not"
SAMPLE_SIZES = [10, 100, 1000, 10000]
MC_TRIALS = 500
IS_TRIALS = 200
IS_TILT = 0.4
IS_BAD_TEMP = 1.8

# Stochastic gradient variance settings (reusing Section 3 V=68 Softmax bigram on a 50-passage slice)
GRAD_PASSAGES = 50
GRAD_GD_LR, GRAD_GD_STEPS = 15.0, 300
BATCH_SIZES = [1, 4, 16, 64, 256, 1024, 4096]
IS_GRAD_BATCHES = [16, 64, 256, 1024, 4096]
GRAD_TRIALS = 300


def cached_model_prob(model):
    """Cache NGramModel next-token distributions by (order - 1)-gram context for fast repeated trials."""
    prob_fn = make_prob_fn(model)
    cache = {}

    def lookup(history):
        ctx = model.get_context(history)
        if ctx not in cache:
            cache[ctx] = prob_fn(history)
        return cache[ctx]

    return lookup


def normal_pdf(z):
    return np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)


def main():
    data = load_shakespeare()
    cv = data["character"]["vocab"]
    c_tr = data["character"]["train"]

    char_trigram = NGramModel(CHAR_ORDER, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr)
    prob_fn = cached_model_prob(char_trigram)
    prompt_ids = cv.encode(tokenize_chars(PROMPT))
    mod_ids = cv.encode(tokenize_chars(MOD_TARGET))
    rare_ids = cv.encode(tokenize_chars(RARE_TARGET))

    # 1. Theoretical vs. empirical probability (LLN, CLT, Bias, Variance) for P("Th" | "ROMEO:\n")
    p_mod = exact_sequence_prob(prob_fn, prompt_ids, mod_ids)
    model_prop = make_model_proposal(prob_fn)
    rng_mc = np.random.default_rng(SEED)

    lln_rows = []
    clt_zscores = {}
    for n in SAMPLE_SIZES:
        ests = np.empty(MC_TRIALS, dtype=float)
        for t in range(MC_TRIALS):
            seqs, _ = sample_sequences_with_weights(prob_fn, model_prop, prompt_ids, len(mod_ids), n, rng_mc)
            ests[t] = float(np.mean(np.all(seqs == mod_ids, axis=1)))

        stats_n = trial_summary(ests, p_mod)
        theory_var = p_mod * (1.0 - p_mod) / n
        theory_se = math.sqrt(theory_var)
        se_hat = np.sqrt(ests * (1.0 - ests) / n)
        ci_hit = (ests - 1.96 * se_hat <= p_mod) & (p_mod <= ests + 1.96 * se_hat)

        clt_zscores[n] = (ests - p_mod) / theory_se
        lln_rows.append({
            "n_samples": n,
            "p_true": round(p_mod, 6),
            "single_trial_est": round(float(ests[0]), 6),
            "emp_mean": round(stats_n["mean"], 6),
            "emp_bias": round(stats_n["bias"], 6),
            "emp_var": round(stats_n["var"], 8),
            "theory_var": round(theory_var, 8),
            "emp_rmse": round(stats_n["rmse"], 6),
            "theory_se": round(theory_se, 6),
            "zero_hit_rate": round(float(np.mean(ests == 0.0)), 4),
            "ci95_coverage": round(float(np.mean(ci_hit)), 4),
            "skewness": round(stats_n["skewness"], 4),
            "excess_kurtosis": round(stats_n["excess_kurtosis"], 4),
        })
    save_csv(OUT_DIR / "lln_clt.csv", lln_rows)

    # Running cumulative trajectories for 3 seeds (1..10,000) + log-log RMSE slope
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ns_grid = np.arange(1, SAMPLE_SIZES[-1] + 1)
    for seed_offset in range(3):
        rng_path = np.random.default_rng(SEED + 100 + seed_offset)
        seqs, _ = sample_sequences_with_weights(prob_fn, model_prop, prompt_ids, len(mod_ids), SAMPLE_SIZES[-1], rng_path)
        hits = np.all(seqs == mod_ids, axis=1).astype(float)
        running = np.cumsum(hits) / ns_grid
        ax1.plot(ns_grid, running, lw=1.2, alpha=0.85, label=f"Seed {SEED + 100 + seed_offset}")
    env = 1.96 * np.sqrt(p_mod * (1.0 - p_mod) / ns_grid)
    ax1.axhline(p_mod, color="black", ls="--", lw=1.2, label=f"Exact p* = {p_mod:.4f}")
    ax1.fill_between(ns_grid, np.maximum(0.0, p_mod - env), p_mod + env, color="gray", alpha=0.18, label="95% envelope")
    ax1.set(xscale="log", xlabel="Sample size N (log scale)", ylabel="Empirical probability", ylim=(0.0, 0.25), title='LLN Convergence: P("Th" | "ROMEO:\\n")')
    ax1.legend(fontsize=8)

    xs_n = np.array(SAMPLE_SIZES, dtype=float)
    emp_rmses = np.array([r["emp_rmse"] for r in lln_rows])
    thy_ses = np.array([r["theory_se"] for r in lln_rows])
    rmse_slope = float(np.polyfit(np.log10(xs_n), np.log10(emp_rmses), 1)[0])
    ax2.loglog(xs_n, emp_rmses, "o-", color="tab:blue", label=f"Empirical RMSE (slope={rmse_slope:.2f})")
    ax2.loglog(xs_n, thy_ses, "k--", label=r"Theory $\sqrt{p^*(1-p^*)/N}$ (slope=-0.50)")
    ax2.set(xlabel="Sample size N", ylabel="RMSE", title=f"Monte Carlo Error Scaling ({MC_TRIALS} trials)")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "lln_convergence.png")

    # CLT standardized histograms across N = 10, 100, 1000, 10000
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2))
    z_grid = np.linspace(-3.5, 4.0, 200)
    for ax, n, row in zip(axes.flat, SAMPLE_SIZES, lln_rows):
        z = clt_zscores[n]
        bins = min(22, max(8, len(np.unique(z))))
        ax.hist(z, bins=bins, density=True, alpha=0.65, color="tab:blue", edgecolor="white")
        ax.plot(z_grid, normal_pdf(z_grid), "r-", lw=1.6, label=r"$\mathcal{N}(0, 1)$")
        ax.set(
            xlim=(-3.5, 4.0),
            xlabel="Standardized Z",
            ylabel="Density",
            title=f"N = {n:,} (skew={row['skewness']:+.2f}, kurt={row['excess_kurtosis']:+.2f})",
        )
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "clt_histograms.png")

    # 2. Importance Sampling for rare sequence P("Not" | "ROMEO:\n")
    p_rare = exact_sequence_prob(prob_fn, prompt_ids, rare_ids)
    tilted_prop = make_tilted_proposal(prob_fn, rare_ids, tilt=IS_TILT)
    bad_temp_prop = make_temp_proposal(prob_fn, temperature=IS_BAD_TEMP)

    proposals = [
        ("naive_mc", "Naive MC (q = p)", model_prop),
        ("tilted_is", f"Tilted IS (tilt={IS_TILT})", tilted_prop),
        ("mismatched_temp", f"Mismatched IS (T={IS_BAD_TEMP})", bad_temp_prop),
    ]
    q_target_probs = {}
    for pname, _, prop_fn in proposals:
        hist = list(prompt_ids)
        qp = 1.0
        for step, tid in enumerate(rare_ids):
            qp *= float(prop_fn(tuple(hist), step)[tid])
            hist.append(tid)
        q_target_probs[pname] = qp

    is_rows = []
    rng_is = np.random.default_rng(SEED + 1)
    for pname, _, prop_fn in proposals:
        q_star = q_target_probs[pname]
        for n in SAMPLE_SIZES:
            is_ests = np.empty(IS_TRIALS, dtype=float)
            snis_ests = np.empty(IS_TRIALS, dtype=float)
            ess_vals = np.empty(IS_TRIALS, dtype=float)
            max_w_vals = np.empty(IS_TRIALS, dtype=float)
            for t in range(IS_TRIALS):
                seqs, weights = sample_sequences_with_weights(prob_fn, prop_fn, prompt_ids, len(rare_ids), n, rng_is)
                hits = np.all(seqs == rare_ids, axis=1).astype(float)
                is_ests[t] = importance_sampling_estimate(hits, weights)
                snis_ests[t] = self_normalized_is_estimate(hits, weights)
                ess_vals[t] = effective_sample_size(weights)
                max_w_vals[t] = float(np.max(weights))

            st_is = trial_summary(is_ests, p_rare)
            st_snis = trial_summary(snis_ests, p_rare)
            theory_var = (p_rare ** 2) * (1.0 / q_star - 1.0) / n
            is_rows.append({
                "proposal": pname,
                "n_samples": n,
                "p_true": round(p_rare, 6),
                "q_target": round(q_star, 6),
                "is_mean": round(st_is["mean"], 6),
                "is_bias": round(st_is["bias"], 6),
                "is_var": round(st_is["var"], 10),
                "theory_var": round(theory_var, 10),
                "is_rmse": round(st_is["rmse"], 6),
                "theory_se": round(math.sqrt(theory_var), 6),
                "snis_mean": round(st_snis["mean"], 6),
                "snis_bias": round(st_snis["bias"], 6),
                "snis_rmse": round(st_snis["rmse"], 6),
                "zero_hit_rate": round(float(np.mean(is_ests == 0.0)), 4),
                "mean_ess": round(float(np.mean(ess_vals)), 2),
                "ess_ratio": round(float(np.mean(ess_vals) / n), 4),
                "mean_max_weight": round(float(np.mean(max_w_vals)), 3),
            })
    save_csv(OUT_DIR / "importance_sampling.csv", is_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    prop_colors = {"naive_mc": "tab:blue", "tilted_is": "tab:green", "mismatched_temp": "tab:red"}
    for pname, label, _ in proposals:
        sub = [r for r in is_rows if r["proposal"] == pname]
        ns = [r["n_samples"] for r in sub]
        ax1.loglog(ns, [r["is_rmse"] for r in sub], "o-", color=prop_colors[pname], label=label)
        ax1.loglog(ns, [r["theory_se"] for r in sub], "--", color=prop_colors[pname], alpha=0.6)
    ax1.set(xlabel="Sample size N", ylabel="RMSE (solid: empirical, dashed: theory)", title='Importance Sampling: P("Not" | "ROMEO:\\n")')
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(fontsize=8)

    n1000 = {r["proposal"]: r for r in is_rows if r["n_samples"] == 1000}
    names_plot = [label for _, label, _ in proposals]
    ess_ratios = [n1000[p]["ess_ratio"] for p, _, _ in proposals]
    var_ratios = [n1000[p]["is_var"] / n1000["naive_mc"]["is_var"] for p, _, _ in proposals]
    x_pos = np.arange(len(proposals))
    ax2.bar(x_pos - 0.18, ess_ratios, 0.35, color="tab:purple", label="ESS / N")
    ax2.bar(x_pos + 0.18, var_ratios, 0.35, color="tab:orange", label="Var / Var(Naive MC)")
    ax2.set(yscale="log", xticks=x_pos, ylabel="Ratio (log scale)", title="Diagnostics at N = 1,000")
    ax2.set_xticklabels([n.replace(" (", "\n(") for n in names_plot], fontsize=8)
    ax2.axhline(1.0, color="gray", ls=":", lw=1)
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "importance_sampling.png")

    # 3. Exact full gradient vs. uniform mini-batch estimates on a 50-passage SoftmaxBigramModel
    x_sub, y_sub = extract_bigram_pairs(c_tr[:GRAD_PASSAGES])
    n_pairs = len(x_sub)
    counts_sub = bigram_count_matrix(x_sub, y_sub, len(cv))

    sm_model = SoftmaxBigramModel(len(cv))
    sm_model.fit_gd(counts_sub, lr=GRAD_GD_LR, num_steps=GRAD_GD_STEPS, record_every=GRAD_GD_STEPS)
    train_loss_sub, g_exact = sm_model.loss_and_grad_from_counts(counts_sub)
    g_exact_norm = float(np.linalg.norm(g_exact))
    norms = per_example_grad_norms(sm_model, x_sub, y_sub)

    all_batches = BATCH_SIZES + [n_pairs]
    rng_mb = np.random.default_rng(SEED + 2)
    mb_rows = []
    for replace in (True, False):
        mode = "with_replacement" if replace else "without_replacement"
        for b in all_batches:
            g_sum = np.zeros_like(g_exact)
            sq_errs = np.empty(GRAD_TRIALS, dtype=float)
            cos_sims = np.empty(GRAD_TRIALS, dtype=float)
            for t in range(GRAD_TRIALS):
                g_hat = minibatch_gradient(sm_model, x_sub, y_sub, batch_size=b, rng=rng_mb, replace=replace)
                g_sum += g_hat
                sq_errs[t] = float(np.sum((g_hat - g_exact) ** 2))
                hat_norm = float(np.linalg.norm(g_hat))
                cos_sims[t] = float(np.sum(g_hat * g_exact) / (hat_norm * g_exact_norm)) if hat_norm > 0 else 0.0

            g_mean = g_sum / GRAD_TRIALS
            bias_sq = float(np.sum((g_mean - g_exact) ** 2))
            emp_mse = float(np.mean(sq_errs))
            theory_var = theoretical_grad_variance(norms, g_exact, batch_size=b, replace=replace)
            mb_rows.append({
                "sampling": mode,
                "batch_size": b,
                "emp_mse": round(emp_mse, 8),
                "theory_var": round(theory_var, 8),
                "bias_norm": round(math.sqrt(bias_sq), 6),
                "mean_cos_sim": round(float(np.mean(cos_sims)), 5),
            })
    save_csv(OUT_DIR / "minibatch_gradients.csv", mb_rows)

    # 4. Non-uniform gradient estimation: Uniform vs. Optimal IS vs. Biased vs. Mismatched IS
    q_unif = np.full(n_pairs, 1.0 / n_pairs)
    q_opt = norms / np.sum(norms)
    inv_sq = 1.0 / np.maximum(norms ** 2, 1e-6)
    q_bad = inv_sq / np.sum(inv_sq)

    grad_schemes = [
        ("uniform", "Uniform (q = 1/N)", q_unif, True),
        ("optimal_is", "Optimal IS (q ~ ||g_n||)", q_opt, True),
        ("biased_nonuniform", "Biased non-unif (no 1/Nq)", q_opt, False),
        ("mismatched_is", "Mismatched IS (q ~ 1/||g_n||^2)", q_bad, True),
    ]
    rng_g = np.random.default_rng(SEED + 3)
    nu_rows = []
    for sname, _, q_vec, use_w in grad_schemes:
        # Exact single-step theoretical bias when dropping IS weights: E_q[g_i] - g_exact.
        if use_w:
            theory_bias_sq = 0.0
        else:
            p_rows = sm_model.predict_probs()[x_sub]
            diff_all = p_rows.copy()
            diff_all[np.arange(n_pairs), y_sub] -= 1.0
            diff_all *= q_vec[:, None]
            exp_g = np.zeros_like(g_exact)
            np.add.at(exp_g, x_sub, diff_all)
            theory_bias_sq = float(np.sum((exp_g - g_exact) ** 2))

        for b in IS_GRAD_BATCHES:
            g_sum = np.zeros_like(g_exact)
            sq_errs = np.empty(GRAD_TRIALS, dtype=float)
            cos_sims = np.empty(GRAD_TRIALS, dtype=float)
            for t in range(GRAD_TRIALS):
                g_hat = weighted_gradient_estimate(sm_model, x_sub, y_sub, q_vec, batch_size=b, rng=rng_g, use_is_weights=use_w)
                g_sum += g_hat
                sq_errs[t] = float(np.sum((g_hat - g_exact) ** 2))
                hat_norm = float(np.linalg.norm(g_hat))
                cos_sims[t] = float(np.sum(g_hat * g_exact) / (hat_norm * g_exact_norm)) if hat_norm > 0 else 0.0

            g_mean = g_sum / GRAD_TRIALS
            emp_bias_sq = float(np.sum((g_mean - g_exact) ** 2))
            emp_mse = float(np.mean(sq_errs))
            emp_var = max(0.0, emp_mse - emp_bias_sq)
            if use_w:
                theory_var = theoretical_grad_variance(norms, g_exact, batch_size=b, sample_probs=q_vec)
            else:
                theory_var = float(np.sum(q_vec * (norms ** 2)) - np.sum(exp_g ** 2)) / b
            nu_rows.append({
                "scheme": sname,
                "batch_size": b,
                "emp_mse": round(emp_mse, 8),
                "emp_var": round(emp_var, 8),
                "emp_bias_sq": round(emp_bias_sq, 8),
                "theory_var": round(theory_var, 8),
                "theory_bias_sq": round(theory_bias_sq, 8),
                "theory_mse": round(theory_var + theory_bias_sq, 8),
                "mean_cos_sim": round(float(np.mean(cos_sims)), 5),
            })
    save_csv(OUT_DIR / "nonuniform_gradients.csv", nu_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for mode, label, color, marker in [
        ("with_replacement", "With replacement", "tab:blue", "o"),
        ("without_replacement", "Without replacement", "tab:orange", "s"),
    ]:
        sub = [r for r in mb_rows if r["sampling"] == mode and r["theory_var"] > 0]
        bs = [r["batch_size"] for r in sub]
        ax1.loglog(bs, [r["emp_mse"] for r in sub], f"{marker}-", color=color, label=f"{label} (emp)")
        ax1.loglog(bs, [r["theory_var"] for r in sub], "--", color=color, alpha=0.6, label=f"{label} (theory)")
    ax1.axvline(n_pairs, color="gray", ls=":", lw=1)
    ax1.annotate(
        f"B = N ({n_pairs:,}):\nw/o repl. MSE = 0",
        xy=(n_pairs, 5e-5),
        xytext=(1300, 3.5e-5),
        fontsize=7.5,
        arrowprops={"arrowstyle": "->", "color": "tab:orange", "lw": 1.0},
    )
    ax1.set(
        xlabel="Mini-batch size B",
        ylabel=r"Gradient MSE $\mathbb{E}[\|\hat{g} - g\|^2_F]$",
        ylim=(2e-5, 2.0),
        title=f"Exact vs. Mini-batch Gradient (N = {n_pairs:,})",
    )
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(fontsize=7.5)

    scheme_styles = {
        "uniform": ("tab:blue", "o-"),
        "optimal_is": ("tab:green", "s-"),
        "biased_nonuniform": ("tab:purple", "^--"),
        "mismatched_is": ("tab:red", "D-"),
    }
    for sname, label, _, _ in grad_schemes:
        sub = [r for r in nu_rows if r["scheme"] == sname]
        color, fmt = scheme_styles[sname]
        ax2.loglog([r["batch_size"] for r in sub], [r["emp_mse"] for r in sub], fmt, color=color, label=label)
    bias_floor = next(r["theory_bias_sq"] for r in nu_rows if r["scheme"] == "biased_nonuniform")
    ax2.axhline(bias_floor, color="tab:purple", ls=":", lw=1.0, alpha=0.7, label=f"Biased floor ({bias_floor:.1e})")
    ax2.set(xlabel="Mini-batch size B", ylabel=r"Total MSE (Bias$^2$ + Variance)", title="Non-Uniform Gradient Estimation")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=7.5)
    save_fig(fig, OUT_DIR / "gradient_variance.png")

    # 5. Save summary JSON and print key numbers
    norm_cv = float(np.std(norms) / np.mean(norms))
    opt_var_1 = theoretical_grad_variance(norms, g_exact, batch_size=1, sample_probs=q_opt)
    unif_var_1 = theoretical_grad_variance(norms, g_exact, batch_size=1, replace=True)
    bad_var_1 = theoretical_grad_variance(norms, g_exact, batch_size=1, sample_probs=q_bad)

    save_json(OUT_DIR / "summary.json", {
        "config": {
            "seed": SEED, "char_order": CHAR_ORDER, "char_alpha": CHAR_ALPHA,
            "prompt": PROMPT, "mod_target": MOD_TARGET, "rare_target": RARE_TARGET,
            "sample_sizes": SAMPLE_SIZES, "mc_trials": MC_TRIALS, "is_trials": IS_TRIALS,
            "is_tilt": IS_TILT, "is_bad_temp": IS_BAD_TEMP,
            "grad_passages": GRAD_PASSAGES, "grad_pairs": n_pairs,
            "grad_gd_lr": GRAD_GD_LR, "grad_gd_steps": GRAD_GD_STEPS, "grad_trials": GRAD_TRIALS,
        },
        "lln_clt": {"p_true": p_mod, "rmse_log_slope": rmse_slope, "rows": lln_rows},
        "importance_sampling": {"p_true": p_rare, "q_target_probs": q_target_probs, "rows": is_rows},
        "gradient_diagnostics": {
            "train_loss": train_loss_sub,
            "exact_grad_norm": g_exact_norm,
            "per_example_norm_min": float(np.min(norms)),
            "per_example_norm_mean": float(np.mean(norms)),
            "per_example_norm_max": float(np.max(norms)),
            "per_example_norm_cv": norm_cv,
            "single_sample_var_unif": unif_var_1,
            "single_sample_var_opt_is": opt_var_1,
            "single_sample_var_bad_is": bad_var_1,
            "opt_is_var_reduction": 1.0 - opt_var_1 / unif_var_1,
            "bad_is_var_inflation": bad_var_1 / unif_var_1,
        },
        "minibatch_gradients": mb_rows,
        "nonuniform_gradients": nu_rows,
    })

    print(f"\n1) LLN & CLT for P({MOD_TARGET!r} | {PROMPT!r}) = {p_mod:.6f} (log-log RMSE slope = {rmse_slope:.3f}):")
    for r in lln_rows:
        print(f"  N={r['n_samples']:5d} | mean={r['emp_mean']:.5f} bias={r['emp_bias']:+.5f} rmse={r['emp_rmse']:.5f} (se={r['theory_se']:.5f}) zero={r['zero_hit_rate']:.2f} ci95={r['ci95_coverage']:.2f} skew={r['skewness']:+.2f}")

    print(f"\n2) Importance Sampling for P({RARE_TARGET!r} | {PROMPT!r}) = {p_rare:.6f} (N = 1,000):")
    for pname, _, _ in proposals:
        r = n1000[pname]
        print(f"  {pname:<16} | q*={r['q_target']:.5f} mean={r['is_mean']:.5f} rmse={r['is_rmse']:.5f} (se={r['theory_se']:.5f}) ess/N={r['ess_ratio']:.3f} max_w={r['mean_max_weight']:.1f}")

    print(f"\n3) Mini-batch gradient (N={n_pairs:,}, ||g_exact||={g_exact_norm:.4f}, CV(||g_n||)={norm_cv:.3f}):")
    for r in mb_rows:
        if r["batch_size"] in (1, 64, 1024, n_pairs):
            print(f"  {r['sampling']:<19} B={r['batch_size']:4d} | mse={r['emp_mse']:.6f} (thy={r['theory_var']:.6f}) cos={r['mean_cos_sim']:.4f}")

    print(f"\n4) Non-uniform gradient (B=64 and B=4096; optimal IS reduction={1 - opt_var_1/unif_var_1:.1%}, bad IS inflation={bad_var_1/unif_var_1:.2f}x):")
    for r in nu_rows:
        if r["batch_size"] in (64, 4096):
            print(f"  {r['scheme']:<18} B={r['batch_size']:4d} | mse={r['emp_mse']:.6f} var={r['emp_var']:.6f} bias^2={r['emp_bias_sq']:.6f} cos={r['mean_cos_sim']:.4f}")
    print(f"\nSaved all Section 6 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
