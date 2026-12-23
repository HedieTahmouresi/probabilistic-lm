"""Section 6: Monte Carlo convergence (LLN/CLT), Importance Sampling, and gradient variance."""

import math
from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm import monte_carlo as mc
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.evaluation import make_prob_fn
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel, bigram_count_matrix, extract_bigram_pairs
from probabilistic_lm.tokenization import tokenize_chars

OUT_DIR = Path("results/section6")
SEED = 42
CHAR_ORDER, CHAR_ALPHA = 3, 0.1
PROMPT, MOD_TARGET, RARE_TARGET = "ROMEO:\n", "Th", "Not"
SAMPLE_SIZES = [10, 100, 1000, 10000]
MC_TRIALS, IS_TRIALS = 500, 200
IS_TILT, IS_BAD_TEMP = 0.4, 1.8
GRAD_PASSAGES, GRAD_GD_LR, GRAD_GD_STEPS = 50, 15.0, 300
BATCH_SIZES = [1, 4, 16, 64, 256, 1024, 4096]
IS_GRAD_BATCHES = [16, 64, 256, 1024, 4096]
GRAD_TRIALS = 300


def run_gradient_trials(draw_fn, g_exact, num_trials):
    """Run repeated gradient trials and separate sample variance from raw and unbiased bias^2."""
    grads = np.array([draw_fn() for _ in range(num_trials)])
    g_mean = np.mean(grads, axis=0)
    sample_var = float(np.sum((grads - g_mean) ** 2) / (num_trials - 1))
    raw_bias_sq = float(np.sum((g_mean - g_exact) ** 2))
    emp_mse = float(np.mean(np.sum((grads - g_exact) ** 2, axis=(1, 2))))

    g_exact_norm = float(np.linalg.norm(g_exact))
    hat_norms = np.linalg.norm(grads, axis=(1, 2))
    dots = np.sum(grads * g_exact, axis=(1, 2))
    cos_sims = np.zeros(num_trials)
    nz = hat_norms > 0
    cos_sims[nz] = dots[nz] / (hat_norms[nz] * g_exact_norm)
    return {
        "emp_mse": emp_mse,
        "sample_var": sample_var,
        "raw_bias_sq": raw_bias_sq,
        "unbiased_bias_sq": raw_bias_sq - sample_var / num_trials,
        "trial_mean_err_norm": math.sqrt(raw_bias_sq),
        "mean_cos_sim": float(np.mean(cos_sims)),
    }


def main():
    data = load_shakespeare()
    cv, c_tr = data["character"]["vocab"], data["character"]["train"]

    char_trigram = NGramModel(CHAR_ORDER, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr)
    prob_fn = make_prob_fn(char_trigram)
    prompt_ids = cv.encode(tokenize_chars(PROMPT))
    mod_ids = cv.encode(tokenize_chars(MOD_TARGET))
    rare_ids = cv.encode(tokenize_chars(RARE_TARGET))

    # 1. LLN, CLT, bias, and variance for P("Th" | "ROMEO:\n")
    p_mod = mc.exact_sequence_prob(prob_fn, prompt_ids, mod_ids)
    model_prop = mc.make_model_proposal(prob_fn)
    rng_mc = np.random.default_rng(SEED)

    lln_rows, clt_zscores = [], {}
    for n in SAMPLE_SIZES:
        ests = np.empty(MC_TRIALS)
        for t in range(MC_TRIALS):
            seqs, _ = mc.sample_sequences_with_weights(prob_fn, model_prop, prompt_ids, len(mod_ids), n, rng_mc)
            ests[t] = float(np.mean(np.all(seqs == mod_ids, axis=1)))
        st = mc.trial_summary(ests, p_mod)
        theory_var = p_mod * (1.0 - p_mod) / n
        theory_se = math.sqrt(theory_var)
        se_hat = np.sqrt(ests * (1.0 - ests) / n)
        ci_hit = (ests - 1.96 * se_hat <= p_mod) & (p_mod <= ests + 1.96 * se_hat)
        clt_zscores[n] = (ests - p_mod) / theory_se
        lln_rows.append({
            "n_samples": n, "p_true": round(p_mod, 6), "single_trial_est": round(float(ests[0]), 6),
            "emp_mean": round(st["mean"], 6), "emp_bias": round(st["bias"], 6),
            "emp_var": round(st["var"], 8), "theory_var": round(theory_var, 8),
            "emp_rmse": round(st["rmse"], 6), "theory_se": round(theory_se, 6),
            "zero_hit_rate": round(float(np.mean(ests == 0.0)), 4), "ci95_coverage": round(float(np.mean(ci_hit)), 4),
            "skewness": round(st["skewness"], 4), "excess_kurtosis": round(st["excess_kurtosis"], 4),
        })
    save_csv(OUT_DIR / "lln_clt.csv", lln_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ns_grid = np.arange(1, SAMPLE_SIZES[-1] + 1)
    for offset in range(3):
        rng_path = np.random.default_rng(SEED + 100 + offset)
        seqs, _ = mc.sample_sequences_with_weights(prob_fn, model_prop, prompt_ids, len(mod_ids), SAMPLE_SIZES[-1], rng_path)
        ax1.plot(ns_grid, np.cumsum(np.all(seqs == mod_ids, axis=1)) / ns_grid, lw=1.2, alpha=0.85, label=f"Seed {SEED + 100 + offset}")
    env = 1.96 * np.sqrt(p_mod * (1.0 - p_mod) / ns_grid)
    ax1.axhline(p_mod, color="black", ls="--", lw=1.2, label=f"Exact p* = {p_mod:.4f}")
    ax1.fill_between(ns_grid, np.maximum(0.0, p_mod - env), p_mod + env, color="gray", alpha=0.18, label="95% envelope")
    ax1.set(xscale="log", xlabel="Sample size N (log scale)", ylabel="Empirical probability",
            ylim=(0.0, 0.45), title='LLN Convergence: P("Th" | "ROMEO:\\n")')
    ax1.legend(fontsize=8)

    xs_n = np.array(SAMPLE_SIZES, dtype=float)
    emp_rmses = np.array([r["emp_rmse"] for r in lln_rows])
    rmse_slope = float(np.polyfit(np.log10(xs_n), np.log10(emp_rmses), 1)[0])
    ax2.loglog(xs_n, emp_rmses, "o-", color="tab:blue", label=f"Empirical RMSE (slope={rmse_slope:.2f})")
    ax2.loglog(xs_n, [r["theory_se"] for r in lln_rows], "k--", label=r"Theory $\sqrt{p^*(1-p^*)/N}$ (slope=-0.50)")
    ax2.set(xlabel="Sample size N", ylabel="RMSE", title=f"Monte Carlo Error Scaling ({MC_TRIALS} trials)")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "lln_convergence.png")

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2))
    z_grid = np.linspace(-3.5, 4.0, 200)
    std_normal = np.exp(-0.5 * z_grid ** 2) / math.sqrt(2.0 * math.pi)
    for ax, n, row in zip(axes.flat, SAMPLE_SIZES, lln_rows):
        z = clt_zscores[n]
        if n <= 100:
            theory_se = math.sqrt(p_mod * (1.0 - p_mod) / n)
            k_min = int(round((z.min() * theory_se + p_mod) * n))
            k_max = int(round((z.max() * theory_se + p_mod) * n))
            bins = ((np.arange(k_min, k_max + 2) - 0.5) / n - p_mod) / theory_se
        else:
            bins = 22
        ax.hist(z, bins=bins, density=True, alpha=0.65, color="tab:blue", edgecolor="white")
        ax.plot(z_grid, std_normal, "r-", lw=1.6, label=r"$\mathcal{N}(0, 1)$")
        ax.set(xlim=(-3.5, 4.0), xlabel="Standardized Z", ylabel="Density",
               title=f"N = {n:,} (skew={row['skewness']:+.2f}, kurt={row['excess_kurtosis']:+.2f})")
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "clt_histograms.png")

    # 2. Importance Sampling for rare sequence P("Not" | "ROMEO:\n")
    p_rare = mc.exact_sequence_prob(prob_fn, prompt_ids, rare_ids)
    proposals = [
        ("naive_mc", "Naive MC (q = p)", model_prop),
        ("tilted_is", f"Tilted IS (tilt={IS_TILT})", mc.make_tilted_proposal(prob_fn, rare_ids, tilt=IS_TILT)),
        ("mismatched_temp", f"Mismatched IS (T={IS_BAD_TEMP})", mc.make_temp_proposal(prob_fn, temperature=IS_BAD_TEMP)),
    ]
    q_target_probs = {p: mc.proposal_sequence_prob(fn, prompt_ids, rare_ids) for p, _, fn in proposals}

    is_rows, rng_is = [], np.random.default_rng(SEED + 1)
    for pname, _, prop_fn in proposals:
        q_star = q_target_probs[pname]
        for n in SAMPLE_SIZES:
            is_ests = np.empty(IS_TRIALS)
            snis_ests = np.empty(IS_TRIALS)
            ess_vals = np.empty(IS_TRIALS)
            max_w = np.empty(IS_TRIALS)
            for t in range(IS_TRIALS):
                seqs, w = mc.sample_sequences_with_weights(prob_fn, prop_fn, prompt_ids, len(rare_ids), n, rng_is)
                hits = np.all(seqs == rare_ids, axis=1).astype(float)
                is_ests[t] = mc.importance_sampling_estimate(hits, w)
                snis_ests[t] = mc.self_normalized_is_estimate(hits, w)
                ess_vals[t], max_w[t] = mc.effective_sample_size(w), float(np.max(w))
            st_is, st_snis = mc.trial_summary(is_ests, p_rare), mc.trial_summary(snis_ests, p_rare)
            theory_var = (p_rare ** 2) * (1.0 / q_star - 1.0) / n
            is_rows.append({
                "proposal": pname, "n_samples": n, "p_true": round(p_rare, 6), "q_target": round(q_star, 6),
                "is_mean": round(st_is["mean"], 6), "is_bias": round(st_is["bias"], 6),
                "is_var": round(st_is["var"], 10), "theory_var": round(theory_var, 10),
                "is_rmse": round(st_is["rmse"], 6), "theory_se": round(math.sqrt(theory_var), 6),
                "snis_mean": round(st_snis["mean"], 6), "snis_bias": round(st_snis["bias"], 6),
                "snis_rmse": round(st_snis["rmse"], 6), "zero_hit_rate": round(float(np.mean(is_ests == 0.0)), 4),
                "mean_ess": round(float(np.mean(ess_vals)), 2), "ess_ratio": round(float(np.mean(ess_vals) / n), 4),
                "mean_max_weight": round(float(np.mean(max_w)), 3),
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
    ess_ratios = [n1000[p]["ess_ratio"] for p, _, _ in proposals]
    var_ratios = [n1000[p]["is_var"] / n1000["naive_mc"]["is_var"] for p, _, _ in proposals]
    x_pos = np.arange(len(proposals))
    bars_ess = ax2.bar(x_pos - 0.18, ess_ratios, 0.35, color="tab:purple", label="ESS / N")
    bars_var = ax2.bar(x_pos + 0.18, var_ratios, 0.35, color="tab:orange", label="Var / Var(Naive MC)")
    for bar, val in zip(bars_ess, ess_ratios):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
    for bar, val in zip(bars_var, var_ratios):
        lbl = f"{val:.2f}x" if val >= 0.5 else f"{val:.3f}x"
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.15, lbl, ha="center", va="bottom", fontsize=7.5)
    ax2.set(yscale="log", ylim=(0.01, 6.0), xticks=x_pos, ylabel="Ratio (log scale)", title="Diagnostics at N = 1,000")
    ax2.set_xticklabels([label.replace(" (", "\n(") for _, label, _ in proposals], fontsize=8)
    ax2.axhline(1.0, color="gray", ls=":", lw=1)
    ax2.legend(fontsize=8, loc="upper left")
    save_fig(fig, OUT_DIR / "importance_sampling.png")

    # 3. Exact full gradient vs. uniform mini-batch estimates on a 50-passage SoftmaxBigramModel
    x_sub, y_sub = extract_bigram_pairs(c_tr[:GRAD_PASSAGES])
    n_pairs = len(x_sub)
    counts_sub = bigram_count_matrix(x_sub, y_sub, len(cv))
    safe_lr_bound = float(4.0 * n_pairs / counts_sub.sum(axis=1).max())

    sm_model = SoftmaxBigramModel(len(cv))
    sm_model.fit_gd(counts_sub, lr=GRAD_GD_LR, num_steps=GRAD_GD_STEPS, record_every=GRAD_GD_STEPS)
    train_loss_sub, g_exact = sm_model.loss_and_grad_from_counts(counts_sub)
    g_exact_norm = float(np.linalg.norm(g_exact))
    norms = mc.per_example_grad_norms(sm_model, x_sub, y_sub)

    mb_rows, rng_mb = [], np.random.default_rng(SEED + 2)
    for replace in (True, False):
        mode = "with_replacement" if replace else "without_replacement"
        for b in BATCH_SIZES + [n_pairs]:
            res = run_gradient_trials(
                lambda: mc.minibatch_gradient(sm_model, x_sub, y_sub, b, rng_mb, replace=replace),
                g_exact,
                GRAD_TRIALS,
            )
            mb_rows.append({
                "sampling": mode,
                "batch_size": b,
                "emp_mse": round(res["emp_mse"], 8),
                "theory_var": round(mc.theoretical_grad_variance(norms, g_exact, b, replace=replace), 8),
                "trial_mean_err_norm": round(res["trial_mean_err_norm"], 6),
                "mean_cos_sim": round(res["mean_cos_sim"], 5),
            })
    save_csv(OUT_DIR / "minibatch_gradients.csv", mb_rows)

    # 4. Non-uniform gradient estimation: Uniform vs. Optimal IS vs. Biased vs. Mismatched IS
    q_unif = np.full(n_pairs, 1.0 / n_pairs)
    q_opt = norms / np.sum(norms)
    q_bad = (1.0 / np.maximum(norms ** 2, 1e-6))
    q_bad /= np.sum(q_bad)
    grad_schemes = [
        ("uniform", "Uniform (q = 1/N)", q_unif, True),
        ("optimal_is", "Optimal IS (q ~ ||g_n||)", q_opt, True),
        ("biased_nonuniform", "Biased non-unif (no 1/Nq)", q_opt, False),
        ("mismatched_is", "Mismatched IS (q ~ 1/||g_n||^2)", q_bad, True),
    ]
    nu_rows, rng_g = [], np.random.default_rng(SEED + 3)
    for sname, _, q_vec, use_w in grad_schemes:
        for b in IS_GRAD_BATCHES:
            res = run_gradient_trials(
                lambda: mc.weighted_gradient_estimate(
                    sm_model, x_sub, y_sub, q_vec, b, rng_g, use_is_weights=use_w
                ),
                g_exact,
                GRAD_TRIALS,
            )
            t_var, t_bias_sq = mc.nonuniform_gradient_moments(sm_model, x_sub, y_sub, q_vec, g_exact, b, use_is_weights=use_w)
            nu_rows.append({
                "scheme": sname, "batch_size": b, "emp_mse": round(res["emp_mse"], 8),
                "sample_var": round(res["sample_var"], 8), "raw_bias_sq": round(res["raw_bias_sq"], 8),
                "unbiased_bias_sq": round(res["unbiased_bias_sq"], 8), "theory_var": round(t_var, 8),
                "theory_bias_sq": round(t_bias_sq, 8), "theory_mse": round(t_var + t_bias_sq, 8),
                "mean_cos_sim": round(res["mean_cos_sim"], 5),
            })
    save_csv(OUT_DIR / "nonuniform_gradients.csv", nu_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for mode, label, color, marker in [("with_replacement", "With replacement", "tab:blue", "o"), ("without_replacement", "Without replacement", "tab:orange", "s")]:
        sub = [r for r in mb_rows if r["sampling"] == mode and r["theory_var"] > 0]
        bs = [r["batch_size"] for r in sub]
        ax1.loglog(bs, [r["emp_mse"] for r in sub], f"{marker}-", color=color, label=f"{label} (emp)")
        ax1.loglog(bs, [r["theory_var"] for r in sub], "--", color=color, alpha=0.6, label=f"{label} (theory)")
    ax1.axvline(n_pairs, color="gray", ls=":", lw=1)
    ax1.annotate(f"B = N ({n_pairs:,}):\nw/o repl. MSE = 0", xy=(n_pairs, 4e-5), xytext=(120, 4e-5),
                 va="center", fontsize=7.5, arrowprops={"arrowstyle": "->", "color": "tab:orange", "lw": 1.0})
    ax1.set(xlabel="Mini-batch size B", ylabel=r"Gradient MSE $\mathbb{E}[\|\hat{g} - g\|^2_F]$",
            ylim=(2e-5, 2.0), title=f"Exact vs. Mini-batch Gradient (N = {n_pairs:,})")
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(fontsize=7.5)

    styles = {"uniform": ("tab:blue", "o-"), "optimal_is": ("tab:green", "s-"),
              "biased_nonuniform": ("tab:purple", "^--"), "mismatched_is": ("tab:red", "D-")}
    for sname, label, _, _ in grad_schemes:
        sub = [r for r in nu_rows if r["scheme"] == sname]
        color, fmt = styles[sname]
        ax2.loglog([r["batch_size"] for r in sub], [r["emp_mse"] for r in sub], fmt, color=color, label=label)
    bias_floor = next(r["theory_bias_sq"] for r in nu_rows if r["scheme"] == "biased_nonuniform")
    ax2.axhline(bias_floor, color="tab:purple", ls=":", lw=1.0, alpha=0.7, label=f"Biased floor ({bias_floor:.1e})")
    ax2.set(xlabel="Mini-batch size B", ylabel=r"Total MSE (Bias$^2$ + Variance)", title="Non-Uniform Gradient Estimation")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=7.5)
    save_fig(fig, OUT_DIR / "gradient_variance.png")

    # 5. Save summary JSON and print compact tables
    norm_cv = float(np.std(norms) / np.mean(norms))
    opt_var_1 = mc.theoretical_grad_variance(norms, g_exact, 1, sample_probs=q_opt)
    unif_var_1 = mc.theoretical_grad_variance(norms, g_exact, 1, replace=True)
    bad_var_1 = mc.theoretical_grad_variance(norms, g_exact, 1, sample_probs=q_bad)
    save_json(OUT_DIR / "summary.json", {
        "config": {
            "seed": SEED, "char_order": CHAR_ORDER, "char_alpha": CHAR_ALPHA,
            "prompt": PROMPT, "mod_target": MOD_TARGET, "rare_target": RARE_TARGET,
            "sample_sizes": SAMPLE_SIZES, "mc_trials": MC_TRIALS, "is_trials": IS_TRIALS,
            "is_tilt": IS_TILT, "is_bad_temp": IS_BAD_TEMP, "grad_passages": GRAD_PASSAGES,
            "grad_pairs": n_pairs, "grad_gd_lr": GRAD_GD_LR, "grad_gd_steps": GRAD_GD_STEPS, "grad_trials": GRAD_TRIALS,
        },
        "lln_clt": {"p_true": p_mod, "rmse_log_slope": rmse_slope, "rows": lln_rows},
        "importance_sampling": {"p_true": p_rare, "q_target_probs": q_target_probs, "rows": is_rows},
        "gradient_diagnostics": {
            "train_loss": train_loss_sub, "safe_lr_bound": safe_lr_bound, "exact_grad_norm": g_exact_norm,
            "per_example_norm_min": float(np.min(norms)), "per_example_norm_mean": float(np.mean(norms)),
            "per_example_norm_max": float(np.max(norms)), "per_example_norm_cv": norm_cv,
            "single_sample_var_unif": unif_var_1, "single_sample_var_opt_is": opt_var_1,
            "single_sample_var_bad_is": bad_var_1, "opt_is_var_reduction": 1.0 - opt_var_1 / unif_var_1,
            "bad_is_var_inflation": bad_var_1 / unif_var_1,
        },
        "minibatch_gradients": mb_rows, "nonuniform_gradients": nu_rows,
    })

    print(f"\n1) LLN & CLT for P({MOD_TARGET!r} | {PROMPT!r}) = {p_mod:.6f} (slope={rmse_slope:.3f}):")
    for r in lln_rows:
        print(f"  N={r['n_samples']:5d} | mean={r['emp_mean']:.5f} bias={r['emp_bias']:+.5f} rmse={r['emp_rmse']:.5f} (se={r['theory_se']:.5f}) zero={r['zero_hit_rate']:.2f} ci95={r['ci95_coverage']:.2f} skew={r['skewness']:+.2f}")
    print(f"\n2) Importance Sampling for P({RARE_TARGET!r} | {PROMPT!r}) = {p_rare:.6f} (N=1,000):")
    for pname, _, _ in proposals:
        r = n1000[pname]
        print(f"  {pname:<16} | q*={r['q_target']:.5f} mean={r['is_mean']:.5f} rmse={r['is_rmse']:.5f} (se={r['theory_se']:.5f}) ess/N={r['ess_ratio']:.3f} max_w={r['mean_max_weight']:.1f}")
    print(f"\n3) Mini-batch gradient (N={n_pairs:,}, safe_lr={safe_lr_bound:.2f}, ||g||={g_exact_norm:.4f}, CV={norm_cv:.3f}):")
    for r in mb_rows:
        if r["batch_size"] in (1, 64, 1024, n_pairs):
            print(f"  {r['sampling']:<19} B={r['batch_size']:4d} | mse={r['emp_mse']:.6f} (thy={r['theory_var']:.6f}) cos={r['mean_cos_sim']:.4f}")
    print(f"\n4) Non-uniform gradient (opt IS reduction={1 - opt_var_1/unif_var_1:.1%}, bad IS={bad_var_1/unif_var_1:.2f}x):")
    for r in nu_rows:
        if r["batch_size"] in (64, 4096):
            print(f"  {r['scheme']:<18} B={r['batch_size']:4d} | mse={r['emp_mse']:.6f} var={r['sample_var']:.6f} raw_b2={r['raw_bias_sq']:.2e} unb_b2={r['unbiased_bias_sq']:+.2e} cos={r['mean_cos_sim']:.4f}")
    print(f"\nSaved all Section 6 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
