"""Section 6: Monte Carlo convergence (LLN/CLT), Importance Sampling, and gradient variance."""

import math
from pathlib import Path

import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm import monte_carlo as mc
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.evaluation import make_prob_fn
from probabilistic_lm.softmax_bigram import (
    SoftmaxBigramModel,
    bigram_count_matrix,
    extract_bigram_pairs,
)
from probabilistic_lm.tokenization import tokenize_chars

OUT_DIR = Path("results/section6")
SEED = 42
CHAR_ORDER = 3
CHAR_ALPHA = 0.1
PROMPT = "ROMEO:\n"
MOD_TARGET = "Th"
RARE_TARGET = "Not"
SAMPLE_SIZES = [10, 100, 1000, 10000]
MC_TRIALS = 500
IS_TRIALS = 200
IS_TILT = 0.4
IS_BAD_TEMP = 1.8
GRAD_PASSAGES = 50
GRAD_GD_LR = 15.0
GRAD_GD_STEPS = 300
BATCH_SIZES = [1, 4, 16, 64, 256, 1024, 4096]
IS_GRAD_BATCHES = [16, 64, 256, 1024, 4096]
GRAD_TRIALS = 300


def summarize_gradient_trials(grads, g_exact):
    g_mean = np.mean(grads, axis=0)
    emp_mse = float(np.mean(np.sum((grads - g_exact) ** 2, axis=(1, 2))))
    mean_err = float(np.linalg.norm(g_mean - g_exact))
    return {"emp_mse": emp_mse, "trial_mean_err_norm": mean_err}


def main():
    data = load_shakespeare()
    cv = data["character"]["vocab"]
    c_tr = data["character"]["train"]

    char_trigram = NGramModel(CHAR_ORDER, len(cv), "bayesian", CHAR_ALPHA).fit(c_tr)
    prob_fn = make_prob_fn(char_trigram)
    prompt_ids = cv.encode(tokenize_chars(PROMPT))
    mod_ids = cv.encode(tokenize_chars(MOD_TARGET))
    rare_ids = cv.encode(tokenize_chars(RARE_TARGET))

    # 1. LLN, CLT, bias, and variance for P("Th" | "ROMEO:\n")
    p_mod = mc.exact_sequence_prob(prob_fn, prompt_ids, mod_ids)
    rng_mc = np.random.default_rng(SEED)
    lln_rows = []
    clt_counts = {}
    lln_paths = []
    for n in SAMPLE_SIZES:
        hits_count = np.empty(MC_TRIALS, dtype=int)
        for t in range(MC_TRIALS):
            seqs, _ = mc.sample_sequences_with_weights(
                prob_fn, prompt_ids, len(mod_ids), n, rng_mc
            )
            hits = np.all(seqs == mod_ids, axis=1)
            hits_count[t] = int(np.sum(hits))
            if n == SAMPLE_SIZES[-1] and t < 3:
                lln_paths.append(hits)
        ests = hits_count / n
        clt_counts[n] = hits_count
        st = mc.trial_summary(ests, p_mod)
        theory_var = p_mod * (1.0 - p_mod) / n
        lln_rows.append({
            "n_samples": n,
            "p_true": p_mod,
            "single_trial_est": float(ests[0]),
            "emp_mean": st["mean"],
            "emp_bias": st["bias"],
            "emp_var": st["var"],
            "theory_var": theory_var,
            "emp_rmse": st["rmse"],
            "theory_se": math.sqrt(theory_var),
            "zero_hit_rate": float(np.mean(ests == 0.0)),
        })
    save_csv(OUT_DIR / "lln_clt.csv", lln_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ns_grid = np.arange(1, SAMPLE_SIZES[-1] + 1)
    for i, hits in enumerate(lln_paths, start=1):
        ax1.plot(ns_grid, np.cumsum(hits) / ns_grid, alpha=0.85, label=f"Trial {i}")
    env = 1.96 * np.sqrt(p_mod * (1.0 - p_mod) / ns_grid)
    ax1.axhline(p_mod, color="black", linestyle="--", label=f"Exact p* = {p_mod:.4f}")
    ax1.fill_between(
        ns_grid,
        np.maximum(0.0, p_mod - env),
        p_mod + env,
        color="gray",
        alpha=0.2,
        label="Approx. 95% pointwise band",
    )
    ax1.set(
        xscale="log",
        xlabel="Sample size N (log scale)",
        ylabel="Empirical probability",
        ylim=(0.0, 0.45),
        title='LLN Convergence: P("Th" | "ROMEO:\\n")',
    )
    ax1.grid(alpha=0.3)
    ax1.legend()

    xs_n = np.array(SAMPLE_SIZES, dtype=float)
    emp_rmses = np.array([r["emp_rmse"] for r in lln_rows])
    rmse_slope = float(np.polyfit(np.log10(xs_n), np.log10(emp_rmses), 1)[0])
    theory_ses = [r["theory_se"] for r in lln_rows]
    ax2.loglog(xs_n, emp_rmses, "o-", label=f"Empirical RMSE (slope={rmse_slope:.2f})")
    ax2.loglog(xs_n, theory_ses, "k--", label=r"Theory $\sqrt{p^*(1-p^*)/N}$ (slope=-0.50)")
    ax2.set(
        xlabel="Sample size N",
        ylabel="RMSE",
        title=f"Monte Carlo Error Scaling ({MC_TRIALS} trials)",
    )
    ax2.grid(alpha=0.3)
    ax2.legend()
    save_fig(fig, OUT_DIR / "lln_convergence.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    z_grid = np.linspace(-4.5, 4.5, 200)
    std_normal = np.exp(-0.5 * z_grid ** 2) / math.sqrt(2.0 * math.pi)
    for ax, n in zip(axes.flat, SAMPLE_SIZES):
        counts = clt_counts[n]
        theory_se = math.sqrt(p_mod * (1.0 - p_mod) / n)
        z = (counts / n - p_mod) / theory_se
        if n <= 100:
            edges = np.arange(counts.min(), counts.max() + 2) - 0.5
            bins = (edges / n - p_mod) / theory_se
        else:
            bins = 22
        ax.hist(z, bins=bins, density=True, alpha=0.65, edgecolor="white")
        ax.plot(z_grid, std_normal, "r-", label=r"$\mathcal{N}(0, 1)$")
        ax.set(xlim=(-4.5, 4.5), xlabel="Standardized Z", ylabel="Density", title=f"N = {n:,}")
        ax.grid(alpha=0.3)
        ax.legend()
    save_fig(fig, OUT_DIR / "clt_histograms.png")

    # 2. Importance Sampling for rare sequence P("Not" | "ROMEO:\n")
    p_rare = mc.exact_sequence_prob(prob_fn, prompt_ids, rare_ids)
    tilted_fn = mc.make_tilted_proposal(prob_fn, rare_ids, tilt=IS_TILT)
    temp_fn = mc.make_temp_proposal(prob_fn, temperature=IS_BAD_TEMP)
    proposals = [
        ("naive_mc", "Naive MC (q = p)", None, "tab:blue"),
        ("tilted_is", f"Tilted IS (tilt={IS_TILT})", tilted_fn, "tab:green"),
        ("mismatched_temp", f"Mismatched IS (T={IS_BAD_TEMP})", temp_fn, "tab:red"),
    ]
    q_target_probs = {}
    for pname, _, prop_fn, _ in proposals:
        if prop_fn is None:
            q_target_probs[pname] = p_rare
        else:
            q_target_probs[pname] = mc.proposal_sequence_prob(prop_fn, prompt_ids, rare_ids)

    is_rows = []
    n1000_ests = {}
    rng_is = np.random.default_rng(SEED + 1)
    for pname, _, prop_fn, _ in proposals:
        q_star = q_target_probs[pname]
        for n in SAMPLE_SIZES:
            is_ests = np.empty(IS_TRIALS)
            for t in range(IS_TRIALS):
                seqs, w = mc.sample_sequences_with_weights(
                    prob_fn, prompt_ids, len(rare_ids), n, rng_is, proposal_fn=prop_fn
                )
                hits = np.all(seqs == rare_ids, axis=1).astype(float)
                is_ests[t] = mc.importance_sampling_estimate(hits, w)
            if n == 1000:
                n1000_ests[pname] = is_ests
            st_is = mc.trial_summary(is_ests, p_rare)
            theory_var = (p_rare ** 2) * (1.0 / q_star - 1.0) / n
            is_rows.append({
                "proposal": pname,
                "n_samples": n,
                "p_true": p_rare,
                "q_target": q_star,
                "is_mean": st_is["mean"],
                "is_bias": st_is["bias"],
                "is_var": st_is["var"],
                "theory_var": theory_var,
                "is_rmse": st_is["rmse"],
                "theory_se": math.sqrt(theory_var),
                "zero_hit_rate": float(np.mean(is_ests == 0.0)),
            })
    save_csv(OUT_DIR / "importance_sampling.csv", is_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for pname, label, _, color in proposals:
        sub = [r for r in is_rows if r["proposal"] == pname]
        ns = [r["n_samples"] for r in sub]
        ax1.loglog(ns, [r["is_rmse"] for r in sub], "o-", color=color, label=label)
        ax1.loglog(ns, [r["theory_se"] for r in sub], "--", color=color, alpha=0.6)
    ax1.set(
        xlabel="Sample size N",
        ylabel="RMSE (solid: empirical, dashed: theory)",
        title='Importance Sampling: P("Not" | "ROMEO:\\n")',
    )
    ax1.grid(alpha=0.3)
    ax1.legend()

    hist_max = max(float(np.max(vals)) for vals in n1000_ests.values())
    shared_bins = np.linspace(0.0, hist_max, 36)
    for pname, label, _, color in proposals:
        ax2.hist(
            n1000_ests[pname],
            bins=shared_bins,
            density=True,
            alpha=0.5,
            color=color,
            label=label,
        )
    ax2.axvline(p_rare, color="black", linestyle="--", label=f"Exact p* = {p_rare:.4f}")
    ax2.set(
        xlabel="Estimated probability at N = 1,000",
        ylabel="Density",
        title=f"Distribution of {IS_TRIALS} IS Estimates (N = 1,000)",
    )
    ax2.grid(alpha=0.3)
    ax2.legend()
    save_fig(fig, OUT_DIR / "importance_sampling.png")

    # 3. Exact full gradient vs. uniform mini-batch estimates on a 50-passage SoftmaxBigramModel
    x_sub, y_sub = extract_bigram_pairs(c_tr[:GRAD_PASSAGES])
    n_pairs = len(x_sub)
    counts_sub = bigram_count_matrix(x_sub, y_sub, len(cv))
    sm_model = SoftmaxBigramModel(len(cv))
    sm_model.fit_gd(counts_sub, lr=GRAD_GD_LR, num_steps=GRAD_GD_STEPS, record_every=GRAD_GD_STEPS)
    train_loss_sub, g_exact = sm_model.loss_and_grad_from_counts(counts_sub)
    g_exact_norm = float(np.linalg.norm(g_exact))
    norms = mc.per_example_grad_norms(sm_model, x_sub, y_sub)

    mb_rows = []
    rng_mb = np.random.default_rng(SEED + 2)
    for replace in (True, False):
        mode = "with_replacement" if replace else "without_replacement"
        for b in BATCH_SIZES + [n_pairs]:
            grads = np.array([
                mc.minibatch_gradient(sm_model, x_sub, y_sub, b, rng_mb, replace=replace)
                for _ in range(GRAD_TRIALS)
            ])
            res = summarize_gradient_trials(grads, g_exact)
            theory_var = mc.theoretical_minibatch_variance(norms, g_exact, b, replace=replace)
            mb_rows.append({
                "sampling": mode,
                "batch_size": b,
                "emp_mse": res["emp_mse"],
                "theory_var": theory_var,
                "trial_mean_err_norm": res["trial_mean_err_norm"],
            })
    save_csv(OUT_DIR / "minibatch_gradients.csv", mb_rows)

    # 4. Non-uniform gradient estimation: Uniform vs. Optimal IS vs. Biased vs. Mismatched IS
    q_unif = np.full(n_pairs, 1.0 / n_pairs)
    q_opt = norms / np.sum(norms)
    q_bad = (1.0 / (norms ** 2)) / np.sum(1.0 / (norms ** 2))

    expected_biased = mc.expected_biased_gradient(sm_model, x_sub, y_sub, q_opt)
    bias_floor = float(np.sum((expected_biased - g_exact) ** 2))
    biased_single_var = float(np.sum(q_opt * (norms ** 2)) - np.sum(expected_biased ** 2))

    grad_schemes = [
        ("uniform", "Uniform (q = 1/N)", q_unif, True, "tab:blue", "o", "-"),
        ("optimal_is", "Optimal IS (q ~ ||g_n||)", q_opt, True, "tab:green", "s", "-"),
        ("biased_nonuniform", "Biased non-unif (no 1/Nq)", q_opt, False, "tab:purple", "^", "--"),
        ("mismatched_is", "Mismatched IS (q ~ 1/||g_n||^2)", q_bad, True, "tab:red", "D", "-"),
    ]
    nu_rows = []
    rng_g = np.random.default_rng(SEED + 3)
    for sname, _, q_vec, use_w, _, _, _ in grad_schemes:
        for b in IS_GRAD_BATCHES:
            grads = np.array([
                mc.weighted_gradient_estimate(
                    sm_model, x_sub, y_sub, q_vec, b, rng_g, use_is_weights=use_w
                )
                for _ in range(GRAD_TRIALS)
            ])
            res = summarize_gradient_trials(grads, g_exact)
            if use_w:
                t_var = mc.theoretical_is_grad_variance(norms, g_exact, q_vec, b)
                t_bias_sq = 0.0
            else:
                t_var = biased_single_var / b
                t_bias_sq = bias_floor
            nu_rows.append({
                "scheme": sname,
                "batch_size": b,
                "emp_mse": res["emp_mse"],
                "theory_mse": t_var + t_bias_sq,
                "theory_bias_sq": t_bias_sq,
                "trial_mean_err_norm": res["trial_mean_err_norm"],
            })
    save_csv(OUT_DIR / "nonuniform_gradients.csv", nu_rows)

    norm_cv = float(np.std(norms) / np.mean(norms))
    opt_var_1 = mc.theoretical_is_grad_variance(norms, g_exact, q_opt, 1)
    unif_var_1 = mc.theoretical_minibatch_variance(norms, g_exact, 1, replace=True)
    bad_var_1 = mc.theoretical_is_grad_variance(norms, g_exact, q_bad, 1)
    opt_reduction = 1.0 - opt_var_1 / unif_var_1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    mb_styles = [
        ("with_replacement", "With replacement", "tab:blue", "o"),
        ("without_replacement", "Without replacement", "tab:orange", "s"),
    ]
    for mode, label, color, marker in mb_styles:
        sub = [r for r in mb_rows if r["sampling"] == mode and r["theory_var"] > 0]
        bs = [r["batch_size"] for r in sub]
        emp_mses = [r["emp_mse"] for r in sub]
        thy_vars = [r["theory_var"] for r in sub]
        ax1.loglog(bs, emp_mses, f"{marker}-", color=color, label=f"{label} (emp)")
        ax1.loglog(bs, thy_vars, "--", color=color, alpha=0.6, label=f"{label} (theory)")
    full_label = f"Full batch N = {n_pairs:,} (w/o repl. MSE = 0)"
    ax1.axvline(n_pairs, color="gray", linestyle=":", label=full_label)
    ax1.set(
        xlabel="Mini-batch size B",
        ylabel=r"Gradient MSE $\mathbb{E}[\|\hat{g} - g\|^2_F]$",
        title=f"Exact vs. Mini-batch Gradient (N = {n_pairs:,})",
    )
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    for sname, label, _, _, color, marker, ls in grad_schemes:
        sub = [r for r in nu_rows if r["scheme"] == sname]
        bs = [r["batch_size"] for r in sub]
        mses = [r["emp_mse"] for r in sub]
        if sname == "uniform":
            ax2.loglog(bs, mses, color=color, marker=marker, linestyle=ls, label=label,
                       markerfacecolor="none", markersize=8, zorder=4)
        else:
            ax2.loglog(bs, mses, color=color, marker=marker, linestyle=ls, label=label)
    ax2.axhline(
        bias_floor,
        color="tab:purple",
        linestyle=":",
        label=f"Biased floor ({bias_floor:.1e})",
    )
    ax2.set(
        xlabel="Mini-batch size B",
        ylabel=r"Total MSE (Bias$^2$ + Variance)",
        title="Non-Uniform Gradient Estimation",
    )
    ax2.grid(alpha=0.3)
    ax2.text(0.04, 0.07, f"Optimal IS: {opt_reduction:.1%} lower variance\nthan uniform",
             transform=ax2.transAxes)
    ax2.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "gradient_variance.png")

    # 5. Save concise headline summary JSON and print compact tables
    save_json(OUT_DIR / "summary.json", {
        "config": {
            "seed": SEED,
            "char_order": CHAR_ORDER,
            "char_alpha": CHAR_ALPHA,
            "prompt": PROMPT,
            "mod_target": MOD_TARGET,
            "rare_target": RARE_TARGET,
            "sample_sizes": SAMPLE_SIZES,
            "mc_trials": MC_TRIALS,
            "is_trials": IS_TRIALS,
            "is_tilt": IS_TILT,
            "is_bad_temp": IS_BAD_TEMP,
            "grad_passages": GRAD_PASSAGES,
            "grad_pairs": n_pairs,
            "grad_gd_lr": GRAD_GD_LR,
            "grad_gd_steps": GRAD_GD_STEPS,
            "grad_trials": GRAD_TRIALS,
        },
        "p_mod": p_mod,
        "rmse_log_slope": rmse_slope,
        "p_rare": p_rare,
        "q_target_probs": q_target_probs,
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
            "opt_is_var_reduction": opt_reduction,
            "bad_is_var_inflation": bad_var_1 / unif_var_1,
            "biased_grad_bias_floor": bias_floor,
        },
    })

    print(
        f"\n1) LLN & CLT for P({MOD_TARGET!r} | {PROMPT!r}) = "
        f"{p_mod:.6f} (slope={rmse_slope:.3f}):"
    )
    for r in lln_rows:
        print(
            f"  N={r['n_samples']:5d} | mean={r['emp_mean']:.5f} "
            f"rmse={r['emp_rmse']:.5f} (se={r['theory_se']:.5f}) zero={r['zero_hit_rate']:.2f}"
        )

    n1000 = {r["proposal"]: r for r in is_rows if r["n_samples"] == 1000}
    print(f"\n2) Importance Sampling for P({RARE_TARGET!r} | {PROMPT!r}) = {p_rare:.6f} (N=1,000):")
    for pname, _, _, _ in proposals:
        r = n1000[pname]
        print(
            f"  {pname:<16} | q*={r['q_target']:.5f} mean={r['is_mean']:.5f} "
            f"rmse={r['is_rmse']:.5f} (se={r['theory_se']:.5f}) zero={r['zero_hit_rate']:.2f}"
        )

    print(f"\n3) Mini-batch gradient (N={n_pairs:,}, ||g||={g_exact_norm:.4f}, CV={norm_cv:.3f}):")
    for r in mb_rows:
        if r["batch_size"] in (1, 64, 1024, n_pairs):
            print(
                f"  {r['sampling']:<19} B={r['batch_size']:4d} | "
                f"mse={r['emp_mse']:.6f} (thy={r['theory_var']:.6f}) "
                f"mean_err={r['trial_mean_err_norm']:.5f}"
            )

    print(
        f"\n4) Non-uniform gradient "
        f"(opt IS -{opt_reduction:.1%}, bad IS {bad_var_1 / unif_var_1:.2f}x):"
    )
    for r in nu_rows:
        if r["batch_size"] in (64, 4096):
            print(
                f"  {r['scheme']:<18} B={r['batch_size']:4d} | "
                f"mse={r['emp_mse']:.6f} (thy={r['theory_mse']:.6f}) "
                f"mean_err={r['trial_mean_err_norm']:.5f}"
            )
    print(f"\nSaved all Section 6 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
