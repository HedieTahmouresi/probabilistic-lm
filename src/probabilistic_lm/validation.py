"""Statistical validation: block paired bootstrap, paired t-test, power, Bonferroni, and McNemar."""

import math
from statistics import NormalDist

import numpy as np
from scipy import stats

from probabilistic_lm.evaluation import make_prob_fn
from probabilistic_lm.tokenization import BOS_ID, EOS_ID

_STD_NORMAL = NormalDist(0.0, 1.0)


def collect_passage_nlls(model, encoded_passages, include_eos=True):
    """Return a list of 1D arrays holding per-token NLL (-ln p) for each non-empty passage."""
    ctx_len = model.order - 1 if hasattr(model, "order") else 1
    use_scalar = hasattr(model, "prob")
    prob_fn = None if use_scalar else make_prob_fn(model)

    passage_nlls = []
    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage)
        if include_eos:
            seq.append(EOS_ID)

        losses = np.empty(len(seq) - ctx_len, dtype=float)
        for idx, pos in enumerate(range(ctx_len, len(seq))):
            history = seq[pos - ctx_len : pos]
            target = seq[pos]
            p = float(model.prob(target, history)) if use_scalar else float(prob_fn(history)[target])
            losses[idx] = math.inf if p <= 0.0 else -math.log(p)
        passage_nlls.append(losses)

    if not passage_nlls:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    return passage_nlls


def block_means(values, block_size):
    """Split a 1D array into non-overlapping blocks of size block_size and return block means.

    Any trailing partial block shorter than block_size is dropped so all blocks have equal size.
    """
    arr = np.asarray(values, dtype=float)
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    n_blocks = len(arr) // block_size
    if n_blocks == 0:
        raise ValueError("Not enough elements for a single block")
    trimmed = arr[: n_blocks * block_size]
    return np.mean(trimmed.reshape(n_blocks, block_size), axis=1)


def paired_bootstrap_ci(losses_a, losses_b, num_resamples=5000, alpha=0.05, weights=None, rng=None):
    """Block-level paired bootstrap percentile CI for Delta = L_A - L_B (negative means A wins)."""
    a = np.asarray(losses_a, dtype=float)
    b = np.asarray(losses_b, dtype=float)
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("losses_a and losses_b must be non-empty and have the same length")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    n = len(a)
    diffs = a - b
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != n or np.any(w <= 0.0):
        raise ValueError("weights must be positive and match losses length")

    weighted_diffs = w * diffs
    observed = float(np.sum(weighted_diffs) / np.sum(w))

    rng = np.random.default_rng() if rng is None else rng
    boot = np.empty(num_resamples, dtype=float)
    for r in range(num_resamples):
        idx = rng.integers(0, n, size=n)
        boot[r] = float(np.sum(weighted_diffs[idx]) / np.sum(w[idx]))

    ci_low, ci_high = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "diff": observed,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se": float(np.std(boot, ddof=1)) if num_resamples > 1 else 0.0,
        "alpha": float(alpha),
        "num_blocks": n,
        "num_resamples": int(num_resamples),
    }


def paired_t_test(losses_a, losses_b, alpha=0.05):
    """Two-sided paired t-test on block differences d_b = L_A(b) - L_B(b)."""
    a = np.asarray(losses_a, dtype=float)
    b = np.asarray(losses_b, dtype=float)
    if len(a) < 2 or len(a) != len(b):
        raise ValueError("Need at least 2 paired blocks of equal length")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    diffs = a - b
    n = len(diffs)
    df = n - 1
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))
    se = sd_diff / math.sqrt(n)

    if sd_diff == 0.0:
        if mean_diff == 0.0:
            t_stat, p_val, cohen_d = 0.0, 1.0, 0.0
        else:
            t_stat = math.copysign(math.inf, mean_diff)
            p_val = 0.0
            cohen_d = math.copysign(math.inf, mean_diff)
        ci_low = ci_high = mean_diff
    else:
        t_stat = mean_diff / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
        cohen_d = mean_diff / sd_diff
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se

    return {
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "se": se,
        "t_stat": t_stat,
        "df": df,
        "p_value": p_val,
        "cohen_d": cohen_d,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def bonferroni_correction(p_values, alpha=0.05):
    """Apply Bonferroni family-wise error control across K tests."""
    p_arr = [float(p) for p in p_values]
    k = len(p_arr)
    if k == 0:
        raise ValueError("p_values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    alpha_adj = alpha / k
    p_adj = [min(1.0, k * p) for p in p_arr]
    reject = [p < alpha_adj for p in p_arr]
    return {
        "num_tests": k,
        "alpha": float(alpha),
        "alpha_adj": alpha_adj,
        "p_adjusted": p_adj,
        "reject": reject,
    }


def paired_test_power(effect_size, sd_diff, n_blocks, alpha=0.05):
    """Two-sided normal-approximation power for a paired difference test."""
    if sd_diff <= 0.0:
        raise ValueError("sd_diff must be positive")
    if n_blocks <= 0:
        raise ValueError("n_blocks must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    z_crit = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    ncp = abs(float(effect_size)) * math.sqrt(n_blocks) / float(sd_diff)
    return _STD_NORMAL.cdf(ncp - z_crit) + _STD_NORMAL.cdf(-ncp - z_crit)


def required_blocks_for_power(effect_size, sd_diff, target_power=0.80, alpha=0.05):
    """Minimum number of paired blocks needed to reach target_power at two-sided level alpha."""
    if effect_size == 0.0:
        raise ValueError("effect_size must be non-zero")
    if sd_diff <= 0.0:
        raise ValueError("sd_diff must be positive")
    if not (0.0 < alpha < 1.0) or not (0.0 < target_power < 1.0):
        raise ValueError("alpha and target_power must be in (0, 1)")

    z_alpha = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_beta = _STD_NORMAL.inv_cdf(target_power)
    n_needed = ((z_alpha + z_beta) * float(sd_diff) / abs(float(effect_size))) ** 2
    return max(2, math.ceil(n_needed))


def _binomial_two_sided_half_p(k, m):
    """Exact two-sided p-value for Binomial(m, 0.5) using log-factorials."""
    if m == 0:
        return 1.0
    low = min(k, m - k)
    log_half_m = -m * math.log(2.0)
    log_m_fact = math.lgamma(m + 1)
    tail = 0.0
    for i in range(low + 1):
        log_pmf = log_m_fact - math.lgamma(i + 1) - math.lgamma(m - i + 1) + log_half_m
        tail += math.exp(log_pmf)
    return min(1.0, 2.0 * tail)


def mcnemar_test(correct_a, correct_b, continuity=True):
    """McNemar's test (exact binomial + asymptotic chi^2_1) for paired binary outcomes."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("correct_a and correct_b must be non-empty and have the same length")

    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n00 = int(np.sum(~a & ~b))
    n_disc = n10 + n01

    if n_disc == 0:
        chi2, p_chi2 = 0.0, 1.0
    else:
        num = max(0.0, abs(n10 - n01) - (1.0 if continuity else 0.0))
        chi2 = (num * num) / n_disc
        p_chi2 = math.erfc(math.sqrt(chi2 / 2.0))

    return {
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "n_discordant": n_disc,
        "chi2": chi2,
        "p_chi2": p_chi2,
        "p_exact": _binomial_two_sided_half_p(n10, n_disc),
        "continuity": bool(continuity),
    }


def lag_autocorrelation(values, max_lag=20):
    """Compute sample autocorrelation rho_k for lags k = 1..max_lag."""
    arr = np.asarray(values, dtype=float)
    centered = arr - np.mean(arr)
    denom = float(np.sum(centered * centered))
    if denom == 0.0:
        return [0.0] * max_lag
    return [float(np.sum(centered[:-k] * centered[k:]) / denom) for k in range(1, max_lag + 1)]


def block_se_and_vif(token_diffs, block_sizes):
    """Compare block-level SE against naive token-level SE (M=1) and compute variance inflation."""
    arr = np.asarray(token_diffs, dtype=float)
    n_tokens = len(arr)
    se_token = float(np.std(arr, ddof=1) / math.sqrt(n_tokens))

    rows = []
    for m in block_sizes:
        means = block_means(arr, m)
        n_blocks = len(means)
        se_block = float(np.std(means, ddof=1) / math.sqrt(n_blocks))
        vif = (se_block / se_token) ** 2 if se_token > 0.0 else 1.0
        rows.append({
            "block_size": int(m),
            "num_blocks": n_blocks,
            "mean_diff": float(np.mean(means)),
            "block_sd": float(np.std(means, ddof=1)),
            "se": se_block,
            "vif": vif,
            "n_eff": n_tokens / vif if vif > 0.0 else float(n_tokens),
        })
    return rows
