"""Monte Carlo estimation, Importance Sampling, and stochastic gradient variance."""

import numpy as np

from probabilistic_lm.evaluation import make_prob_fn


def exact_sequence_prob(model, prompt_ids, target_ids):
    """Compute exact P(target_ids | prompt_ids) = prod_t P(w_t | prompt, w_<t)."""
    prob_fn = make_prob_fn(model)
    history = list(prompt_ids)
    prob = 1.0
    for tid in target_ids:
        prob *= float(prob_fn(history)[tid])
        history.append(tid)
    return prob


def proposal_sequence_prob(proposal_fn, prompt_ids, target_ids):
    """Compute exact Q(target_ids | prompt_ids) for a step-indexed proposal_fn(history, step)."""
    history = list(prompt_ids)
    prob = 1.0
    for step, tid in enumerate(target_ids):
        prob *= float(proposal_fn(tuple(history), step)[tid])
        history.append(tid)
    return prob


def sample_sequences_with_weights(target_model, proposal_fn, prompt_ids, length, num_samples, rng):
    """Draw sequences from proposal_fn and return (sequences, importance_weights)."""
    target_fn = make_prob_fn(target_model)
    prompt = tuple(prompt_ids)
    sequences = np.empty((num_samples, length), dtype=np.int64)
    log_p = np.zeros(num_samples, dtype=float)
    log_q = np.zeros(num_samples, dtype=float)

    # Batch samples by shared prefix so N=10,000 repeated trials run in seconds.
    groups = {(): np.arange(num_samples, dtype=np.int64)}
    for step in range(length):
        next_groups = {}
        for prefix, idx in groups.items():
            history = prompt + prefix
            p_dist = target_fn(history)
            q_dist = proposal_fn(history, step)
            draws = rng.choice(len(q_dist), size=len(idx), p=q_dist)

            sequences[idx, step] = draws
            p_vals = p_dist[draws]
            pos = p_vals > 0.0
            log_p[idx[pos]] += np.log(p_vals[pos])
            log_p[idx[~pos]] = -np.inf
            log_q[idx] += np.log(q_dist[draws])

            if step + 1 < length:
                for tok in np.unique(draws):
                    next_groups[prefix + (int(tok),)] = idx[draws == tok]
        groups = next_groups

    weights = np.zeros(num_samples, dtype=float)
    valid = np.isfinite(log_p)
    weights[valid] = np.exp(log_p[valid] - log_q[valid])
    return sequences, weights


def make_model_proposal(model):
    """Wrap a model as a step-indexed proposal q_t = p_t (standard Monte Carlo)."""
    prob_fn = make_prob_fn(model)
    return lambda history, step: prob_fn(history)


def make_tilted_proposal(model, target_ids, tilt):
    """Build a mixture proposal q_t = (1 - tilt) * p_t + tilt * one_hot(target_ids[t])."""
    if not (0.0 <= tilt < 1.0):
        raise ValueError("tilt must be in [0, 1)")
    prob_fn = make_prob_fn(model)

    def proposal(history, step):
        q = (1.0 - tilt) * prob_fn(history)
        q[target_ids[step]] += tilt
        return q

    return proposal


def make_temp_proposal(model, temperature):
    """Build a temperature-scaled proposal q_t(w) proportional to p_t(w)^(1 / temperature)."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    prob_fn = make_prob_fn(model)

    def proposal(history, step):
        p = prob_fn(history)
        q = np.zeros_like(p)
        pos = p > 0.0
        scaled = np.log(p[pos]) / temperature
        scaled -= np.max(scaled)
        exp_vals = np.exp(scaled)
        q[pos] = exp_vals / np.sum(exp_vals)
        return q

    return proposal


def importance_sampling_estimate(f_vals, weights):
    """Compute standard unbiased Importance Sampling estimate (1 / N) * sum(w_i * f_i)."""
    f_arr = np.asarray(f_vals, dtype=float)
    w_arr = np.asarray(weights, dtype=float)
    return float(np.mean(w_arr * f_arr))


def self_normalized_is_estimate(f_vals, weights):
    """Compute self-normalized IS estimate sum(w_i * f_i) / sum(w_i)."""
    f_arr = np.asarray(f_vals, dtype=float)
    w_arr = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w_arr))
    if w_sum == 0.0:
        raise ValueError("Importance weights sum to zero")
    return float(np.sum(w_arr * f_arr) / w_sum)


def effective_sample_size(weights):
    """Compute Kish Effective Sample Size: (sum w_i)^2 / sum(w_i^2)."""
    w_arr = np.asarray(weights, dtype=float)
    denom = float(np.sum(w_arr ** 2))
    if denom == 0.0:
        return 0.0
    return float((np.sum(w_arr) ** 2) / denom)


def trial_summary(estimates, true_value):
    """Summarize repeated-trial bias, variance, RMSE, skewness, and excess kurtosis."""
    est = np.asarray(estimates, dtype=float)
    mean = float(np.mean(est))
    centered = est - mean
    var = float(np.var(est, ddof=1)) if len(est) > 1 else 0.0
    std = float(np.sqrt(var))
    rmse = float(np.sqrt(np.mean((est - true_value) ** 2)))
    pop_std = float(np.std(est))
    if pop_std > 0.0:
        z = centered / pop_std
        skew = float(np.mean(z ** 3))
        excess_kurt = float(np.mean(z ** 4) - 3.0)
    else:
        skew, excess_kurt = 0.0, 0.0
    return {
        "mean": mean,
        "bias": mean - float(true_value),
        "var": var,
        "std": std,
        "rmse": rmse,
        "skewness": skew,
        "excess_kurtosis": excess_kurt,
    }


def per_example_grad_norms(model, x, y):
    """Compute ||g_n(W)||_F = ||p(x_n) - e_{y_n}||_2 for each SoftmaxBigram pair."""
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    diff = model.predict_probs()[x]
    diff[np.arange(len(x)), y] -= 1.0
    return np.linalg.norm(diff, axis=1)


def minibatch_gradient(model, x, y, batch_size, rng, replace=False):
    """Estimate the full gradient using a uniform mini-batch of size batch_size."""
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    idx = rng.choice(len(x), size=batch_size, replace=replace)
    _, grad = model.loss_and_grad(x[idx], y[idx])
    return grad


def weighted_gradient_estimate(model, x, y, sample_probs, batch_size, rng, use_is_weights=True):
    """Estimate the gradient under non-uniform sampling q, with or without 1/(N*q_i) IS weights."""
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    q = np.asarray(sample_probs, dtype=float)
    n = len(x)

    idx = rng.choice(n, size=batch_size, replace=True, p=q)
    xb, yb = x[idx], y[idx]

    # Row-wise gradient for each sampled pair is (p - e_y), scaled by 1 / (N * q_i) if IS-weighted.
    diff = model.predict_probs()[xb]
    diff[np.arange(batch_size), yb] -= 1.0
    if use_is_weights:
        weights = 1.0 / (n * q[idx])
        diff *= weights[:, None]

    grad = np.zeros_like(model.W)
    np.add.at(grad, xb, diff / batch_size)
    return grad


def theoretical_grad_variance(norms, exact_grad, batch_size, sample_probs=None, replace=True):
    """Compute exact E[||g_hat - g_exact||_F^2] for uniform or IS-weighted mini-batch gradients."""
    norms = np.asarray(norms, dtype=float)
    n = len(norms)
    g_exact_sq = float(np.sum(np.asarray(exact_grad, dtype=float) ** 2))

    if sample_probs is None:
        single_var = float(np.mean(norms ** 2)) - g_exact_sq
        if replace:
            return single_var / batch_size
        if batch_size > n:
            raise ValueError("batch_size cannot exceed n without replacement")
        if batch_size == n:
            return 0.0
        fpc = (n - batch_size) / (n - 1)
        return fpc * single_var / batch_size

    if not replace:
        raise ValueError("Non-uniform gradient variance assumes sampling with replacement")
    q = np.asarray(sample_probs, dtype=float)
    second_moment = float(np.sum((norms ** 2) / q) / (n ** 2))
    return (second_moment - g_exact_sq) / batch_size


def nonuniform_gradient_moments(model, x, y, sample_probs, exact_grad, batch_size, use_is_weights=True):
    """Compute exact theoretical (variance, bias_sq) for non-uniform mini-batch gradients."""
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    q = np.asarray(sample_probs, dtype=float)
    norms = per_example_grad_norms(model, x, y)

    if use_is_weights:
        var = theoretical_grad_variance(norms, exact_grad, batch_size, sample_probs=q, replace=True)
        return var, 0.0

    diff = model.predict_probs()[x]
    diff[np.arange(len(x)), y] -= 1.0
    diff *= q[:, None]
    expected_grad = np.zeros_like(exact_grad, dtype=float)
    np.add.at(expected_grad, x, diff)

    bias_sq = float(np.sum((expected_grad - exact_grad) ** 2))
    single_var = float(np.sum(q * (norms ** 2)) - np.sum(expected_grad ** 2))
    return single_var / batch_size, bias_sq
