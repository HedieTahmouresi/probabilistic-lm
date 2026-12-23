"""Monte Carlo estimation, Importance Sampling, and stochastic gradient variance."""

import numpy as np

from probabilistic_lm.evaluation import make_prob_fn
from probabilistic_lm.softmax_bigram import softmax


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


def sample_sequences_with_weights(
    target_model, prompt_ids, length, num_samples, rng, proposal_fn=None
):
    """Draw sequences from proposal_fn (or target_model if None) and return (sequences, weights)."""
    target_fn = make_prob_fn(target_model)
    prompt = tuple(prompt_ids)
    sequences = np.empty((num_samples, length), dtype=np.int64)
    weights = np.ones(num_samples, dtype=float)

    # Batch samples that share the same generated prefix so large N x trials stays fast.
    prefix_groups = {(): np.arange(num_samples, dtype=np.int64)}
    for step in range(length):
        next_groups = {}
        for prefix, idx in prefix_groups.items():
            history = prompt + prefix
            p_dist = target_fn(history)
            if proposal_fn is None:
                draws = rng.choice(len(p_dist), size=len(idx), p=p_dist)
            else:
                q_dist = proposal_fn(history, step)
                draws = rng.choice(len(q_dist), size=len(idx), p=q_dist)
                weights[idx] *= p_dist[draws] / q_dist[draws]

            sequences[idx, step] = draws
            if step + 1 < length:
                for tok in np.unique(draws):
                    mask = draws == tok
                    next_groups[prefix + (int(tok),)] = idx[mask]
        prefix_groups = next_groups

    return sequences, weights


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
        q[pos] = softmax(np.log(p[pos]), temperature=temperature)
        return q

    return proposal


def importance_sampling_estimate(f_vals, weights):
    """Compute unbiased Importance Sampling estimate (1 / N) * sum(w_i * f_i)."""
    w = np.asarray(weights, dtype=float)
    f = np.asarray(f_vals, dtype=float)
    return float(np.mean(w * f))


def trial_summary(estimates, true_value):
    """Summarize repeated-trial mean, bias, variance, std, and RMSE."""
    est = np.asarray(estimates, dtype=float)
    mean = float(np.mean(est))
    var = float(np.var(est, ddof=1)) if len(est) > 1 else 0.0
    return {
        "mean": mean,
        "bias": mean - float(true_value),
        "var": var,
        "std": float(np.sqrt(var)),
        "rmse": float(np.sqrt(np.mean((est - true_value) ** 2))),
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


def weighted_gradient_estimate(
    model, x, y, sample_probs, batch_size, rng, use_is_weights=True
):
    """Estimate the gradient under non-uniform sampling q, with or without 1/(N*q_i) weights."""
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    q = np.asarray(sample_probs, dtype=float)
    n = len(x)
    idx = rng.choice(n, size=batch_size, replace=True, p=q)

    diff = model.predict_probs()[x[idx]]
    diff[np.arange(batch_size), y[idx]] -= 1.0
    if use_is_weights:
        diff *= (1.0 / (n * q[idx]))[:, None]

    grad = np.zeros_like(model.W)
    np.add.at(grad, x[idx], diff / batch_size)
    return grad


def expected_biased_gradient(model, x, y, sample_probs):
    """Compute E_q[g_i(W)] = sum_n q_n * g_n(W) for non-uniform sampling without IS weights."""
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    q = np.asarray(sample_probs, dtype=float)
    diff = model.predict_probs()[x]
    diff[np.arange(len(x)), y] -= 1.0
    grad = np.zeros_like(model.W)
    np.add.at(grad, x, diff * q[:, None])
    return grad


def theoretical_minibatch_variance(norms, exact_grad, batch_size, replace=True):
    """Compute exact E[||g_hat - g_exact||_F^2] for a uniform mini-batch of size B."""
    norms = np.asarray(norms, dtype=float)
    n = len(norms)
    g_exact_sq = float(np.sum(np.asarray(exact_grad, dtype=float) ** 2))
    single_var = float(np.mean(norms ** 2)) - g_exact_sq
    if replace:
        return single_var / batch_size
    if batch_size > n:
        raise ValueError("batch size cannot exceed population size without replacement")
    if batch_size == n:
        return 0.0
    fpc = (n - batch_size) / (n - 1)
    return fpc * single_var / batch_size


def theoretical_is_grad_variance(norms, exact_grad, sample_probs, batch_size):
    """Compute exact E[||g_hat_IS - g_exact||_F^2] for IS-weighted gradient sampling."""
    norms = np.asarray(norms, dtype=float)
    q = np.asarray(sample_probs, dtype=float)
    n = len(norms)
    g_exact_sq = float(np.sum(np.asarray(exact_grad, dtype=float) ** 2))
    second_moment = float(np.sum((norms ** 2) / q) / (n ** 2))
    return (second_moment - g_exact_sq) / batch_size
