"""Teacher Forcing vs. Autoregressive rollouts and context-shift diagnostics."""

from collections import Counter
import math

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.decoding import top_p_probs
from probabilistic_lm.evaluation import brier_score_step, make_prob_fn, nll_from_prob, top_k_accuracy_step
from probabilistic_lm.statistics import entropy, token_probabilities
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


def total_variation(p_counts, q_counts):
    """Total variation distance 0.5 * sum_c |p(c) - q(c)| between two count dicts."""
    p = token_probabilities(p_counts)
    q = token_probabilities(q_counts)
    if not p or not q:
        raise ValueError("Count dictionaries must be non-empty")
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def jensen_shannon(p_counts, q_counts):
    """Jensen-Shannon divergence 0.5 * (KL(P||M) + KL(Q||M)) in bits between count dicts."""
    p = token_probabilities(p_counts)
    q = token_probabilities(q_counts)
    if not p or not q:
        raise ValueError("Count dictionaries must be non-empty")

    total = 0.0
    for k in set(p) | set(q):
        pk = p.get(k, 0.0)
        qk = q.get(k, 0.0)
        mk = 0.5 * (pk + qk)
        if pk > 0.0:
            total += 0.5 * pk * math.log2(pk / mk)
        if qk > 0.0:
            total += 0.5 * qk * math.log2(qk / mk)
    return total


def _pick_ar_token(probs, mode, top_p, rng):
    """Pick the next autoregressive token after masking BOS, EOS, and UNK."""
    masked = probs.copy()
    for bad_id in (BOS_ID, EOS_ID, UNK_ID):
        if bad_id < len(masked):
            masked[bad_id] = 0.0
    total = float(masked.sum())
    if total <= 0.0:
        raise ValueError("No allowed tokens available for autoregressive rollout")

    if mode == "greedy":
        # Break exact ties uniformly at random instead of favoring low frequency-sorted IDs.
        best = np.flatnonzero(masked == masked.max())
        return int(best[0]) if len(best) == 1 else int(rng.choice(best))
    masked = masked / total
    if mode == "top_p":
        masked = top_p_probs(masked, top_p)
    return int(rng.choice(len(masked), p=masked))


def _context_and_seen(model, history, seen_contexts):
    """Return (full context tuple, whether that context appeared in training)."""
    if isinstance(model, NGramModel):
        ctx = model.get_context(history)
        is_seen = model.is_context_seen(history) if seen_contexts is None else (ctx in seen_contexts)
        return ctx, is_seen
    ctx = (history[-1] if history else BOS_ID,)
    is_seen = True if seen_contexts is None else (ctx in seen_contexts)
    return ctx, is_seen


def rollout_mode(model, passages, prompt_len, horizon, mode,
                 top_p=0.9, top_k=5, seed=42, seen_contexts=None):
    """Run one rollout mode ('tf', 'greedy', 'random', or 'top_p') over passages."""
    if mode not in ("tf", "greedy", "random", "top_p"):
        raise ValueError(f"Unsupported rollout mode: {mode}")

    prob_fn = make_prob_fn(model)
    rng = np.random.default_rng(seed)
    metric_names = (
        "true_nll", "self_nll", "true_top1", "true_topk",
        "true_brier", "exact_match", "unseen_rate",
    )
    per_step = {name: np.zeros(horizon, dtype=float) for name in metric_names}
    visited_contexts = Counter()

    for passage in passages:
        history = list(passage[:prompt_len])
        for step in range(horizon):
            true_tok = passage[prompt_len + step]
            probs = np.asarray(prob_fn(history), dtype=float)

            per_step["true_nll"][step] += nll_from_prob(float(probs[true_tok]))
            per_step["true_brier"][step] += brier_score_step(probs, true_tok)
            per_step["true_top1"][step] += top_k_accuracy_step(probs, true_tok, 1)
            per_step["true_topk"][step] += top_k_accuracy_step(probs, true_tok, top_k)

            ctx, is_seen = _context_and_seen(model, history, seen_contexts)
            visited_contexts[ctx] += 1
            per_step["unseen_rate"][step] += float(not is_seen)

            next_tok = true_tok if mode == "tf" else _pick_ar_token(probs, mode, top_p, rng)
            per_step["self_nll"][step] += nll_from_prob(float(probs[next_tok]))
            per_step["exact_match"][step] += float(next_tok == true_tok)
            history.append(next_tok)

    n_docs = len(passages)
    summary = {}
    for name, values in per_step.items():
        values /= n_docs
        summary[f"overall_{name}"] = float(np.mean(values))

    summary["unique_contexts"] = len(visited_contexts)
    summary["context_entropy_bits"] = entropy(token_probabilities(visited_contexts).values())
    summary["per_step"] = {name: values.tolist() for name, values in per_step.items()}
    return summary, visited_contexts


def compare_tf_vs_ar(model, encoded_passages, prompt_len, horizon,
                     modes=("greedy", "random", "top_p"), top_p=0.9, top_k=5,
                     seed=42, seen_contexts=None):
    """Compare Teacher Forcing against Autoregressive rollouts across horizon steps."""
    qualifying = [p for p in encoded_passages if len(p) >= prompt_len + horizon]
    if not qualifying:
        raise ValueError("No passages are long enough for prompt_len + horizon")

    results = {}
    mode_contexts = {}
    all_modes = ("tf",) + tuple(modes)
    for mode in all_modes:
        summary, visited = rollout_mode(
            model, qualifying, prompt_len, horizon, mode,
            top_p=top_p, top_k=top_k, seed=seed, seen_contexts=seen_contexts,
        )
        results[mode] = summary
        mode_contexts[mode] = visited

    tf_contexts = mode_contexts["tf"]
    for mode in all_modes:
        if mode == "tf":
            results[mode]["tv_vs_tf"] = 0.0
            results[mode]["jsd_bits_vs_tf"] = 0.0
        else:
            results[mode]["tv_vs_tf"] = total_variation(mode_contexts[mode], tf_contexts)
            results[mode]["jsd_bits_vs_tf"] = jensen_shannon(mode_contexts[mode], tf_contexts)

    return {
        "num_passages": len(qualifying),
        "prompt_len": prompt_len,
        "horizon": horizon,
        "modes": results,
    }
