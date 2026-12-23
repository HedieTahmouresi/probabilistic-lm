"""Weighted n-gram ensemble, total variance decomposition, calibration, and accept/reject rules."""

from functools import lru_cache
import math

import numpy as np

from probabilistic_lm.decoding import pick_greedy_id
from probabilistic_lm.evaluation import make_prob_fn
from probabilistic_lm.tokenization import BOS_ID, EOS_ID


def _iter_steps(passages, ctx_len, include_eos=True):
    for passage in passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage)
        if include_eos:
            seq.append(EOS_ID)
        for i in range(ctx_len, len(seq)):
            yield seq[i - ctx_len : i], seq[i]


class WeightedNGramEnsemble:
    """Step-level linear mixture P(x_t | h_t) = sum_m w_m * P_m(x_t | h_t)."""

    def __init__(self, models, weights):
        if len(models) == 0 or len(models) != len(weights):
            raise ValueError("models and weights must be non-empty and have the same length")
        w = np.asarray(weights, dtype=float)
        if np.any(w < 0.0) or not math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-9):
            raise ValueError("weights must be non-negative and sum to 1")
        if len({m.vocab_size for m in models}) != 1:
            raise ValueError("All component models must share the same vocab_size")

        self.models = list(models)
        self.weights = w
        self.vocab_size = self.models[0].vocab_size
        self.order = max(m.order for m in self.models)

    def prob(self, target_id, history=()):
        """Return scalar mixture probability sum_m w_m * P_m(target_id | history)."""
        return sum(float(w) * m.prob(target_id, history) for w, m in zip(self.weights, self.models))

    def predict_probs(self, history=()):
        """Return next-token mixture distribution as a length-V NumPy array."""
        return sum((float(w) * m.predict_probs(history) for w, m in zip(self.weights, self.models) if w > 0.0), np.zeros(self.vocab_size))

    def make_prob_fn(self):
        """Return a context-cached next_probs(history) callable for corpus evaluation."""
        components = [(float(w), make_prob_fn(m)) for w, m in zip(self.weights, self.models) if w > 0.0]
        ctx_len = self.order - 1

        @lru_cache(maxsize=4096 if self.vocab_size <= 256 else 2048)
        def mix_for_context(ctx):
            return sum((w * fn(ctx) for w, fn in components), np.zeros(self.vocab_size, dtype=float))

        return lambda history: mix_for_context(tuple(history[-ctx_len:]) if ctx_len > 0 else ())

    def __call__(self, history=()):
        return self.predict_probs(history)


def collect_component_probs(models, encoded_passages, include_eos=True):
    """Collect per-token probabilities P_m(x_t | h_t) as a (T, M) matrix."""
    ctx_len = max(m.order for m in models) - 1
    rows = [[m.prob(t, h) for m in models] for h, t in _iter_steps(encoded_passages, ctx_len, include_eos)]
    if not rows:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    return np.asarray(rows, dtype=float)


def fit_weights_em(prob_matrix, init_weights=None, max_iter=500, tol=1e-10):
    """Find simplex weights minimizing mixture NLL via EM updates."""
    P = np.asarray(prob_matrix, dtype=float)
    w = np.full(P.shape[1], 1.0 / P.shape[1]) if init_weights is None else np.asarray(init_weights, dtype=float)
    w = w / float(np.sum(w))
    for _ in range(max_iter):
        mix = P @ w
        if np.any(mix <= 0.0):
            raise ValueError("Mixture assigned zero probability to a token")
        w_new = np.mean((P * w) / mix[:, None], axis=0)
        delta = float(np.max(np.abs(w_new - w)))
        w = w_new
        if delta < tol:
            break
    w = w / float(np.sum(w))
    return w, float(-np.mean(np.log(P @ w)))


def indicator_variance_decomposition(model_probs, weights):
    """Decompose Var(X) = E[Var(X|M)] + Var(E[X|M]) for indicator X = 1[token == v]."""
    p = np.asarray(model_probs, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean_p = float(np.sum(w * p))
    total_var = mean_p * (1.0 - mean_p)
    within_var = float(np.sum(w * p * (1.0 - p)))
    between_var = float(np.sum(w * (p - mean_p) ** 2))
    return {
        "mean": mean_p, "total_var": total_var, "within_var": within_var,
        "between_var": between_var, "between_share": between_var / total_var if total_var > 0.0 else 0.0,
    }


def corpus_indicator_variance(models, weights, encoded_passages, token_id, include_eos=True):
    """Average the indicator variance decomposition across all positions of a corpus."""
    ctx_len = max(m.order for m in models) - 1
    rows = [[m.prob(token_id, h) for m in models] for h, _ in _iter_steps(encoded_passages, ctx_len, include_eos)]
    if not rows:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    P = np.asarray(rows, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean_p = P @ w
    mean_total = float(np.mean(mean_p * (1.0 - mean_p)))
    mean_within = float(np.mean((P * (1.0 - P)) @ w))
    mean_between = float(np.mean(((P - mean_p[:, None]) ** 2) @ w))
    return {
        "num_tokens": len(P), "mean_p": float(np.mean(mean_p)),
        "mean_total_var": mean_total, "mean_within_var": mean_within,
        "mean_between_var": mean_between, "between_share": mean_between / mean_total if mean_total > 0.0 else 0.0,
    }


def logsumexp(values):
    """Numerically stable log(sum(exp(values)))."""
    arr = np.asarray(values, dtype=float)
    max_val = float(np.max(arr))
    if not math.isfinite(max_val):
        return max_val
    return max_val + math.log(float(np.sum(np.exp(arr - max_val))))


def step_mixture_sequence_log_prob(models, weights, passage, include_eos=True):
    """Compute sum_t log(sum_m w_m * P_m(x_t | x_<t)) for a passage."""
    ctx_len = max(m.order for m in models) - 1
    total_log_p = 0.0
    for history, target in _iter_steps([passage], ctx_len, include_eos):
        p_mix = sum(float(w) * m.prob(target, history) for w, m in zip(weights, models))
        if p_mix <= 0.0:
            return -math.inf
        total_log_p += math.log(p_mix)
    return total_log_p


def sequence_mixture_log_prob(models, weights, passage, include_eos=True):
    """Compute log(sum_m w_m * P_m(x_1:L)) and posterior model responsibilities."""
    model_lps = np.array([m.sequence_log_prob(passage, include_eos=include_eos) for m in models], dtype=float)
    log_terms = np.array([math.log(float(w)) + float(lp) if w > 0.0 and math.isfinite(lp) else -math.inf for w, lp in zip(weights, model_lps)])
    total_lp = logsumexp(log_terms)
    posterior = np.exp(log_terms - total_lp) if math.isfinite(total_lp) else np.zeros(len(models))
    return total_lp, posterior, model_lps


def compare_step_vs_sequence(models, weights, encoded_passages, include_eos=True):
    """Compare step-level vs. sequence-level model mixtures across passages."""
    tot_tokens, step_nll, seq_nll, oracle_nll, per_doc = 0, 0.0, 0.0, 0.0, []
    for passage in encoded_passages:
        if not passage:
            continue
        n = len(passage) + int(include_eos)
        lp_step = step_mixture_sequence_log_prob(models, weights, passage, include_eos=include_eos)
        lp_seq, post, model_lps = sequence_mixture_log_prob(models, weights, passage, include_eos=include_eos)
        lp_oracle = float(np.max(model_lps))
        tot_tokens += n
        step_nll -= lp_step
        seq_nll -= lp_seq
        oracle_nll -= lp_oracle
        per_doc.append({
            "num_tokens": n, "step_nll": -lp_step / n, "seq_nll": -lp_seq / n, "oracle_nll": -lp_oracle / n,
            "posterior": post.tolist(), "gap_seq_minus_step": 0.0 if lp_seq == lp_step else (lp_step - lp_seq) / n,
        })
    if tot_tokens == 0:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    posts = np.array([d["posterior"] for d in per_doc], dtype=float)
    return {
        "num_docs": len(per_doc), "num_tokens": tot_tokens, "step_tok_nll": step_nll / tot_tokens,
        "seq_tok_nll": seq_nll / tot_tokens, "oracle_tok_nll": oracle_nll / tot_tokens,
        "step_doc_nll": float(np.mean([d["step_nll"] for d in per_doc])),
        "seq_doc_nll": float(np.mean([d["seq_nll"] for d in per_doc])),
        "mean_posterior": np.mean(posts, axis=0).tolist(), "mean_max_posterior": float(np.mean(np.max(posts, axis=1))),
        "step_beats_seq_doc_rate": float(np.mean([d["step_nll"] < d["seq_nll"] for d in per_doc])), "per_doc": per_doc,
    }


def collect_top1_predictions(model, encoded_passages, include_eos=True, seed=None):
    """Collect (top1_confidence, is_correct) arrays using greedy prediction (seeded tie-breaking)."""
    prob_fn = make_prob_fn(model)
    ctx_len = model.order - 1 if hasattr(model, "order") else 1
    rng = np.random.default_rng(seed) if seed is not None else None
    confs, hits = [], []
    for history, target in _iter_steps(encoded_passages, ctx_len, include_eos):
        probs = np.asarray(prob_fn(history), dtype=float)
        pred_id = pick_greedy_id(probs, rng=rng)
        confs.append(float(probs[pred_id]))
        hits.append(1.0 if pred_id == target else 0.0)
    if not confs:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    return np.asarray(confs, dtype=float), np.asarray(hits, dtype=float)


def calibration_metrics(confidences, correct, num_bins=10):
    """Compute equal-width reliability bins, Expected Calibration Error (ECE), and MCE."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    n = len(conf)
    if n == 0 or len(corr) != n:
        raise ValueError("confidences and correct must be non-empty and have the same length")
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = mce = 0.0
    bins = []
    for b in range(num_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (conf >= lo) if b == num_bins - 1 else (conf >= lo) & (conf < hi)
        count = int(np.sum(mask))
        mean_conf = float(np.mean(conf[mask])) if count else None
        mean_acc = float(np.mean(corr[mask])) if count else None
        gap = abs(mean_acc - mean_conf) if count else None
        if count:
            ece += (count / n) * gap
            mce = max(mce, gap)
        bins.append({"bin_low": lo, "bin_high": hi, "count": count, "mean_conf": mean_conf, "mean_acc": mean_acc, "gap": gap})
    return {
        "num_tokens": n, "accuracy": float(np.mean(corr)), "mean_confidence": float(np.mean(conf)),
        "ece": ece, "mce": mce, "bins": bins,
    }


def bayes_accept_threshold(cost_error, cost_reject):
    """Bayes-optimal confidence threshold tau* = 1 - C_rej / C_err."""
    if not (0.0 < cost_reject < cost_error):
        raise ValueError("Require 0 < cost_reject < cost_error")
    return 1.0 - float(cost_reject) / float(cost_error)


def accept_reject_metrics(confidences, correct, threshold, cost_error=1.0, cost_reject=0.35):
    """Evaluate expected cost, coverage, and selective accuracy for accepting conf >= threshold."""
    accept = np.asarray(confidences, dtype=float) >= threshold
    corr = np.asarray(correct, dtype=float)
    n = len(corr)
    n_acc = int(np.sum(accept))
    n_corr = float(np.sum(corr[accept])) if n_acc > 0 else 0.0
    expected_cost = ((n - n_acc) * cost_reject + (n_acc - n_corr) * cost_error) / n
    return {
        "threshold": float(threshold), "coverage": n_acc / n,
        "selective_acc": n_corr / n_acc if n_acc > 0 else None,
        "expected_cost": expected_cost, "always_accept_cost": float(cost_error * (1.0 - np.mean(corr))),
    }
