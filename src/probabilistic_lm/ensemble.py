"""Weighted n-gram ensemble, total variance decomposition, calibration, and accept/reject rules."""

from functools import lru_cache
import math

import numpy as np

from probabilistic_lm.decoding import pick_greedy_id
from probabilistic_lm.evaluation import make_prob_fn, nll_from_prob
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
        total = 0.0
        for w, m in zip(self.weights, self.models):
            total += float(w) * m.prob(target_id, history)
        return total

    def predict_probs(self, history=()):
        """Return next-token mixture distribution as a length-V NumPy array."""
        probs = np.zeros(self.vocab_size, dtype=float)
        for w, m in zip(self.weights, self.models):
            if w > 0.0:
                probs += float(w) * m.predict_probs(history)
        return probs

    def make_prob_fn(self):
        """Return a context-cached next_probs(history) callable for corpus evaluation."""
        components = []
        for w, m in zip(self.weights, self.models):
            if w > 0.0:
                components.append((float(w), make_prob_fn(m)))
        ctx_len = self.order - 1
        cache_size = 4096 if self.vocab_size <= 256 else 2048

        @lru_cache(maxsize=cache_size)
        def mix_for_context(ctx):
            probs = np.zeros(self.vocab_size, dtype=float)
            for w, fn in components:
                probs += w * fn(ctx)
            return probs

        def ensemble_probs(history):
            ctx = tuple(history[-ctx_len:]) if ctx_len > 0 else ()
            return mix_for_context(ctx)

        return ensemble_probs

    def __call__(self, history=()):
        return self.predict_probs(history)


def collect_component_probs(models, encoded_passages, include_eos=True):
    """Collect per-token probabilities P_m(x_t | h_t) as a (T, M) matrix."""
    ctx_len = max(m.order for m in models) - 1
    rows = []
    for history, target in _iter_steps(encoded_passages, ctx_len, include_eos):
        row = []
        for m in models:
            row.append(m.prob(target, history))
        rows.append(row)
    if not rows:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    return np.asarray(rows, dtype=float)


def fit_weights_em(prob_matrix, init_weights=None, max_iter=500, tol=1e-10):
    """Find simplex weights minimizing mixture NLL via EM updates."""
    P = np.asarray(prob_matrix, dtype=float)
    if init_weights is None:
        w = np.full(P.shape[1], 1.0 / P.shape[1], dtype=float)
    else:
        w = np.asarray(init_weights, dtype=float)
    w = w / float(np.sum(w))

    for _ in range(max_iter):
        mix = P @ w
        if np.any(mix <= 0.0):
            raise ValueError("Mixture assigned zero probability to a token")
        responsibilities = (P * w) / mix[:, None]
        w_new = np.mean(responsibilities, axis=0)
        delta = float(np.max(np.abs(w_new - w)))
        w = w_new
        if delta < tol:
            break

    w = w / float(np.sum(w))
    nll = float(-np.mean(np.log(P @ w)))
    return w, nll


def indicator_variance_decomposition(model_probs, weights):
    """Decompose Var(X) = E[Var(X|M)] + Var(E[X|M]) for indicator X = 1[token == v]."""
    p = np.asarray(model_probs, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean_p = float(np.sum(w * p))
    total_var = mean_p * (1.0 - mean_p)
    within_var = float(np.sum(w * p * (1.0 - p)))
    between_var = float(np.sum(w * (p - mean_p) ** 2))
    between_share = between_var / total_var if total_var > 0.0 else 0.0
    return {
        "mean": mean_p,
        "total_var": total_var,
        "within_var": within_var,
        "between_var": between_var,
        "between_share": between_share,
    }


def corpus_indicator_variance(models, weights, encoded_passages, token_id, include_eos=True):
    """Average the indicator variance decomposition across all positions of a corpus."""
    ctx_len = max(m.order for m in models) - 1

    # Only history changes for a fixed indicator. Reuse each context's component probabilities.
    @lru_cache(maxsize=16384)
    def indicator_probs(history):
        return [m.prob(token_id, history) for m in models]

    steps = _iter_steps(encoded_passages, ctx_len, include_eos)
    rows = [indicator_probs(tuple(history)) for history, _ in steps]
    if not rows:
        raise ValueError("encoded_passages must contain at least one non-empty passage")

    P = np.asarray(rows, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean_p = P @ w
    mean_total = float(np.mean(mean_p * (1.0 - mean_p)))
    mean_within = float(np.mean((P * (1.0 - P)) @ w))
    mean_between = float(np.mean(((P - mean_p[:, None]) ** 2) @ w))
    between_share = mean_between / mean_total if mean_total > 0.0 else 0.0
    return {
        "num_tokens": len(P),
        "mean_p": float(np.mean(mean_p)),
        "mean_total_var": mean_total,
        "mean_within_var": mean_within,
        "mean_between_var": mean_between,
        "between_share": between_share,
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
        p_mix = 0.0
        for w, m in zip(weights, models):
            p_mix += float(w) * m.prob(target, history)
        if p_mix <= 0.0:
            return -math.inf
        total_log_p += math.log(p_mix)
    return total_log_p


def sequence_mixture_log_prob(models, weights, passage, include_eos=True):
    """Compute log(sum_m w_m * P_m(x_1:L)) and posterior model responsibilities."""
    model_lps = [m.sequence_log_prob(passage, include_eos=include_eos) for m in models]
    model_lps = np.array(model_lps, dtype=float)
    total_lp, posterior = _sequence_posterior(model_lps, weights)
    return total_lp, posterior, model_lps


def _sequence_posterior(model_lps, weights):
    log_terms = []
    for w, lp in zip(weights, model_lps):
        if w > 0.0 and math.isfinite(lp):
            log_terms.append(math.log(float(w)) + lp)
        else:
            log_terms.append(-math.inf)
    log_terms = np.array(log_terms, dtype=float)
    total_lp = logsumexp(log_terms)
    if math.isfinite(total_lp):
        posterior = np.exp(log_terms - total_lp)
    else:
        posterior = np.zeros(len(model_lps), dtype=float)
    return total_lp, posterior


def compare_step_vs_sequence(models, weights, encoded_passages, include_eos=True):
    """Compare step-level vs. sequence-level model mixtures across passages."""
    ctx_len = max(m.order for m in models) - 1
    weights = [float(w) for w in weights]

    @lru_cache(maxsize=32768)
    def step_logs(history, target):
        # Both passage mixtures use the same frozen conditional probabilities at each target.
        probs = [m.prob(target, history) for m in models]
        mix = 0.0
        for w, p in zip(weights, probs):
            mix += w * p
        return -nll_from_prob(mix), [-nll_from_prob(p) for p in probs]

    total_tokens = 0
    step_nll = 0.0
    seq_nll = 0.0
    per_doc = []
    all_model_lps = []

    for passage in encoded_passages:
        if not passage:
            continue
        n = len(passage) + int(include_eos)
        lp_step = 0.0
        model_lps = [0.0] * len(models)
        for history, target in _iter_steps([passage], ctx_len, include_eos):
            step_log, component_logs = step_logs(tuple(history), target)
            lp_step += step_log
            for i, log_p in enumerate(component_logs):
                model_lps[i] += log_p
        all_model_lps.append(model_lps)
        lp_seq, post = _sequence_posterior(model_lps, weights)
        total_tokens += n
        step_nll -= lp_step
        seq_nll -= lp_seq
        gap = 0.0 if lp_seq == lp_step else (lp_step - lp_seq) / n
        per_doc.append({
            "num_tokens": n,
            "step_nll": -lp_step / n,
            "seq_nll": -lp_seq / n,
            "posterior": post.tolist(),
            "gap_seq_minus_step": gap,
        })

    if total_tokens == 0:
        raise ValueError("encoded_passages must contain at least one non-empty passage")

    posts = np.array([d["posterior"] for d in per_doc], dtype=float)
    step_wins = [d["step_nll"] < d["seq_nll"] for d in per_doc]
    return {
        "num_docs": len(per_doc),
        "num_tokens": total_tokens,
        "step_tok_nll": step_nll / total_tokens,
        "best_single_tok_nll": min(-sum(lps) / total_tokens for lps in zip(*all_model_lps)),
        "seq_tok_nll": seq_nll / total_tokens,
        "mean_posterior": np.mean(posts, axis=0).tolist(),
        "mean_max_posterior": float(np.mean(np.max(posts, axis=1))),
        "step_beats_seq_doc_rate": float(np.mean(step_wins)),
        "per_doc": per_doc,
    }


def collect_top1_predictions(model, encoded_passages, include_eos=True, seed=None):
    """Collect top-1 confidence and correctness arrays with seeded greedy tie-breaking."""
    prob_fn = make_prob_fn(model)
    ctx_len = model.order - 1 if hasattr(model, "order") else 1
    rng = np.random.default_rng(seed) if seed is not None else None
    confs = []
    hits = []
    for history, target in _iter_steps(encoded_passages, ctx_len, include_eos):
        probs = np.asarray(prob_fn(history), dtype=float)
        pred_id = pick_greedy_id(probs, rng=rng)
        confs.append(float(probs[pred_id]))
        hits.append(1.0 if pred_id == target else 0.0)
    if not confs:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    return np.asarray(confs, dtype=float), np.asarray(hits, dtype=float)


def calibration_metrics(confidences, correct, num_bins=10):
    """Compute equal-width reliability bins and Expected Calibration Error (ECE)."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    n = len(conf)
    if n == 0 or len(corr) != n:
        raise ValueError("confidences and correct must be non-empty and have the same length")

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins = []
    for b in range(num_bins):
        lo = float(edges[b])
        hi = float(edges[b + 1])
        if b == num_bins - 1:
            mask = (conf >= lo) & (conf <= 1.0 + 1e-12)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(np.sum(mask))
        mean_conf = float(np.mean(conf[mask])) if count > 0 else None
        mean_acc = float(np.mean(corr[mask])) if count > 0 else None
        gap = abs(mean_acc - mean_conf) if count > 0 else None
        if count > 0:
            ece += (count / n) * gap
        bins.append({
            "bin_low": lo,
            "bin_high": hi,
            "count": count,
            "mean_conf": mean_conf,
            "mean_acc": mean_acc,
            "gap": gap,
        })

    return {
        "num_tokens": n,
        "accuracy": float(np.mean(corr)),
        "mean_confidence": float(np.mean(conf)),
        "ece": ece,
        "bins": bins,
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
        "threshold": float(threshold),
        "coverage": n_acc / n,
        "selective_acc": n_corr / n_acc if n_acc > 0 else None,
        "expected_cost": expected_cost,
        "always_accept_cost": float(cost_error * (1.0 - np.mean(corr))),
    }
