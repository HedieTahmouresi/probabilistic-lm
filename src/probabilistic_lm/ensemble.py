"""Weighted n-gram ensemble, total variance decomposition, calibration, and accept/reject rules."""

import math

import numpy as np

from probabilistic_lm.decoding import pick_greedy_id
from probabilistic_lm.evaluation import make_prob_fn
from probabilistic_lm.tokenization import BOS_ID, EOS_ID


class WeightedNGramEnsemble:
    """Step-level linear mixture P(x_t | h_t) = sum_m w_m * P_m(x_t | h_t)."""

    def __init__(self, models, weights):
        if len(models) == 0 or len(models) != len(weights):
            raise ValueError("models and weights must be non-empty and have the same length")
        w = np.asarray(weights, dtype=float)
        if np.any(w < 0.0) or not math.isclose(float(np.sum(w)), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("weights must be non-negative and sum to 1")

        self.models = list(models)
        if len({m.vocab_size for m in self.models}) != 1:
            raise ValueError("All component models must share the same vocab_size")
        self.weights = w / float(np.sum(w))
        self.vocab_size = self.models[0].vocab_size
        self.order = max(m.order for m in self.models)

    def prob(self, target_id, history=()):
        """Return scalar mixture probability sum_m w_m * P_m(target_id | history)."""
        return sum(float(w) * m.prob(target_id, history) for w, m in zip(self.weights, self.models))

    def predict_probs(self, history=()):
        """Return next-token mixture distribution as a length-V NumPy array."""
        probs = np.zeros(self.vocab_size, dtype=float)
        for w, m in zip(self.weights, self.models):
            if w > 0.0:
                probs += float(w) * m.predict_probs(history)
        return probs

    def __call__(self, history=()):
        return self.predict_probs(history)


def collect_component_probs(models, encoded_passages, include_eos=True):
    """Collect per-token probabilities P_m(x_t | h_t) as a (T, M) matrix."""
    ctx_len = max(m.order for m in models) - 1
    rows = []
    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage)
        if include_eos:
            seq.append(EOS_ID)
        for i in range(ctx_len, len(seq)):
            history = seq[i - ctx_len : i]
            target = seq[i]
            rows.append([m.prob(target, history) for m in models])
    if not rows:
        raise ValueError("encoded_passages must contain at least one non-empty passage")
    return np.asarray(rows, dtype=float)


def fit_weights_em(prob_matrix, init_weights=None, max_iter=500, tol=1e-10):
    """Find simplex weights minimizing mixture NLL via EM updates."""
    P = np.asarray(prob_matrix, dtype=float)
    n_models = P.shape[1]
    if init_weights is None:
        w = np.full(n_models, 1.0 / n_models, dtype=float)
    else:
        w = np.asarray(init_weights, dtype=float)
        w = w / float(np.sum(w))

    for _ in range(max_iter):
        mix = P @ w
        if np.any(mix <= 0.0):
            raise ValueError("Mixture assigned zero probability to a token")
        # w_m_new = (1 / T) * sum_t (w_m * P[t, m] / mix[t])
        w_new = w * ((1.0 / mix) @ P) / len(P)
        if float(np.max(np.abs(w_new - w))) < tol:
            w = w_new
            break
        w = w_new

    w = w / float(np.sum(w))
    nll = float(-np.mean(np.log(P @ w)))
    return w, nll


def grid_search_weights(prob_matrix, step=0.05):
    """Evaluate a 3-model simplex grid and return (best_weights, best_nll, grid_rows)."""
    P = np.asarray(prob_matrix, dtype=float)
    if P.shape[1] != 3:
        raise ValueError("grid_search_weights expects a 3-column probability matrix")
    n_steps = int(round(1.0 / step))
    if not math.isclose(n_steps * step, 1.0, abs_tol=1e-9):
        raise ValueError("1 / step must be an integer")

    best_w, best_nll = None, math.inf
    grid_rows = []
    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            w = np.array([i, j, k], dtype=float) / n_steps
            mix = P @ w
            nll = math.inf if np.any(mix <= 0.0) else float(-np.mean(np.log(mix)))
            grid_rows.append({"w1": w[0], "w2": w[1], "w3": w[2], "nll": nll})
            if nll < best_nll:
                best_nll, best_w = nll, w
    return best_w, best_nll, grid_rows


def indicator_variance_decomposition(model_probs, weights):
    """Decompose Var(X) = E[Var(X|M)] + Var(E[X|M]) for indicator X = 1[token == v]."""
    p = np.asarray(model_probs, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean_p = float(np.sum(w * p))
    total_var = mean_p * (1.0 - mean_p)
    within_var = float(np.sum(w * p * (1.0 - p)))
    between_var = float(np.sum(w * (p - mean_p) ** 2))
    return {
        "mean": mean_p,
        "total_var": total_var,
        "within_var": within_var,
        "between_var": between_var,
        "between_share": between_var / total_var if total_var > 0.0 else 0.0,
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
    if not passage:
        return 0.0
    ctx_len = max(m.order for m in models) - 1
    seq = [BOS_ID] * ctx_len + list(passage)
    if include_eos:
        seq.append(EOS_ID)

    total_log_p = 0.0
    for i in range(ctx_len, len(seq)):
        history = seq[i - ctx_len : i]
        target = seq[i]
        p_mix = sum(float(w) * m.prob(target, history) for w, m in zip(weights, models))
        if p_mix <= 0.0:
            return -math.inf
        total_log_p += math.log(p_mix)
    return total_log_p


def sequence_mixture_log_prob(models, weights, passage, include_eos=True):
    """Compute log(sum_m w_m * P_m(x_1:L)) and posterior model responsibilities."""
    w = np.asarray(weights, dtype=float)
    model_log_ps = np.array([m.sequence_log_prob(passage, include_eos=include_eos) for m in models], dtype=float)

    log_terms = np.full(len(models), -math.inf, dtype=float)
    for m_idx, (wm, lp) in enumerate(zip(w, model_log_ps)):
        if wm > 0.0 and math.isfinite(lp):
            log_terms[m_idx] = math.log(float(wm)) + float(lp)

    total_log_p = logsumexp(log_terms)
    if not math.isfinite(total_log_p):
        posterior = np.zeros(len(models), dtype=float)
    else:
        posterior = np.exp(log_terms - total_log_p)
    return total_log_p, posterior, model_log_ps


def compare_step_vs_sequence(models, weights, encoded_passages, include_eos=True):
    """Compare step-level vs. sequence-level model mixtures across passages."""
    w = np.asarray(weights, dtype=float)
    w_list = [float(x) for x in w]
    ctx_len = max(m.order for m in models) - 1
    tot_tokens = 0
    step_nll_sum = seq_nll_sum = oracle_nll_sum = 0.0
    model_nll_sums = np.zeros(len(models), dtype=float)
    posteriors, per_doc = [], []

    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage) + ([EOS_ID] if include_eos else [])
        n_steps = len(seq) - ctx_len
        lp_step = 0.0
        model_lps = np.zeros(len(models), dtype=float)
        for i in range(ctx_len, len(seq)):
            hist, target = seq[i - ctx_len : i], seq[i]
            ps = [m.prob(target, hist) for m in models]
            p_mix = sum(wm * pm for wm, pm in zip(w_list, ps))
            lp_step = -math.inf if p_mix <= 0.0 else lp_step + math.log(p_mix)
            for j, pm in enumerate(ps):
                model_lps[j] = -math.inf if pm <= 0.0 else model_lps[j] + math.log(pm)

        log_terms = np.array([
            math.log(wm) + lp if (wm > 0.0 and math.isfinite(lp)) else -math.inf
            for wm, lp in zip(w_list, model_lps)
        ])
        lp_seq = logsumexp(log_terms)
        post = np.exp(log_terms - lp_seq) if math.isfinite(lp_seq) else np.zeros(len(models), dtype=float)
        lp_oracle = float(np.max(model_lps))

        tot_tokens += n_steps
        step_nll_sum += -lp_step
        seq_nll_sum += -lp_seq
        oracle_nll_sum += -lp_oracle
        model_nll_sums += -model_lps
        posteriors.append(post)
        per_doc.append({
            "num_tokens": n_steps, "step_nll": -lp_step / n_steps,
            "seq_nll": -lp_seq / n_steps, "oracle_nll": -lp_oracle / n_steps,
            "gap_seq_minus_step": 0.0 if lp_seq == lp_step else (lp_step - lp_seq) / n_steps,
            "posterior": post.tolist(),
        })

    if tot_tokens == 0:
        raise ValueError("encoded_passages must contain at least one non-empty passage")

    post_arr = np.asarray(posteriors, dtype=float)
    return {
        "num_docs": len(per_doc), "num_tokens": tot_tokens,
        "step_tok_nll": step_nll_sum / tot_tokens,
        "seq_tok_nll": seq_nll_sum / tot_tokens,
        "oracle_tok_nll": oracle_nll_sum / tot_tokens,
        "model_tok_nlls": (model_nll_sums / tot_tokens).tolist(),
        "step_doc_nll": float(np.mean([d["step_nll"] for d in per_doc])),
        "seq_doc_nll": float(np.mean([d["seq_nll"] for d in per_doc])),
        "oracle_doc_nll": float(np.mean([d["oracle_nll"] for d in per_doc])),
        "mean_posterior": np.mean(post_arr, axis=0).tolist(),
        "mean_max_posterior": float(np.mean(np.max(post_arr, axis=1))),
        "step_beats_seq_doc_rate": float(np.mean([d["step_nll"] < d["seq_nll"] for d in per_doc])),
        "per_doc": per_doc,
    }


def collect_top1_predictions(model, encoded_passages, include_eos=True, seed=None):
    """Collect (top1_confidence, is_correct) arrays using greedy prediction (seeded tie-breaking)."""
    prob_fn = make_prob_fn(model)
    ctx_len = model.order - 1 if hasattr(model, "order") else 1
    rng = np.random.default_rng(seed) if seed is not None else None
    confs, hits = [], []

    for passage in encoded_passages:
        if not passage:
            continue
        seq = [BOS_ID] * ctx_len + list(passage)
        if include_eos:
            seq.append(EOS_ID)
        for i in range(ctx_len, len(seq)):
            probs = np.asarray(prob_fn(seq[i - ctx_len : i]), dtype=float)
            pred_id = pick_greedy_id(probs, rng=rng)
            confs.append(float(probs[pred_id]))
            hits.append(1.0 if pred_id == seq[i] else 0.0)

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
    ece, mce = 0.0, 0.0
    bins = []
    for b in range(num_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (conf >= lo) if b == num_bins - 1 else (conf >= lo) & (conf < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append({"bin_low": lo, "bin_high": hi, "count": 0, "mean_conf": None, "mean_acc": None, "gap": None})
            continue
        mean_conf = float(np.mean(conf[mask]))
        mean_acc = float(np.mean(corr[mask]))
        gap = abs(mean_acc - mean_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins.append({
            "bin_low": lo, "bin_high": hi, "count": count,
            "mean_conf": mean_conf, "mean_acc": mean_acc, "gap": gap,
        })

    return {
        "num_tokens": n,
        "accuracy": float(np.mean(corr)),
        "mean_confidence": float(np.mean(conf)),
        "ece": ece,
        "mce": mce,
        "bins": bins,
    }


def bayes_accept_threshold(cost_error, cost_reject):
    """Bayes-optimal confidence threshold tau* = 1 - C_rej / C_err."""
    if not (0.0 < cost_reject < cost_error):
        raise ValueError("Require 0 < cost_reject < cost_error")
    return 1.0 - float(cost_reject) / float(cost_error)


def accept_reject_metrics(confidences, correct, threshold, cost_error=1.0, cost_reject=0.35):
    """Evaluate expected cost, coverage, and selective accuracy for accepting conf >= threshold."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    n = len(conf)
    accept = conf >= threshold
    n_acc = int(np.sum(accept))
    n_corr = float(np.sum(corr[accept])) if n_acc > 0 else 0.0
    coverage = n_acc / n
    expected_cost = ((n - n_acc) * cost_reject + (n_acc - n_corr) * cost_error) / n
    always_accept_cost = float(cost_error * (1.0 - np.mean(corr)))
    selective_acc = n_corr / n_acc if n_acc > 0 else None

    return {
        "threshold": float(threshold),
        "coverage": coverage,
        "reject_rate": 1.0 - coverage,
        "selective_acc": selective_acc,
        "selective_err": None if selective_acc is None else 1.0 - selective_acc,
        "expected_cost": expected_cost,
        "always_accept_cost": always_accept_cost,
        "always_reject_cost": float(cost_reject),
    }


def sweep_thresholds(confidences, correct, thresholds, cost_error=1.0, cost_reject=0.35):
    """Evaluate accept_reject_metrics across a grid of thresholds and return (rows, best_row)."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    n = len(conf)
    order = np.argsort(conf)
    conf_s = conf[order]
    corr_cum = np.concatenate(([0.0], np.cumsum(corr[order])))
    always_acc = float(cost_error * (1.0 - corr_cum[-1] / n))
    always_rej = float(cost_reject)

    rows = []
    for t in thresholds:
        idx = int(np.searchsorted(conf_s, t, side="left"))
        n_acc = n - idx
        n_corr = float(corr_cum[-1] - corr_cum[idx])
        cov = n_acc / n
        sel_acc = n_corr / n_acc if n_acc > 0 else None
        exp_cost = ((n - n_acc) * cost_reject + (n_acc - n_corr) * cost_error) / n
        rows.append({
            "threshold": float(t), "coverage": cov, "reject_rate": 1.0 - cov,
            "selective_acc": sel_acc, "selective_err": None if sel_acc is None else 1.0 - sel_acc,
            "expected_cost": exp_cost, "always_accept_cost": always_acc, "always_reject_cost": always_rej,
        })
    return rows, min(rows, key=lambda r: r["expected_cost"])
