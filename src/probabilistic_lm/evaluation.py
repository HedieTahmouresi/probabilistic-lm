"""Evaluation metrics, lossless Bits per Byte guard, and doc- vs. token-level aggregation."""

from functools import lru_cache
import math

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


def _make_ngram_lookup(model):
    """Return (key_fn, vec_fn) with a per-call LRU cache for an NGramModel."""
    unseen = np.zeros(model.vocab_size, dtype=float)
    unseen[EOS_ID:] = 1.0 / model.num_targets
    cache_size = 4096 if model.vocab_size <= 256 else 2048

    @lru_cache(maxsize=cache_size)
    def vec_fn(key):
        if key is None:
            return unseen
        total = model.context_totals[key]
        denom = total + model.num_targets * model.pseudocount
        probs = np.zeros(model.vocab_size, dtype=float)
        probs[EOS_ID:] = model.pseudocount / denom
        for tid, count in model.counts[key].items():
            probs[tid] = (count + model.pseudocount) / denom
        return probs

    def key_fn(history):
        ctx = model.active_context(history)
        return ctx if ctx in model.context_totals else None

    return key_fn, vec_fn


def _make_lookup(model):
    """Return (key_fn, vec_fn, cache_size) for cacheable models, or None for plain callables."""
    if isinstance(model, NGramModel):
        key_fn, vec_fn = _make_ngram_lookup(model)
        return key_fn, vec_fn, (4096 if model.vocab_size <= 256 else 2048)

    if isinstance(model, SoftmaxBigramModel):
        rows = model.predict_probs()
        return (lambda history: history[-1] if history else BOS_ID), (lambda ctx: rows[ctx]), len(rows)

    if hasattr(model, "models") and hasattr(model, "weights"):
        # Use cached dense vectors for high-fan-out contexts (e.g. unigram or bigram after space)
        # and sparse count updates for narrow contexts.
        comps = [(_make_ngram_lookup(m), float(w), m) for w, m in zip(model.weights, model.models) if w > 0.0]

        def mix_vec(keys):
            probs = np.zeros(model.vocab_size, dtype=float)
            floor = 0.0
            for ((_, vec_fn), w, m), key in zip(comps, keys):
                if key is None:
                    floor += w / m.num_targets
                elif len(m.counts[key]) > 64:
                    probs += w * vec_fn(key)
                else:
                    denom = m.context_totals[key] + m.num_targets * m.pseudocount
                    floor += w * m.pseudocount / denom
                    scale = w / denom
                    for tid, count in m.counts[key].items():
                        probs[tid] += count * scale
            if floor > 0.0:
                probs[EOS_ID:] += floor
            return probs

        def ens_key(history):
            return tuple(key_fn(history) for (key_fn, _), _, _ in comps)

        return ens_key, mix_vec, (4096 if model.vocab_size <= 256 else 2048)

    return None


def make_prob_fn(model):
    """Wrap an NGramModel, SoftmaxBigramModel, ensemble, or callable into next_probs(history)."""
    lookup = _make_lookup(model)
    if lookup is not None:
        key_fn, vec_fn, cache_size = lookup
        if isinstance(model, (NGramModel, SoftmaxBigramModel)):
            return lambda history: vec_fn(key_fn(history))
        cached_vec = lru_cache(maxsize=cache_size)(vec_fn)
        return lambda history: cached_vec(key_fn(history))
    if callable(model):
        return model
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def nll_from_prob(p):
    """Natural negative log-likelihood -ln(p) in nats."""
    return math.inf if p <= 0.0 else -math.log(p)


def cross_entropy_from_prob(p):
    """Cross-entropy -log2(p) in bits."""
    return math.inf if p <= 0.0 else -math.log2(p)


def perplexity(mean_nll):
    """Perplexity exp(mean_nll)."""
    return math.inf if math.isinf(mean_nll) else math.exp(mean_nll)


def top_k_accuracy_step(probs, target_id, k):
    """Expected Top-k credit in [0, 1] under uniform random tie-breaking."""
    arr = np.asarray(probs, dtype=float)
    p_y = arr[target_id]
    n_greater = int(np.sum(arr > p_y))
    if n_greater >= k:
        return 0.0
    n_equal = int(np.sum(arr == p_y))
    if n_greater + n_equal <= k:
        return 1.0
    return (k - n_greater) / n_equal


def brier_score_step(probs, target_id):
    """Multi-class Brier score sum_j (p_j - 1[j == y])^2 = sum_j p_j^2 - 2*p_y + 1."""
    arr = np.asarray(probs, dtype=float)
    return float(np.sum(arr * arr)) - 2.0 * float(arr[target_id]) + 1.0


def is_lossless(encoded_passages, raw_passages, vocab):
    """Return True if passages have no <UNK> and decode back to raw_passages."""
    if raw_passages is None or vocab is None or len(encoded_passages) != len(raw_passages):
        return False
    if any(UNK_ID in enc for enc in encoded_passages):
        return False
    try:
        return all(vocab.decode(enc) == raw for enc, raw in zip(encoded_passages, raw_passages))
    except ValueError:
        return False


def bits_per_byte(total_bits, raw_passages, encoded_passages, vocab):
    """Compute total cross-entropy bits divided by total raw UTF-8 bytes."""
    if not is_lossless(encoded_passages, raw_passages, vocab):
        raise ValueError("BPB requires lossless tokenization with zero <UNK> tokens")
    total_bytes = sum(len(text.encode("utf-8")) for text in raw_passages)
    if total_bytes == 0:
        raise ValueError("raw_passages must be non-empty")
    return total_bits / total_bytes


def _dist_stats(probs, top_k):
    arr = np.asarray(probs, dtype=float)
    sum_p2 = float(np.sum(arr * arr))
    hi = arr[arr >= 0.01]
    if len(hi) >= top_k:
        hi.sort()
        max_p = float(hi[-1])
        kth_p = float(hi[-top_k])
        n_gt = int(np.sum(hi > kth_p))
        n_eq = int(np.sum(hi == kth_p))
    else:
        max_p = float(np.max(arr))
        kth_p = float(np.partition(arr, -top_k)[-top_k]) if top_k < len(arr) else float(np.min(arr))
        n_gt = int(np.sum(arr > kth_p))
        n_eq = int(np.sum(arr == kth_p))
    best_ids = np.flatnonzero(arr == max_p)
    kth_credit = 1.0 if n_gt + n_eq <= top_k else (top_k - n_gt) / n_eq
    return arr, None, sum_p2, max_p, best_ids, kth_p, kth_credit


def _make_ngram_stats_fn(model, top_k):
    """Build a cached sparse scorer for NGramModel (avoids allocating dense V-vectors per context)."""
    num_targets = model.num_targets
    unseen_p = 1.0 / num_targets
    unseen_best = np.arange(EOS_ID, model.vocab_size)
    unseen_kth_credit = min(1.0, top_k / num_targets)

    @lru_cache(maxsize=16384)
    def stats_for_key(key):
        if key is None:
            return None, unseen_p, unseen_p, unseen_p, unseen_best, unseen_p, unseen_kth_credit
        counts = model.counts[key]
        total = model.context_totals[key]
        denom = total + num_targets * model.pseudocount
        p_base = model.pseudocount / denom
        probs_map = {tid: (c + model.pseudocount) / denom for tid, c in counts.items()}
        n_seen = len(probs_map)
        sum_p2 = (num_targets - n_seen) * (p_base ** 2) + sum(p * p for p in probs_map.values())

        vals = sorted(probs_map.values(), reverse=True)
        max_p = vals[0]
        best_ids = np.array(sorted(tid for tid, p in probs_map.items() if p == max_p))
        if top_k <= n_seen:
            kth_p = vals[top_k - 1]
            n_gt = sum(1 for p in vals if p > kth_p)
            n_eq = sum(1 for p in vals if p == kth_p)
        elif n_seen < num_targets:
            kth_p = p_base
            n_gt = n_seen
            n_eq = (model.vocab_size if p_base == 0.0 else num_targets) - n_seen
        else:
            kth_p, n_gt, n_eq = 0.0, n_seen, 1
        kth_credit = 1.0 if n_gt + n_eq <= top_k else (top_k - n_gt) / n_eq
        return probs_map, p_base, sum_p2, max_p, best_ids, kth_p, kth_credit

    def stats_fn(history):
        ctx = model.active_context(history)
        return stats_for_key(ctx if ctx in model.context_totals else None)

    return stats_fn


def _make_stats_fn(model, top_k):
    if isinstance(model, NGramModel):
        return _make_ngram_stats_fn(model, top_k)

    lookup = _make_lookup(model)
    if lookup is None:
        prob_fn = make_prob_fn(model)
        return lambda history: _dist_stats(prob_fn(history), top_k)

    key_fn, vec_fn, cache_size = lookup

    @lru_cache(maxsize=cache_size)
    def stats_for_key(key):
        return _dist_stats(vec_fn(key), top_k)

    return lambda history: stats_for_key(key_fn(history))


def _score_passage(stats_fn, passage, ctx_len, top_k, include_eos,
                   rng=None, top1_confs=None, top1_correct=None):
    seq = [BOS_ID] * ctx_len + list(passage)
    if include_eos:
        seq.append(EOS_ID)

    nll_sum = bits_sum = brier_sum = 0.0
    top1_hits = topk_hits = 0.0
    for i in range(ctx_len, len(seq)):
        probs, p_base, sum_p2, max_p, best_ids, kth_p, kth_credit = stats_fn(seq[i - ctx_len : i])
        target = seq[i]
        if p_base is None:
            p_y = float(probs[target])
        elif probs is None:
            p_y = 0.0 if target == BOS_ID else p_base
        else:
            p_y = 0.0 if target == BOS_ID else probs.get(target, p_base)

        nll_sum += nll_from_prob(p_y)
        bits_sum += cross_entropy_from_prob(p_y)
        top1_hits += 1.0 / len(best_ids) if p_y == max_p else 0.0
        if p_y > kth_p:
            topk_hits += 1.0
        elif p_y == kth_p:
            topk_hits += kth_credit
        brier_sum += sum_p2 - 2.0 * p_y + 1.0

        if rng is not None:
            pred_id = int(best_ids[0]) if len(best_ids) == 1 else int(rng.choice(best_ids))
            top1_confs.append(max_p)
            top1_correct.append(1.0 if pred_id == target else 0.0)

    return {
        "num_tokens": len(seq) - ctx_len,
        "nll_sum": nll_sum,
        "bits_sum": bits_sum,
        "top1_hits": top1_hits,
        "topk_hits": topk_hits,
        "brier_sum": brier_sum,
    }


def _doc_averages(per_doc, bpb_valid):
    doc_nll = float(np.mean([d["nll"] for d in per_doc]))
    doc_ppls = [d["perplexity"] for d in per_doc]
    return {
        "nll": doc_nll,
        "cross_entropy": float(np.mean([d["cross_entropy"] for d in per_doc])),
        "perplexity": perplexity(doc_nll),
        "perplexity_arith_mean": float(np.mean(doc_ppls)),
        "perplexity_median": float(np.median(doc_ppls)),
        "bpb": float(np.mean([d["bpb"] for d in per_doc])) if bpb_valid else None,
        "top1_acc": float(np.mean([d["top1_acc"] for d in per_doc])),
        "topk_acc": float(np.mean([d["topk_acc"] for d in per_doc])),
        "brier": float(np.mean([d["brier"] for d in per_doc])),
    }


def evaluate_passages(model, encoded_passages, raw_passages=None, vocab=None,
                      top_k=5, include_eos=True, require_bpb=False, context_len=None,
                      top1_seed=None):
    """Compute token-level (length-weighted) and document-level (unweighted) metrics."""
    bpb_valid = is_lossless(encoded_passages, raw_passages, vocab)
    if require_bpb and not bpb_valid:
        raise ValueError("BPB requires lossless tokenization with zero <UNK> tokens")

    stats_fn = _make_stats_fn(model, top_k)
    if context_len is None:
        context_len = model.order - 1 if hasattr(model, "order") else 1

    rng = np.random.default_rng(top1_seed) if top1_seed is not None else None
    top1_confs = [] if rng is not None else None
    top1_correct = [] if rng is not None else None

    tot_tokens = 0
    tot_nll = tot_bits = tot_top1 = tot_topk = tot_brier = 0.0
    per_doc, used_raw, used_encoded = [], [], []

    for idx, passage in enumerate(encoded_passages):
        if not passage:
            continue
        totals = _score_passage(
            stats_fn, passage, context_len, top_k, include_eos,
            rng=rng, top1_confs=top1_confs, top1_correct=top1_correct,
        )
        n_steps = totals["num_tokens"]
        tot_tokens += n_steps
        tot_nll += totals["nll_sum"]
        tot_bits += totals["bits_sum"]
        tot_top1 += totals["top1_hits"]
        tot_topk += totals["topk_hits"]
        tot_brier += totals["brier_sum"]

        raw_text = raw_passages[idx] if raw_passages is not None else None
        if raw_text is not None:
            used_raw.append(raw_text)
            used_encoded.append(passage)
        doc_nll = totals["nll_sum"] / n_steps
        per_doc.append({
            "num_tokens": n_steps,
            "num_bytes": len(raw_text.encode("utf-8")) if raw_text is not None else None,
            "nll": doc_nll,
            "cross_entropy": totals["bits_sum"] / n_steps,
            "perplexity": perplexity(doc_nll),
            "bpb": bits_per_byte(totals["bits_sum"], [raw_text], [passage], vocab) if bpb_valid else None,
            "top1_acc": totals["top1_hits"] / n_steps,
            "topk_acc": totals["topk_hits"] / n_steps,
            "brier": totals["brier_sum"] / n_steps,
        })

    if tot_tokens == 0:
        raise ValueError("encoded_passages must contain at least one non-empty passage")

    token_nll = tot_nll / tot_tokens
    token_level = {
        "nll": token_nll,
        "cross_entropy": tot_bits / tot_tokens,
        "perplexity": perplexity(token_nll),
        "bpb": bits_per_byte(tot_bits, used_raw, used_encoded, vocab) if bpb_valid else None,
        "top1_acc": tot_top1 / tot_tokens,
        "topk_acc": tot_topk / tot_tokens,
        "brier": tot_brier / tot_tokens,
    }
    result = {
        "num_docs": len(per_doc),
        "num_tokens": tot_tokens,
        "total_bytes": sum(d["num_bytes"] for d in per_doc) if raw_passages is not None else None,
        "top_k": top_k,
        "unk_tokens": sum(t == UNK_ID for p in encoded_passages for t in p),
        "unk_docs": sum(UNK_ID in p for p in encoded_passages),
        "bpb_valid": bpb_valid,
        "token_level": token_level,
        "doc_level": _doc_averages(per_doc, bpb_valid),
        "per_doc": per_doc,
    }
    if rng is not None:
        result["top1_confidences"] = np.asarray(top1_confs, dtype=float)
        result["top1_correct"] = np.asarray(top1_correct, dtype=float)
    return result
