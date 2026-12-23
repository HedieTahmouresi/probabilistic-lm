"""Evaluation metrics, lossless Bits per Byte guard, and doc- vs. token-level aggregation."""

from functools import lru_cache
import math

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


def make_prob_fn(model):
    """Wrap an NGramModel, SoftmaxBigramModel, ensemble, or callable into next_probs(history)."""
    if isinstance(model, NGramModel):
        # All unseen contexts share one uniform fallback vector; bound the cache for large vocabs.
        unseen = np.zeros(model.vocab_size, dtype=float)
        unseen[EOS_ID:] = 1.0 / model.num_targets
        cache_size = 4096 if model.vocab_size <= 256 else 2048

        @lru_cache(maxsize=cache_size)
        def probs_for_key(key):
            return unseen if key is None else model.predict_probs(key)

        def ngram_probs(history):
            ctx = model.active_context(history)
            return probs_for_key(ctx if ctx in model.context_totals else None)

        return ngram_probs

    if isinstance(model, SoftmaxBigramModel):
        rows = model.predict_probs()
        def softmax_probs(history):
            ctx = history[-1] if history else BOS_ID
            return rows[ctx]
        return softmax_probs

    if hasattr(model, "models") and hasattr(model, "weights"):
        components = [
            (float(w), make_prob_fn(m))
            for w, m in zip(model.weights, model.models)
            if w > 0.0
        ]
        ctx_len = model.order - 1
        cache_size = 4096 if model.vocab_size <= 256 else 2048

        @lru_cache(maxsize=cache_size)
        def mix_for_context(ctx):
            probs = np.zeros(model.vocab_size, dtype=float)
            for w, prob_fn in components:
                probs += w * prob_fn(ctx)
            return probs

        def ensemble_probs(history):
            ctx = tuple(history[-ctx_len:]) if ctx_len > 0 else ()
            return mix_for_context(ctx)

        return ensemble_probs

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


def _score_passage(prob_fn, passage, ctx_len, top_k, include_eos):
    seq = [BOS_ID] * ctx_len + list(passage)
    if include_eos:
        seq.append(EOS_ID)

    nll_sum = bits_sum = brier_sum = 0.0
    top1_hits = topk_hits = 0.0
    for i in range(ctx_len, len(seq)):
        probs = np.asarray(prob_fn(seq[i - ctx_len : i]), dtype=float)
        target = seq[i]
        p_y = float(probs[target])

        nll_sum += nll_from_prob(p_y)
        bits_sum += cross_entropy_from_prob(p_y)
        top1_hits += top_k_accuracy_step(probs, target, 1)
        topk_hits += top_k_accuracy_step(probs, target, top_k)
        brier_sum += brier_score_step(probs, target)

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
                      top_k=5, include_eos=True, require_bpb=False, context_len=None):
    """Compute token-level (length-weighted) and document-level (unweighted) metrics."""
    bpb_valid = is_lossless(encoded_passages, raw_passages, vocab)
    if require_bpb and not bpb_valid:
        raise ValueError("BPB requires lossless tokenization with zero <UNK> tokens")

    prob_fn = make_prob_fn(model)
    if context_len is None:
        context_len = model.order - 1 if hasattr(model, "order") else 1

    tot_tokens = 0
    tot_nll = tot_bits = tot_top1 = tot_topk = tot_brier = 0.0
    per_doc, used_raw, used_encoded = [], [], []

    for idx, passage in enumerate(encoded_passages):
        if not passage:
            continue
        totals = _score_passage(prob_fn, passage, context_len, top_k, include_eos)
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
    return {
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
