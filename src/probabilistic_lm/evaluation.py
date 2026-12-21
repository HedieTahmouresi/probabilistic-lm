"""Evaluation metrics, lossless Bits per Byte guard, and doc- vs. token-level aggregation."""

import math

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


def make_prob_fn(model):
    """Wrap an NGramModel, SoftmaxBigramModel, or callable into next_probs(history)."""
    if callable(model):
        return model
    if isinstance(model, NGramModel):
        # Cache each seen context once so repeated contexts (like unigram or spaces) stay fast.
        cache = {}
        def ngram_probs(history):
            ctx = model.active_context(history)
            if ctx not in cache:
                cache[ctx] = model.predict_probs(history)
            return cache[ctx]
        return ngram_probs
    if isinstance(model, SoftmaxBigramModel):
        rows = model.predict_probs()
        def softmax_probs(history):
            ctx = history[-1] if history else BOS_ID
            return rows[ctx]
        return softmax_probs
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


def top_k_ids(probs, k):
    """Return the k highest-probability token IDs (ties broken by ascending ID)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    arr = np.asarray(probs, dtype=float)
    return np.argsort(-arr, kind="stable")[: min(k, len(arr))]


def is_in_top_k(probs, target_id, k):
    """Check whether target_id is in the top k (ties broken by ascending ID)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    p_y = probs[target_id]
    better = int(np.sum(probs > p_y)) + int(np.sum(probs[:target_id] == p_y))
    return better < k


def brier_score_step(probs, target_id):
    """Multi-class Brier score sum_j (p_j - 1[j == y])^2 in [0, 2]."""
    diff = np.array(probs, dtype=float, copy=True)
    diff[target_id] -= 1.0
    return float(np.sum(diff * diff))


def verify_lossless(encoded_passages, raw_passages=None, vocab=None):
    """Raise ValueError if encoded passages contain <UNK> or fail to decode to raw text."""
    for enc in encoded_passages:
        if UNK_ID in enc:
            raise ValueError("BPB requires lossless tokenization with zero <UNK> tokens")

    if raw_passages is None:
        return
    if len(encoded_passages) != len(raw_passages):
        raise ValueError("encoded_passages and raw_passages must have the same length")
    if vocab is not None:
        for enc, raw in zip(encoded_passages, raw_passages):
            if vocab.decode(enc) != raw:
                raise ValueError("Decoded tokens do not match the raw text")


def _is_lossless(encoded_passages, raw_passages, vocab):
    """Return True if passages contain no <UNK> and match raw_passages when vocab is given."""
    if any(UNK_ID in enc for enc in encoded_passages):
        return False
    if vocab is None:
        return True
    return all(vocab.decode(enc) == raw for enc, raw in zip(encoded_passages, raw_passages))


def bits_per_byte(total_bits, raw_passages, encoded_passages=None, vocab=None):
    """Compute total cross-entropy bits divided by total raw UTF-8 bytes."""
    if encoded_passages is not None:
        verify_lossless(encoded_passages, raw_passages, vocab)
    total_bytes = sum(len(text.encode("utf-8")) for text in raw_passages)
    if total_bytes <= 0:
        raise ValueError("Total UTF-8 byte count must be positive")
    return total_bits / total_bytes


def evaluate_passage(prob_fn, passage, raw_text=None, ctx_len=1,
                     top_k=5, include_eos=True, bpb_valid=False):
    """Evaluate all step-level metrics on a single encoded passage."""
    seq = [BOS_ID] * ctx_len + list(passage)
    if include_eos:
        seq.append(EOS_ID)

    n_steps = len(seq) - ctx_len
    nll_sum = 0.0
    bits_sum = 0.0
    brier_sum = 0.0
    top1_hits = 0
    topk_hits = 0

    for i in range(ctx_len, len(seq)):
        probs = np.asarray(prob_fn(seq[:i]), dtype=float)
        target = seq[i]
        p_y = float(probs[target])

        nll_sum += nll_from_prob(p_y)
        bits_sum += cross_entropy_from_prob(p_y)
        top1_hits += int(target == int(np.argmax(probs)))
        topk_hits += int(is_in_top_k(probs, target, top_k))
        brier_sum += brier_score_step(probs, target)

    doc_nll = nll_sum / n_steps
    doc_bytes = len(raw_text.encode("utf-8")) if raw_text is not None else None
    doc_bpb = (bits_sum / doc_bytes) if (bpb_valid and doc_bytes) else None

    return {
        "num_tokens": n_steps,
        "num_bytes": doc_bytes,
        "nll": doc_nll,
        "cross_entropy": bits_sum / n_steps,
        "perplexity": perplexity(doc_nll),
        "bpb": doc_bpb,
        "top1_acc": top1_hits / n_steps,
        "topk_acc": topk_hits / n_steps,
        "brier": brier_sum / n_steps,
    }


def evaluate_passages(model, encoded_passages, raw_passages=None, vocab=None,
                      top_k=5, include_eos=True, require_bpb=False, context_len=None):
    """Compute token-level (length-weighted) and document-level (unweighted) metrics."""
    if raw_passages is not None and len(encoded_passages) != len(raw_passages):
        raise ValueError("encoded_passages and raw_passages must have the same length")
    if require_bpb and raw_passages is None:
        raise ValueError("require_bpb=True needs raw_passages")

    bpb_valid = False
    if raw_passages is not None:
        if require_bpb:
            verify_lossless(encoded_passages, raw_passages, vocab)
            bpb_valid = True
        else:
            bpb_valid = _is_lossless(encoded_passages, raw_passages, vocab)

    prob_fn = make_prob_fn(model)
    if context_len is None:
        context_len = model.order - 1 if isinstance(model, NGramModel) else 1

    per_doc = []
    for idx, passage in enumerate(encoded_passages):
        if not passage:
            continue
        raw_text = raw_passages[idx] if raw_passages is not None else None
        per_doc.append(
            evaluate_passage(prob_fn, passage, raw_text, context_len, top_k, include_eos, bpb_valid)
        )

    if not per_doc:
        raise ValueError("Need at least one non-empty passage to evaluate")

    tot_tokens = sum(d["num_tokens"] for d in per_doc)
    tot_bytes = sum(d["num_bytes"] for d in per_doc) if raw_passages is not None else None
    tot_bits = sum(d["num_tokens"] * d["cross_entropy"] for d in per_doc)
    token_nll = sum(d["num_tokens"] * d["nll"] for d in per_doc) / tot_tokens
    doc_nll_mean = float(np.mean([d["nll"] for d in per_doc]))
    doc_ppls = [d["perplexity"] for d in per_doc]

    return {
        "num_docs": len(per_doc),
        "num_tokens": tot_tokens,
        "total_bytes": tot_bytes,
        "unk_tokens": sum(t == UNK_ID for p in encoded_passages for t in p),
        "unk_docs": sum(UNK_ID in p for p in encoded_passages),
        "bpb_valid": bpb_valid,
        "token_level": {
            "nll": token_nll,
            "cross_entropy": tot_bits / tot_tokens,
            "perplexity": perplexity(token_nll),
            "bpb": (tot_bits / tot_bytes) if bpb_valid else None,
            "top1_acc": sum(d["num_tokens"] * d["top1_acc"] for d in per_doc) / tot_tokens,
            "topk_acc": sum(d["num_tokens"] * d["topk_acc"] for d in per_doc) / tot_tokens,
            "brier": sum(d["num_tokens"] * d["brier"] for d in per_doc) / tot_tokens,
        },
        "doc_level": {
            "nll": doc_nll_mean,
            "cross_entropy": float(np.mean([d["cross_entropy"] for d in per_doc])),
            "perplexity": perplexity(doc_nll_mean),
            "perplexity_arith_mean": float(np.mean(doc_ppls)),
            "perplexity_median": float(np.median(doc_ppls)),
            "bpb": float(np.mean([d["bpb"] for d in per_doc])) if bpb_valid else None,
            "top1_acc": float(np.mean([d["top1_acc"] for d in per_doc])),
            "topk_acc": float(np.mean([d["topk_acc"] for d in per_doc])),
            "brier": float(np.mean([d["brier"] for d in per_doc])),
        },
        "per_doc": per_doc,
    }
