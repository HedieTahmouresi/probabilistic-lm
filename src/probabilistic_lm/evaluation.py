"""Evaluation metrics, lossless BPB guard, and Teacher Forcing vs. Autoregressive context shift."""

from collections import Counter
import math

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.decoding import logits_to_probs, make_logit_fn, mask_logits, top_p_probs
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


def make_prob_fn(model):
    """Wrap an NGramModel, SoftmaxBigramModel, or callable into next_probs(history)."""
    if callable(model):
        return model

    if isinstance(model, SoftmaxBigramModel):
        def softmax_probs(history):
            ctx = history[-1] if history else BOS_ID
            return model.predict_probs(ctx)

        return softmax_probs

    if isinstance(model, NGramModel):
        vocab_size = model.num_targets + EOS_ID

        def ngram_probs(history):
            context = model._lookup_context(history)
            total = model.context_totals.get(context, 0)
            probs = np.zeros(vocab_size, dtype=float)
            # BOS is only a left-padding context token, never a predicted target.
            if total == 0:
                probs[EOS_ID:] = 1.0 / model.num_targets
            else:
                denom = total + model.num_targets * model.pseudocount
                probs[EOS_ID:] = model.pseudocount / denom
                for tid, count in model.counts[context].items():
                    probs[tid] = (count + model.pseudocount) / denom
            return probs

        return ngram_probs

    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def nll_from_prob(p):
    """Compute natural negative log-likelihood -ln(p) in nats."""
    if p <= 0.0:
        return math.inf
    return -math.log(p)


def cross_entropy_from_prob(p):
    """Compute cross-entropy -log2(p) in bits."""
    if p <= 0.0:
        return math.inf
    return -math.log2(p)


def perplexity(mean_nll):
    """Compute perplexity exp(mean_nll)."""
    if math.isinf(mean_nll):
        return math.inf
    return math.exp(mean_nll)


def top_k_ids(probs, k):
    """Return the k highest-probability token IDs (ties broken by ascending ID)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    arr = np.asarray(probs, dtype=float)
    return np.argsort(-arr, kind="stable")[: min(k, len(arr))]


def brier_score_step(probs, target_id):
    """Compute multi-class Brier score sum_j (p_j - 1[j == y])^2 in [0, 2]."""
    p = np.asarray(probs, dtype=float)
    return float(np.sum(p * p) - 2.0 * p[target_id] + 1.0)


def verify_lossless(encoded_passages, raw_passages=None, vocab=None):
    """Ensure encoded passages contain zero <UNK> tokens and optionally match raw text."""
    for enc in encoded_passages:
        if UNK_ID in enc:
            raise ValueError("BPB requires lossless tokenization with zero <UNK> tokens")

    if raw_passages is not None:
        if len(encoded_passages) != len(raw_passages):
            raise ValueError("encoded_passages and raw_passages must have the same length")
        if vocab is not None:
            for enc, raw in zip(encoded_passages, raw_passages):
                if vocab.decode(enc) != raw:
                    raise ValueError("Decoded tokens do not match the raw text")


def bits_per_byte(total_bits, raw_passages, encoded_passages=None, vocab=None):
    """Compute total cross-entropy bits divided by total raw UTF-8 bytes."""
    if encoded_passages is not None:
        verify_lossless(encoded_passages, raw_passages, vocab)

    total_bytes = sum(len(text.encode("utf-8")) for text in raw_passages)
    if total_bytes <= 0:
        raise ValueError("Total UTF-8 byte count must be positive")
    return total_bits / total_bytes


def _default_context_len(model, context_len):
    if context_len is not None:
        return context_len
    if isinstance(model, NGramModel):
        return model.order - 1
    return 1


def _context_key(model, history):
    if isinstance(model, NGramModel):
        return model._lookup_context(history)
    if isinstance(model, SoftmaxBigramModel):
        return history[-1] if history else BOS_ID
    return None


def _context_tuple(model, history):
    """Return the full (pre-backoff) context tuple for context-shift tracking."""
    if isinstance(model, NGramModel):
        return model._get_context(history)
    if isinstance(model, SoftmaxBigramModel):
        return (history[-1] if history else BOS_ID,)
    return (history[-1],) if history else (BOS_ID,)


def _is_context_seen(model, history, seen_contexts=None):
    if isinstance(model, NGramModel):
        return model.is_context_seen(history)
    if seen_contexts is not None:
        ctx = history[-1] if history else BOS_ID
        return ctx in seen_contexts
    return True


def _distribution_stats(model, prob_fn, history, top_k, cache):
    """Fetch (probs, sum_sq, top1_id, topk_set), caching repeated contexts."""
    key = _context_key(model, history)
    if key is not None and key in cache:
        return cache[key]

    if isinstance(model, NGramModel) and model.context_totals.get(key, 0) == 0:
        num_targets = model.num_targets
        topk_list = list(range(EOS_ID, EOS_ID + min(top_k, num_targets)))
        entry = (None, 1.0 / num_targets, topk_list[0], set(topk_list), 1.0 / num_targets)
    else:
        probs = np.asarray(prob_fn(history), dtype=float)
        sum_sq = float(np.sum(probs * probs))
        topk_arr = top_k_ids(probs, top_k)
        topk_set = set(int(i) for i in topk_arr)
        entry = (probs, sum_sq, int(topk_arr[0]), topk_set, None)

    if key is not None:
        cache[key] = entry
    return entry


def evaluate_passages(
    model,
    encoded_passages,
    raw_passages=None,
    vocab=None,
    top_k=5,
    include_eos=True,
    require_bpb=False,
    context_len=None,
):
    """Compute token-level and document-level LM evaluation metrics over passages."""
    if raw_passages is not None and len(encoded_passages) != len(raw_passages):
        raise ValueError("encoded_passages and raw_passages must have the same length")

    if require_bpb:
        if raw_passages is None:
            raise ValueError("require_bpb=True needs raw_passages")
        verify_lossless(encoded_passages, raw_passages, vocab)

    unk_tokens = sum(t == UNK_ID for p in encoded_passages for t in p)
    unk_docs = sum(UNK_ID in p for p in encoded_passages)

    bpb_valid = False
    if raw_passages is not None and unk_tokens == 0:
        try:
            verify_lossless(encoded_passages, raw_passages, vocab)
            bpb_valid = True
        except ValueError:
            bpb_valid = False

    prob_fn = make_prob_fn(model)
    ctx_len = _default_context_len(model, context_len)
    cache = {}

    per_doc = []
    total_tokens = 0
    total_bytes = 0 if raw_passages is not None else None
    total_nll = 0.0
    total_bits = 0.0
    total_top1 = 0
    total_topk = 0
    total_brier = 0.0

    for idx, passage in enumerate(encoded_passages):
        if not passage:
            continue

        seq = [BOS_ID] * ctx_len + list(passage)
        if include_eos:
            seq.append(EOS_ID)

        doc_nll_sum = 0.0
        doc_bits_sum = 0.0
        doc_top1_hits = 0
        doc_topk_hits = 0
        doc_brier_sum = 0.0
        doc_steps = len(seq) - ctx_len

        for i in range(ctx_len, len(seq)):
            history = seq[:i]
            target = seq[i]
            probs, sum_sq, top1_id, topk_set, uniform_p = _distribution_stats(
                model, prob_fn, history, top_k, cache
            )
            p_target = uniform_p if probs is None else float(probs[target])

            doc_nll_sum += nll_from_prob(p_target)
            doc_bits_sum += cross_entropy_from_prob(p_target)
            if target == top1_id:
                doc_top1_hits += 1
            if target in topk_set:
                doc_topk_hits += 1
            doc_brier_sum += sum_sq - 2.0 * p_target + 1.0

        doc_nll = doc_nll_sum / doc_steps
        doc_ce = doc_bits_sum / doc_steps
        doc_bytes = len(raw_passages[idx].encode("utf-8")) if raw_passages is not None else None
        doc_bpb = (doc_bits_sum / doc_bytes) if (bpb_valid and doc_bytes > 0) else None

        per_doc.append({
            "num_tokens": doc_steps,
            "num_bytes": doc_bytes,
            "nll": doc_nll,
            "cross_entropy": doc_ce,
            "perplexity": perplexity(doc_nll),
            "bpb": doc_bpb,
            "top1_acc": doc_top1_hits / doc_steps,
            "topk_acc": doc_topk_hits / doc_steps,
            "brier": doc_brier_sum / doc_steps,
        })

        total_tokens += doc_steps
        if total_bytes is not None:
            total_bytes += doc_bytes
        total_nll += doc_nll_sum
        total_bits += doc_bits_sum
        total_top1 += doc_top1_hits
        total_topk += doc_topk_hits
        total_brier += doc_brier_sum

    if not per_doc:
        raise ValueError("Need at least one non-empty passage to evaluate")

    token_nll = total_nll / total_tokens
    doc_nll_mean = float(np.mean([d["nll"] for d in per_doc]))
    doc_ppls = [d["perplexity"] for d in per_doc]
    doc_ppl_arith = math.inf if any(math.isinf(x) for x in doc_ppls) else float(np.mean(doc_ppls))
    doc_ppl_median = float(np.median(doc_ppls))

    return {
        "num_docs": len(per_doc),
        "num_tokens": total_tokens,
        "total_bytes": total_bytes,
        "unk_tokens": unk_tokens,
        "unk_docs": unk_docs,
        "bpb_valid": bpb_valid,
        "token_level": {
            "nll": token_nll,
            "cross_entropy": total_bits / total_tokens,
            "perplexity": perplexity(token_nll),
            "bpb": (total_bits / total_bytes) if bpb_valid else None,
            "top1_acc": total_top1 / total_tokens,
            "topk_acc": total_topk / total_tokens,
            "brier": total_brier / total_tokens,
        },
        "doc_level": {
            "nll": doc_nll_mean,
            "cross_entropy": float(np.mean([d["cross_entropy"] for d in per_doc])),
            "perplexity": perplexity(doc_nll_mean),
            "perplexity_arith_mean": doc_ppl_arith,
            "perplexity_median": doc_ppl_median,
            "bpb": float(np.mean([d["bpb"] for d in per_doc])) if bpb_valid else None,
            "top1_acc": float(np.mean([d["top1_acc"] for d in per_doc])),
            "topk_acc": float(np.mean([d["topk_acc"] for d in per_doc])),
            "brier": float(np.mean([d["brier"] for d in per_doc])),
        },
        "per_doc": per_doc,
    }


def total_variation(p_counts, q_counts):
    """Compute total variation distance 0.5 * sum_c |p(c) - q(c)| between count dicts."""
    p_total = sum(p_counts.values())
    q_total = sum(q_counts.values())
    if p_total == 0 or q_total == 0:
        raise ValueError("Count dictionaries must be non-empty")

    keys = set(p_counts) | set(q_counts)
    diff = 0.0
    for key in keys:
        p = p_counts.get(key, 0) / p_total
        q = q_counts.get(key, 0) / q_total
        diff += abs(p - q)
    return 0.5 * diff


def jensen_shannon(p_counts, q_counts):
    """Compute Jensen-Shannon divergence 0.5 * (KL(P||M) + KL(Q||M)) in bits."""
    p_total = sum(p_counts.values())
    q_total = sum(q_counts.values())
    if p_total == 0 or q_total == 0:
        raise ValueError("Count dictionaries must be non-empty")

    keys = set(p_counts) | set(q_counts)
    total = 0.0
    for key in keys:
        p = p_counts.get(key, 0) / p_total
        q = q_counts.get(key, 0) / q_total
        m = 0.5 * (p + q)
        if p > 0.0:
            total += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            total += 0.5 * q * math.log2(q / m)
    return total


def distribution_entropy(counts):
    """Compute Shannon entropy in bits of an empirical count dict."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            h -= p * math.log2(p)
    return h


def _decode_probs(model, logit_fn, history, mode, top_p, horizon, cache):
    """Return the cached sampling/greedy distribution over allowed tokens (step < horizon)."""
    key = _context_key(model, history)
    cache_key = (key, mode) if key is not None else None
    if cache_key is not None and cache_key in cache:
        return cache[cache_key]

    raw_logits = np.asarray(logit_fn(history), dtype=float)
    masked = mask_logits(raw_logits, step=0, min_new_tokens=horizon, ban_bos=True, ban_unk=True)
    if mode == "greedy":
        result = int(np.argmax(masked))
    else:
        probs = logits_to_probs(masked, temperature=1.0)
        if mode == "top_p":
            probs = top_p_probs(probs, top_p)
        result = probs

    if cache_key is not None:
        cache[cache_key] = result
    return result


def compare_tf_vs_ar(
    model,
    encoded_passages,
    prompt_len,
    horizon,
    modes=("greedy", "random", "top_p"),
    top_p=0.9,
    top_k=5,
    seed=42,
    seen_contexts=None,
):
    """Compare Teacher Forcing against Autoregressive rollouts across horizon steps."""
    qualifying = [p for p in encoded_passages if len(p) >= prompt_len + horizon]
    if not qualifying:
        raise ValueError("No passages are long enough for prompt_len + horizon")

    prob_fn = make_prob_fn(model)
    logit_fn = make_logit_fn(model)
    stat_cache = {}
    sample_cache = {}

    results = {}
    all_modes = ("tf",) + tuple(modes)
    n_docs = len(qualifying)

    for mode in all_modes:
        if mode not in ("tf", "greedy", "random", "top_p"):
            raise ValueError(f"Unsupported rollout mode: {mode}")

        rng = np.random.default_rng(seed)
        true_nll = np.zeros(horizon, dtype=float)
        self_nll = np.zeros(horizon, dtype=float)
        true_top1 = np.zeros(horizon, dtype=float)
        true_topk = np.zeros(horizon, dtype=float)
        true_brier = np.zeros(horizon, dtype=float)
        exact_match = np.zeros(horizon, dtype=float)
        unseen_rate = np.zeros(horizon, dtype=float)
        visited_contexts = Counter()

        for passage in qualifying:
            history = list(passage[:prompt_len])
            for step in range(horizon):
                true_tok = passage[prompt_len + step]
                probs, sum_sq, top1_id, topk_set, uniform_p = _distribution_stats(
                    model, prob_fn, history, top_k, stat_cache
                )
                p_true = uniform_p if probs is None else float(probs[true_tok])

                true_nll[step] += nll_from_prob(p_true)
                true_brier[step] += sum_sq - 2.0 * p_true + 1.0
                if true_tok == top1_id:
                    true_top1[step] += 1.0
                if true_tok in topk_set:
                    true_topk[step] += 1.0

                visited_contexts[_context_tuple(model, history)] += 1
                if not _is_context_seen(model, history, seen_contexts):
                    unseen_rate[step] += 1.0

                if mode == "tf":
                    next_tok = true_tok
                    p_next = p_true
                else:
                    dist_or_id = _decode_probs(
                        model, logit_fn, history, mode, top_p, horizon, sample_cache
                    )
                    if mode == "greedy":
                        next_tok = dist_or_id
                    else:
                        next_tok = int(rng.choice(len(dist_or_id), p=dist_or_id))
                    p_next = uniform_p if probs is None else float(probs[next_tok])

                self_nll[step] += nll_from_prob(p_next)
                if next_tok == true_tok:
                    exact_match[step] += 1.0
                history.append(next_tok)

        true_nll /= n_docs
        self_nll /= n_docs
        true_top1 /= n_docs
        true_topk /= n_docs
        true_brier /= n_docs
        exact_match /= n_docs
        unseen_rate /= n_docs

        results[mode] = {
            "overall_true_nll": float(np.mean(true_nll)),
            "overall_self_nll": float(np.mean(self_nll)),
            "overall_true_top1": float(np.mean(true_top1)),
            "overall_true_topk": float(np.mean(true_topk)),
            "overall_true_brier": float(np.mean(true_brier)),
            "overall_exact_match": float(np.mean(exact_match)),
            "overall_unseen_rate": float(np.mean(unseen_rate)),
            "unique_contexts": len(visited_contexts),
            "context_entropy_bits": distribution_entropy(visited_contexts),
            "per_step": {
                "true_nll": true_nll.tolist(),
                "self_nll": self_nll.tolist(),
                "true_top1": true_top1.tolist(),
                "true_topk": true_topk.tolist(),
                "true_brier": true_brier.tolist(),
                "exact_match": exact_match.tolist(),
                "unseen_rate": unseen_rate.tolist(),
            },
            "_contexts": visited_contexts,
        }

    tf_contexts = results["tf"]["_contexts"]
    for mode in all_modes:
        mode_contexts = results[mode].pop("_contexts")
        results[mode]["tv_vs_tf"] = 0.0 if mode == "tf" else total_variation(mode_contexts, tf_contexts)
        results[mode]["jsd_bits_vs_tf"] = (
            0.0 if mode == "tf" else jensen_shannon(mode_contexts, tf_contexts)
        )

    return {
        "num_passages": n_docs,
        "prompt_len": prompt_len,
        "horizon": horizon,
        "modes": results,
    }
