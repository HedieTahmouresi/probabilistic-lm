"""Evaluation metrics, lossless BPB guard, and Teacher Forcing vs. Autoregressive context shift."""

from collections import Counter
import math

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.decoding import logits_to_probs, make_logit_fn, mask_logits, top_p_probs
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel
from probabilistic_lm.statistics import entropy, token_probabilities
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


def make_prob_fn(model):
    """Wrap an NGramModel, SoftmaxBigramModel, or callable into next_probs(history)."""
    if callable(model):
        return model
    if isinstance(model, NGramModel):
        return model.predict_probs
    if isinstance(model, SoftmaxBigramModel):
        def softmax_probs(history):
            ctx = history[-1] if history else BOS_ID
            return model.predict_probs(ctx)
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


def brier_score_step(probs, target_id):
    """Multi-class Brier score sum_j (p_j - 1[j == y])^2 in [0, 2]."""
    diff = np.array(probs, dtype=float, copy=True)
    diff[target_id] -= 1.0
    return float(np.sum(diff * diff))


def verify_lossless(encoded_passages, raw_passages=None, vocab=None):
    """Ensure encoded passages contain zero <UNK> tokens and match raw text when given."""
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


def bits_per_byte(total_bits, raw_passages, encoded_passages=None, vocab=None):
    """Compute total cross-entropy bits divided by total raw UTF-8 bytes."""
    if encoded_passages is not None:
        verify_lossless(encoded_passages, raw_passages, vocab)
    total_bytes = sum(len(text.encode("utf-8")) for text in raw_passages)
    if total_bytes <= 0:
        raise ValueError("Total UTF-8 byte count must be positive")
    return total_bits / total_bytes


def _context_key(model, history):
    """Return a hashable key for caching repeated contexts on n-gram and bigram models."""
    if isinstance(model, NGramModel):
        ctx = model.active_context(history)
        return ctx if model.context_totals.get(ctx, 0) > 0 else ("unseen",)
    if isinstance(model, SoftmaxBigramModel):
        return history[-1] if history else BOS_ID
    return None


def _next_step_stats(model, prob_fn, history, top_k, cache):
    """Get (probs, top1_id, topk_set) for history, caching repeated contexts for speed."""
    key = _context_key(model, history)
    if key is not None and key in cache:
        return cache[key]

    probs = np.asarray(prob_fn(history), dtype=float)
    topk = top_k_ids(probs, top_k)
    stats = (probs, int(topk[0]), set(topk.tolist()))
    if key is not None:
        cache[key] = stats
    return stats


def _score_passage(model, prob_fn, passage, raw_text, ctx_len, top_k, include_eos, bpb_valid, cache):
    """Evaluate all step-level metrics on a single passage."""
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
        target = seq[i]
        probs, top1_id, topk_set = _next_step_stats(model, prob_fn, seq[:i], top_k, cache)
        p_y = float(probs[target])

        nll_sum += nll_from_prob(p_y)
        bits_sum += cross_entropy_from_prob(p_y)
        top1_hits += int(target == top1_id)
        topk_hits += int(target in topk_set)
        brier_sum += brier_score_step(probs, target)

    doc_nll = nll_sum / n_steps
    doc_bytes = len(raw_text.encode("utf-8")) if raw_text is not None else None
    doc_bpb = (bits_sum / doc_bytes) if (bpb_valid and doc_bytes and doc_bytes > 0) else None

    doc_metrics = {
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
    totals = (n_steps, doc_bytes or 0, nll_sum, bits_sum, top1_hits, topk_hits, brier_sum)
    return doc_metrics, totals


def evaluate_passages(model, encoded_passages, raw_passages=None, vocab=None,
                      top_k=5, include_eos=True, require_bpb=False, context_len=None):
    """Compute token-level and document-level LM evaluation metrics over passages."""
    if raw_passages is not None and len(encoded_passages) != len(raw_passages):
        raise ValueError("encoded_passages and raw_passages must have the same length")
    if require_bpb and raw_passages is None:
        raise ValueError("require_bpb=True needs raw_passages")

    unk_tokens = sum(t == UNK_ID for p in encoded_passages for t in p)
    unk_docs = sum(UNK_ID in p for p in encoded_passages)

    bpb_valid = False
    if raw_passages is not None:
        if require_bpb:
            verify_lossless(encoded_passages, raw_passages, vocab)
            bpb_valid = True
        elif unk_tokens == 0:
            try:
                verify_lossless(encoded_passages, raw_passages, vocab)
                bpb_valid = True
            except ValueError:
                bpb_valid = False

    prob_fn = make_prob_fn(model)
    if context_len is None:
        context_len = model.order - 1 if isinstance(model, NGramModel) else 1

    cache = {}
    per_doc = []
    tot_tokens = 0
    tot_bytes = 0
    tot_nll = 0.0
    tot_bits = 0.0
    tot_top1 = 0
    tot_topk = 0
    tot_brier = 0.0

    for idx, passage in enumerate(encoded_passages):
        if not passage:
            continue
        raw_text = raw_passages[idx] if raw_passages is not None else None
        doc_metrics, totals = _score_passage(
            model, prob_fn, passage, raw_text, context_len, top_k, include_eos, bpb_valid, cache
        )
        per_doc.append(doc_metrics)

        n_steps, n_bytes, nll_s, bits_s, top1_s, topk_s, brier_s = totals
        tot_tokens += n_steps
        tot_bytes += n_bytes
        tot_nll += nll_s
        tot_bits += bits_s
        tot_top1 += top1_s
        tot_topk += topk_s
        tot_brier += brier_s

    if not per_doc:
        raise ValueError("Need at least one non-empty passage to evaluate")

    token_nll = tot_nll / tot_tokens
    doc_nll_mean = float(np.mean([d["nll"] for d in per_doc]))
    doc_ppls = [d["perplexity"] for d in per_doc]
    if any(math.isinf(x) for x in doc_ppls):
        doc_ppl_arith = math.inf
    else:
        doc_ppl_arith = float(np.mean(doc_ppls))

    return {
        "num_docs": len(per_doc),
        "num_tokens": tot_tokens,
        "total_bytes": tot_bytes if raw_passages is not None else None,
        "unk_tokens": unk_tokens,
        "unk_docs": unk_docs,
        "bpb_valid": bpb_valid,
        "token_level": {
            "nll": token_nll,
            "cross_entropy": tot_bits / tot_tokens,
            "perplexity": perplexity(token_nll),
            "bpb": (tot_bits / tot_bytes) if bpb_valid else None,
            "top1_acc": tot_top1 / tot_tokens,
            "topk_acc": tot_topk / tot_tokens,
            "brier": tot_brier / tot_tokens,
        },
        "doc_level": {
            "nll": doc_nll_mean,
            "cross_entropy": float(np.mean([d["cross_entropy"] for d in per_doc])),
            "perplexity": perplexity(doc_nll_mean),
            "perplexity_arith_mean": doc_ppl_arith,
            "perplexity_median": float(np.median(doc_ppls)),
            "bpb": float(np.mean([d["bpb"] for d in per_doc])) if bpb_valid else None,
            "top1_acc": float(np.mean([d["top1_acc"] for d in per_doc])),
            "topk_acc": float(np.mean([d["topk_acc"] for d in per_doc])),
            "brier": float(np.mean([d["brier"] for d in per_doc])),
        },
        "per_doc": per_doc,
    }


def total_variation(p_counts, q_counts):
    """Total variation distance 0.5 * sum_c |p(c) - q(c)| between two count dicts."""
    p = token_probabilities(p_counts)
    q = token_probabilities(q_counts)
    if not p or not q:
        raise ValueError("Count dictionaries must be non-empty")
    all_keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in all_keys)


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


def _next_ar_token(model, logit_fn, history, mode, top_p, horizon, rng, cache):
    """Pick the next autoregressive token under greedy, random, or top-p decoding."""
    key = _context_key(model, history)
    cache_key = (key, mode) if key is not None else None

    if cache_key is not None and cache_key in cache:
        choice_data = cache[cache_key]
    else:
        masked = mask_logits(
            logit_fn(history), step=0, min_new_tokens=horizon, ban_bos=True, ban_unk=True
        )
        if mode == "greedy":
            choice_data = int(np.argmax(masked))
        else:
            probs = logits_to_probs(masked, temperature=1.0)
            choice_data = top_p_probs(probs, top_p) if mode == "top_p" else probs
        if cache_key is not None:
            cache[cache_key] = choice_data

    if mode == "greedy":
        return choice_data
    return int(rng.choice(len(choice_data), p=choice_data))


def _rollout_mode(model, prob_fn, logit_fn, passages, prompt_len, horizon,
                  mode, top_p, top_k, seed, seen_contexts, stat_cache, ar_cache):
    """Run one rollout mode ('tf', 'greedy', 'random', or 'top_p') over all passages."""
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
            probs, top1_id, topk_set = _next_step_stats(model, prob_fn, history, top_k, stat_cache)
            p_true = float(probs[true_tok])

            per_step["true_nll"][step] += nll_from_prob(p_true)
            per_step["true_brier"][step] += brier_score_step(probs, true_tok)
            per_step["true_top1"][step] += float(true_tok == top1_id)
            per_step["true_topk"][step] += float(true_tok in topk_set)

            if isinstance(model, NGramModel):
                ctx = model.get_context(history)
                is_seen = model.is_context_seen(history)
            else:
                ctx = (history[-1] if history else BOS_ID,)
                is_seen = seen_contexts is None or ctx[0] in seen_contexts
            visited_contexts[ctx] += 1
            per_step["unseen_rate"][step] += float(not is_seen)

            if mode == "tf":
                next_tok = true_tok
            else:
                next_tok = _next_ar_token(
                    model, logit_fn, history, mode, top_p, horizon, rng, ar_cache
                )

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

    prob_fn = make_prob_fn(model)
    logit_fn = make_logit_fn(model)
    stat_cache = {}
    ar_cache = {}
    results = {}
    mode_contexts = {}

    all_modes = ("tf",) + tuple(modes)
    for mode in all_modes:
        if mode not in ("tf", "greedy", "random", "top_p"):
            raise ValueError(f"Unsupported rollout mode: {mode}")
        summary, visited = _rollout_mode(
            model, prob_fn, logit_fn, qualifying, prompt_len, horizon,
            mode, top_p, top_k, seed, seen_contexts, stat_cache, ar_cache,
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
