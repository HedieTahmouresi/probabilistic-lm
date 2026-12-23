"""Text generation and decoding strategies over a unified next-token logit interface."""

import itertools

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel, log_softmax, softmax
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


def make_logit_fn(model):
    """Wrap an NGramModel, SoftmaxBigramModel, or callable into next_logits(history)."""
    if callable(model):
        return model
    if isinstance(model, SoftmaxBigramModel):
        def softmax_logits(history):
            ctx = history[-1] if history else BOS_ID
            return model.W[ctx].astype(float, copy=True)
        return softmax_logits
    if isinstance(model, NGramModel):
        def ngram_logits(history):
            probs = model.predict_probs(history)
            logits = np.full_like(probs, -np.inf)
            pos = probs > 0.0
            logits[pos] = np.log(probs[pos])
            return logits
        return ngram_logits
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def mask_logits(logits, step, min_new_tokens=0, ban_bos=True, ban_unk=True):
    """Set disallowed token logits to -inf before selection or sampling."""
    masked = np.array(logits, dtype=float, copy=True)
    if ban_bos and BOS_ID < len(masked):
        masked[BOS_ID] = -np.inf
    if ban_unk and UNK_ID < len(masked):
        masked[UNK_ID] = -np.inf
    if step < min_new_tokens and EOS_ID < len(masked):
        masked[EOS_ID] = -np.inf
    return masked


def logits_to_probs(logits, temperature=1.0):
    """Convert (possibly masked) logits to probabilities via temperature-scaled softmax."""
    arr = np.asarray(logits, dtype=float)
    if not np.any(np.isfinite(arr)):
        raise ValueError("At least one logit must be finite")
    return softmax(arr, temperature=temperature)


def top_k_probs(probs, k):
    """Keep only the k highest-probability tokens and renormalize."""
    if k < 1:
        raise ValueError("k must be at least 1")
    arr = np.asarray(probs, dtype=float)
    keep = np.argsort(-arr, kind="stable")[:k]
    filtered = np.zeros_like(arr)
    filtered[keep] = arr[keep]
    total = filtered.sum()
    if total <= 0.0:
        raise ValueError("Top-k subset has zero probability mass")
    return filtered / total


def top_p_probs(probs, p):
    """Keep the smallest prefix of tokens whose cumulative mass reaches p, then renormalize."""
    if not (0.0 < p <= 1.0):
        raise ValueError("p must be in (0, 1]")
    arr = np.asarray(probs, dtype=float)
    if p == 1.0:
        total = arr.sum()
        if total <= 0.0:
            raise ValueError("Top-p subset has zero probability mass")
        return arr / total
    order = np.argsort(-arr, kind="stable")
    cum = np.cumsum(arr[order])
    cutoff = len(order) - 1
    for idx, mass in enumerate(cum):
        # Tiny tolerance for float sums like 0.7 + 0.2 == 0.8999999999999999.
        if mass >= p - 1e-12:
            cutoff = idx
            break
    keep = order[: cutoff + 1]
    filtered = np.zeros_like(arr)
    filtered[keep] = arr[keep]
    total = filtered.sum()
    if total <= 0.0:
        raise ValueError("Top-p subset has zero probability mass")
    return filtered / total


def pick_greedy_id(scores, rng=None):
    """Pick the highest-scoring token ID, breaking ties by lowest ID or uniformly via rng."""
    arr = np.asarray(scores, dtype=float)
    if not np.any(np.isfinite(arr)):
        raise ValueError("No allowed tokens available to decode")
    if rng is None:
        return int(np.argmax(arr))
    best = np.flatnonzero(arr == arr.max())
    return int(best[0]) if len(best) == 1 else int(rng.choice(best))


def greedy_decode(model, prompt_ids, max_new_tokens, min_new_tokens=0,
                  stop_on_eos=True, ban_bos=True, ban_unk=True, seed=None):
    """Pick the single highest-probability allowed token at each step."""
    logit_fn = make_logit_fn(model)
    rng = np.random.default_rng(seed) if seed is not None else None
    history = list(prompt_ids)
    generated, total_log_prob = [], 0.0

    for step in range(max_new_tokens):
        raw_logits = np.asarray(logit_fn(history), dtype=float)
        raw_log_p = log_softmax(raw_logits)
        masked = mask_logits(raw_log_p, step, min_new_tokens, ban_bos, ban_unk)

        next_id = pick_greedy_id(masked, rng=rng)
        generated.append(next_id)
        history.append(next_id)
        total_log_prob += float(raw_log_p[next_id])
        if stop_on_eos and next_id == EOS_ID:
            break

    return generated, total_log_prob


def _beam_rank_score(log_prob, length, length_penalty):
    if length == 0 or length_penalty == 0.0:
        return log_prob
    return log_prob / (length ** length_penalty)


def beam_search_decode(model, prompt_ids, max_new_tokens, beam_width=3, length_penalty=0.0,
                       min_new_tokens=0, stop_on_eos=True, ban_bos=True, ban_unk=True):
    """Maintain the top beam_width hypotheses scored by (length-normalized) log-probability."""
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1")

    logit_fn = make_logit_fn(model)
    prompt = list(prompt_ids)
    # Each beam entry is (generated_ids, sum_log_prob, finished).
    beams = [([], 0.0, False)]

    for step in range(max_new_tokens):
        candidates = []
        for seq, log_p, finished in beams:
            if finished:
                candidates.append((seq, log_p, True))
                continue

            raw_logits = np.asarray(logit_fn(prompt + seq), dtype=float)
            raw_log_p = log_softmax(raw_logits)
            masked = mask_logits(raw_log_p, step, min_new_tokens, ban_bos, ban_unk)
            valid_ids = np.flatnonzero(np.isfinite(masked))
            if len(valid_ids) == 0:
                raise ValueError("No allowed tokens available to decode")

            # Expand only the top beam_width extensions from this beam.
            order = np.argsort(-raw_log_p[valid_ids], kind="stable")
            top_ids = valid_ids[order[:beam_width]]
            for tid in top_ids:
                tid = int(tid)
                new_seq = seq + [tid]
                new_log_p = log_p + float(raw_log_p[tid])
                is_done = stop_on_eos and (tid == EOS_ID)
                candidates.append((new_seq, new_log_p, is_done))

        candidates.sort(
            key=lambda item: (-_beam_rank_score(item[1], len(item[0]), length_penalty), item[0])
        )
        beams = candidates[:beam_width]
        if all(finished for _, _, finished in beams):
            break

    best_seq, best_log_p, _ = beams[0]
    return best_seq, best_log_p


def sample_decode(model, prompt_ids, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                  seed=42, min_new_tokens=0, stop_on_eos=True, ban_bos=True, ban_unk=True):
    """Sample sequentially using optional temperature, top-k, and top-p filtering."""
    logit_fn = make_logit_fn(model)
    rng = np.random.default_rng(seed)
    history = list(prompt_ids)
    generated, total_log_prob = [], 0.0

    for step in range(max_new_tokens):
        raw_logits = np.asarray(logit_fn(history), dtype=float)
        raw_log_p = log_softmax(raw_logits)
        masked = mask_logits(raw_logits, step, min_new_tokens, ban_bos, ban_unk)
        probs = logits_to_probs(masked, temperature=temperature)
        if top_k is not None:
            probs = top_k_probs(probs, top_k)
        if top_p is not None:
            probs = top_p_probs(probs, top_p)

        next_id = int(rng.choice(len(probs), p=probs))
        generated.append(next_id)
        history.append(next_id)
        total_log_prob += float(raw_log_p[next_id])
        if stop_on_eos and next_id == EOS_ID:
            break

    return generated, total_log_prob


def random_sample_decode(model, prompt_ids, max_new_tokens, seed=42, **kwargs):
    return sample_decode(model, prompt_ids, max_new_tokens, temperature=1.0, seed=seed, **kwargs)


def temperature_sample_decode(model, prompt_ids, max_new_tokens, temperature=1.0, seed=42, **kwargs):
    return sample_decode(model, prompt_ids, max_new_tokens, temperature=temperature, seed=seed, **kwargs)


def top_k_decode(model, prompt_ids, max_new_tokens, k=10, temperature=1.0, seed=42, **kwargs):
    return sample_decode(model, prompt_ids, max_new_tokens, temperature=temperature, top_k=k, seed=seed, **kwargs)


def top_p_decode(model, prompt_ids, max_new_tokens, p=0.9, temperature=1.0, seed=42, **kwargs):
    return sample_decode(model, prompt_ids, max_new_tokens, temperature=temperature, top_p=p, seed=seed, **kwargs)


def brute_force_decode(model, prompt_ids, length, ban_bos=False, ban_unk=False, max_sequences=10000):
    """Enumerate all allowed sequences of exact length to find the true global optimum."""
    logit_fn = make_logit_fn(model)
    prompt = list(prompt_ids)
    vocab_size = len(logit_fn(prompt))
    allowed = [
        tid for tid in range(vocab_size)
        if not (ban_bos and tid == BOS_ID) and not (ban_unk and tid == UNK_ID)
    ]
    if len(allowed) ** length > max_sequences:
        raise ValueError(f"Brute-force search too large: {len(allowed) ** length} sequences")

    all_results = []
    for seq_tuple in itertools.product(allowed, repeat=length):
        seq = list(seq_tuple)
        history, log_p = list(prompt), 0.0
        for tid in seq:
            log_p += float(log_softmax(np.asarray(logit_fn(history), dtype=float))[tid])
            history.append(tid)
        all_results.append((seq, log_p))

    all_results.sort(key=lambda item: (-item[1], item[0]))
    return all_results[0][0], all_results[0][1], all_results


def build_counterexample_model():
    """Return a 3-token, 2-step Markov model where Greedy < Beam(2) < Global Optimum."""
    id_to_token = ["a", "b", "c"]
    step1 = np.array([0.40, 0.35, 0.25], dtype=float)
    step2 = {
        0: np.array([0.35, 0.35, 0.30], dtype=float),  # 0.40 * 0.35 = 0.140 (a -> a)
        1: np.array([0.50, 0.25, 0.25], dtype=float),  # 0.35 * 0.50 = 0.175 (b -> a)
        2: np.array([0.90, 0.05, 0.05], dtype=float),  # 0.25 * 0.90 = 0.225 (c -> a)
    }
    def toy_logits(history):
        probs = step1 if not history else step2[history[-1]]
        return np.log(probs)

    return toy_logits, id_to_token


def distinct_ngram_ratio(tokens, n):
    """Return the fraction of unique n-grams in a token sequence (distinct-n)."""
    if len(tokens) < n or n < 1:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)
