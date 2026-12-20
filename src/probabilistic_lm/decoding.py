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
        vocab_size = model.num_targets + EOS_ID

        def ngram_logits(history):
            context = model._lookup_context(history)
            total = model.context_totals.get(context, 0)
            probs = np.zeros(vocab_size, dtype=float)
            if total == 0:
                probs[EOS_ID:] = 1.0 / model.num_targets
            else:
                denom = total + model.num_targets * model.pseudocount
                probs[EOS_ID:] = model.pseudocount / denom
                for tid, count in model.counts[context].items():
                    probs[tid] = (count + model.pseudocount) / denom

            logits = np.full(vocab_size, -np.inf, dtype=float)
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
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    arr = np.asarray(logits, dtype=float)
    if not np.any(np.isfinite(arr)):
        raise ValueError("At least one logit must be finite")
    return softmax(arr, temperature=temperature)


def top_k_probs(probs, k):
    """Keep only the k highest-probability tokens and renormalize."""
    if k < 1:
        raise ValueError("k must be at least 1")
    arr = np.asarray(probs, dtype=float)
    keep = np.argsort(-arr, kind="stable")[: min(k, len(arr))]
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
    order = np.argsort(-arr, kind="stable")
    cum = np.cumsum(arr[order])
    cutoff = min(int(np.searchsorted(cum, p, side="left")), len(order) - 1)
    keep = order[: cutoff + 1]
    filtered = np.zeros_like(arr)
    filtered[keep] = arr[keep]
    total = filtered.sum()
    if total <= 0.0:
        raise ValueError("Top-p subset has zero probability mass")
    return filtered / total


def greedy_decode(
    model,
    prompt_ids,
    max_new_tokens,
    min_new_tokens=0,
    stop_on_eos=True,
    ban_bos=True,
    ban_unk=True,
):
    """Pick the single highest-probability allowed token at each step."""
    logit_fn = make_logit_fn(model)
    history = list(prompt_ids)
    generated = []
    total_log_prob = 0.0

    for step in range(max_new_tokens):
        raw_logits = np.asarray(logit_fn(history), dtype=float)
        raw_log_p = log_softmax(raw_logits)
        masked = mask_logits(raw_logits, step, min_new_tokens, ban_bos, ban_unk)
        if not np.any(np.isfinite(masked)):
            raise ValueError("No allowed tokens available to decode")

        next_id = int(np.argmax(masked))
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


def beam_search_decode(
    model,
    prompt_ids,
    max_new_tokens,
    beam_width=3,
    length_penalty=0.0,
    min_new_tokens=0,
    stop_on_eos=True,
    ban_bos=True,
    ban_unk=True,
    return_all=False,
):
    """Maintain the top beam_width hypotheses scored by (length-normalized) log-probability."""
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1")
    logit_fn = make_logit_fn(model)
    prompt = list(prompt_ids)
    beams = [([], 0.0, False)]

    for step in range(max_new_tokens):
        candidates = []
        for gen, log_p, done in beams:
            if done:
                candidates.append((gen, log_p, True))
                continue

            raw_logits = np.asarray(logit_fn(prompt + gen), dtype=float)
            raw_log_p = log_softmax(raw_logits)
            masked = mask_logits(raw_logits, step, min_new_tokens, ban_bos, ban_unk)
            valid_ids = np.flatnonzero(np.isfinite(masked))
            if len(valid_ids) == 0:
                raise ValueError("No allowed tokens available to decode")

            # Only the top beam_width extensions of a single beam can enter the global top beam_width.
            order = np.argsort(-raw_log_p[valid_ids], kind="stable")[:beam_width]
            for tid in valid_ids[order]:
                tid = int(tid)
                new_gen = gen + [tid]
                new_log_p = log_p + float(raw_log_p[tid])
                new_done = stop_on_eos and tid == EOS_ID
                candidates.append((new_gen, new_log_p, new_done))

        candidates.sort(
            key=lambda item: (-_beam_rank_score(item[1], len(item[0]), length_penalty), item[0])
        )
        beams = candidates[:beam_width]
        if all(done for _, _, done in beams):
            break

    ranked = [
        (gen, log_p, _beam_rank_score(log_p, len(gen), length_penalty))
        for gen, log_p, _ in beams
    ]
    if return_all:
        return ranked
    return ranked[0][0], ranked[0][1]


def sample_decode(
    model,
    prompt_ids,
    max_new_tokens,
    temperature=1.0,
    top_k=None,
    top_p=None,
    seed=42,
    min_new_tokens=0,
    stop_on_eos=True,
    ban_bos=True,
    ban_unk=True,
):
    """Sample sequentially using optional temperature, top-k, and top-p filtering."""
    logit_fn = make_logit_fn(model)
    rng = np.random.default_rng(seed)
    history = list(prompt_ids)
    generated = []
    total_log_prob = 0.0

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
    """Sample directly from the untempered model distribution (T = 1)."""
    return sample_decode(model, prompt_ids, max_new_tokens, temperature=1.0, seed=seed, **kwargs)


def temperature_sample_decode(model, prompt_ids, max_new_tokens, temperature=1.0, seed=42, **kwargs):
    """Sample after scaling logits by 1 / temperature."""
    return sample_decode(
        model, prompt_ids, max_new_tokens, temperature=temperature, seed=seed, **kwargs
    )


def top_k_decode(model, prompt_ids, max_new_tokens, k=10, temperature=1.0, seed=42, **kwargs):
    """Sample from the top-k highest-probability tokens."""
    return sample_decode(
        model, prompt_ids, max_new_tokens, temperature=temperature, top_k=k, seed=seed, **kwargs
    )


def top_p_decode(model, prompt_ids, max_new_tokens, p=0.9, temperature=1.0, seed=42, **kwargs):
    """Sample from the smallest nucleus of tokens whose cumulative probability reaches p."""
    return sample_decode(
        model, prompt_ids, max_new_tokens, temperature=temperature, top_p=p, seed=seed, **kwargs
    )


def brute_force_decode(model, prompt_ids, length, ban_bos=False, ban_unk=False, max_sequences=10000):
    """Enumerate all allowed sequences of exact length to find the true global optimum."""
    logit_fn = make_logit_fn(model)
    prompt = list(prompt_ids)
    vocab_size = len(logit_fn(prompt))

    allowed = []
    for tid in range(vocab_size):
        if ban_bos and tid == BOS_ID:
            continue
        if ban_unk and tid == UNK_ID:
            continue
        allowed.append(tid)

    total_combos = len(allowed) ** length
    if total_combos > max_sequences:
        raise ValueError(f"Brute-force search too large: {total_combos} sequences")

    all_results = []
    for seq_tuple in itertools.product(allowed, repeat=length):
        seq = list(seq_tuple)
        history = list(prompt)
        log_p = 0.0
        for tid in seq:
            raw_log_p = log_softmax(np.asarray(logit_fn(history), dtype=float))
            log_p += float(raw_log_p[tid])
            history.append(tid)
        all_results.append((seq, log_p))

    all_results.sort(key=lambda item: (-item[1], item[0]))
    return all_results[0][0], all_results[0][1], all_results


def build_counterexample_model():
    """Return a 3-token, 2-step Markov model where Greedy < Beam(2) < Global Optimum."""
    id_to_token = ["a", "b", "c"]
    step1 = np.array([0.40, 0.35, 0.25], dtype=float)
    step2 = {
        0: np.array([0.35, 0.35, 0.30], dtype=float),  # max: 0.40 * 0.35 = 0.140 (a -> a)
        1: np.array([0.50, 0.25, 0.25], dtype=float),  # max: 0.35 * 0.50 = 0.175 (b -> a)
        2: np.array([0.90, 0.05, 0.05], dtype=float),  # max: 0.25 * 0.90 = 0.225 (c -> a)
    }

    def next_logits(history):
        probs = step1 if not history else step2[history[-1]]
        return np.log(probs)

    return next_logits, id_to_token


def distinct_ngram_ratio(tokens, n):
    """Return the fraction of unique n-grams in a token sequence (distinct-n)."""
    if len(tokens) < n or n < 1:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)
