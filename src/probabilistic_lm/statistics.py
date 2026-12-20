"""Descriptive corpus statistics: probabilities, entropy, KL, MI, covariance, and Zipf."""

from collections import Counter
import math


def count_tokens(passages):
    """Count token occurrences across all passages."""
    counts = Counter()
    for passage in passages:
        counts.update(passage)
    return counts


def token_probabilities(counts):
    """Normalize token counts into a probability dictionary."""
    total = sum(counts.values())
    if total == 0:
        return {}
    return {token: count / total for token, count in counts.items()}


def sequence_length_stats(passages):
    """Return (mean, population variance) of passage lengths in tokens."""
    if not passages:
        return None
    lengths = [len(passage) for passage in passages]
    mean = sum(lengths) / len(lengths)
    variance = sum((length - mean) ** 2 for length in lengths) / len(lengths)
    return mean, variance


def entropy(probs):
    """Compute Shannon entropy H(P) in bits."""
    total = 0.0
    for p in probs:
        if p > 0:
            total -= p * math.log2(p)
    return total


def kl_divergence(p, q):
    """Compute KL divergence D_KL(P || Q) in bits."""
    total = 0.0
    for token, p_val in p.items():
        if p_val == 0:
            continue
        q_val = q.get(token, 0.0)
        if q_val == 0:
            return float("inf")
        total += p_val * math.log2(p_val / q_val)
    return max(0.0, total)


def count_lag_pairs(passages, lag):
    """Count (token[i], token[i + lag]) pairs within each passage."""
    if lag < 1:
        raise ValueError("lag must be at least 1")
    pair_counts = Counter()
    for passage in passages:
        for i in range(len(passage) - lag):
            pair_counts[(passage[i], passage[i + lag])] += 1
    return pair_counts


def lag_marginals(pair_counts):
    """Compute left and right marginal counts from observed pair counts."""
    left_counts = Counter()
    right_counts = Counter()
    for (left, right), count in pair_counts.items():
        left_counts[left] += count
        right_counts[right] += count
    return left_counts, right_counts


def joint_probability(pair_counts, left, right):
    """Return P(X = left, Y = right) over all observed pairs."""
    total = sum(pair_counts.values())
    if total == 0:
        return None
    return pair_counts.get((left, right), 0) / total


def conditional_probability(pair_counts, left, right):
    """Return P(Y = right | X = left), or None if left was never observed."""
    left_counts, _ = lag_marginals(pair_counts)
    if left_counts[left] == 0:
        return None
    return pair_counts.get((left, right), 0) / left_counts[left]


def conditional_entropy(pair_counts):
    """Compute conditional entropy H(Y | X) in bits."""
    total = sum(pair_counts.values())
    if total == 0:
        return None
    left_counts, _ = lag_marginals(pair_counts)
    h_cond = 0.0
    for (left, _), count in pair_counts.items():
        p_xy = count / total
        p_y_given_x = count / left_counts[left]
        h_cond -= p_xy * math.log2(p_y_given_x)
    return h_cond


def mutual_information(pair_counts):
    """Compute mutual information I(X; Y) in bits."""
    total = sum(pair_counts.values())
    if total == 0:
        return None
    left_counts, right_counts = lag_marginals(pair_counts)
    mi = 0.0
    for (left, right), count in pair_counts.items():
        p_xy = count / total
        p_x = left_counts[left] / total
        p_y = right_counts[right] / total
        mi += p_xy * math.log2(p_xy / (p_x * p_y))
    return mi


def indicator_covariance(pair_counts, token_x, token_y):
    """Compute Cov(1[X = token_x], 1[Y = token_y]) = P(x, y) - P(x) * P(y)."""
    total = sum(pair_counts.values())
    if total == 0:
        return None
    left_counts, right_counts = lag_marginals(pair_counts)
    p_xy = pair_counts.get((token_x, token_y), 0) / total
    p_x = left_counts.get(token_x, 0) / total
    p_y = right_counts.get(token_y, 0) / total
    return p_xy - p_x * p_y


def lexical_ranks(counts):
    """Rank letter-based word tokens by descending count, then alphabetical order."""
    words = [(token, count) for token, count in counts.items() if token[0].isalpha()]
    return sorted(words, key=lambda item: (-item[1], item[0]))
