"""Empirical statistics over source tokens and within-passage token pairs."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from math import fsum, isclose, isfinite, log2


def token_counts(passages: Iterable[Iterable[str]]) -> Counter[str]:
    """Count source token occurrences across passages."""
    return Counter(token for passage in passages for token in passage)


def token_probabilities(counts: Mapping[str, int]) -> dict[str, float]:
    """Normalize source token counts. An empty sample returns an empty mapping."""
    total = sum(counts.values())
    return {token: count / total for token, count in counts.items()} if total else {}


def entropy(probabilities: Iterable[float]) -> float:
    """Compute entropy in bits for a probability distribution, skipping zeros."""
    return fsum(-p * log2(p) for p in probabilities if p != 0)


def kl_divergence(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Return D(P || Q) in bits. Missing keys mean zero probability.

    Both distributions must be finite, nonnegative and normalized within 1e-12.
    Positive P mass outside the support of Q gives infinite divergence.
    """
    for distribution in (p, q):
        if (any(not isfinite(value) or value < 0 for value in distribution.values())
                or not isclose(fsum(distribution.values()), 1, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("probabilities must be finite, nonnegative and sum to one")
    terms = []
    for token, probability in p.items():
        if probability == 0:
            continue
        reference = q.get(token, 0)
        if reference == 0:
            return float("inf")
        terms.append(probability * (log2(probability) - log2(reference)))
    return max(0.0, fsum(terms))


def length_moments(passages: Iterable[Sequence[str]]) -> tuple[float, float] | None:
    """Return mean and population variance in source token units; None for no passages."""
    lengths = [len(passage) for passage in passages]
    if not lengths:
        return None
    mean = fsum(lengths) / len(lengths)
    variance = fsum((length - mean) ** 2 for length in lengths) / len(lengths)
    return mean, variance


def lexical_ranks(counts: Mapping[str, int]) -> list[tuple[str, int]]:
    """Rank letter-based word tokenizer tokens by count, then code-point order."""
    words = [(token, count) for token, count in counts.items() if token[0].isalpha()]
    return sorted(words, key=lambda item: (-item[1], item[0]))


class LagCounts:
    """Sparse joint counts and marginals from the same eligible ordered pairs."""

    def __init__(self, pairs: Counter[tuple[str, str]]):
        self.pairs = pairs
        self.left = Counter()
        self.right = Counter()
        for (left, right), count in pairs.items():
            self.left[left] += count
            self.right[right] += count
        self.total = pairs.total()

    def joint(self, left: str, right: str) -> float | None:
        """Return the joint probability, or None when no pairs were eligible."""
        return self.pairs[left, right] / self.total if self.total else None

    def conditional(self, left: str, right: str) -> float | None:
        """Return P(right | left), or None when left occurs in no eligible pair."""
        return self.pairs[left, right] / self.left[left] if self.left[left] else None

    def covariance(self, left: str, right: str) -> float | None:
        """Return population covariance of two token indicators over eligible pairs."""
        if not self.total:
            return None
        numerator = self.pairs[left, right] * self.total - self.left[left] * self.right[right]
        return numerator / self.total**2

    def conditional_entropy(self) -> float | None:
        """Return H(right | left) in bits, or None when there are no pairs."""
        if not self.total:
            return None
        return fsum(
            -(count / self.total) * log2(count / self.left[left])
            for (left, _), count in self.pairs.items()
        )

    def mutual_information(self) -> float | None:
        """Return I(left; right) in bits, or None when there are no pairs."""
        if not self.total:
            return None
        return fsum(
            (count / self.total) * log2(count * self.total / (self.left[left] * self.right[right]))
            for (left, right), count in self.pairs.items()
        )


def lag_counts(passages: Iterable[Sequence[str]], lag: int) -> LagCounts:
    """Count (token at i, token at i+lag) for each valid i within each passage."""
    if lag < 1:
        raise ValueError("lag must be positive")
    pairs = Counter(
        (passage[index], passage[index + lag])
        for passage in passages
        for index in range(len(passage) - lag)
    )
    return LagCounts(pairs)
