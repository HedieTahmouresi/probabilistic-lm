"""Sparse count language models and categorical predictions."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

from probabilistic_lm.tokenization import BOS, EOS, FIRST_SOURCE_ID, UNK, Vocabulary, model_sequence


class CountModel:
    """Fit sparse unigram, bigram or trigram rows on encoded passages and EOS targets."""

    def __init__(self, passages: Iterable[Sequence[int]], vocabulary: Vocabulary,
                 estimator: str, *, order: int, alpha: float | None = None):
        if order not in (1, 2, 3):
            raise ValueError("model order must be 1, 2 or 3")
        if estimator == "mle" and alpha is None:
            pseudocount = 0.0
        elif (estimator == "map" and alpha is not None
              and math.isfinite(alpha) and alpha >= 1):
            pseudocount = alpha - 1
        elif (estimator == "bayesian" and alpha is not None
              and math.isfinite(alpha) and alpha > 0):
            pseudocount = alpha
        else:
            raise ValueError("use MLE without alpha, MAP with alpha >= 1, "
                             "or Bayesian prediction with alpha > 0 (finite alpha)")

        stop_id = FIRST_SOURCE_ID + len(vocabulary.source_tokens)
        self.target_ids = range(EOS, stop_id)
        self._context_length = order - 1
        self._estimator = estimator
        counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        for passage in passages:
            if any(not UNK <= token_id < stop_id for token_id in passage):
                raise ValueError("passages must contain source IDs or UNK")
            sequence = model_sequence(passage, order)
            for position in range(self._context_length, len(sequence)):
                context = tuple(sequence[position - self._context_length:position])
                target = sequence[position]
                counts[context][target] += 1
                if estimator == "mle":
                    # Each suffix retains the BOS padding of its own order.
                    for offset in range(1, len(context) + 1):
                        counts[context[offset:]][target] += 1
        if not counts:
            raise ValueError("fitting requires at least one prediction target")

        self._pseudocount = pseudocount
        # Scale the row weights so a large finite alpha cannot overflow the total.
        self._scale = max(1.0, pseudocount)
        prior_mass = len(self.target_ids) * (pseudocount / self._scale)
        self._rows = {context: (row, row.total() / self._scale + prior_mass)
                      for context, row in counts.items()}

    def _row(self, history: Sequence[int]) -> tuple[Counter[int], float] | None:
        start = max(0, len(history) - self._context_length)
        suffix = tuple(history[start:])
        context = (BOS,) * (self._context_length - len(suffix)) + suffix
        row = self._rows.get(context)
        if self._estimator == "mle":
            while row is None:
                context = context[1:]
                row = self._rows.get(context)
        return row

    def predict(self, history: Sequence[int] = ()) -> tuple[float, ...]:
        """Return the ordered EOS, UNK and source probabilities after a history."""
        row = self._row(history)
        if row is None:
            return (1 / len(self.target_ids),) * len(self.target_ids)
        counts, normalizer = row
        return tuple((counts[token_id] + self._pseudocount)
                     / self._scale / normalizer for token_id in self.target_ids)

    def log_probability(self, target_id: int, history: Sequence[int] = ()) -> float:
        """Return a target's natural log probability, with -inf for a true zero."""
        if target_id not in self.target_ids:
            raise ValueError("target ID is outside the prediction support")
        row = self._row(history)
        if row is None:
            return -math.log(len(self.target_ids))
        counts, normalizer = row
        weight = counts[target_id] + self._pseudocount
        if weight == 0:
            return -math.inf
        return math.log(weight) - math.log(self._scale) - math.log(normalizer)



class UnigramModel(CountModel):
    """Fit a single categorical row with no conditioning history."""

    def __init__(self, passages: Iterable[Sequence[int]], vocabulary: Vocabulary,
                 estimator: str, *, alpha: float | None = None):
        super().__init__(passages, vocabulary, estimator, order=1, alpha=alpha)
