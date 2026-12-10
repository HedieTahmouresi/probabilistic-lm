"""Sparse count language models and categorical predictions."""

import math
from collections import Counter
from collections.abc import Iterable, Sequence

from probabilistic_lm.tokenization import EOS, FIRST_SOURCE_ID, UNK, Vocabulary, model_sequence


class UnigramModel:
    """Fit one categorical row on encoded passages and their EOS targets."""

    def __init__(self, passages: Iterable[Sequence[int]], vocabulary: Vocabulary,
                 estimator: str, *, alpha: float | None = None):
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
        self._counts: Counter[int] = Counter()
        for passage in passages:
            if any(not UNK <= token_id < stop_id for token_id in passage):
                raise ValueError("passages must contain source IDs or UNK")
            self._counts.update(model_sequence(passage, order=1))
        if not self._counts:
            raise ValueError("fitting requires at least one prediction target")

        self._pseudocount = pseudocount
        # Scale the row weights so a large finite alpha cannot overflow the total.
        self._scale = max(1.0, pseudocount)
        self._normalizer = (self._counts.total() / self._scale
                            + len(self.target_ids) * (pseudocount / self._scale))

    def predict(self) -> tuple[float, ...]:
        """Return probabilities for EOS, UNK and source IDs in vocabulary order."""
        return tuple((self._counts[token_id] + self._pseudocount)
                     / self._scale / self._normalizer for token_id in self.target_ids)

    def log_probability(self, target_id: int) -> float:
        """Return a target's natural log probability, with -inf for a true zero."""
        if target_id not in self.target_ids:
            raise ValueError("target ID is outside the prediction support")
        weight = self._counts[target_id] + self._pseudocount
        if weight == 0:
            return -math.inf
        return math.log(weight) - math.log(self._scale) - math.log(self._normalizer)
