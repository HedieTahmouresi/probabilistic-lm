"""Sparse unigram, bigram, and trigram language models (MLE, MAP, Bayesian)."""

from collections import Counter, defaultdict
import math

from probabilistic_lm.tokenization import BOS_ID, EOS_ID, add_boundaries


class NGramModel:
    """Sparse n-gram model supporting MLE, MAP, and Bayesian predictive estimation."""

    def __init__(self, order, vocab_size, estimator="mle", alpha=None):
        if order not in (1, 2, 3):
            raise ValueError("order must be 1, 2, or 3")
        if estimator == "mle":
            self.pseudocount = 0.0
        elif estimator == "map" and alpha is not None and alpha >= 1.0:
            self.pseudocount = alpha - 1.0
        elif estimator == "bayesian" and alpha is not None and alpha > 0.0:
            self.pseudocount = alpha
        else:
            raise ValueError("Use mle (no alpha), map (alpha >= 1), or bayesian (alpha > 0)")

        self.order = order
        self.estimator = estimator
        self.alpha = alpha
        # BOS_ID (0) only appears in contexts, never as a predicted target.
        self.target_ids = list(range(EOS_ID, vocab_size))
        self.num_targets = len(self.target_ids)

        self.counts = defaultdict(Counter)
        self.context_totals = Counter()

    def fit(self, encoded_passages):
        """Count (context, next_token) occurrences sparsely over training passages."""
        context_len = self.order - 1
        for passage in encoded_passages:
            seq = add_boundaries(passage, self.order)
            for i in range(context_len, len(seq)):
                context = tuple(seq[i - context_len : i])
                target = seq[i]
                self.counts[context][target] += 1
                self.context_totals[context] += 1

                # For MLE, also keep shorter suffix counts so unseen contexts can back off.
                if self.estimator == "mle":
                    for k in range(1, len(context) + 1):
                        short_ctx = context[k:]
                        self.counts[short_ctx][target] += 1
                        self.context_totals[short_ctx] += 1

        if not self.context_totals:
            raise ValueError("Training data must contain at least one non-empty passage")
        return self

    def _get_context(self, history):
        """Extract the fixed-length context tuple (BOS-padded on the left if short)."""
        context_len = self.order - 1
        if context_len == 0:
            return ()
        recent = tuple(history[-context_len:])
        pad_len = context_len - len(recent)
        return (BOS_ID,) * pad_len + recent

    def _lookup_context(self, history):
        """Find the active context; MLE backs off to the longest seen suffix."""
        context = self._get_context(history)
        if self.estimator == "mle":
            while context not in self.context_totals and len(context) > 0:
                context = context[1:]
        return context

    def prob(self, target_id, history=()):
        """Return P(target_id | history) using the model's estimator."""
        if target_id < EOS_ID or target_id >= EOS_ID + self.num_targets:
            raise ValueError(f"Invalid target token ID: {target_id}")

        context = self._lookup_context(history)
        total = self.context_totals.get(context, 0)

        # Unseen context rule: Bayesian and MAP fall back to the uniform Dirichlet prior (1 / V).
        if total == 0:
            return 1.0 / self.num_targets

        count = self.counts[context].get(target_id, 0)
        return (count + self.pseudocount) / (total + self.num_targets * self.pseudocount)

    def log_prob(self, target_id, history=()):
        """Return natural log P(target_id | history), or -inf if probability is zero."""
        p = self.prob(target_id, history)
        if p == 0.0:
            return -math.inf
        return math.log(p)

    def predict(self, history=()):
        """Return the full probability distribution over EOS, UNK, and source token IDs."""
        return [self.prob(tid, history) for tid in self.target_ids]
