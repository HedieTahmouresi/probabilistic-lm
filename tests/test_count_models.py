import math
import unittest

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.tokenization import BOS_ID, UNK_ID, Vocabulary


class CountModelTests(unittest.TestCase):
    def test_unigram_mle_map_and_bayesian_by_hand(self):
        vocab = Vocabulary(["A", "B"])
        passages = [vocab.encode(["A", "A"])]
        # Target IDs are [EOS, UNK, A, B] (V = 4). Counts are (1, 0, 2, 0), total = 3.
        cases = [
            ("mle", None, [1 / 3, 0.0, 2 / 3, 0.0]),
            ("map", 1.0, [1 / 3, 0.0, 2 / 3, 0.0]),
            ("map", 2.0, [2 / 7, 1 / 7, 3 / 7, 1 / 7]),
            ("bayesian", 1.0, [2 / 7, 1 / 7, 3 / 7, 1 / 7]),
            ("bayesian", 2.0, [3 / 11, 2 / 11, 4 / 11, 2 / 11]),
        ]
        for estimator, alpha, expected in cases:
            model = NGramModel(order=1, vocab_size=len(vocab), estimator=estimator, alpha=alpha)
            model.fit(passages)
            dist = model.predict()
            self.assertTrue(all(p >= 0.0 for p in dist))
            self.assertAlmostEqual(sum(dist), 1.0, places=12)
            for actual, ref in zip(dist, expected):
                self.assertAlmostEqual(actual, ref, places=12)

    def test_zero_probability_and_unk_target(self):
        vocab = Vocabulary(["A"])
        passages = [vocab.encode(["A", "A"])]
        # Target IDs are [EOS, UNK, A] (V = 3).
        mle = NGramModel(order=1, vocab_size=len(vocab), estimator="mle").fit(passages)
        bayes = NGramModel(order=1, vocab_size=len(vocab), estimator="bayesian", alpha=2.0).fit(passages)

        self.assertEqual(mle.prob(UNK_ID), 0.0)
        self.assertEqual(mle.log_prob(UNK_ID), -math.inf)
        # Bayesian: (0 + 2) / (3 + 3 * 2) = 2 / 9.
        self.assertAlmostEqual(bayes.prob(UNK_ID), 2 / 9, places=12)
        self.assertAlmostEqual(bayes.log_prob(UNK_ID), math.log(2 / 9), places=12)

    def test_bigram_unseen_context_rules(self):
        vocab = Vocabulary(["A", "B"])
        a, b = vocab.encode(["A", "B"])
        # Training sequences: [BOS, A, A, EOS] and [BOS, A, EOS].
        # Context (A,) saw [A, EOS, EOS] -> P(EOS|A)=2/3, P(A|A)=1/3.
        # Context (B,) was never seen.
        passages = [[a, a], [a]]

        mle = NGramModel(order=2, vocab_size=len(vocab), estimator="mle").fit(passages)
        self.assertAlmostEqual(mle.prob(a, [BOS_ID]), 1.0, places=12)
        self.assertEqual(mle.predict([a]), [2 / 3, 0.0, 1 / 3, 0.0])
        # Unseen context (B,) in MLE backs off to unigram counts: 2 EOS, 3 A out of 5 targets.
        self.assertEqual(mle.predict([b]), [2 / 5, 0.0, 3 / 5, 0.0])
        self.assertFalse(mle.is_context_seen([b]))
        self.assertTrue(mle.is_context_seen([a]))

        # Unseen context (B,) in MAP and Bayesian returns uniform 1 / V = 1/4.
        for estimator, alpha in [("map", 2.0), ("bayesian", 2.0)]:
            model = NGramModel(order=2, vocab_size=len(vocab), estimator=estimator, alpha=alpha).fit(passages)
            self.assertEqual(model.predict([b]), [0.25, 0.25, 0.25, 0.25])

    def test_trigram_backoff_to_longest_seen_suffix(self):
        vocab = Vocabulary(["A", "B", "C"])
        a, b, c = vocab.encode(["A", "B", "C"])
        # Sequences: [BOS, BOS, A, B, A, EOS] and [BOS, BOS, B, C, EOS].
        model = NGramModel(order=3, vocab_size=len(vocab), estimator="mle").fit([[a, b, a], [b, c]])

        # Seen trigram context (A, B) -> always followed by A.
        self.assertEqual(model.predict([a, b]), [0.0, 0.0, 1.0, 0.0, 0.0])
        # Unseen trigram context (C, B) backs off to bigram (B,) which saw A once and C once.
        self.assertEqual(model.predict([c, b]), [0.0, 0.0, 0.5, 0.0, 0.5])
        # Unseen trigram (A, UNK) backs off all the way to unigram (total 7 targets).
        self.assertEqual(model.predict([a, UNK_ID]), [2 / 7, 0.0, 2 / 7, 2 / 7, 1 / 7])

    def test_bayesian_adaptive_vs_frozen_unigram(self):
        vocab = Vocabulary(["A", "B"])
        a, b = vocab.encode(["A", "B"])
        # Training passage [A] -> unigram counts: A=1, EOS=1, total=2, V=4, alpha=1.
        model = NGramModel(order=1, vocab_size=len(vocab), estimator="bayesian", alpha=1.0).fit([[a]])

        # Scoring [A, A] without EOS:
        # Frozen: (1+1)/(2+4) * (1+1)/(2+4) = (2/6) * (2/6).
        # Adaptive: (1+1)/(2+4) * (2+1)/(3+4) = (2/6) * (3/7).
        frozen = model.bayesian_sequence_log_prob([a, a], adaptive=False, include_eos=False)
        adaptive = model.bayesian_sequence_log_prob([a, a], adaptive=True, include_eos=False)

        self.assertAlmostEqual(frozen, math.log((2 / 6) * (2 / 6)), places=12)
        self.assertAlmostEqual(adaptive, math.log((2 / 6) * (3 / 7)), places=12)
        self.assertGreater(adaptive, frozen)

        # Exchangeability: adaptive unigram probability is invariant to token order.
        p_aba = model.bayesian_sequence_log_prob([a, b, a], adaptive=True, include_eos=False)
        p_aab = model.bayesian_sequence_log_prob([a, a, b], adaptive=True, include_eos=False)
        self.assertAlmostEqual(p_aba, p_aab, places=12)

        # Adaptive scoring must not mutate the fitted model counts.
        self.assertEqual(model.context_totals[()], 2)

    def test_bayesian_adaptive_updates_active_bigram_context(self):
        vocab = Vocabulary(["A", "B"])
        a, b = vocab.encode(["A", "B"])
        # Training: [A, B] -> (BOS,)->A=1, (A,)->B=1, (B,)->EOS=1. V=4, alpha=1.
        model = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=1.0).fit([[a, b]])

        # Sequence [A, B, A, B] without EOS visits context (A,) twice with target B:
        # Step 1 (BOS->A): (1+1)/(1+4) = 2/5
        # Step 2 (A->B):   (1+1)/(1+4) = 2/5
        # Step 3 (B->A):   (0+1)/(1+4) = 1/5
        # Step 4 (A->B):   frozen = 2/5, adaptive = (2+1)/(2+4) = 3/6 = 1/2
        frozen = model.bayesian_sequence_log_prob([a, b, a, b], adaptive=False, include_eos=False)
        adaptive = model.bayesian_sequence_log_prob([a, b, a, b], adaptive=True, include_eos=False)

        self.assertAlmostEqual(frozen, math.log((2 / 5) * (2 / 5) * (1 / 5) * (2 / 5)), places=12)
        self.assertAlmostEqual(adaptive, math.log((2 / 5) * (2 / 5) * (1 / 5) * (3 / 6)), places=12)
        self.assertEqual(model.context_totals[(a,)], 1)

    def test_mle_and_bayesian_recover_synthetic_distribution(self):
        # Generate synthetic passages [A, nxt] where nxt is B (70%) or C (30%).
        # Since A is never at the end of a passage, P(B|A)=0.7 and P(C|A)=0.3 exactly.
        rng = np.random.default_rng(42)
        vocab = Vocabulary(["A", "B", "C"])
        a, b, c = vocab.encode(["A", "B", "C"])
        true_probs = {a: 0.0, b: 0.7, c: 0.3}

        passages = [[a, int(rng.choice([b, c], p=[0.7, 0.3]))] for _ in range(10000)]

        mle = NGramModel(order=2, vocab_size=len(vocab), estimator="mle").fit(passages)
        bayes = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=1.0).fit(passages)

        for model in (mle, bayes):
            for tok, truth in true_probs.items():
                self.assertAlmostEqual(model.prob(tok, [a]), truth, delta=0.02)
