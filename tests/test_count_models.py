from collections import Counter, defaultdict
import math
import unittest

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID, Vocabulary, add_boundaries


class CountModelTests(unittest.TestCase):
    def test_unigram_mle_map_and_bayesian_by_hand(self):
        vocab = Vocabulary(["A", "B"])
        passages = [vocab.encode(["A", "A"])]
        # Vocab order is [BOS, EOS, UNK, A, B]. Targets are [EOS, UNK, A, B] (V = 4).
        # Counts are (EOS=1, UNK=0, A=2, B=0), total = 3, with P(BOS) = 0.
        cases = [
            ("mle", None, [0.0, 1 / 3, 0.0, 2 / 3, 0.0]),
            ("map", 1.0, [0.0, 1 / 3, 0.0, 2 / 3, 0.0]),
            ("map", 2.0, [0.0, 2 / 7, 1 / 7, 3 / 7, 1 / 7]),
            ("bayesian", 1.0, [0.0, 2 / 7, 1 / 7, 3 / 7, 1 / 7]),
            ("bayesian", 2.0, [0.0, 3 / 11, 2 / 11, 4 / 11, 2 / 11]),
        ]
        for estimator, alpha, expected in cases:
            model = NGramModel(order=1, vocab_size=len(vocab), estimator=estimator, alpha=alpha)
            model.fit(passages)
            probs = model.predict_probs()
            self.assertEqual(probs[BOS_ID], 0.0)
            self.assertTrue(np.all(probs >= 0.0))
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
            np.testing.assert_allclose(probs, expected, atol=1e-12)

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
        np.testing.assert_allclose(mle.predict_probs([a]), [0.0, 2 / 3, 0.0, 1 / 3, 0.0], atol=1e-12)
        # Unseen context (B,) in MLE backs off to unigram counts: 2 EOS, 3 A out of 5 targets.
        np.testing.assert_allclose(mle.predict_probs([b]), [0.0, 2 / 5, 0.0, 3 / 5, 0.0], atol=1e-12)
        self.assertFalse(mle.is_context_seen([b]))
        self.assertTrue(mle.is_context_seen([a]))

        # Unseen context (B,) in MAP and Bayesian returns uniform 1 / V = 1/4 over targets.
        for estimator, alpha in [("map", 2.0), ("bayesian", 2.0)]:
            model = NGramModel(order=2, vocab_size=len(vocab), estimator=estimator, alpha=alpha).fit(passages)
            np.testing.assert_allclose(model.predict_probs([b]), [0.0, 0.25, 0.25, 0.25, 0.25], atol=1e-12)

    def test_trigram_backoff_to_longest_seen_suffix(self):
        vocab = Vocabulary(["A", "B", "C"])
        a, b, c = vocab.encode(["A", "B", "C"])
        # Sequences: [BOS, BOS, A, B, A, EOS] and [BOS, BOS, B, C, EOS].
        model = NGramModel(order=3, vocab_size=len(vocab), estimator="mle").fit([[a, b, a], [b, c]])

        # Seen trigram context (A, B) -> always followed by A.
        np.testing.assert_allclose(model.predict_probs([a, b]), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], atol=1e-12)
        # Unseen trigram context (C, B) backs off to bigram (B,) which saw A once and C once.
        np.testing.assert_allclose(model.predict_probs([c, b]), [0.0, 0.0, 0.0, 0.5, 0.0, 0.5], atol=1e-12)
        # Unseen trigram (A, UNK) backs off all the way to unigram (total 7 targets).
        np.testing.assert_allclose(
            model.predict_probs([a, UNK_ID]), [0.0, 2 / 7, 0.0, 2 / 7, 2 / 7, 1 / 7], atol=1e-12
        )

    def test_predict_probs_matches_prob(self):
        vocab = Vocabulary(["A", "B"])
        a, b = vocab.encode(["A", "B"])
        passages = [[a, b, a], [a]]

        for estimator, alpha in [("mle", None), ("map", 2.0), ("bayesian", 0.5)]:
            model = NGramModel(order=2, vocab_size=len(vocab), estimator=estimator, alpha=alpha).fit(passages)
            for history in ([BOS_ID], [a], [b], [UNK_ID]):
                probs = model.predict_probs(history)
                self.assertEqual(probs[BOS_ID], 0.0)
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
                for tid in range(EOS_ID, len(vocab)):
                    self.assertAlmostEqual(probs[tid], model.prob(tid, history), places=12)

    def test_sequence_log_prob_with_eos_and_zero_prob(self):
        vocab = Vocabulary(["A", "B"])
        a, b = vocab.encode(["A", "B"])
        # Training: [BOS, A, B, EOS] -> P(A|BOS)=1, P(B|A)=1, P(EOS|B)=1, P(A|B)=0.
        mle = NGramModel(order=2, vocab_size=len(vocab), estimator="mle").fit([[a, b]])
        self.assertAlmostEqual(mle.sequence_log_prob([a, b], include_eos=True), 0.0, places=12)
        self.assertEqual(mle.sequence_log_prob([a, b, a], include_eos=True), -math.inf)

        # Bayesian (alpha=1, V=4) with EOS: (1+1)/(1+4) = 2/5 on each of the 3 seen steps.
        bayes = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=1.0).fit([[a, b]])
        expected = 3 * math.log(2 / 5)
        self.assertAlmostEqual(bayes.sequence_log_prob([a, b], include_eos=True), expected, places=12)

    def test_invalid_target_id_raises(self):
        vocab = Vocabulary(["A", "B"])
        a = vocab.encode(["A"])[0]
        model = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=1.0).fit([[a]])

        for bad_id in (BOS_ID, -1, len(vocab)):
            with self.assertRaises(ValueError):
                model.prob(bad_id, [a])
            with self.assertRaises(ValueError):
                model.bayesian_sequence_log_prob([a, bad_id], adaptive=True, include_eos=False)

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

    def test_adaptive_matches_closed_form_dirichlet_multinomial_lgamma(self):
        vocab = Vocabulary(["A", "B", "C"])
        a, b, c = vocab.encode(["A", "B", "C"])
        alpha = 0.7
        model = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=alpha)
        model.fit([[a, b, a], [b, c, a]])

        # Independent closed-form ordered Dirichlet-Multinomial log probability via math.lgamma.
        passage = [a, b, a, b, c, a]
        seq = add_boundaries(passage, order=2)
        delta_counts = defaultdict(Counter)
        for i in range(1, len(seq)):
            delta_counts[(seq[i - 1],)][seq[i]] += 1

        ref_log_p = 0.0
        v = model.num_targets
        for ctx, targets in delta_counts.items():
            n_ctx = model.context_totals.get(ctx, 0)
            d_ctx = sum(targets.values())
            ref_log_p += math.lgamma(n_ctx + v * alpha) - math.lgamma(n_ctx + d_ctx + v * alpha)
            for tok, d_tok in targets.items():
                n_tok = model.counts[ctx].get(tok, 0)
                ref_log_p += math.lgamma(n_tok + d_tok + alpha) - math.lgamma(n_tok + alpha)

        actual = model.bayesian_sequence_log_prob(passage, adaptive=True, include_eos=True)
        self.assertAlmostEqual(actual, ref_log_p, places=12)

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
