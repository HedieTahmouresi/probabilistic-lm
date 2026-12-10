import math
import unittest

from probabilistic_lm.count_models import CountModel
from probabilistic_lm.tokenization import BOS, UNK, Vocabulary


class UnigramTests(unittest.TestCase):
    def test_ordered_predictions_for_a_tiny_passage(self):
        vocabulary = Vocabulary(["A", "B"])
        passages = [vocabulary.encode(["A", "A"]), []]
        # In ID order (EOS, UNK, A, B), the target counts are (1, 0, 2, 0).
        cases = (
            ("mle", None, (1 / 3, 0, 2 / 3, 0)),
            ("map", 1, (1 / 3, 0, 2 / 3, 0)),
            ("map", 2, (2 / 7, 1 / 7, 3 / 7, 1 / 7)),
            ("bayesian", 1, (2 / 7, 1 / 7, 3 / 7, 1 / 7)),
            ("bayesian", 2, (3 / 11, 2 / 11, 4 / 11, 2 / 11)),
        )
        for estimator, alpha, expected in cases:
            with self.subTest(estimator=estimator, alpha=alpha):
                model = CountModel(passages, vocabulary, estimator, order=1, alpha=alpha)
                actual = model.predict()
                self.assertEqual(len(actual), len(expected))
                self.assertTrue(all(probability >= 0 for probability in actual))
                self.assertAlmostEqual(sum(actual), 1, delta=1e-12)
                for probability, reference in zip(actual, expected, strict=True):
                    self.assertAlmostEqual(probability, reference, delta=1e-12)

    def test_log_probability_distinguishes_unknown_and_invalid_targets(self):
        vocabulary = Vocabulary(["A"])
        passages = [vocabulary.encode(["A", "A"])]
        unknown_id, = vocabulary.encode(["unseen"])
        self.assertEqual(unknown_id, UNK)

        mle = CountModel(passages, vocabulary, "mle", order=1)
        predictive = CountModel(passages, vocabulary, "bayesian", order=1, alpha=2)
        self.assertEqual(mle.log_probability(unknown_id), -math.inf)
        self.assertAlmostEqual(predictive.log_probability(unknown_id),
                               math.log(2 / 9), delta=1e-12)
        with self.assertRaises(ValueError):
            mle.log_probability(BOS)


class BigramTests(unittest.TestCase):
    def test_bos_padding_and_estimator_specific_unseen_contexts(self):
        vocabulary = Vocabulary(["A", "B"])
        a, b = vocabulary.encode(["A", "B"])
        passages = [[a, a], [a], []]
        mle = CountModel(passages, vocabulary, "mle", order=2)
        self.assertEqual(mle.predict(), (0, 0, 1, 0))
        self.assertEqual(mle.predict([BOS]), (0, 0, 1, 0))
        self.assertEqual(mle.predict([BOS, a]), (2 / 3, 0, 1 / 3, 0))
        self.assertEqual(mle.log_probability(b, [a]), -math.inf)

        # The full training targets are three A and two EOS. B never precedes a target.
        cases = (
            ("mle", None, (2 / 5, 0, 3 / 5, 0)),
            ("map", 1, (1 / 4, 1 / 4, 1 / 4, 1 / 4)),
            ("map", 2, (1 / 4, 1 / 4, 1 / 4, 1 / 4)),
            ("bayesian", 2, (1 / 4, 1 / 4, 1 / 4, 1 / 4)),
        )
        for estimator, alpha, expected in cases:
            with self.subTest(estimator=estimator, alpha=alpha):
                model = CountModel(passages, vocabulary, estimator, order=2, alpha=alpha)
                self.assertEqual(model.predict([b]), expected)
                self.assertAlmostEqual(model.log_probability(a, [b]),
                                       math.log(expected[2]), delta=1e-12)


class TrigramTests(unittest.TestCase):
    def test_bos_padding_and_longest_observed_suffix(self):
        vocabulary = Vocabulary(["A", "B", "C"])
        a, b, c = vocabulary.encode(["A", "B", "C"])
        model = CountModel([[a, b, a], [b, c]], vocabulary, "mle", order=3)

        # Rows are ordered EOS, UNK, A, B, C.
        starts = (0, 0, 1 / 2, 1 / 2, 0)
        self.assertEqual(model.predict(), starts)
        self.assertEqual(model.predict([BOS, BOS]), starts)
        self.assertEqual(model.predict([a]), (0, 0, 0, 1, 0))
        self.assertEqual(model.predict([a]), model.predict([BOS, a]))

        # AB was observed. CB was unseen, but B preceded A and C once each.
        self.assertEqual(model.predict([a, b]), (0, 0, 1, 0, 0))
        self.assertEqual(model.log_probability(c, [a, b]), -math.inf)
        self.assertEqual(model.predict([c, b]), (0, 0, 1 / 2, 0, 1 / 2))
        self.assertAlmostEqual(model.log_probability(c, [c, b]), math.log(1 / 2),
                               delta=1e-12)

        # UNK never preceded a target, so the unigram counts supply the row.
        self.assertEqual(model.predict([a, UNK]), (2 / 7, 0, 2 / 7, 2 / 7, 1 / 7))
