import math
import unittest

from probabilistic_lm.count_models import UnigramModel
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
                model = UnigramModel(passages, vocabulary, estimator, alpha=alpha)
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

        mle = UnigramModel(passages, vocabulary, "mle")
        predictive = UnigramModel(passages, vocabulary, "bayesian", alpha=2)
        self.assertEqual(mle.log_probability(unknown_id), -math.inf)
        self.assertAlmostEqual(predictive.log_probability(unknown_id),
                               math.log(2 / 9), delta=1e-12)
        with self.assertRaises(ValueError):
            mle.log_probability(BOS)
