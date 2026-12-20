import math
import unittest

from probabilistic_lm.statistics import (
    conditional_entropy,
    conditional_probability,
    count_lag_pairs,
    count_tokens,
    entropy,
    indicator_covariance,
    joint_probability,
    kl_divergence,
    lexical_ranks,
    mutual_information,
    sequence_length_stats,
    token_probabilities,
)
from probabilistic_lm.tokenization import tokenize_chars, tokenize_words


class StatisticsTests(unittest.TestCase):
    def test_probabilities_and_constant_variance(self):
        passages = [tokenize_chars("ABA"), tokenize_chars("ABBA")]
        counts = count_tokens(passages)
        probs = token_probabilities(counts)

        self.assertEqual(counts, {"A": 4, "B": 3})
        self.assertTrue(all(p >= 0 for p in probs.values()))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=12)
        self.assertAlmostEqual(probs["A"], 4 / 7, places=12)

        # Length stats: lengths are [3, 4] -> mean = 3.5, pop var = 0.25.
        self.assertEqual(sequence_length_stats(passages), (3.5, 0.25))
        # Variance of a constant random variable is 0.
        self.assertEqual(sequence_length_stats(["AAA", "BBB", "CCC"]), (3.0, 0.0))

    def test_entropy_and_kl_properties(self):
        p = {"A": 0.5, "B": 0.5}
        q = {"A": 0.25, "B": 0.75}

        self.assertAlmostEqual(entropy(p.values()), 1.0, places=12)
        self.assertEqual(kl_divergence(p, p), 0.0)
        self.assertGreaterEqual(kl_divergence(p, q), 0.0)
        expected_kl = 0.5 * math.log2(0.5 / 0.25) + 0.5 * math.log2(0.5 / 0.75)
        self.assertAlmostEqual(kl_divergence(p, q), expected_kl, places=12)
        # Positive P mass where Q is 0 gives infinite KL.
        self.assertEqual(kl_divergence(p, {"A": 1.0, "B": 0.0}), float("inf"))

    def test_lag_pairs_mi_and_covariance_by_hand(self):
        # Lag-1 pairs from "ABA" and "ABBA": (A,B), (B,A), (A,B), (B,B), (B,A) -> 5 pairs total.
        # Left counts: A=2, B=3. Right counts: A=2, B=3.
        passages = ["ABA", "ABBA"]
        pairs = count_lag_pairs(passages, lag=1)

        self.assertEqual(pairs, {("A", "B"): 2, ("B", "A"): 2, ("B", "B"): 1})
        self.assertAlmostEqual(joint_probability(pairs, "A", "B"), 2 / 5, places=12)
        self.assertAlmostEqual(conditional_probability(pairs, "A", "B"), 1.0, places=12)
        self.assertAlmostEqual(conditional_probability(pairs, "B", "A"), 2 / 3, places=12)
        self.assertIsNone(conditional_probability(pairs, "Z", "A"))

        # Cov(1[X=A], 1[Y=B]) = P(A,B) - P(X=A)*P(Y=B) = 2/5 - (2/5)*(3/5) = 0.16.
        self.assertAlmostEqual(indicator_covariance(pairs, "A", "B"), 0.16, places=12)

        # Identity check: I(X; Y) = H(Y) - H(Y | X).
        h_y = entropy([2 / 5, 3 / 5])
        h_y_given_x = conditional_entropy(pairs)
        mi = mutual_information(pairs)
        self.assertAlmostEqual(mi, h_y - h_y_given_x, places=12)

    def test_lexical_ranks_only_keeps_words(self):
        tokens = tokenize_words("Go! go go. 123")
        ranked = lexical_ranks(count_tokens([tokens]))
        self.assertEqual(ranked, [("go", 2), ("Go", 1)])
