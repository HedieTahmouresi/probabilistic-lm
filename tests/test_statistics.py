import unittest

from probabilistic_lm.statistics import (
    entropy, kl_divergence, lag_counts, length_moments, lexical_ranks, token_counts,
    token_probabilities,
)
from probabilistic_lm.tokenization import character_tokens, word_tokens


class CorpusStatisticsTest(unittest.TestCase):
    def test_kl_divergence(self):
        observed = {"A": 1.0, "B": 0.0}
        self.assertEqual(kl_divergence(observed, observed), 0.0)
        self.assertEqual(kl_divergence(observed, {"A": 0.25, "B": 0.75}), 2.0)
        self.assertEqual(kl_divergence(observed, {"B": 1.0}), float("inf"))
        self.assertAlmostEqual(
            kl_divergence({"A": 0.5, "B": 0.5}, {"A": 0.25, "B": 0.75}),
            0.2075187496394219,
            delta=1e-12,
        )
        with self.assertRaises(ValueError):
            kl_divergence(observed, {"A": 1.25, "B": -0.25})
        with self.assertRaises(ValueError):
            kl_divergence(observed, {"A": 0.5})

    def test_marginal_lengths_and_lexical_ranks(self):
        passages = [character_tokens(b"ABA"), character_tokens(b"ABBA")]
        counts = token_counts(passages)
        self.assertEqual(counts, {"A": 4, "B": 3})
        self.assertEqual(token_probabilities(counts), {"A": 4 / 7, "B": 3 / 7})
        self.assertEqual(token_probabilities({}), {})
        self.assertAlmostEqual(
            entropy([*token_probabilities(counts).values(), 0]), 0.9852281360342515, delta=1e-12
        )
        self.assertEqual(length_moments(passages), (3.5, 0.25))
        self.assertEqual(length_moments([[], []]), (0, 0))
        self.assertIsNone(length_moments([]))
        words = word_tokens(b"Go! go go. 123")
        self.assertEqual(lexical_ranks(token_counts([words])), [("go", 2), ("Go", 1)])

    def test_within_passage_lag_statistics(self):
        passages = ["ABA", "ABBA", "", "A"]
        table = lag_counts(passages, 1)
        self.assertEqual(table.pairs, {("A", "B"): 2, ("B", "A"): 2, ("B", "B"): 1})
        self.assertEqual(table.total, 5)
        self.assertEqual(table.joint("A", "B"), 2 / 5)
        self.assertEqual(table.joint("A", "A"), 0)
        self.assertEqual(table.conditional("A", "B"), 1)
        self.assertEqual(table.conditional("A", "A"), 0)
        self.assertIsNone(table.conditional("Z", "B"))
        for left in ("A", "B"):
            self.assertAlmostEqual(
                sum(table.conditional(left, right) for right in ("A", "B")), 1.0, delta=1e-12
            )
        self.assertAlmostEqual(sum(table.joint(*pair) for pair in table.pairs), 1.0, delta=1e-12)
        self.assertEqual(table.covariance("A", "B"), 0.16)
        self.assertEqual(table.covariance("Z", "B"), 0)
        self.assertAlmostEqual(table.conditional_entropy(), 0.5509775004326937, delta=1e-12)
        self.assertAlmostEqual(table.mutual_information(), 0.4199730940219749, delta=1e-12)
        self.assertAlmostEqual(
            table.mutual_information(), entropy([2 / 5, 3 / 5]) - table.conditional_entropy(),
            delta=1e-12,
        )
        self.assertEqual(lag_counts(passages, 2).pairs, {("A", "A"): 1, ("A", "B"): 1, ("B", "A"): 1})
        empty = lag_counts(passages, 4)
        self.assertEqual(empty.total, 0)
        self.assertIsNone(empty.joint("A", "A"))
        self.assertIsNone(empty.conditional_entropy())
        self.assertIsNone(empty.mutual_information())
        self.assertIsNone(empty.covariance("A", "B"))
        with self.assertRaises(ValueError):
            lag_counts(passages, 0)
