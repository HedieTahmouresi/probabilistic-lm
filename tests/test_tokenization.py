import unittest

from probabilistic_lm.data import split_passages
from probabilistic_lm.statistics import lag_counts
from probabilistic_lm.tokenization import (
    BOS, EOS, UNK, character_tokens, fit_vocabulary, model_sequence, word_tokens,
)


class TokenizationTest(unittest.TestCase):
    def test_exact_utf8_round_trip(self):
        raw = "'Don't' l’été e\u0301 １２ 12--12!\r\n\n".encode()
        self.assertEqual(character_tokens(raw), list(raw.decode()))
        self.assertEqual(word_tokens(raw), [
            "'", "Don't", "'", " ", "l’été", " ", "e", "\u0301", " ",
            "１２", " ", "12", "-", "-", "12", "!", "\r\n\n",
        ])
        for tokenize in (character_tokens, word_tokens):
            self.assertEqual("".join(tokenize(raw)).encode(), raw)
            self.assertEqual(tokenize(b""), [])
            with self.assertRaises(UnicodeDecodeError):
                tokenize(b"\xff")

    def test_training_ids_and_model_boundaries(self):
        raw = b"B A B\n\nFOX\n\nEOS"
        splits = split_passages(raw, (47, 80))
        for tokenize, expected_ids in (
            (character_tokens, [5, 4, 6, 4, 5, 3, 3]),
            (word_tokens, [4, 3, 6, 3, 4, 5]),
        ):
            train = [tokenize(raw[start:stop]) for start, stop in splits["train"]]
            validation = [tokenize(raw[start:stop]) for start, stop in splits["validation"]]
            vocabulary = fit_vocabulary(train)
            source_ids = vocabulary.encode(train[0])
            self.assertEqual(source_ids, expected_ids)
            self.assertEqual(vocabulary.decode(source_ids), raw[:7])
            self.assertEqual(lag_counts(train, 1).total, len(expected_ids) - 1)
            self.assertEqual(vocabulary.encode(validation[0])[0], UNK)
            with self.assertRaises(ValueError):
                vocabulary.decode(vocabulary.encode(validation[0]))
            self.assertEqual(model_sequence(source_ids, 3), [BOS, BOS, *source_ids, EOS])
            self.assertEqual(model_sequence(source_ids, 1), [*source_ids, EOS])
            self.assertEqual(model_sequence([], 3), [])
        literal = fit_vocabulary([word_tokens(b"EOS UNK BOS")])
        self.assertEqual(literal.decode(literal.encode(word_tokens(b"EOS UNK BOS"))), b"EOS UNK BOS")
