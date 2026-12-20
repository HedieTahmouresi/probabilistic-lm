import unittest

from probabilistic_lm.tokenization import (
    BOS_ID,
    EOS_ID,
    UNK_ID,
    Vocabulary,
    add_boundaries,
    tokenize_chars,
    tokenize_words,
)


class TokenizationTests(unittest.TestCase):
    def test_char_and_word_tokenizers_are_lossless(self):
        text = "We know't, we'll go!\n\nLine 2.\n"
        self.assertEqual("".join(tokenize_chars(text)), text)
        self.assertEqual("".join(tokenize_words(text)), text)
        self.assertEqual(
            tokenize_words("We know't, 2!"),
            ["We", " ", "know't", ",", " ", "2", "!"],
        )

    def test_training_only_vocab_maps_unseen_to_unk(self):
        train_passages = [tokenize_words("the cat sat")]
        vocab = Vocabulary.from_passages(train_passages)

        # Training tokens round-trip cleanly.
        train_ids = vocab.encode(train_passages[0])
        self.assertEqual(vocab.decode(train_ids), "the cat sat")

        # An unseen word maps to UNK_ID and cannot be losslessly decoded.
        val_ids = vocab.encode(["dog"])
        self.assertEqual(val_ids, [UNK_ID])
        with self.assertRaises(ValueError):
            vocab.decode(val_ids)

    def test_max_vocab_size_caps_source_tokens(self):
        train_passages = [tokenize_words("a a a b b c")]
        vocab = Vocabulary.from_passages(train_passages, max_size=2)
        self.assertEqual(len(vocab.source_tokens), 2)
        self.assertEqual(vocab.encode(["c"]), [UNK_ID])

    def test_add_boundaries(self):
        self.assertEqual(add_boundaries([3, 4], order=1), [3, 4, EOS_ID])
        self.assertEqual(add_boundaries([3, 4], order=2), [BOS_ID, 3, 4, EOS_ID])
        self.assertEqual(add_boundaries([3, 4], order=3), [BOS_ID, BOS_ID, 3, 4, EOS_ID])
        self.assertEqual(add_boundaries([], order=3), [])
