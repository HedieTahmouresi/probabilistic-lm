import tempfile
from pathlib import Path
import unittest

from probabilistic_lm.data import load_gutenberg_text, split_passages, split_train_val_test


class DataSplitTests(unittest.TestCase):
    def test_split_passages_is_lossless(self):
        text = "First line.\n\nSecond passage.\n\n\nThird passage.\n"
        passages = split_passages(text)
        self.assertEqual(passages, ["First line.\n\n", "Second passage.\n\n\n", "Third passage.\n"])
        self.assertEqual("".join(passages), text)

    def test_split_passages_handles_leading_blank_lines(self):
        text = "\n\nFirst passage.\n\nSecond passage.\n"
        passages = split_passages(text)
        self.assertEqual(passages, ["\n\nFirst passage.\n\n", "Second passage.\n"])
        self.assertEqual("".join(passages), text)

    def test_train_val_test_split_is_sequential_and_complete(self):
        passages = [f"p{i}\n\n" for i in range(10)]
        splits = split_train_val_test(passages, train_ratio=0.8, val_ratio=0.1)
        self.assertEqual(len(splits["train"]), 8)
        self.assertEqual(len(splits["validation"]), 1)
        self.assertEqual(len(splits["test"]), 1)
        self.assertEqual(splits["train"] + splits["validation"] + splits["test"], passages)

    def test_load_gutenberg_strips_header_and_footer(self):
        sample = (
            "Header junk\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK 1342 ***\n\n\n"
            "Chapter 1\n\nIt is a truth universally acknowledged.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK 1342 ***\n"
            "Footer license\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "book.txt"
            path.write_text(sample, encoding="utf-8")
            body = load_gutenberg_text(path)
        self.assertEqual(body, "Chapter 1\n\nIt is a truth universally acknowledged.\n")
