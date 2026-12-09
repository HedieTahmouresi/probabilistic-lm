import unittest

from probabilistic_lm.data import split_passages


class SplitPassagesTest(unittest.TestCase):
    def test_exact_ties_and_separator_ownership(self):
        raw = b"A\n\nB\n\n\nC\n\nD12345678\n"
        splits = split_passages(raw, (25, 45))
        self.assertEqual(splits, {
            "train": [(0, 3)],
            "validation": [(3, 7), (7, 10)],
            "test": [(10, 20)],
        })
        self.assertEqual(b"".join(raw[a:b] for spans in splits.values()
                                  for a, b in spans), raw)

    def test_no_interior_cut_at_end_of_file(self):
        with self.assertRaises(ValueError):
            split_passages(b"A\n\nB\n\n", (40, 80))
