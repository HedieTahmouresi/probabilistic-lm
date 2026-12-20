"""Character and word tokenizers, training-only vocabulary, and sequence markers."""

from collections import Counter
import re

BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"

BOS_ID = 0
EOS_ID = 1
UNK_ID = 2
FIRST_TOKEN_ID = 3

# Match words (with internal apostrophes), numbers, whitespace runs, or single punctuation.
WORD_PATTERN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+|\s+|.")


def tokenize_chars(text):
    """Split text into individual characters."""
    return list(text)


def tokenize_words(text):
    """Split text into words, numbers, whitespace runs, and punctuation."""
    return WORD_PATTERN.findall(text)


class Vocabulary:
    """Mapping between string tokens and integer IDs, built from training data only."""

    def __init__(self, tokens):
        self.id_to_token = [BOS, EOS, UNK] + list(tokens)
        self.token_to_id = {token: idx for idx, token in enumerate(self.id_to_token)}

    @classmethod
    def from_passages(cls, train_passages, max_size=None):
        """Build a vocabulary ordered by descending training frequency."""
        counts = Counter()
        for passage in train_passages:
            counts.update(passage)

        sorted_tokens = sorted(counts.keys(), key=lambda tok: (-counts[tok], tok))
        if max_size is not None:
            sorted_tokens = sorted_tokens[:max_size]
        return cls(sorted_tokens)

    def __len__(self):
        return len(self.id_to_token)

    @property
    def source_tokens(self):
        """Return only the non-special tokens learned from training data."""
        return self.id_to_token[FIRST_TOKEN_ID:]

    def encode(self, tokens):
        """Map string tokens to integer IDs, using UNK_ID for unseen tokens."""
        return [self.token_to_id.get(token, UNK_ID) for token in tokens]

    def decode(self, token_ids):
        """Recover the original string from source token IDs."""
        tokens = []
        for token_id in token_ids:
            if token_id < FIRST_TOKEN_ID or token_id >= len(self.id_to_token):
                raise ValueError(f"Token ID {token_id} is not a lossless source token")
            tokens.append(self.id_to_token[token_id])
        return "".join(tokens)


def add_boundaries(token_ids, order):
    """Pad a non-empty token ID list with (order - 1) BOS tokens and one EOS token."""
    if order < 1:
        raise ValueError("order must be at least 1")
    if not token_ids:
        return []
    return [BOS_ID] * (order - 1) + list(token_ids) + [EOS_ID]
