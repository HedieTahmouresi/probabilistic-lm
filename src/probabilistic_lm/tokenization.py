"""Reversible UTF-8 tokenization and training-fitted token IDs."""

from collections import Counter
from collections.abc import Iterable, Sequence

BOS, EOS, UNK = range(3)
FIRST_SOURCE_ID = 3


def character_tokens(raw: bytes) -> list[str]:
    """Return the Unicode code points in strictly decoded UTF-8 bytes."""
    return list(raw.decode("utf-8"))


def word_tokens(raw: bytes) -> list[str]:
    """Preserve letter runs, internal apostrophes, whitespace and decimal runs."""
    source = raw.decode("utf-8")
    tokens = []
    start = 0
    while start < len(source):
        first = source[start]
        stop = start + 1
        if first.isalpha():
            while stop < len(source):
                if source[stop].isalpha():
                    stop += 1
                elif (source[stop] in "'’" and stop + 1 < len(source)
                      and source[stop + 1].isalpha()):
                    stop += 2
                else:
                    break
        elif first.isspace():
            while stop < len(source) and source[stop].isspace():
                stop += 1
        elif first.isdecimal():
            while stop < len(source) and source[stop].isdecimal():
                stop += 1
        tokens.append(source[start:stop])
        start = stop
    return tokens


class Vocabulary:
    """A fixed ID ordering for source strings, following the three reserved IDs."""

    def __init__(self, source_tokens: Sequence[str]):
        self.source_tokens = tuple(source_tokens)
        self._ids = {token: index for index, token in
                     enumerate(self.source_tokens, start=FIRST_SOURCE_ID)}

    def encode(self, tokens: Iterable[str]) -> list[int]:
        """Map source strings to IDs, using UNK for strings absent from training."""
        return [self._ids.get(token, UNK) for token in tokens]

    def decode(self, ids: Iterable[int]) -> bytes:
        """Recover UTF-8 bytes from source IDs. Reserved and invalid IDs raise ValueError."""
        tokens = []
        for token_id in ids:
            index = token_id - FIRST_SOURCE_ID
            if not 0 <= index < len(self.source_tokens):
                raise ValueError(f"ID {token_id} does not identify a source token")
            tokens.append(self.source_tokens[index])
        return "".join(tokens).encode("utf-8")


def fit_vocabulary(training_passages: Iterable[Iterable[str]]) -> Vocabulary:
    """Order training-only tokens by descending count, then by code-point order."""
    counts = Counter(token for passage in training_passages for token in passage)
    return Vocabulary(sorted(counts, key=lambda token: (-counts[token], token)))


def model_sequence(source_ids: Sequence[int], order: int) -> list[int]:
    """Pad a nonempty source sequence with order-1 BOS markers and one EOS target."""
    if order < 1:
        raise ValueError("model order must be positive")
    if not source_ids:
        return []
    return [BOS] * (order - 1) + [*source_ids, EOS]
