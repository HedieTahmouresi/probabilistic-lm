"""Raw UTF-8 corpus boundaries."""

import re


def split_passages(
    raw: bytes, cut_percentages: tuple[int, int]
) -> dict[str, list[tuple[int, int]]]:
    """Split a raw UTF-8 corpus into passages and assign them to train/validation/test."""
    first, second = cut_percentages
    if not 0 < first < second < 100:
        raise ValueError("cut percentages must increase between 0 and 100")
    boundaries = [match.end() for match in re.finditer(rb"\n{2,}", raw)
                  if match.end() < len(raw)]
    if len(boundaries) < 2:
        raise ValueError("at least two interior passage boundaries are required")
    # Compare distances in exact hundredths of a byte.
    cuts = [min(boundaries, key=lambda offset: (abs(100 * offset - pct * len(raw)), offset))
            for pct in cut_percentages]
    if cuts[0] == cuts[1]:
        raise ValueError("both targets snapped to the same passage boundary")
    splits = {}
    offsets = [0, *boundaries, len(raw)]
    spans = list(zip(offsets[:-1], offsets[1:], strict=True))
    for name, start, stop in zip(
        ("train", "validation", "test"), [0, *cuts], [*cuts, len(raw)], strict=True
    ):
        splits[name] = [(a, b) for a, b in spans if start <= a < stop]
    return splits
