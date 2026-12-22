"""Load text corpora and split them into train, validation, and test passages."""

from pathlib import Path
import re


def load_text(path):
    """Read a UTF-8 text file as a plain string."""
    return Path(path).read_text(encoding="utf-8")


def load_gutenberg_text(path):
    """Read a Project Gutenberg text file and strip its header and footer markers."""
    text = load_text(path)
    start_match = re.search(r"\*\*\* START OF .*?\*\*\*\r?\n", text)
    end_match = re.search(r"\*\*\* END OF .*?\*\*\*", text)
    start = start_match.end() if start_match else 0
    end = end_match.start() if end_match else len(text)
    return text[start:end].lstrip("\r\n")


def split_passages(text):
    """Split text into passages on blank lines while keeping exact text intact."""
    parts = re.split(r"(\n{2,})", text)
    # Keep leading blank lines attached to the first passage so no blank-only passage is created.
    if len(parts) >= 3 and parts[0] == "":
        parts[2] = parts[1] + parts[2]
        parts = parts[2:]

    passages = []
    for i in range(0, len(parts), 2):
        chunk = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if chunk or sep:
            passages.append(chunk + sep)
    return passages


def split_train_val_test(passages, train_ratio=0.8, val_ratio=0.1):
    """Split passages sequentially into train, validation, and test sets."""
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")

    n = len(passages)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    if train_end == 0 or val_end == train_end or val_end == n:
        raise ValueError("Not enough passages to form non-empty train, validation, and test splits")

    return {
        "train": passages[:train_end],
        "validation": passages[train_end:val_end],
        "test": passages[val_end:],
    }
