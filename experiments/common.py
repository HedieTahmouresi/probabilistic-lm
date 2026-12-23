"""Shared helpers for experiment scripts: data loading, CSV/JSON saving, and plotting."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from probabilistic_lm.data import load_text, split_passages, split_train_val_test
from probabilistic_lm.tokenization import Vocabulary, tokenize_chars, tokenize_words

SHAKESPEARE_PATH = Path("data/raw/tiny-shakespeare.txt")


def load_shakespeare(max_word_vocab=None, train_ratio=0.8, val_ratio=0.1):
    """Load Tiny Shakespeare, split sequentially, and build training-only char/word vocabs."""
    text = load_text(SHAKESPEARE_PATH)
    splits = split_train_val_test(split_passages(text), train_ratio=train_ratio, val_ratio=val_ratio)

    data = {"raw_text": text, "splits": splits}
    specs = [("character", tokenize_chars, None), ("word", tokenize_words, max_word_vocab)]
    for name, tok_fn, max_size in specs:
        tok_splits = {k: [tok_fn(p) for p in v] for k, v in splits.items()}
        vocab = Vocabulary.from_passages(tok_splits["train"], max_size=max_size)
        data[name] = {
            "vocab": vocab,
            "train_tok": tok_splits["train"],
            "val_tok": tok_splits["validation"],
            "test_tok": tok_splits["test"],
            "train": [vocab.encode(p) for p in tok_splits["train"]],
            "val": [vocab.encode(p) for p in tok_splits["validation"]],
            "test": [vocab.encode(p) for p in tok_splits["test"]],
        }
    return data


def save_csv(path, rows):
    """Write a list of dicts to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    """Write a dictionary to a formatted JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def save_fig(fig, path, dpi=150, rect=None):
    """Tighten layout, save figure, and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
