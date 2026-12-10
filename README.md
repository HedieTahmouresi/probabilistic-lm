# Probabilistic language models

## Local setup

Use Python 3.12. From the repository root, create the environment and run the offline smoke test.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python -m unittest discover -s tests -v
```

The smoke fixture checks UTF-8 input, float64 frequency arithmetic and headless PNG rendering.

## Corpus acquisition

```sh
mkdir -p data/raw
curl -fSL 'https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt' -o data/raw/tiny-shakespeare.txt
curl -fSL 'https://www.gutenberg.org/files/1342/1342-0.txt' -o data/raw/pride-and-prejudice.txt
sha256sum -c data/SHA256SUMS
```

Both sources were acquired on December 9, 2026. They decode as strict UTF-8 without a BOM, use LF newlines, and are retained byte-for-byte under `data/raw/`.

| Source | Raw bytes | LF count | Version |
| --- | ---: | ---: | --- |
| Tiny Shakespeare | 1,115,394 | 40,000 | karpathy/char-rnn commit `370cbcd448eb7daf32f21a6be560b70e0b33c4e3` |
| *Pride and Prejudice* | 738,046 | 14,537 | Project Gutenberg ebook #1342, UTF-8 transcription of the 1894 George Allen edition |

The Gutenberg input span is the half-open byte interval `[50, 737998)`, from the byte after the opening archive marker's LF through the byte before the closing marker. It retains the edition's front matter and illustration captions. Its SHA-256 is `0ab24fe06fdc27186e8d424a24bf8f9e3f8a6132a1bc4c4b8c36e35379ddc9a6`. Treat a checksum mismatch as a source version change.

## Section 1 training analysis

From the repository root, run the primary experiment and the lag-4 check with the same recipe.

See the [Section 1 report](report.md#1-tokenization-and-descriptive-statistics) for methods, results, figures, and limitations.

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/tokenization_study.py
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/tokenization_study.py --extra-lag 4
```

Each command prints a fresh directory under `results/`. Its `summary.json` records the resolved configuration, corpus and vocabulary fingerprints, per-lag statistics, and artifact checksums. Read `lag_pairs.csv.gz` with a gzip-aware CSV reader to preserve whitespace tokens.
