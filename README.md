# Probabilistic Language Model from Scratch

This repository contains a from-scratch Python and NumPy implementation of probabilistic language models across eight sections: tokenization and corpus statistics, statistical n-gram models, a trainable Softmax bigram, decoding methods, evaluation metrics, Monte Carlo estimation, ensembling under distribution shift, and statistical validation.

## Setup

Create a Python 3.12 virtual environment, install dependencies, and run the test suite from the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -W error -m unittest discover -s tests -v
```

## Datasets

I use two English text corpora stored under `data/raw/`:

| Dataset | Role | Size | Source |
| --- | --- | ---: | --- |
| Tiny Shakespeare | Main train / validation / test corpus | 1,115,394 bytes (40,000 lines) | `karpathy/char-rnn` commit `370cbcd448eb7daf32f21a6be560b70e0b33c4e3` |
| *Pride and Prejudice* | Non-dramatic distribution-shift corpus (Section 7) | 738,046 bytes (14,537 lines) | Project Gutenberg ebook #1342 (UTF-8) |

To re-download both raw files and verify their SHA-256 hashes:

```sh
mkdir -p data/raw
curl -fSL 'https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt' -o data/raw/tiny-shakespeare.txt
curl -fSL 'https://www.gutenberg.org/files/1342/1342-0.txt' -o data/raw/pride-and-prejudice.txt
sha256sum -c data/SHA256SUMS
```

When loading *Pride and Prejudice*, `load_gutenberg_text` strips the Project Gutenberg `*** START OF ... ***` and `*** END OF ... ***` boilerplate markers so the ebook body is evaluated.

I split Tiny Shakespeare on blank lines and kept the separators with their passages. In file order, the first 5,777 passages are training data, the next 722 are for validation, and the last 723 are held out for Section 8. I build the vocabularies and fit the component models on training data. I choose hyperparameters and fit ensemble weights on validation.

## Project Layout

- `src/probabilistic_lm/`: core modules (`data.py`, `tokenization.py`, `statistics.py`, `count_models.py`, `softmax_bigram.py`, `decoding.py`, `evaluation.py`, `context_shift.py`, `monte_carlo.py`, `ensemble.py`, `validation.py`).
- `tests/`: hand-checked unit tests for each module.
- `experiments/`: one runnable script per section (`sec01_tokenization.py` through `sec08_validation.py`).
- `results/`: saved tables, JSON summaries, and plots (`results/section1/` through `results/section8/`).
- `report.md`: experiment write-ups, figures, and analysis.

## Running Experiments

Section 1 (tokenization, corpus statistics, mutual information across lags, and Zipf's law):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec01_tokenization.py
```

Section 2 (18-combination n-gram comparison, prior and data-size sweeps, rare tokens, and frozen vs. adaptive Bayesian prediction):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec02_ngrams.py
```

Section 3 (trainable Softmax bigram, gradient checking, Hessian inspection, GD vs. mini-batch SGD, MLE comparison, temperature scaling, and label smoothing):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec03_softmax_bigram.py
```

Section 4 (six decoding strategies, brute-force optimality counterexample, probability vs. diversity trade-off, and `<EOS>` length-bias diagnostics):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec04_decoding.py
```

Section 5 (NLL, cross-entropy, perplexity, lossless BPB guard, Top-1/Top-5, multi-class Brier score, doc vs. token averages, and Teacher Forcing vs. Autoregressive context shift):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec05_evaluation.py
```

Section 6 (LLN/CLT convergence, bias and variance across repeated trials, Importance Sampling for rare sequences, exact vs. mini-batch gradient variance, and non-uniform gradient estimation):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec06_monte_carlo.py
```

Section 7 (weighted n-gram ensemble tuned via EM on validation, Law of Total Variance, step-level vs. sequence-level selection, calibration, cost-sensitive accept/reject, and Project Gutenberg distribution shift):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec07_ensemble.py
```

Section 8 (held-out test evaluation, block-level paired bootstrap CIs, paired t-tests with Bonferroni correction, token-dependence VIF, power analysis, and McNemar's test on sampled passages and synthetic data):

```sh
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec08_validation.py
```

Outputs are saved under `results/section1/` through `results/section8/`.
