# Probabilistic Language Model from Scratch: Report

## 1. Tokenization and Statistical Analysis

### Data Split and Tokenization Conventions

We split Tiny Shakespeare (`data/raw/tiny-shakespeare.txt`, `karpathy/char-rnn` commit `370cbcd`) into passages at blank lines (`\n\n`), keeping each blank-line separator attached to the end of its passage so concatenating all passages recovers the original file byte-for-byte. We then split the 7,222 passages sequentially into 80% train, 10% validation, and 10% test before fitting any vocabulary:

| Split | Passages | Characters | Share of corpus |
| --- | ---: | ---: | ---: |
| Train | 5,777 | 928,183 | 83.2% |
| Validation | 722 | 104,802 | 9.4% |
| Test | 723 | 82,409 | 7.4% |

All Section 1 statistics and vocabularies are computed on the **training split only**.

We built two lossless tokenizers from scratch:
- **Character tokenizer:** splits text into individual Unicode characters (`list(text)`).
- **Word tokenizer:** uses the pattern `[A-Za-z]+(?:['’][A-Za-z]+)*|\d+|\s+|.` to group English words (including internal apostrophes like `know't` and `we'll`), digit runs, whitespace runs, and individual punctuation characters.

Because both tokenizers keep whitespace, case, and punctuation, joining their tokens reproduces the exact input string. Each vocabulary reserves three special IDs: `0 = <BOS>` (sequence start context), `1 = <EOS>` (end of passage), and `2 = <UNK>` (any token not seen in training). Training tokens start at ID `3` in descending frequency order. Any sequence containing `<UNK>` is no longer lossless, which matters later when comparing Bits per Byte in Section 5.

---

### Marginal Statistics and Passage Lengths

| Tokenizer | Training tokens | Vocabulary size (source types) | Mean length (tokens) | Length variance (tokens²) | Token entropy $H(X)$ (bits) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character | 928,183 | 65 | 160.67 | 48,997.76 | 4.7744 |
| Word | 378,977 | 12,894 | 65.60 | 8,128.38 | 6.5319 |

Space (`" "`) is the most common token in both views: 141,628 times (15.26%) at the character level and 141,597 times (37.36%) as a standalone token at the word level. Passage lengths vary widely because Shakespeare alternates between short one-line replies and long monologues.

![Training passage length ECDF](results/section1/passage_lengths.png)

---

### Within-Passage Dependence Across Lags

For each lag $k \in \{1, 2, 3, 4, 5, 10\}$, we collect all ordered pairs $(x_i, x_{i+k})$ inside each training passage and compute the empirical joint distribution $P(X, Y)$, conditional entropy $H(Y \mid X)$, mutual information $I(X; Y) = H(Y) - H(Y \mid X)$, and the indicator covariance $\text{Cov}(\mathbf{1}[X=x], \mathbf{1}[Y=y]) = P(x, y) - P(x)P(y)$ for each tokenizer's top two tokens: `(" ", "e")` for characters and `(" ", "\n")` for words.

| Lag $k$ | Char pairs | Char $H(Y\mid X)$ | Char $I(X;Y)$ | Char Cov(`" "`, `"e"`) | Word pairs | Word $H(Y\mid X)$ | Word $I(X;Y)$ | Word Cov(`" "`, `"\n"`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 922,406 | 3.5221 | 1.2266 | −0.011130 | 373,200 | 4.7495 | 1.6759 | −0.021588 |
| 2 | 916,629 | 4.1234 | 0.6092 | +0.006623 | 367,423 | 3.6765 | 2.7791 | −0.007107 |
| 3 | 910,852 | 4.3888 | 0.3245 | +0.003287 | 361,646 | 5.1032 | 1.3414 | +0.012712 |
| 4 | 905,075 | 4.4878 | 0.2060 | +0.003609 | 355,944 | 4.4954 | 1.8983 | −0.003872 |
| 5 | 899,298 | 4.5303 | 0.1489 | +0.000712 | 350,242 | 5.2318 | 1.1986 | +0.011242 |
| 10 | 870,460 | 4.5491 | 0.0412 | −0.000407 | 322,195 | 5.2488 | 1.1693 | −0.003830 |

For example, at character lag 1, the joint probability $P(\text{" "}, \text{"e"})$ is `0.002059` and the conditional probability $P(\text{"e"} \mid \text{" "})$ is `0.013408`. That is much lower than the overall frequency of `"e"` (`8.54%`), which produces the negative covariance `−0.011130` because English words rarely start with `"e"` compared to how often `"e"` appears inside or at the end of words. At word lag 1, `" "` and `"\n"` are never adjacent because `\s+` merges consecutive whitespace into one token, so $P(\text{" "}, \text{"\n"}) = 0$ and the covariance is negative (`−0.021588`).

![Mutual information and conditional entropy across lags](results/section1/lag_mi.png)

- **Hypothesis:** Nearby tokens should share much more information than distant tokens, so mutual information $I(X; Y)$ should drop as lag $k$ increases and conditional entropy $H(Y \mid X)$ should approach the marginal entropy $H(Y)$.
- **Theoretical expectation:** In a short-memory text process, dependence fades with distance: $I(X_t; X_{t+k}) \to 0$ and $H(X_{t+k} \mid X_t) \to H(X)$ as $k$ grows.
- **Empirical result:** Character MI follows this decay smoothly, dropping from `1.2266` bits at lag 1 to `0.0412` bits at lag 10. Word MI does not decay monotonically: it peaks at lag 2 (`2.7791` bits) and bumps up again at lag 4 (`1.8983` bits), and even at lag 10 remains at `1.1693` bits.
- **Why they differ:** Two effects drive the word-level pattern. First, because our lossless word tokenizer emits whitespace as its own token, text alternates `word -> " " -> word -> " " -> word`, so lag 2 pairs real words with real words while lag 1 pairs words with spaces or punctuation. Second, the word vocabulary has 12,894 types over ~350k pairs; empirical MI has a well-known upward finite-sample bias when the joint table is huge and sparse, which keeps lag-10 word MI well above zero.
- **NLP takeaway:** How you tokenize changes which statistical dependencies appear at each step. With whitespace kept as separate tokens, a word bigram (`order=2`) often only sees a space right before a word, so a trigram (`order=3`) is needed to condition one word directly on the previous word. High vocabulary sparsity also explains why raw MLE word models will suffer heavily from zero probabilities in Section 2.

---

### Zipf's Law

Ranking the 12,876 letter-based word types in the training split by frequency and fitting an ordinary least-squares line to $\log_{10}(\text{frequency})$ vs. $\log_{10}(\text{rank})$ over ranks 10–1,000 gives a slope of **−1.0380** with **$R^2 = 0.9945$**.

![Zipf's law log-log rank-frequency plot](results/section1/zipf.png)

- **Hypothesis:** Word frequencies in Shakespeare's plays should follow an inverse power law with rank.
- **Theoretical expectation:** Zipf's law predicts $f(r) \propto r^{-s}$ with $s \approx 1$, which appears as a straight line with slope around `−1` on a log–log plot.
- **Empirical result:** Across ranks 10–1,000 the relationship is nearly linear with slope `−1.0380` and $R^2 = 0.9945$. The very top ranks bend slightly below the extrapolated line, and the tail forms flat steps at counts 1, 2, and 3.
- **Why they differ:** Zipf's law is an empirical approximation rather than an exact distribution. In a finite corpus of ~379k tokens, discrete low counts create plateaus in the tail, and a handful of function words and character names dominate the head differently from a pure power law.
- **NLP takeaway:** The heavy tail means thousands of words appear only once or twice in training, while many valid English words never appear at all. Any language model needs a way to handle rare and unseen tokens, whether through smoothing, Dirichlet priors, vocabulary caps, or subword and character representations.

---

### Reproducing Section 1

Run the script and tests from `my-language-model/`:

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec01_tokenization.py
```

Raw outputs are saved in `results/section1/summary.json`, `results/section1/lag_stats.csv`, and the three PNG figures above.
