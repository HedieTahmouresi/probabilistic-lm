# Probabilistic Language Model from Scratch: Report

## 1. Tokenization and Statistical Analysis

### Data Split and Tokenization Conventions

I split Tiny Shakespeare (`data/raw/tiny-shakespeare.txt`, `karpathy/char-rnn` commit `370cbcd`) into passages at blank lines (`\n\n`), keeping each blank-line separator attached to the end of its passage so concatenating all passages recovers the original file byte-for-byte. Download URLs and `sha256sum -c data/SHA256SUMS` verification commands for both Tiny Shakespeare and the Section 7 Project Gutenberg corpus are recorded in `README.md`. Before fitting any vocabulary, the 7,222 passages are split sequentially into 80% train, 10% validation, and 10% test:

| Split | Passages | Characters | Share of corpus |
| --- | ---: | ---: | ---: |
| Train | 5,777 | 928,183 | 83.2% |
| Validation | 722 | 104,802 | 9.4% |
| Test | 723 | 82,409 | 7.4% |

All Section 1 vocabularies and corpus statistics are computed deterministically on the unpadded training split only (no `<BOS>`/`<EOS>` padding and no random seed).

Two lossless tokenizers are built from scratch in `src/probabilistic_lm/tokenization.py`:
- Character tokenizer (`tokenize_chars`): splits text into individual Unicode characters (`list(text)`).
- Word tokenizer (`tokenize_words`): matches `[A-Za-z]+(?:['’][A-Za-z]+)*|\d+|\s+|.` to group English words (including internal apostrophes like `know't` and `we'll`), digit runs, whitespace runs, and individual punctuation characters.

Because both tokenizers keep whitespace, case, and punctuation, joining their tokens reproduces the exact input string. Each vocabulary reserves three special IDs: `0` for `<BOS>` (sequence start context), `1` for `<EOS>` (end of passage), and `2` for `<UNK>` (any token not seen in training). Training tokens start at ID `3` in descending frequency order. For the n-gram and Softmax models in Sections 2 and beyond, `add_boundaries(token_ids, order)` pads each non-empty passage with `(order - 1)` copies of `<BOS>` at the front and one `<EOS>` at the end. Any sequence containing `<UNK>` is no longer lossless, which matters when comparing Bits per Byte in Section 5.

### Marginal Statistics and Passage Lengths

| Tokenizer | Training tokens | Vocabulary size (source types) | Mean length (tokens) | Length variance (tokens²) | Token entropy $H(X)$ (bits) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character | 928,183 | 65 | 160.67 | 48,997.76 | 4.7744 |
| Word | 378,977 | 12,894 | 65.60 | 8,128.38 | 6.5319 |

Space (`" "`) is the most common token in both views: 141,628 times (15.26%) at the character level and 141,597 times (37.36%) as a standalone token at the word level. Passage lengths vary widely because Shakespeare alternates between short one-line replies and long monologues.

![Training passage length ECDF](results/section1/passage_lengths.png)

### Within-Passage Dependence Across Lags

For each lag $k \in \{1, 2, 3, 4, 5, 6, 8, 10\}$, I collect all ordered pairs $(x_i, x_{i+k})$ inside each training passage and compute the empirical joint distribution $P(X, Y)$, right-marginal entropy $H(Y_{\text{lag } k})$, conditional entropy $H(Y \mid X)$, mutual information $I(X; Y) = H(Y_{\text{lag } k}) - H(Y \mid X)$, and the indicator covariance $\text{Cov}(\mathbf{1}[X=x], \mathbf{1}[Y=y]) = P(x, y) - P(x)P(y)$ for each tokenizer's top two tokens: `(" ", "e")` for characters and `(" ", "\n")` for words.

| Lag $k$ | Char pairs | Char $H(Y\mid X)$ | Char $I(X;Y)$ | Char Cov(`" "`, `"e"`) | Word pairs | Word $H(Y\mid X)$ | Word $I(X;Y)$ | Word Cov(`" "`, `"\n"`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 922,406 | 3.5221 | 1.2266 | -0.011130 | 373,200 | 4.7495 | 1.6759 | -0.021588 |
| 2 | 916,629 | 4.1234 | 0.6092 | +0.006623 | 367,423 | 3.6765 | 2.7791 | -0.007107 |
| 3 | 910,852 | 4.3888 | 0.3245 | +0.003287 | 361,646 | 5.1032 | 1.3414 | +0.012712 |
| 4 | 905,075 | 4.4878 | 0.2060 | +0.003609 | 355,944 | 4.4954 | 1.8983 | -0.003872 |
| 5 | 899,298 | 4.5303 | 0.1489 | +0.000712 | 350,242 | 5.2318 | 1.1986 | +0.011242 |
| 6 | 893,521 | 4.5456 | 0.1159 | +0.001088 | 344,546 | 4.8980 | 1.4914 | -0.003388 |
| 8 | 881,971 | 4.5527 | 0.0691 | +0.000256 | 333,265 | 5.1290 | 1.2728 | -0.003486 |
| 10 | 870,460 | 4.5491 | 0.0412 | -0.000407 | 322,195 | 5.2488 | 1.1693 | -0.003830 |

Notice that at every lag, $H(Y \mid X) + I(X; Y)$ equals the lag-$k$ right-marginal entropy $H(Y_{\text{lag } k})$ (saved as `right_entropy_bits` in `results/section1/lag_stats.csv` and `summary.json`) rather than the full-corpus marginal $H(X)$. For example, at character lag 10, $4.5491 + 0.0412 = 4.5903$ bits, which sits 0.1841 bits below full-corpus $H(X) = 4.7744$ bits because taking $Y = x_{i+k}$ drops the first $k$ tokens of every passage (mostly uppercase speaker names like `FIRST CITIZEN:`) along with passages shorter than $k + 1$.

At character lag 1, the joint probability $P(\text{" "}, \text{"e"})$ is 0.002059 and the conditional probability $P(\text{"e"} \mid \text{" "})$ is 0.013408. That is far below the overall training share of `"e"` (8.54%), giving a negative covariance of -0.011130 because English words rarely start with `"e"` compared to how often `"e"` appears inside or at the end of words. At word lag 1, `" "` and `"\n"` are never adjacent because `\s+` merges consecutive whitespace into a single token, so $P(\text{" "}, \text{"\n"}) = 0$ and the covariance is -0.021588.

![Mutual information and conditional entropy across lags](results/section1/lag_mi.png)

- **Hypothesis:** Nearby tokens should share much more information than distant tokens, so mutual information $I(X; Y)$ should drop as lag $k$ increases and conditional entropy $H(Y \mid X)$ should approach the right-marginal entropy $H(Y_{\text{lag } k})$.
- **Theoretical expectation:** In a short-memory text process, dependence fades with distance: $I(X_t; X_{t+k}) \to 0$ and $H(X_{t+k} \mid X_t) \to H(X_{t+k})$ as $k$ grows.
- **Empirical result:** Character MI decays smoothly from 1.2266 bits at lag 1 to 0.0412 bits at lag 10, while character $H(Y \mid X)$ rises toward $H(Y_{\text{lag } k})$ (even dipping slightly from 4.5527 at lag 8 to 4.5491 at lag 10 as $H(Y_{\text{lag } k})$ drops). Word MI oscillates instead of decaying monotonically: it peaks at even lags 2 (2.7791 bits), 4 (1.8983 bits), and 6 (1.4914 bits), drops at odd lags, and still sits at 1.1693 bits at lag 10.
- **Why they differ:** Two effects drive the word-level curve. First, because the lossless word tokenizer emits whitespace as its own token, text alternates `word -> " " -> word -> " " -> word`, so even lags pair real words with real words while odd lags mostly pair words with spaces or punctuation. Second, the word vocabulary has 12,894 types over ~322k–373k pairs; plug-in empirical MI has a well-known upward finite-sample bias when the joint contingency table is large and sparse, which keeps word lag-10 MI well above zero.
- **NLP takeaway:** Tokenization choices directly shape which dependencies a local model can see. With whitespace kept as separate tokens, a word bigram (`order=2`) often only conditions on a preceding space, so at least a trigram (`order=3`) is needed to condition one word directly on the previous word. High word-pair sparsity also foreshadows why raw MLE word models hit severe zero-probability rates in Section 2.

### Zipf's Law

Ranking the 12,876 letter-based word types in the training split by frequency and fitting an ordinary least-squares line to $\log_{10}(\text{frequency})$ vs. $\log_{10}(\text{rank})$ over ranks 10–1,000 gives a slope of -1.0380 with $R^2 = 0.9945$.

![Zipf's law log-log rank-frequency plot](results/section1/zipf.png)

- **Hypothesis:** Word frequencies in Shakespeare's plays should follow an inverse power law with rank.
- **Theoretical expectation:** Zipf's law predicts $f(r) \propto r^{-s}$ with $s \approx 1$, which appears as a straight line with slope near -1 on a log–log plot.
- **Empirical result:** Across ranks 10–1,000 the overall trend is close to linear with slope -1.0380 and $R^2 = 0.9945$. However, observed frequencies bend visibly below the fitted line both at ranks 1–9 and inside the start of the fit window across ranks 10–25, while the tail forms flat steps at counts 1, 2, and 3.
- **Why they differ:** Unweighted linear-rank OLS on integer ranks 10–1,000 puts 901 points in ranks 100–1,000 and only 90 points in ranks 10–99, so the fit is anchored ~10× more heavily to the middle-to-lower ranks than to ranks 10–25. On top of that, a finite ~379k-token corpus has discrete low-count plateaus in the tail, and the most frequent function words and speaker names deviate from a pure power law at the head.
- **NLP takeaway:** The heavy tail means thousands of words occur only once or twice in training, while many valid English words never appear in training at all. Any practical language model needs smoothing, Dirichlet priors, vocabulary caps, or character/subword representations to handle rare and unseen tokens.

### Reproducing Section 1

Run the tests and experiment script from `my-language-model/`:

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec01_tokenization.py
```

Raw outputs are saved in `results/section1/summary.json`, `results/section1/lag_stats.csv`, and the three PNG figures above.

---

## 2. Statistical N-Gram Language Models

### Model Setup and Unseen-Context Convention

I implemented sparse unigram ($n=1$), bigram ($n=2$), and trigram ($n=3$) models in `src/probabilistic_lm/count_models.py` (`NGramModel`) for both tokenizers using three estimators:

$$P(w \mid c) = \frac{\text{count}(c, w) + \text{pseudocount}}{\text{total}(c) + V \cdot \text{pseudocount}}$$

Here $V$ is the number of predictable target tokens (`<EOS>`, `<UNK>`, and all training source tokens; `<BOS>` only appears in contexts, so $V = 67$ for characters and $V = 12,896$ for words). The three estimators differ only in their pseudocount:
- MLE: $\text{pseudocount} = 0$.
- MAP (posterior mode under a symmetric $\text{Dirichlet}(\alpha, \dots, \alpha)$ prior, $\alpha \ge 1$): $\text{pseudocount} = \alpha - 1$.
- Bayesian Predictive (posterior mean under $\text{Dirichlet}(\alpha, \dots, \alpha)$, $\alpha > 0$): $\text{pseudocount} = \alpha$.

Unseen-context rule: when a context $c$ never appeared in training ($\text{total}(c) = 0$), Bayesian Predictive returns the symmetric Dirichlet prior mean ($1/V$) and MAP ($\alpha > 1$) returns the symmetric Dirichlet prior mode (also $1/V$), with a flat-prior tie-break to $1/V$ when $\alpha = 1$. For MLE, $0/0$ is undefined, so `NGramModel` uses classic suffix backoff: an unseen trigram context $(w_{t-2}, w_{t-1})$ backs off to bigram $(w_{t-1},)$ and then to unigram $()$.

### 18-Combination Comparison on Validation

To compare all 18 combinations (2 tokenizers × 3 orders × 3 estimators) under the same prior, I evaluated every model on the 722 validation passages using $\alpha = 2.0$ for both MAP (pseudocount $= 1$) and Bayesian Predictive (pseudocount $= 2$).

| Tokenizer | Order | Estimator | Prior $\alpha$ | Val NLL (nats/tok) | Val Perplexity | Non-zero NLL | Zero-prob rate | Unseen-context rate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 1 | MLE | — | 3.3341 | 28.05 | 3.3341 | 0.00% | 0.00% |
| Character | 1 | MAP | 2.0 | 3.3341 | 28.05 | 3.3341 | 0.00% | 0.00% |
| Character | 1 | Bayesian | 2.0 | 3.3341 | 28.05 | 3.3341 | 0.00% | 0.00% |
| Character | 2 | MLE | — | $\infty$ | $\infty$ | 2.4770 | 0.14% | 0.00% |
| Character | 2 | MAP | 2.0 | 2.4862 | 12.02 | 2.4862 | 0.00% | 0.00% |
| Character | 2 | Bayesian | 2.0 | 2.4875 | 12.03 | 2.4875 | 0.00% | 0.00% |
| Character | 3 | MLE | — | $\infty$ | $\infty$ | 1.9367 | 1.56% | 0.14% |
| Character | 3 | MAP | 2.0 | 2.0436 | 7.72 | 2.0436 | 0.00% | 0.14% |
| Character | 3 | Bayesian | 2.0 | 2.0735 | 7.95 | 2.0735 | 0.00% | 0.14% |
| Word | 1 | MLE | — | $\infty$ | $\infty$ | 4.3081 | 3.46% | 0.00% |
| Word | 1 | MAP | 2.0 | 4.6161 | 101.10 | 4.6161 | 0.00% | 0.00% |
| Word | 1 | Bayesian | 2.0 | 4.6088 | 100.36 | 4.6088 | 0.00% | 0.00% |
| Word | 2 | MLE | — | $\infty$ | $\infty$ | 3.1438 | 5.93% | 3.46% |
| Word | 2 | MAP | 2.0 | 5.5187 | 249.31 | 5.5187 | 0.00% | 3.46% |
| Word | 2 | Bayesian | 2.0 | 5.8236 | 338.20 | 5.8236 | 0.00% | 3.46% |
| Word | 3 | MLE | — | $\infty$ | $\infty$ | 1.9690 | 18.40% | 9.39% |
| Word | 3 | MAP | 2.0 | 6.6655 | 784.86 | 6.6655 | 0.00% | 9.39% |
| Word | 3 | Bayesian | 2.0 | 7.0625 | 1,167.37 | 7.0625 | 0.00% | 9.39% |

- **Hypothesis:** Adding context (1-gram $\to$ 2-gram $\to$ 3-gram) should lower validation NLL and perplexity, while MLE should suffer from zero probabilities that MAP and Bayesian smoothing eliminate.
- **Theoretical expectation:** Conditioning on more history reduces conditional entropy $H(X_t \mid X_{t-1}, X_{t-2}) \le H(X_t \mid X_{t-1}) \le H(X_t)$ in the true distribution. Under MLE, any unseen $(c, w)$ pair produces $P=0$ and infinite NLL, whereas any positive pseudocount guarantees finite NLL.
- **Empirical result:** On the character tokenizer, NLL drops from 3.33 (unigram) to 2.49 (bigram) to 2.04–2.07 (trigram). On the word tokenizer at $\alpha = 2.0$, the opposite happens: validation perplexity jumps from 100.36 (unigram) to 338.20 (bigram) to 1,167.37 (trigram). MLE hits zero probability on every model except character unigram, reaching 18.40% zero predictions on word trigrams.
- **Why they differ:** The total prior mass added to each context is $V \cdot \alpha$. For characters ($V=67$), $V \cdot 2 = 134$ is small next to typical character-context counts. For words ($V=12,896$), $V \cdot 2 = 25,792$ overwhelms most bigram and trigram contexts (which only appeared a handful of times), flattening their predictions almost to uniform. On top of that, 9.39% of word trigram contexts in validation never appeared in training, so MAP and Bayesian fall back to uniform $1/12,896$ (NLL $= 9.46$ nats) on those steps.
- **NLP takeaway:** More context only helps if you have enough data per context and a prior scaled to the vocabulary size. Naive add-1 or add-2 smoothing works fine for small character alphabets but breaks down on large word vocabularies.

### Effect of Prior Strength $\alpha$, Data Size, and Rare Tokens

Sweeping $\alpha \in [10^{-5}, 10]$ for the Bayesian models confirms the vocabulary-scaling effect and captures the full U-shaped tradeoff for both word bigrams and word trigrams:

![Validation NLL across Dirichlet prior strengths](results/section2/prior_sensitivity.png)

| Model | Best $\alpha$ on validation | Best Val NLL | Best Val Perplexity |
| --- | ---: | ---: | ---: |
| Character 1-gram | 0.00001 | 3.3341 | 28.05 |
| Character 2-gram | 0.5 | 2.4861 | 12.01 |
| Character 3-gram | 0.1 | 2.0272 | 7.59 |
| Word 1-gram | 2.0 | 4.6088 | 100.36 |
| Word 2-gram | 0.001 | 4.1688 | 64.63 |
| Word 3-gram | 0.001 | 4.5877 | 98.27 |

Once $\alpha$ is lowered to 0.001 (so $V \alpha \approx 12.9$ instead of 25,792), word bigram perplexity drops from 338.20 down to 64.63, beating the word unigram (100.36). Lowering $\alpha$ further below 0.001 hurts again (at $\alpha = 10^{-5}$, word 2-gram NLL climbs back to 4.3191 and word 3-gram to 5.1275) because seen contexts start assigning tiny probabilities to unseen next words. Word trigram drops from 1,167.37 to 98.27 at $\alpha = 0.001$, though it still trails word bigram because 9.39% of validation trigram contexts are unseen and fall back to uniform $1/V$ rather than backing off to a bigram or unigram distribution. Character 1-gram has 0% unseen targets, so its curve stays flat at 3.3341 and nudges down slightly toward MLE as $\alpha \to 0$.

Growing the training set from 1% (57 passages) to 100% (5,777 passages) with `DATA_SIZE_ALPHA = 1.0` steadily reduces both validation NLL and unseen-context rates across all models. In `run_data_size_study`, the 100%-train vocabulary stays fixed across every subset size so all NLL values are measured over one common target space $V$.

![Validation NLL and unseen-context rate vs. training set size](results/section2/data_size_effect.png)

At 1% training data, character trigram (NLL $= 2.98$) loses to character bigram (2.75) because 7.57% of trigram contexts are unseen; by 5% data (2.55 vs. 2.62) the curves cross and trigram stays ahead. Word trigram unseen contexts drop from 39.3% at 1% data to 9.4% at 100% data, showing that sparsity remains substantial even on the full training split.

Bucketing word bigram validation targets by their training frequency shows directly how Dirichlet smoothing at $\alpha = 2.0$ redistributes probability mass:

![Word bigram mean assigned probability by frequency bucket](results/section2/rare_tokens.png)

| Frequency bucket | Validation targets | MLE mean prob (zero rate) | MAP ($\alpha=2$) mean prob | Bayesian ($\alpha=2$) mean prob |
| --- | ---: | ---: | ---: | ---: |
| Unseen (`0 / UNK`) | 1,519 | 0.000000 (100.0%) | 0.000023 | 0.000031 |
| Rare (1–5) | 1,514 | 0.000038 (5.7%) | 0.000031 | 0.000034 |
| Medium (6–50) | 3,328 | 0.000358 (2.5%) | 0.000216 | 0.000185 |
| Frequent (>50) | 37,585 | 0.421670 (2.4%) | 0.060398 | 0.037395 |

- **Hypothesis:** Larger training data should reduce unseen contexts and NLL, smaller $\alpha$ should help large-vocabulary n-grams, and Dirichlet priors should eliminate zero probabilities by shifting probability mass away from frequent tokens.
- **Theoretical expectation:** As $N \to \infty$, unseen contexts shrink and the prior term $V\alpha$ becomes negligible relative to $\text{total}(c)$, so MLE, MAP, and Bayesian estimates all converge to the true distribution. At finite $N$, a symmetric Dirichlet prior pulls every row toward $1/V$ with weight proportional to $V\alpha$.
- **Empirical result:** All three experiments match the finite-$N$ prediction, with an instructive nuance in the frequency buckets. Smoothing lifts the 1,519 unseen `<UNK>` targets off zero (0.000000 under MLE to 0.000023 under MAP and 0.000031 under Bayesian) and drops the zero-probability rate on rare (1–5) tokens from 5.7% to 0%. However, mean probability on rare (1–5) tokens actually dips slightly from 0.000038 (MLE) to 0.000031 (MAP) and 0.000034 (Bayesian) at $\alpha = 2.0$, because the large denominator term $V\alpha = 25,792$ shrinks observed small-count contexts more than the $+1$ or $+2$ numerator pseudocount adds. Meanwhile, frequent tokens pay the heaviest cost, falling from 0.422 under MLE to 0.060 (MAP) and 0.037 (Bayesian).
- **Why they differ from asymptotic theory:** At ~379k word tokens across 12,896 target types, most word contexts are nowhere near the large-$N$ regime. A single flat symmetric prior $\alpha$ cannot simultaneously give enough mass to `<UNK>` and avoid over-smoothing observed rare and frequent words.
- **NLP takeaway:** Practical statistical language models replace flat symmetric Dirichlet smoothing with hierarchical backoff or interpolation (such as Kneser-Ney or the Section 7 weighted ensemble) so unseen higher-order contexts fall back to lower-order n-gram estimates instead of uniform $1/V$.

### Frozen vs. Adaptive Multi-Token Bayesian Prediction

For a multi-token sequence $(y_1, \dots, y_T)$, multiplying frozen probabilities evaluates every step with fixed training counts $n_{c, w}$. Adaptive Bayesian prediction updates the posterior counts in the active context after each observed token, computing the exact ordered Dirichlet–Multinomial joint probability:

$$P_{\text{adaptive}}(y_1, \dots, y_T \mid \mathcal{D}_{\text{train}}) = \prod_{t=1}^{T} \frac{n_{c_t, y_t} + \Delta_{c_t, y_t} + \alpha}{N_{c_t} + \Delta_{c_t} + V\alpha}$$

where $\Delta_{c, w}$ counts earlier occurrences of $(c, w)$ within the same sequence.

Controlled short-sequence checks (character models, $\alpha = 1.0$, no `<EOS>`):

| Sequence and model | Frozen $\log P$ | Adaptive $\log P$ | $\Delta \log P$ (adaptive − frozen) |
| --- | ---: | ---: | ---: |
| Char unigram, repetitive `"zzzzzzzz"` | -64.2156 | -64.1246 | +0.0910 |
| Char unigram, diverse `"abcdefgh"` | -29.6553 | -29.6553 | -0.00003 |
| Char bigram, repetitive `"abababab"` | -34.7165 | -34.7003 | +0.0162 |
| Char bigram, diverse `"abcdefgh"` | -50.0476 | -50.0476 | 0.0000 |

Validation passages (722 passages, $\alpha = 1.0$):

| Tokenizer | Order | Mean $\Delta \log P$ / passage | Mean $\Delta$ NLL / token | Passages where adaptive > frozen |
| --- | ---: | ---: | ---: | ---: |
| Character | 1 | +0.0009 | -0.000006 | 41.7% |
| Character | 2 | +0.0423 | -0.000290 | 43.4% |
| Character | 3 | +0.1348 | -0.000922 | 45.7% |
| Word | 1 | +1.9678 | -0.032329 | 56.9% |
| Word | 2 | +2.1040 | -0.034566 | 51.7% |
| Word | 3 | +1.0220 | -0.016791 | 47.9% |

![Distribution of adaptive minus frozen log-probability across validation passages](results/section2/frozen_vs_adaptive.png)

- **Hypothesis:** Updating posterior counts within a passage should boost sequence probability whenever tokens or contexts repeat, and leave probability unchanged when no context repeats.
- **Theoretical expectation:** In a Dirichlet–Multinomial predictive distribution (a Pólya urn), observing $y_t$ in context $c_t$ raises the numerator for $y_t$ more than the denominator for future visits to $c_t$, so repeated $(c, w)$ pairs get higher probability under adaptive scoring, while novel tokens in a repeated context get slightly lower probability. If every context appears only once, frozen and adaptive are identical.
- **Empirical result:** On the controlled examples, `"zzzzzzzz"` and `"abababab"` gain probability under adaptive updates, diverse `"abcdefgh"` loses a tiny amount under unigram and has exact zero difference under bigram (no repeated context). Across all 722 validation passages (shown without trimming on the symmetric log axis above), adaptive scoring improves mean log-probability for every model, with a much larger average gain on word models (+2.10 nats/passage on word bigram) than character models (+0.04 nats/passage on char bigram).
- **Why they differ across models and passages:** Two effects explain the two-sided histogram and the gap between word and character models. First, natural text is bursty: a Shakespeare speech reuses the same rare words, character names (often mapped to `<UNK>`), and phrases several times in one passage, so once adaptive Bayes sees a rare word or `<UNK>` once, its second occurrence gets a much higher probability (driving the positive tail from +1 to +100+ nats on word bigram). Second, character contexts already have huge training counts, so adding +1 barely moves the ratio, whereas sparse word contexts shift noticeably after a single observation. On shorter passages without repeated rare pairs, the growing denominator slightly lowers adaptive log-probability, creating the negative cluster just left of zero and keeping the median near zero even when the mean gain is strongly positive.
- **NLP takeaway:** Posterior updating acts as a simple online cache model: it adapts immediately to the local topic and vocabulary of the current document, much like cache language models and in-context learning reuse recent words.

### Reproducing Section 2

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec02_ngrams.py
```

Raw tables and figures are saved under `results/section2/`.

---

## 3. Trainable Softmax Bigram Model

### Model Setup, Vocabulary Cap, and Loss Equations

I implemented a trainable bigram model in `src/probabilistic_lm/softmax_bigram.py` (`SoftmaxBigramModel`) parameterized by a dense $V \times V$ logit matrix $W$, where row $i$ holds the unnormalized scores for the next token after context $i$. Unlike Section 2's count model, which dropped `<BOS>` from the output set, this model keeps all $V$ token IDs (including `<BOS>` at ID 0) in both rows and columns of $W$ to match standard neural language models. Training drives the `<BOS>` column logits negative because `<BOS>` never appears as a target; when generation needs to forbid `<BOS>`, decoding masks its logit to $-\infty$ rather than changing the matrix shape.

For the character model, I kept the full training vocabulary ($V = 68$: 65 source characters plus `<BOS>`, `<EOS>`, `<UNK>`, with 0.00% `<UNK>` rate on both train and validation, 933,960 training pairs and 105,524 validation pairs). For the word model, a full $12{,}897 \times 12{,}897$ float64 matrix would occupy 1.3 GB before gradients, so I capped the vocabulary to the top 1,000 training tokens ($V = 1{,}003$, 7.7 MB, 384,754 training pairs, 43,946 validation pairs) and mapped all remaining words to `<UNK>`. That cap gives a 9.52% `<UNK>` rate on training tokens (9.37% of bigram targets including `<EOS>`) and 11.01% on validation tokens (10.83% of targets). Because collapsing rare words into one `<UNK>` token makes prediction easier than choosing among 12,894 distinct words, the capped word NLL below is not directly comparable to Section 2's full-vocabulary word models.

Given logits $z = W_{x,:}$ and temperature $T > 0$, numerically stable Softmax and log-Softmax subtract the row maximum $m = \max_k (z_k / T)$ before exponentiating:

$$\text{softmax}\!\left(\frac{z}{T}\right)_j = \frac{\exp(z_j / T - m)}{\sum_{k=1}^{V} \exp(z_k / T - m)}$$

For $N$ bigram pairs $\{(x_n, y_n)\}_{n=1}^N$ and label smoothing $\varepsilon \in [0, 1)$, the target distribution is $q_n(j) = (1 - \varepsilon)\mathbf{1}[j = y_n] + \frac{\varepsilon}{V}$. The cross-entropy loss and analytical gradient are:

$$\mathcal{L}_\varepsilon(W) = -\frac{1}{N}\sum_{n=1}^{N}\sum_{j=1}^{V} q_n(j)\log P_W(j \mid x_n), \qquad \frac{\partial \mathcal{L}_\varepsilon}{\partial W_{i,j}} = \frac{1}{N}\sum_{n:\,x_n = i}\big(P_W(j \mid i) - q_n(j)\big)$$

`loss_and_grad(x, y)` computes this full $V \times V$ pair-level gradient directly for gradient checking and unit tests. Inside `fit_sgd`, mini-batch updates apply the exact same formula in place to only the active rows in each batch via `np.add.at`, avoiding a full $V \times V$ gradient allocation on every mini-batch. Because a bigram model depends only on the single previous token, summing over all $N$ pairs is also algebraically identical to aggregating the training set once into the $V \times V$ count matrix $C$, where row $i$ has total $c_i = \sum_j C_{i,j}$:

$$\frac{\partial \mathcal{L}_\varepsilon}{\partial W_{i,j}} = \frac{c_i P_W(j \mid i) - \tilde{C}_{i,j}}{N}, \qquad \tilde{C}_{i,j} = (1 - \varepsilon)C_{i,j} + \frac{\varepsilon}{V}c_i$$

Unit tests verify that both forms agree to within 1e-12. `fit_gd` uses `loss_and_grad_from_counts` to run exact full-batch gradient descent. Setting the gradient to zero explains the MLE connection directly: for $\varepsilon = 0$, $c_i P_W(j \mid i) = C_{i,j}$, so $P_W(j \mid i) = C_{i,j} / c_i = \hat{P}_{\text{MLE}}(j \mid i)$ on every seen context.

### Gradient Checking and Hessian Inspection

I checked the analytical gradient against central finite differences ($\frac{\mathcal{L}(W + hE_{ij}) - \mathcal{L}(W - hE_{ij})}{2h}$ with $h = 10^{-5}$):

| Check | Entries checked | Max abs error | Max rel error |
| --- | ---: | ---: | ---: |
| Toy model ($V = 5$, pair-level) | 25 (all) | 2.19e-11 | 3.40e-9 |
| Character model ($V = 68$, count matrix) | 12 (random) | 4.13e-11 | 1.27e-3 |

The larger relative error on one character entry comes from dividing roughly 4e-11 finite-difference noise by a very small gradient magnitude on a low-frequency coordinate; absolute agreement is around 4e-11 on both checks.

Because each context row $W_{i,:}$ only interacts with pairs starting at $i$, the full $V^2 \times V^2$ Hessian is block-diagonal with one $V \times V$ block per row:

$$H^{(i)} = \frac{\partial^2 \mathcal{L}}{\partial W_{i,:}^2} = \frac{c_i}{N}\big(\operatorname{diag}(p_i) - p_i p_i^\top\big)$$

Since $\operatorname{diag}(p_i) - p_i p_i^\top$ is the covariance matrix of a categorical random variable, every block is symmetric and positive semi-definite ($H^{(i)} \succeq 0$), making $\mathcal{L}(W)$ convex. Each block also satisfies $H^{(i)}\mathbf{1} = 0$ because adding a constant to a row leaves Softmax unchanged. On a random $V = 5$ toy model (25 × 25 Hessian), $\lambda_{\min} = -8.67 \times 10^{-18}$ (zero up to floating-point rounding), $\lambda_{\max} = 0.0641$, and 5 eigenvalues are zero (one per row).

Inspecting three character context rows after 1,000 GD steps shows how uneven the curvature is across frequencies:

| Context group | Token | Count $c_i$ | Weight $c_i / N$ | $\lambda_{\max}$ (trained) | Worst-case bound $\frac{c_i}{2N}$ | Safe row LR $< \frac{4N}{c_i}$ | Non-zero condition ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequent | `' '` | 141,628 | 0.1516 | 1.97e-2 | 7.58e-2 | 26.38 | 594.1 |
| Medium | `'O'` | 4,141 | 0.0044 | 6.22e-4 | 2.22e-3 | 902.16 | 43.7 |
| Rare | `'$'` | 1 | 1.07e-6 | 1.61e-8 | 5.35e-7 | 3,735,840 | 1.02 |

![Character row-Hessian spectra by context frequency](results/section3/hessian_spectrum.png)

- **Hypothesis:** Every Hessian block should be positive semi-definite with a zero eigenvalue from shift invariance, and its curvature should scale directly with the context frequency $c_i / N$.
- **Theoretical expectation:** For any probability vector $p$, $\lambda_{\max}(\operatorname{diag}(p) - pp^\top) \le \frac{1}{2}$, so $\lambda_{\max}(H^{(i)}) \le \frac{c_i}{2N}$. Full-batch GD with a single global learning rate $\eta$ must satisfy $\eta < 2 / \lambda_{\max}$ across the most frequent context to avoid diverging.
- **Empirical result:** Every eigenvalue is non-negative up to floating-point noise, the $V = 5$ model has 5 zero eigenvalues, and across character contexts $\lambda_{\max}$ spans six orders of magnitude from 1.97e-2 (`' '`) down to 1.61e-8 (`'$'`). That gives global curvature bounds of $\eta < 26.38$ for character ($\max c_i / N = 0.1516$) and $\eta < 10.87$ for capped word ($\max c_i / N = 0.3680$, where `' '` accounts for an even larger share of pairs).
- **Why exact $\lambda_{\max}$ is below the bound:** At initialization ($W = 0$), every probability is $1/V$, so the non-zero eigenvalues all equal $\frac{c_i}{NV}$ (2.23e-3 for `' '`). As training concentrates mass onto a subset of likely next tokens, curvature rises from $\frac{c_i}{NV}$ toward the upper bound $\frac{c_i}{2N}$ (which is attained only at a 50/50 split between two tokens). For `' '`, mass stays spread across several common word-initial letters, so $\lambda_{\max}$ reaches 1.97e-2 instead of 7.58e-2. If a row sharpens all the way toward a deterministic one-hot distribution ($p_{(1)} \to 1$), curvature drops back toward 0 because $\operatorname{tr}(\operatorname{diag}(p_i) - p_i p_i^\top) = 1 - \sum_j p_{ij}^2 \to 0$.
- **NLP takeaway:** Dividing the loss by $N$ makes each token row's curvature proportional to how often that token appears. Under plain full-batch GD, a single step size safe for `' '` moves rare tokens orders of magnitude slower, which is why real NLP training uses mini-batch updates or per-parameter adaptive learning rates like Adam.

### Full-Batch GD vs. Mini-Batch SGD

Guided by the Hessian bounds, I trained full-batch GD with `lr = 20.0` (1,000 steps, 0.79s) on character and `lr = 8.0` (400 steps, 24.27s) on capped word, then compared those runs against mini-batch SGD (`SEED = 42`) at batch sizes 64, 512, and 4,096 (all runtimes are saved in `results/section3/summary.json`):

| Tokenizer | Optimizer | Batch size | LR | Passes (epochs/steps) | Optimizer updates | Final train NLL | Final val NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | Full-batch GD | 933,960 | 20.0 | 1,000 | 1,000 | 2.4823 | 2.5150 |
| Character | Mini-batch SGD | 64 | 1.0 | 5 | 72,970 | 2.4591 | 2.4969 |
| Character | Mini-batch SGD | 512 | 4.0 | 5 | 9,125 | 2.4678 | 2.5039 |
| Character | Mini-batch SGD | 4,096 | 12.0 | 5 | 1,145 | 2.5005 | 2.5325 |
| Word (cap 1,000) | Full-batch GD | 384,754 | 8.0 | 400 | 400 | 3.8237 | 3.6120 |
| Word (cap 1,000) | Mini-batch SGD | 64 | 1.0 | 3 | 18,036 | 3.1510 | 2.9964 |
| Word (cap 1,000) | Mini-batch SGD | 512 | 4.0 | 3 | 2,256 | 3.3953 | 3.2066 |
| Word (cap 1,000) | Mini-batch SGD | 4,096 | 8.0 | 3 | 282 | 3.9922 | 3.7838 |

![Validation NLL across passes over the training data for GD vs. SGD](results/section3/gd_vs_sgd.png)

- **Hypothesis:** Full-batch GD should decrease loss smoothly and monotonically, while mini-batch SGD should make much faster progress per epoch over the data, with smaller batches taking more updates per epoch.
- **Theoretical expectation:** Because the objective is convex and each GD step satisfies $\eta < 2 / \lambda_{\max}$, full-batch GD decreases training loss monotonically. Mini-batch SGD makes unbiased but noisy updates, trading gradient variance for $N / B$ parameter updates per pass; with a constant learning rate $\eta$, it settles in an $O(\eta \sigma^2)$ noise neighborhood around the optimum (where $\sigma^2$ is the stochastic gradient variance), whereas exact convergence requires a decaying step-size schedule ($\sum_t \eta_t = \infty$ and $\sum_t \eta_t^2 < \infty$).
- **Empirical result:** On character data, 5 epochs of SGD at $B = 64$ (72,970 updates) reach val NLL 2.4969, beating 1,000 steps of full-batch GD (2.5150). On capped word data the gap is much larger: 3 epochs of SGD at $B = 64$ (18,036 updates) reach val NLL 2.9964, beating 400 steps of full-batch GD (3.6120) by more than 0.61 nats.
- **Why word validation NLL is lower than training NLL:** In all four word runs, validation NLL is 0.15–0.21 nats lower than training NLL (3.6120 vs. 3.8237 for GD). That happens because 83.4% of validation pairs have frequent contexts ($\text{count} > 500$) compared to 80.8% in training, mostly because `<UNK>` makes up 10.8% of validation contexts versus 9.4% in training. Those frequent contexts converged much closer to MLE than the rare contexts that appear more often in training.
- **NLP takeaway:** On skewed language data where a handful of tokens dominate the Hessian, doing many cheap mini-batch updates per epoch beats waiting for exact full-corpus gradients, even on a convex model.

### Comparison with Empirical MLE and Zero-Probability Behavior

After full-batch GD, I compared the learned Softmax bigram distribution against the exact empirical bigram MLE $\hat{P}_{\text{MLE}}$:

| Tokenizer | MLE train NLL | GD train NLL | Gap | MLE val zero rate | GD val NLL | Mean prob on zero pairs | Min prob on zero pairs | Max $|W_{i,j}|$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 2.4458 | 2.4823 | 0.0365 | 0.14% | 2.5150 | 4.22e-3 | 1.81e-4 | 8.01 |
| Word (cap 1,000) | 2.5391 | 3.8237 | 1.2846 | 0.38% | 3.6120 | 9.70e-4 | 2.45e-5 | 10.53 |

Breaking down the gap by context frequency bucket matches the Hessian prediction:

| Tokenizer | Context bucket | Contexts | Weighted TV distance | Weighted KL(MLE $\|$ Softmax) |
| --- | --- | ---: | ---: | ---: |
| Character | Rare (1–1,000) | 12 | 0.5180 | 0.8638 |
| Character | Medium (1,001–10,000) | 33 | 0.1098 | 0.1288 |
| Character | Frequent (>10,000) | 21 | 0.0166 | 0.0173 |
| Word | Rare (1–50) | 514 | 0.9948 | 5.7906 |
| Word | Medium (51–500) | 429 | 0.9894 | 5.0608 |
| Word | Frequent (>500) | 59 | 0.1886 | 0.3513 |

![Weighted KL divergence between empirical MLE and GD-trained Softmax bigram](results/section3/mle_comparison.png)

- **Hypothesis:** Under $\varepsilon = 0$, learned Softmax probabilities should approach $\hat{P}_{\text{MLE}}$ fastest on frequent contexts, while keeping strictly positive probabilities on zero-count pairs after a finite number of steps.
- **Theoretical expectation:** For any pair $(i, j)$ with $C_{i,j} = 0$, the gradient pushes $W_{i,j} \to -\infty$ as steps $\to \infty$, so exact MLE is only attained in the limit with infinite logits. At any finite step count, $\exp(W_{i,j}) > 0$ prevents exact zeros and keeps validation NLL finite.
- **Empirical result:** Frequent character contexts ($>10{,}000$ occurrences) match MLE within 0.0166 weighted TV distance (0.0173 nats KL), while rare character contexts (1–1,000) remain 0.5180 TV (0.8638 nats) away. On capped word data, the 514 rare contexts (1–50) and 429 medium contexts (51–500) have barely moved from uniform ($\text{TV} \approx 0.99$), whereas the 59 frequent contexts dropped to $\text{TV} = 0.1886$ ($\text{KL} = 0.3513$). MLE gets $\text{NLL} = \infty$ on validation due to 0.14% (char) and 0.38% (word) unseen pairs, while finite-step GD assigns positive probability everywhere (minimum 1.81e-4 char, 2.45e-5 word).
- **Why they differ:** Two factors separate finite-step GD from MLE. Uneven Hessian curvature slows rare rows down by orders of magnitude, and zero-count transitions (including `<BOS>` as a target) have no finite optimal logit when $\varepsilon = 0$, so their logits drift slowly negative without settling.
- **NLP takeaway:** Stopping gradient-based training after a finite budget acts as an implicit regularizer against zero probabilities. Left to run forever with no regularization or smoothing, an unregularized Softmax bigram reproduces MLE's zero-probability failure with diverging logits.

### Temperature Scaling

I evaluated the GD-trained character and capped word models across temperatures $T \in [0.25, 3.0]$ on validation NLL and mean predictive entropy (in nats):

![Validation NLL and predictive entropy vs. temperature](results/section3/temperature_scaling.png)

| Model | $T = 0.25$ NLL (ent.) | $T = 0.90$ NLL (ent.) | $T = 1.00$ NLL (ent.) | $T = 1.50$ NLL (ent.) | $T = 3.00$ NLL (ent.) | Best $T^*$ on val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 4.7103 (0.738) | 2.5184 (2.397) | **2.5150** (2.570) | 2.6549 (3.248) | 3.1855 (3.975) | **1.0** |
| Word (cap 1,000) | 7.3269 (0.920) | **3.5594** (3.823) | 3.6120 (4.338) | 4.1898 (6.119) | 5.4400 (6.862) | **0.9** |

- **Hypothesis:** Temperature scaling reshapes confidence monotonically (smaller $T$ lowers entropy, larger $T$ raises it), and a well-converged model trained with proper cross-entropy should peak near $T = 1.0$.
- **Theoretical expectation:** As $T \to 0$, Softmax approaches a point mass on the argmax (entropy $\to 0$, with very large NLL on wrong guesses). As $T \to \infty$, it approaches uniform $1/V$ (entropy $\to \log V$, 4.22 nats for char and 6.91 nats for word).
- **Empirical result:** Mean entropy rises monotonically toward $\log V$ on both models. For character, $T^* = 1.0$ achieves the lowest validation NLL (2.5150). For the under-trained word GD model, slightly sharpening logits to $T^* = 0.9$ lowers validation NLL from 3.6120 to 3.5594 (perplexity 37.04 $\to$ 35.14).
- **Why they differ:** The character model is close to converged on almost all validation mass, so its probabilities are already calibrated at $T = 1.0$. The 400-step word GD model is still under-confident because many rows have not moved far enough from uniform initialization, so $T = 0.9$ compensates for under-training by pushing those rows away from uniform.
- **NLP takeaway:** Post-hoc temperature scaling adjusts global over- or under-confidence with a single scalar and no retraining. In Section 4, the same parameter trades off diversity against conservatism during sampling.

### Label Smoothing

I retrained both models under identical GD budgets while varying label smoothing $\varepsilon \in \{0.0, 0.01, 0.05, 0.1, 0.2\}$, always evaluating unsmoothed cross-entropy on validation:

| Tokenizer | $\varepsilon$ | Smoothed train loss | Unsmoothed train NLL | Unsmoothed val NLL | Val PPL | Max $|W_{i,j}|$ | Min prob (seen rows) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 0.00 | 2.4823 | 2.4823 | 2.5150 | 12.37 | 8.01 | 1.81e-4 |
| Character | 0.01 | 2.5217 | 2.4852 | 2.5174 | 12.40 | 7.67 | 2.92e-4 |
| Character | 0.05 | 2.6655 | 2.5017 | 2.5325 | 12.59 | 6.72 | 7.66e-4 |
| Character | 0.10 | 2.8244 | 2.5296 | 2.5590 | 12.92 | 6.06 | 1.47e-3 |
| Character | 0.20 | 3.0993 | 2.5989 | 2.6259 | 13.82 | 5.29 | 2.94e-3 |
| Word | 0.00 | 3.8237 | 3.8237 | 3.6120 | 37.04 | 10.53 | 2.45e-5 |
| Word | 0.01 | 3.8718 | 3.8300 | 3.6187 | 37.29 | 10.33 | 3.10e-5 |
| Word | 0.05 | 4.0582 | 3.8575 | 3.6482 | 38.41 | 9.67 | 5.90e-5 |
| Word | 0.10 | 4.2809 | 3.8966 | 3.6902 | 40.05 | 9.07 | 1.03e-4 |
| Word | 0.20 | 4.6997 | 3.9886 | 3.7889 | 44.21 | 8.29 | 2.00e-4 |

![Unsmoothed validation NLL and max logit magnitude vs. label smoothing](results/section3/label_smoothing.png)

- **Hypothesis:** Label smoothing should keep logits bounded and lift the minimum predicted probability floor, while costing a small amount of unsmoothed validation NLL if the baseline model is not overfitting.
- **Theoretical expectation:** With $\varepsilon > 0$, the exact optimum is $(1 - \varepsilon)\hat{P}_{\text{MLE}} + \frac{\varepsilon}{V}$, which is strictly positive everywhere (at least $\varepsilon / V$ on every entry). That gives a unique finite optimum up to row-wise shifts, preventing logits from diverging to $\pm\infty$.
- **Empirical result:** On both models, raising $\varepsilon$ from 0.00 to 0.20 monotonically shrinks $\max |W_{i,j}|$ (8.01 $\to$ 5.29 char; 10.53 $\to$ 8.29 word) and raises the minimum probability on seen rows by roughly an order of magnitude (1.81e-4 $\to$ 2.94e-3 char; 2.45e-5 $\to$ 2.00e-4 word). Unsmoothed validation NLL increases monotonically with $\varepsilon$ (2.5150 $\to$ 2.6259 char; 3.6120 $\to$ 3.7889 word).
- **Why validation NLL rises instead of falling:** Unlike large neural networks that memorize noisy training targets, a bigram model trained with finite-step GD on hundreds of thousands of pairs is not overconfident. Unseen-pair rates are already tiny (0.14% char, 0.38% capped word), so pulling probability mass uniformly toward all $V$ tokens (including `<BOS>` and impossible character combinations) costs more likelihood on common transitions than it saves on rare ones.
- **NLP takeaway:** Label smoothing guarantees bounded logits and non-zero probabilities (like a uniform interpolation term over the vocabulary), but it helps generalization mainly when a model would otherwise overfit its training targets.

### Reproducing Section 3

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec03_softmax_bigram.py
```

Raw tables, `summary.json`, and all five PNG figures are saved under `results/section3/`.

---

## 4. Text Generation and Decoding

### Decoding Setup and Special-Token Handling

I implemented all six decoding strategies in `src/probabilistic_lm/decoding.py` behind a single `make_logit_fn(model)` adapter that returns next-token logits for any history. `SoftmaxBigramModel` returns its raw row `W[ctx]` directly, matching neural language models; `NGramModel` converts its sparse probability distribution into `log(p)` with `-inf` for zero-probability entries. Any custom callable works the same way, which I use for the small brute-force counterexample below.

At each step $t$, I compute untempered, unmasked log-probabilities $\log P_{\text{model}}(w \mid \text{prompt}, w_{<t})$ via `log_softmax` so every strategy is scored under the same sequence objective:

$$S(w_{1:L}) = \sum_{t=1}^{L} \log P_{\text{model}}(w_t \mid \text{prompt}, w_{<t})$$

Before choosing or sampling a token, `mask_logits` sets disallowed tokens to $-\infty$: `<BOS>` is always banned, `<UNK>` is suppressed by default (`ban_unk=True`), and `<EOS>` is banned while `step < min_new_tokens`. The six strategies then operate on the masked logits (or masked log-probabilities) $z_t$:

- **Greedy:** $\hat{w}_t = \arg\max_w z_{t,w}$.
- **Beam Search (width $B$):** keeps the top-$B$ partial sequences ranked by length-normalized score $S(w_{1:t}) / t^{\gamma}$ ($\gamma = 0$ for standard unnormalized sum and $\gamma = 1$ for mean log-probability per token). Finished beams that emit `<EOS>` remain in the pool without expanding further.
- **Random Sampling:** draws $w_t \sim \text{softmax}(z_t)$ ($T = 1$).
- **Temperature Sampling ($T > 0$):** draws $w_t \sim p_T$, where $p_T = \text{softmax}(z_t / T)$. For count n-gram models, this is identical to $p_T(w) \propto P(w \mid w_{<t})^{1/T}$.
- **Top-$k$ Sampling:** keeps the $k$ highest-probability tokens $V_k$ and renormalizes $p_{\text{top-}k}(w) = p_T(w)\mathbf{1}[w \in V_k] / \sum_{j \in V_k} p_T(j)$.
- **Top-$p$ (Nucleus) Sampling:** sorts tokens by descending probability, keeps the smallest prefix $V_p = \{w_{(1)}, \dots, w_{(r^*)}\}$ with $\sum_{i=1}^{r^*} p_T(w_{(i)}) \ge p$, and renormalizes over $V_p$.

For the main same-prompt, same-length comparison, I set `min_new_tokens = max_new_tokens = L` so every method produces the exact same length ($L = 160$ characters for the character trigram, $L = 50$ tokens for the word bigram) from the in-vocabulary prompt `"ROMEO:\n"`.

### Brute-Force Optimality Counterexample

To show that Greedy and limited-width Beam Search can miss the global optimum, `build_counterexample_model()` defines a 3-token (`a`, `b`, `c`), 2-step Markov model: step 1 has distribution $[0.40, 0.35, 0.25]$, while step 2 gives $[0.35, 0.35, 0.30]$ after `a`, $[0.50, 0.25, 0.25]$ after `b`, and $[0.90, 0.05, 0.05]$ after `c`. `brute_force_decode` enumerates all $3^2 = 9$ sequences (probabilities sum to 1.0000):

| Sequence | Exact probability $P(w_1, w_2)$ | Log-probability | Selected by |
| --- | ---: | ---: | --- |
| `ca` | **0.2250** | −1.4917 | Beam(3), Brute-force |
| `ba` | 0.1750 | −1.7430 | Beam(2) |
| `aa` | 0.1400 | −1.9661 | Greedy |
| `ab` | 0.1400 | −1.9661 | — |
| `ac` | 0.1200 | −2.1203 | — |
| `bb` | 0.0875 | −2.4361 | — |
| `bc` | 0.0875 | −2.4361 | — |
| `cb` | 0.0125 | −4.3820 | — |
| `cc` | 0.0125 | −4.3820 | — |

![Brute-force enumeration showing Greedy < Beam(2) < Global Optimum](results/section4/counterexample.png)

- **Hypothesis:** Picking the highest-probability token early should trap Greedy and a narrow beam once a slightly less likely prefix leads to a much stronger next token.
- **Theoretical expectation:** Greedy only sees step 1 (`a` = 0.40 > `b` = 0.35 > `c` = 0.25), so it commits to `a` and caps itself at 0.1400. Beam($B = 2$) keeps `a` and `b` but prunes `c`, capping itself at 0.1750. Only $B \ge 3$ (or brute-force enumeration) keeps `c` alive to reach 0.2250.
- **Empirical result:** Exact enumeration matches the prediction strictly: $P(\text{Greedy: aa}) = 0.1400 < P(\text{Beam(2): ba}) = 0.1750 < P(\text{Beam(3)/Brute-force: ca}) = 0.2250$.
- **Why they differ:** Decoding searches over $V^L$ paths rather than maximizing one step at a time. Both Greedy and Beam Search prune low-probability prefixes before seeing the stronger transitions that follow them.
- **NLP takeaway:** With vocabularies of tens of thousands of tokens, exact search is intractable ($V^L$ blows up immediately). Beam Search improves on Greedy in practice, yet it remains a heuristic with no optimality guarantee whenever the optimal path is pruned early.

### Six-Strategy Comparison and Probability vs. Perceived Quality

I ran all six strategies (with sweeps over $B$, $T$, $k$, and $p$) on my best validation-tuned Bayesian models from Section 2: character trigram ($\alpha = 0.1$, $L = 160$) and word bigram ($\alpha = 0.001$, $L = 50$). Stochastic methods are averaged over 20 fixed seeds (42–61). As a reference point, I also scored the first $L$ tokens of real validation passages with length $\ge L$ ($n = 213$ for char, $n = 267$ for word). Note that this validation baseline is only an approximate anchor: real passages start from `<BOS>` and may contain `<UNK>`, whereas generated continuations start from `"ROMEO:\n"` with `<BOS>`, `<UNK>`, and `<EOS>` banned.

| Model | Strategy | Mean $\log P$ | Mean NLL / tok | Distinct-1 | Distinct-2 | Distinct-3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Char trigram | Greedy | −161.57 | 1.0098 | 0.031 | 0.031 | 0.032 |
| Char trigram | Beam ($B=2$) | −161.67 | 1.0105 | 0.038 | 0.050 | 0.051 |
| Char trigram | Beam ($B=3$) | −161.67 | 1.0105 | 0.038 | 0.050 | 0.051 |
| Char trigram | Beam ($B=5$) | −160.63 | **1.0040** | 0.044 | 0.044 | 0.044 |
| Char trigram | Temp ($T=0.5$) | −238.73 | 1.4921 | 0.144 | 0.442 | 0.655 |
| Char trigram | Top-$k$ ($k=5$) | −266.03 | 1.6627 | 0.145 | 0.456 | 0.705 |
| Char trigram | Top-$p$ ($p=0.8$) | −272.30 | 1.7019 | 0.162 | 0.554 | 0.816 |
| Char trigram | Top-$p$ ($p=0.9$) | −290.88 | 1.8180 | 0.182 | 0.631 | 0.877 |
| Char trigram | Top-$k$ ($k=20$) | −324.50 | 2.0281 | 0.190 | 0.673 | 0.901 |
| Char trigram | Random ($T=1.0$) | −343.23 | 2.1452 | 0.223 | 0.711 | 0.916 |
| Char trigram | Temp ($T=1.5$) | −500.70 | 3.1294 | 0.312 | 0.877 | 0.983 |
| Char trigram | *Real val (n = 213)* | — | *2.0441* | *0.222* | *0.691* | *0.897* |
| Word bigram | Greedy | −85.58 | **1.7116** | 0.060 | 0.061 | 0.062 |
| Word bigram | Beam ($B=2,3,5$) | −85.58 | **1.7116** | 0.060 | 0.061 | 0.062 |
| Word bigram | Top-$k$ ($k=5$) | −99.66 | 1.9932 | 0.182 | 0.300 | 0.518 |
| Word bigram | Temp ($T=0.5$) | −112.98 | 2.2597 | 0.347 | 0.622 | 0.798 |
| Word bigram | Top-$k$ ($k=20$) | −120.47 | 2.4095 | 0.377 | 0.653 | 0.831 |
| Word bigram | Top-$p$ ($p=0.8$) | −179.31 | 3.5862 | 0.559 | 0.916 | 0.970 |
| Word bigram | Top-$p$ ($p=0.9$) | −214.28 | 4.2856 | 0.612 | 0.934 | 0.981 |
| Word bigram | Random ($T=1.0$) | −276.72 | 5.5344 | 0.702 | 0.956 | 0.988 |
| Word bigram | Temp ($T=1.5$) | −466.01 | 9.3202 | 0.982 | 0.999 | 1.000 |
| Word bigram | *Real val (n = 267)* | — | *4.1427* | *0.503* | *0.897* | *0.964* |

Sample outputs from `"ROMEO:\n"` (`SEED = 42`; full outputs for all 36 settings are in `results/section4/samples.json`):

- **Char trigram, Greedy:** `The the the the the the the the the the the the the the the ...`
- **Char trigram, Beam ($B=5$):** `And the the the the the the the the the the the the the the ...`
- **Char trigram, Random ($T=1.0$):** `Hown Client:\nMarrews, LAUTONTESBY:\nAh, way, but you wrichosell faine ret, thers,...`
- **Char trigram, Temp ($T=1.5$):** `Makis?\nWerave, hat,\nHojxYd't fixtoosentleby plord a pright thou,\nShe ise: tanury:\n...`
- **Char trigram, Top-$k$ ($k=20$):** `Hown prient:\nMarre, wakin he myseen there,\nThat me ever, deemall lan he cor hand ...`
- **Char trigram, Top-$p$ ($p=0.9$):** `Hown prient, cono call.\n\n\nyethave not of witime me thounst theadsto the cor hand sion ...`
- **Word bigram, Greedy / Beam ($B=5$):** `And the the the the the the the the the the ...`
- **Word bigram, Random ($T=1.0$):** `Most purepuny detain'despygenerativenext do.\n\nmakestWorthChristiansense successairy...`
- **Word bigram, Temp ($T=1.5$):** `ElevendemesnespatesconcordHaunsatiatefobheartsickterrorbroochsandssortsalmsman'smadst...`
- **Word bigram, Top-$k$ ($k=20$):** `A it the me, my your be to the that of his to the not for of to my not be and with and I`
- **Word bigram, Top-$p$ ($p=0.8$):** `Shall enough.\nWhilejudgestain'd are further:\nA one Murderer:\nWhat,\nFrom no my ELIZABETH:\n...`

Some high-temperature and random word-bigram outputs glue words together (`Whilejudgestain'd`, `Elevendemesnespates...`) because whitespace is its own token in my lossless word tokenizer (Section 1); sampling from a flattened tail lets the model jump straight from one word to another without emitting `" "` in between.

![Mean NLL per token vs. Distinct-3 across decoding strategies](results/section4/prob_vs_diversity.png)

![Temperature, Top-k, and Top-p sweeps showing Distinct-3 and Mean NLL](results/section4/parameter_sweeps.png)

- **Hypothesis:** High-probability decoding (Greedy and Beam) should produce low NLL but repetitive text, high-temperature sampling should push diversity into incoherence, and moderate Top-$k$ or Top-$p$ sampling should land closest to real Shakespeare text.
- **Theoretical expectation:** Real text sits inside a moderate probability band rather than at the global mode. Under a Markov model, once a high-probability cycle exists (`"the "` $\to$ `"the "`), maximizing $\sum \log P$ prefers repeating that cycle forever, whereas flattening logits ($T > 1$) pushes mass onto rare tail tokens.
- **Empirical result:** On character trigram, Greedy (NLL 1.0098, Distinct-3 0.032) and Beam ($B = 5$, NLL 1.0040, Distinct-3 0.044) get roughly half the NLL of real Shakespeare validation text (NLL 2.0441, Distinct-3 0.897), yet immediately loop on `"the the the ..."`. Even on real data, `beam_b2` and `beam_b3` score slightly worse than Greedy (1.0105 vs. 1.0098) because `"That"` crowds `"The "` off the beam early and pays a slightly higher opening prefix cost before entering the same `"the "` cycle as Greedy. On word bigram, Greedy and all tested beam widths ($B = 2, 3, 5$) collapse to the exact same `"And the the the ..."` loop (NLL 1.7116, Distinct-3 0.062, vs. real 4.1427 and 0.964). At the other extreme, $T = 1.5$ hits Distinct-3 0.983 (char) and 1.000 (word) with unreadable output (NLL 3.1294 and 9.3202). Top-$p$ ($p = 0.9$) lands close to real Shakespeare on both metrics: NLL 1.8180 / Distinct-3 0.877 for char and NLL 4.2856 / Distinct-3 0.981 for word.
- **Why sequence probability diverges from perceived quality:** High-probability text under a language model is predictable rather than informative. Natural dialogue constantly introduces unexpected words, names, and clause boundaries, which keeps per-token loss moderate (around 2.0 nats char, 4.1 nats word). Maximizing joint probability instead settles into the cheapest self-reinforcing loop, while finite smoothing mass across 12,897 word types makes raw random sampling (NLL 5.5344) wander into the tail too often.
- **NLP takeaway:** Because maximizing sequence probability rewards degenerate repetition rather than readable text, modern LLMs rely on Nucleus (Top-$p$) and Top-$k$ sampling to cut off the unreliable long tail while keeping enough randomness to stay near human writing's entropy and diversity band.

### Unconstrained `<EOS>` and Beam Search Length Bias

To observe how `<EOS>` interacts with decoding when `min_new_tokens = 0` and `stop_on_eos = True`, I ran Greedy, unnormalized Beam ($B = 5$, $\gamma = 0$), length-normalized Beam ($B = 5$, $\gamma = 1$), and Random Sampling (20 seeds) from `"ROMEO:\n"` up to the same maximum lengths:

| Model | Strategy | Mean length | `<EOS>` hit rate | Mean total $\log P$ | Mean NLL / tok |
| --- | --- | ---: | ---: | ---: | ---: |
| Char trigram | Greedy | 160.0 | 0% | −161.57 | 1.0098 |
| Char trigram | Beam ($B=5$, $\gamma=0$) | 160.0 | 0% | −160.63 | 1.0040 |
| Char trigram | Beam ($B=5$, $\gamma=1$) | 160.0 | 0% | −160.63 | 1.0040 |
| Char trigram | Random ($T=1.0$) | 85.55 | 85% | −170.13 | 1.9561 |
| Word bigram | Greedy | 50.0 | 0% | −85.58 | 1.7116 |
| Word bigram | Beam ($B=5$, $\gamma=0$) | 50.0 | 0% | −85.58 | 1.7116 |
| Word bigram | Beam ($B=5$, $\gamma=1$) | 50.0 | 0% | −85.58 | 1.7116 |
| Word bigram | Random ($T=1.0$) | 37.85 | 45% | −203.04 | 5.0644 |

- **Hypothesis:** In general, unnormalized Beam Search favors shorter sequences because every added token adds a non-positive term $\log P \le 0$.
- **Theoretical expectation:** Whenever `<EOS>` carries competitive probability early on, unnormalized Beam ($\gamma = 0$) terminates sooner than length-normalized Beam ($\gamma = 1$), which my unit test in `tests/test_decoding.py` verifies directly on a tiny 5-token model (`[EOS]` vs. `[A, A, A, A]`).
- **Empirical result:** From `"ROMEO:\n"` on Tiny Shakespeare, neither Greedy nor either Beam variant ever hits `<EOS>` (0% across both models), whereas Random Sampling stops early on 85% of char trials (mean length 85.55) and 45% of word trials (mean length 37.85).
- **Why Greedy and Beam never stopped here:** Because `split_passages` kept each blank-line separator attached to its passage, almost every `<EOS>` follows `"\n\n"`: $P(\text{<EOS>} \mid \text{"\textbackslash n\textbackslash n"}) = 0.9985$ (char) and 0.9978 (word), whereas after `":\n"` or `"the "` it is virtually zero (1.42e-5 and 4.31e-6 for char; 4.71e-8 and 7.06e-9 for word, logged under `eos_diagnostics` in `results/section4/summary.json`). Greedy and Beam fall straight into the `"the the ..."` loop and never emit `"\n\n"`, whereas Random Sampling occasionally hits `"\n\n"` and then immediately picks `<EOS>`.
- **NLP takeaway:** Whether `<EOS>` length bias triggers depends on the model's learned end-of-sequence probabilities. Standard decoders still keep `min_new_tokens` and length normalization available so sequence lengths stay comparable across strategies and early `<EOS>` truncation cannot dominate when `<EOS>` is probable.

### Reproducing Section 4

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec04_decoding.py
```

Raw outputs (`counterexample.csv`, `comparison.csv`, `eos_length_bias.csv`, `samples.json`, `summary.json`) and all three PNG figures are saved under `results/section4/`.

---

## 5. Evaluation Metrics and Context Shift

### Metric Definitions and Design Choices

We implemented the Section 5 evaluation metrics in `src/probabilistic_lm/evaluation.py` and the Teacher Forcing vs. Autoregressive context-shift diagnostics in `src/probabilistic_lm/context_shift.py`, evaluating all models strictly on the **validation split** (`722` passages, `104,802` raw UTF-8 bytes) and keeping the `723`-passage test split untouched for final comparisons in Sections 7 and 8. A single adapter `make_prob_fn(model)` wraps `NGramModel` (padding `P(<BOS>) = 0.0`), `SoftmaxBigramModel`, and toy callables so every model produces full length-$V$ probability vectors $p_t = P(\cdot \mid h_t)$.

At each predicted step $(h_t, y_t)$ (with `<BOS>` left-padding and `<EOS>` appended as the final target), we compute:
- **Negative log-likelihood (nats):** $\text{NLL} = -\frac{1}{N}\sum_{t=1}^N \ln p_t(y_t)$.
- **Cross-entropy (bits/token):** $H = -\frac{1}{N}\sum_{t=1}^N \log_2 p_t(y_t) = \text{NLL} / \ln 2$.
- **Perplexity:** $\text{PPL} = \exp(\text{NLL}) = 2^H$.
- **Bits per Byte (BPB):** $\text{BPB} = \frac{\sum_d N_d H_d}{\sum_d B_d}$, where $B_d = \text{len}(\text{raw\_text}_d.\text{encode}(\text{"utf-8"}))$. Our `is_lossless` and `bits_per_byte` helpers reject any `<UNK>` token or decode mismatch with a `ValueError`.
- **Top-1 and Top-5 accuracy:** expected Top-$k$ credit under uniform random tie-breaking via `top_k_accuracy_step`. If $n_{\text{greater}}$ tokens strictly beat $p_t(y_t)$ and $n_{\text{equal}}$ tokens tie $p_t(y_t)$, the step scores $1$ when $n_{\text{greater}} + n_{\text{equal}} \le k$, $0$ when $n_{\text{greater}} \ge k$, and $(k - n_{\text{greater}}) / n_{\text{equal}}$ when ties straddle $k$ (so a uniform distribution over $V - 1$ targets always scores $k / (V - 1)$, independent of frequency-sorted token IDs).
- **Multi-class Brier score ($\in [0, 2]$):** $\text{BS} = \frac{1}{N}\sum_{t=1}^N \sum_{j=0}^{V-1}(p_t(j) - \mathbf{1}[j = y_t])^2 = \frac{1}{N}\sum_{t=1}^N \big(\|p_t\|_2^2 - 2p_t(y_t) + 1\big)$.

For $D$ passages where document $d$ has $N_d$ predicted tokens and mean metric $m_d$, we report **token-level** averages ($\sum_d N_d m_d / \sum_d N_d$) and **document-level** averages ($\frac{1}{D}\sum_d m_d$) separately. Official document-level perplexity is $\exp(\overline{\text{NLL}}_{\text{doc}})$ (the geometric mean of per-document perplexities). We also record the arithmetic mean and median of per-document $\text{PPL}_d$ to quantify Jensen's inequality and outlier sensitivity.

We evaluated seven models trained on the training split only: character unigram, bigram, and trigram Bayesian models ($\alpha = 0.1$), our full-batch GD character Softmax bigram (`1000` steps, `lr = 20.0`), and word unigram, bigram, and trigram Bayesian models ($\alpha = 0.001$).

---

### Full-Validation Metrics and Document- vs. Token-Level Averages

| Model | Tok NLL | Doc NLL | Tok CE (bits) | Tok PPL | Doc PPL (geom) | Doc PPL (arith) | Doc PPL (med) | Tok Top-1 | Tok Top-5 | Tok Brier | Doc Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Char unigram | 3.3341 | 3.5227 | 4.8101 | 28.05 | 33.87 | 36.17 | 30.85 | 0.152 | 0.401 | 0.9452 | 0.9551 |
| Char bigram | 2.4876 | 2.4994 | 3.5888 | 12.03 | 12.18 | 12.33 | 11.92 | 0.264 | 0.656 | 0.8526 | 0.8485 |
| Char trigram | 2.0272 | 2.0164 | 2.9246 | 7.59 | 7.51 | 7.98 | 7.36 | 0.390 | 0.764 | 0.7415 | 0.7263 |
| Char softmax bigram | 2.5150 | 2.5299 | 3.6284 | 12.37 | 12.55 | 12.70 | 12.31 | 0.264 | 0.656 | 0.8528 | 0.8488 |
| Word unigram | 4.8425 | 4.9705 | 6.9863 | 126.79 | 144.09 | 198.08 | 127.80 | 0.365 | 0.505 | 0.8592 | 0.8885 |
| Word bigram | 4.1688 | 4.0552 | 6.0142 | 64.63 | 57.69 | 141.56 | 55.79 | 0.419 | 0.552 | 0.6643 | 0.6429 |
| Word trigram | 4.5877 | 4.4905 | 6.6187 | 98.27 | 89.16 | 227.39 | 87.44 | 0.414 | 0.551 | 0.6889 | 0.6776 |

Every model satisfies $H = \text{NLL}/\ln 2$, $\text{PPL} = \exp(\text{NLL})$, and $\text{BS} \in [0, 2]$. `char_softmax_bigram` matches Section 3's validation NLL (2.5150) and nearly matches `char_bigram_bayes` on Top-1 (0.264), Top-5 (0.656), and Brier score (0.8528 vs. 0.8526). With order-invariant tie-breaking, `word_bigram_bayes` stays ahead of `word_trigram_bayes` on every metric (NLL 4.1688 vs. 4.5877, Brier 0.6643 vs. 0.6889, Top-1 0.419 vs. 0.414, and Top-5 0.552 vs. 0.551): seen trigram contexts sharpen common continuations, while the 9.39% unseen trigram contexts fall back to uniform $1/12,896$ and receive only $5/12,896$ Top-5 credit instead of arbitrary low-ID hits.

![Token-level vs. document-level metrics and per-document NLL vs. passage length](results/section5/doc_vs_token_metrics.png)

- **Hypothesis:** Token-level and document-level averages should diverge whenever passage lengths vary, and the arithmetic mean of document perplexities should exceed $\exp(\overline{\text{NLL}}_{\text{doc}})$.
- **Theoretical expectation:** Token weighting gives a 500-token monologue 50× the weight of a 10-token reply, while document weighting treats both equally. By Jensen's inequality for the convex function $\exp(\cdot)$, $\frac{1}{D}\sum_{d=1}^D \exp(\text{NLL}_d) \ge \exp\!\left(\frac{1}{D}\sum_{d=1}^D \text{NLL}_d\right)$, with strict inequality whenever document NLLs vary.
- **Empirical result:** For unigrams, document NLL is higher than token NLL (`3.5227` vs. `3.3341` char; `4.9705` vs. `4.8425` word) because short passages have higher unigram loss (`corr(len, NLL) = -0.519` char, `-0.194` word). For word bigram and trigram, the sign flips (`4.0552` vs. `4.1688` bigram; `4.4905` vs. `4.5877` trigram; bigram `corr(len, NLL) = +0.115`). On perplexity, Jensen's gap is huge for sparse word models: word bigram has `doc_ppl_geom = 57.69` (close to median `55.79`) vs. `doc_ppl_arith = 141.56` (**2.45× higher**); word trigram jumps from `89.16` to `227.39` (**2.55× higher**).
- **Why they differ:** Short passages produce much noisier per-document averages (visible in the bottom-right scatter). Under unigrams, short replies and speaker cues carry a higher fraction of rare capitalized names with little dilution from common words. Under conditional models, short passages get a higher share of predictable `<EOS>` and whitespace transitions, yet a single short passage with an unexpected word produces a massive raw $\text{PPL}_d$ that dominates the arithmetic mean.
- **NLP takeaway:** Always average losses in log-space before exponentiating to perplexity, and report both token-level and document-level averages when corpus documents vary widely in length. Relying on arithmetic mean perplexity across documents lets a handful of short outliers dictate the benchmark score.

---

### Bits per Byte and the Lossless Tokenization Rule

On the full `722`-passage validation set (`104,802` UTF-8 bytes), character tokenization has `0` `<UNK>` tokens (100% lossless), whereas word tokenization produces `1,519` `<UNK>` tokens (`3.51%`) across `541` passages. Calling `evaluate_passages(..., require_bpb=True)` on `word_bigram_bayes` immediately raises `ValueError: BPB requires lossless tokenization with zero <UNK> tokens`.

| Model | Full val BPB (`722` docs, `104,802` B) | Doc BPB (`722` docs) | Zero-`<UNK>` subset BPB (`181` docs, `13,364` B) | Subset token PPL |
| --- | ---: | ---: | ---: | ---: |
| Char unigram | 4.8433 | 5.1662 | 5.0827 | 32.33 |
| Char bigram | 3.6136 | 3.6620 | 3.5630 | 11.44 |
| Char trigram | **2.9447** | **2.9543** | 2.6104 | **5.96** |
| Char softmax bigram | 3.6534 | 3.7067 | 3.6258 | 11.94 |
| Word unigram | *N/A (lossy: 3.51% `<UNK>`)* | — | 2.7831 | 87.46 |
| Word bigram | *N/A (lossy: 3.51% `<UNK>`)* | — | **2.0476** | 26.83 |
| Word trigram | *N/A (lossy: 3.51% `<UNK>`)* | — | 2.1553 | 31.90 |

The secondary subset contains only the `181` validation passages (`25.1%` of documents, **`12.8%` of bytes**) where word tokenization contains zero `<UNK>` tokens. Those passages are much shorter than the full validation set: mean length **`73.8` bytes** (median `57.0`) vs. **`145.2` bytes** (median `84.5`) overall. Because this subset filters out rare words and longer speeches, it is **selection-biased** and is not a valid full-corpus benchmark.

![Full-validation lossless char BPB vs. secondary zero-UNK subset comparison](results/section5/bpb_comparison.png)

- **Hypothesis:** Raw token-level perplexity should favor character models unfairly because each character predicts fewer bytes, whereas lossless BPB on identical raw text should put word and character models on the same scale.
- **Theoretical expectation:** BPB measures exact compression cost in bits per UTF-8 byte: $\text{BPB} = H \cdot (N / B)$. Comparing two lossless tokenizers on the exact same byte string makes their BPB directly comparable; allowing `<UNK>` breaks the bound because a single `<UNK>` token hides arbitrarily many rare bytes.
- **Empirical result:** On the full validation set, only character models qualify for BPB, with `char_trigram_bayes` reaching `2.9447` BPB (matching `2.9246 * 105,524 / 104,802 = 2.9447`). On the `181` zero-`<UNK>` passages where both tokenizers are lossless on identical bytes, the ranking flips: `word_bigram_bayes` looks 4.5× worse on token PPL (`26.83` vs. `5.96`), yet beats `char_trigram_bayes` on BPB (`2.0476` vs. `2.6104`). Even `word_trigram_bayes` (`2.1553` BPB) beats char trigram.
- **Why they differ:** A word step predicts about `2.4` bytes on average (`104,802 / 43,224`), while a character step predicts `1` byte. Token PPL ignores that unit difference, which makes word models look artificially worse. Conversely, comparing BPB on the full set with `<UNK>` would be invalid because `<UNK>` skips the cost of spelling unseen names and rare words.
- **NLP takeaway:** Never compare token-level perplexity across different tokenizers, and never compute BPB with `<UNK>`. This is why modern LLMs use byte-level BPE with UTF-8 fallback: zero `<UNK>` tokens guarantees lossless decoding and valid BPB benchmarks on any text.

---

### Teacher Forcing vs. Autoregressive Rollout and Context Shift

To measure exposure bias, we took all validation passages with length $\ge m + H$ (540 passages for char with $m=20, H=30$; 392 passages for word with $m=10, H=20$) and rolled out each model under **Teacher Forcing (TF)**, **AR-Greedy**, **AR-Random ($T=1.0$)**, and **AR-Top-$p$ ($p=0.9$)** with `SEED = 42` (`min_new_tokens = H`, `<BOS>` and `<UNK>` banned during token selection). All true-token metrics (`true_nll`, `true_brier`, `true_top1`, `true_top5`) evaluate the raw model distribution $P(\cdot \mid h_t)$ against the ground-truth next token so every metric scores the same distribution and step 1 matches `evaluate_passages`. During autoregressive rollout, `_pick_ar_token` masks `<BOS>`, `<EOS>`, and `<UNK>` to keep the rollout at length $H$, and Greedy breaks exact ties uniformly at random rather than picking low frequency-sorted IDs; `exact_match` compares that chosen token to the ground truth, so it can differ slightly from `true_top1` when the raw top-1 token is `<EOS>` or `<UNK>`.

| Model | Mode | True NLL | Self NLL | True Top-1 | True Top-5 | Exact match | Unseen ctx | Unique ctx | TV vs. TF | JSD vs. TF (bits) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Char trigram | TF | 1.993 | 1.993 | 0.386 | 0.767 | 1.000 | 0.000 | 635 | 0.000 | 0.000 |
| Char trigram | Greedy | 5.815 | 1.028 | 0.110 | 0.365 | 0.110 | 0.000 | 234 | 0.825 | 0.607 |
| Char trigram | Top-$p$ | 5.781 | 1.811 | 0.107 | 0.309 | 0.079 | 0.002 | 620 | 0.160 | 0.056 |
| Char trigram | Random | 5.764 | 2.082 | 0.101 | 0.296 | 0.070 | 0.020 | 1,191 | 0.173 | 0.064 |
| Char softmax bigram | TF | 2.472 | 2.472 | 0.263 | 0.664 | 1.000 | 0.000 | 57 | 0.000 | 0.000 |
| Char softmax bigram | Greedy | 4.081 | 1.347 | 0.096 | 0.379 | 0.096 | 0.000 | 36 | 0.547 | 0.328 |
| Char softmax bigram | Top-$p$ | 4.190 | 2.264 | 0.098 | 0.347 | 0.074 | 0.000 | 53 | 0.065 | 0.012 |
| Char softmax bigram | Random | 4.314 | 2.556 | 0.093 | 0.327 | 0.065 | 0.000 | 65 | 0.102 | 0.030 |
| Word bigram | TF | 4.037 | 4.037 | 0.403 | 0.552 | 1.000 | 0.024 | 997 | 0.000 | 0.000 |
| Word bigram | Greedy | 10.327 | 1.757 | 0.229 | 0.280 | 0.229 | 0.002 | 155 | 0.553 | 0.443 |
| Word bigram | Top-$p$ | 9.068 | 4.330 | 0.234 | 0.317 | 0.157 | 0.002 | 2,007 | 0.287 | 0.187 |
| Word bigram | Random | 8.623 | 5.427 | 0.240 | 0.323 | 0.128 | 0.002 | 2,943 | 0.391 | 0.262 |
| Word trigram | TF | 4.319 | 4.319 | 0.418 | 0.573 | 1.000 | 0.069 | 2,403 | 0.000 | 0.000 |
| Word trigram | Greedy | 9.229 | 2.070 | 0.221 | 0.281 | 0.221 | 0.062 | 887 | 0.782 | 0.621 |
| Word trigram | Top-$p$ | 8.764 | 7.468 | 0.098 | 0.133 | 0.071 | 0.653 | 6,308 | 0.745 | 0.621 |
| Word trigram | Random | 8.817 | 8.146 | 0.078 | 0.107 | 0.050 | 0.744 | 6,821 | 0.807 | 0.691 |

At horizon step $t = 1$, TF and all three AR modes are identical on every model because they still share the true prompt (for `char_trigram_bayes`, true NLL is 1.830 and Top-1 is 0.443). Divergence begins at step $t = 2$, where `char_trigram_bayes` true NLL jumps from 2.038 under TF to 4.196 (Greedy), 4.725 (Top-$p$), and 4.825 (Random).

![True-token NLL and Top-1 accuracy across rollout steps](results/section5/tf_vs_ar_horizon.png)

![Context-shift diagnostics across AR modes](results/section5/context_shift.png)

- **Hypothesis:** Under autoregressive rollout, Greedy should collapse into a narrow set of repetitive, overconfident contexts (low self-NLL, large context shift), while sampling should drift into broader and increasingly unseen contexts.
- **Theoretical expectation:** Once a single generated token deviates from the ground truth, the Markov context diverges from the training/TF distribution. Because errors compound step by step, true-token NLL rises and Top-1 accuracy falls as horizon $t$ grows.
- **Empirical result:** Both failure modes appear in the results:
  - **Greedy collapse:** On all four models, Greedy cuts self-NLL roughly in half relative to TF (1.993 to 1.028 on char trigram; 4.037 to 1.757 on word bigram; 4.319 to 2.070 on word trigram) while shrinking unique contexts (635 to 234 on char trigram; 997 to 155 on word bigram; 2,403 to 887 on word trigram) and driving large divergence from TF (TV 0.825 on char trigram, 0.782 on word trigram). On word bigram, Greedy's true-token NLL reaches 12.02 by step 20.
  - **Sampling drift:** On dense single-character contexts (`char_softmax_bigram`), Top-$p$ stays close to the TF context distribution (TV 0.065, JSD 0.012 bits, 0% unseen). On sparse `word_trigram_bayes`, sampling runs off the training support: Random visits 74.4% unseen contexts overall (99.2% by step 20) and Top-$p$ visits 65.3% unseen (94.9% by step 20), dropping Top-1 from 0.418 (TF) to 0.078 (Random) and 0.098 (Top-$p$) and Top-5 from 0.573 to 0.107 (Random) and 0.133 (Top-$p$).
- **Why they differ:** The zigzag in word-bigram TF Top-1 accuracy comes from our lossless tokenizer alternating between words and whitespace tokens, which also keeps word-bigram AR Top-1 near 0.23 (spaces are easy to match even after the text diverges). On word bigram, banning `<UNK>` lowers the AR unseen-context rate (0.024 to 0.002) because the model cannot generate `<UNK>` into its own context. Word trigram has no backoff here, so once sampling forms an unfamiliar word-space pair, predictions fall back to uniform $1/12,896$ and step-20 Top-1 drops near zero (0.0001 Random, 0.003 Top-$p$).
- **NLP takeaway:** Strong Teacher Forcing metrics do not guarantee stable autoregressive generation. Greedy decoding hides context collapse behind very low self-NLL, while sparse high-order models fall apart under sampling once they step outside training contexts. Tracking both TF evaluation and AR rollout diagnostics separates local next-token accuracy from long-horizon stability.

---

### Reproducing Section 5

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec05_evaluation.py
```

Raw outputs (`metrics_full_val.csv`, `bpb_lossless_subset.csv`, `tf_vs_ar_summary.csv`, `tf_vs_ar_horizon.csv`, `summary.json`) and all four PNG figures are saved under `results/section5/`.
