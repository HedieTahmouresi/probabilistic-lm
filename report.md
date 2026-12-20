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

---

## 2. Statistical N-Gram Language Models

### Model Setup and Unseen-Context Convention

We implemented sparse unigram ($n=1$), bigram ($n=2$), and trigram ($n=3$) models in `src/probabilistic_lm/count_models.py` (`NGramModel`) for both tokenizers using three estimators:

$$P(w \mid c) = \frac{\text{count}(c, w) + \text{pseudocount}}{\text{total}(c) + V \cdot \text{pseudocount}}$$

Here $V$ is the number of predictable target tokens (`<EOS>`, `<UNK>`, and all training source tokens; `<BOS>` only appears in contexts, so $V = 67$ for characters and $V = 12,896$ for words). The three estimators differ only in their pseudocount:
- **MLE:** $\text{pseudocount} = 0$.
- **MAP** (posterior mode under a symmetric $\text{Dirichlet}(\alpha, \dots, \alpha)$ prior, $\alpha \ge 1$): $\text{pseudocount} = \alpha - 1$.
- **Bayesian Predictive** (posterior mean under $\text{Dirichlet}(\alpha, \dots, \alpha)$, $\alpha > 0$): $\text{pseudocount} = \alpha$.

**Unseen-context rule:** When a context $c$ was never seen in training ($\text{total}(c) = 0$), MAP ($\alpha > 1$) and Bayesian Predictive return the symmetric Dirichlet prior mean, which is uniform $1/V$. For MLE, $0/0$ is undefined, so our model uses classic **suffix backoff**: an unseen trigram context $(w_{t-2}, w_{t-1})$ backs off to bigram $(w_{t-1},)$ and then to unigram $()$.

---

### 18-Combination Comparison on Validation

To compare all 18 combinations (2 tokenizers × 3 orders × 3 estimators) on the same footing, we evaluated every model on the 722 validation passages using the same Dirichlet prior $\alpha = 2.0$ for both MAP (pseudocount $= 1$) and Bayesian Predictive (pseudocount $= 2$).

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
- **Empirical result:** On the character tokenizer, NLL drops cleanly from `3.33` (unigram) to `2.49` (bigram) to `2.04`–`2.07` (trigram). On the word tokenizer at $\alpha = 2.0$, the opposite happens: validation perplexity jumps from `100.36` (unigram) to `338.20` (bigram) to `1,167.37` (trigram). Meanwhile, MLE hits zero probability on every model except character unigram, reaching `18.40%` zero predictions on word trigrams.
- **Why they differ:** The total prior mass added to each context is $V \cdot \alpha$. For characters ($V=67$), $V \cdot 2 = 134$ is small next to typical character-context counts. For words ($V=12,896$), $V \cdot 2 = 25,792$ overwhelms most bigram and trigram contexts (which only appeared a handful of times), flattening their predictions almost to uniform. On top of that, `9.39%` of word trigram contexts in validation never appeared in training, so MAP and Bayesian fall back to uniform $1/12,896$ (`NLL = 9.46` nats) on those steps.
- **NLP takeaway:** More context only helps if you have enough data per context and a prior scaled to the vocabulary size. Naive add-1 or add-2 smoothing works fine for small character alphabets but breaks down on large word vocabularies.

---

### Effect of Prior Strength $\alpha$, Data Size, and Rare Tokens

Sweeping $\alpha \in [10^{-3}, 10]$ for the Bayesian models confirms the vocabulary-scaling effect:

![Validation NLL across Dirichlet prior strengths](results/section2/prior_sensitivity.png)

| Model | Best $\alpha$ on validation | Best Val NLL | Best Val Perplexity |
| --- | ---: | ---: | ---: |
| Character 1-gram | 0.001 | 3.3341 | 28.05 |
| Character 2-gram | 0.500 | 2.4861 | 12.01 |
| Character 3-gram | 0.100 | 2.0272 | 7.59 |
| Word 1-gram | 2.000 | 4.6088 | 100.36 |
| Word 2-gram | 0.001 | 4.1688 | 64.63 |
| Word 3-gram | 0.001 | 4.5877 | 98.27 |

Once $\alpha$ is lowered to `0.001` (so $V \alpha \approx 12.9$ instead of `25,792`), word bigram perplexity drops from `338.20` down to `64.63`, clearly beating the word unigram (`100.36`). Word trigram drops from `1,167.37` to `98.27`, though it still trails word bigram because `9.39%` of validation trigram contexts are unseen and fall back to uniform $1/V$ rather than backing off to a bigram or unigram distribution.

Growing the training set from `1%` (57 passages) to `100%` (5,777 passages) steadily reduces both validation NLL and unseen-context rates across all models:

![Validation NLL and unseen-context rate vs. training set size](results/section2/data_size_effect.png)

At `1%` training data, character trigram (`NLL = 2.98`) actually loses to character bigram (`2.74`) because `7.57%` of trigram contexts are unseen; by `5%` data the curves cross and trigram stays ahead. Word trigram unseen contexts drop from `39.3%` at `1%` data to `9.4%` at `100%` data, but sparsity is still far from gone.

Bucketing word bigram validation targets by their training frequency shows directly how Dirichlet smoothing redistributes mass:

![Word bigram mean assigned probability by frequency bucket](results/section2/rare_tokens.png)

| Frequency bucket | Validation targets | MLE mean prob (zero rate) | MAP ($\alpha=2$) mean prob | Bayesian ($\alpha=2$) mean prob |
| --- | ---: | ---: | ---: | ---: |
| Unseen (`0 / UNK`) | 1,519 | `0.000000` (100.0%) | `0.000023` | `0.000031` |
| Rare (`1-5`) | 1,514 | `0.000038` (5.7%) | `0.000031` | `0.000034` |
| Medium (`6-50`) | 3,328 | `0.000358` (2.5%) | `0.000216` | `0.000185` |
| Frequent (`>50`) | 37,585 | `0.421670` (2.4%) | `0.060398` | `0.037395` |

- **Hypothesis:** Larger training data should reduce unseen contexts and NLL, smaller $\alpha$ should help large-vocabulary n-grams, and Dirichlet priors should transfer probability mass from frequent tokens to unseen and rare tokens.
- **Theoretical expectation:** As $N \to \infty$, unseen contexts shrink and the prior term $V\alpha$ becomes negligible relative to $\text{total}(c)$, so MLE, MAP, and Bayesian estimates all converge to the true distribution. At finite $N$, a symmetric Dirichlet prior pulls every row toward $1/V$ with weight proportional to $V\alpha$.
- **Empirical result:** All three effects match the expectation. For word bigrams at $\alpha = 2$, preventing zero probabilities on the `1,519` `<UNK>` tokens costs frequent tokens heavily: their mean probability drops from `0.422` under MLE to `0.060` (MAP) and `0.037` (Bayesian).
- **Why they differ from asymptotic theory:** At ~379k word tokens across 12,896 types, most contexts are nowhere near the large-$N$ regime. A single flat symmetric prior $\alpha$ cannot simultaneously give enough mass to `<UNK>` and avoid over-smoothing frequent words.
- **NLP takeaway:** Real statistical language models replace symmetric Dirichlet smoothing with hierarchical backoff or interpolation (like Kneser-Ney or the Section 7 weighted ensemble) so unseen higher-order contexts fall back to lower-order n-gram estimates instead of flat uniform $1/V$.

---

### Frozen vs. Adaptive Multi-Token Bayesian Prediction

For a multi-token sequence $(y_1, \dots, y_T)$, multiplying **frozen** probabilities evaluates every step with fixed training counts $n_{c, w}$. **Adaptive** Bayesian prediction updates the posterior counts in the active context after each observed token, computing the exact Dirichlet-Multinomial joint probability:

$$P_{\text{adaptive}}(y_1, \dots, y_T \mid \mathcal{D}_{\text{train}}) = \prod_{t=1}^{T} \frac{n_{c_t, y_t} + \Delta_{c_t, y_t} + \alpha}{N_{c_t} + \Delta_{c_t} + V\alpha}$$

where $\Delta_{c, w}$ counts earlier occurrences of $(c, w)$ within the same sequence.

**Controlled short-sequence checks** (character models, $\alpha = 1.0$, no `<EOS>`):

| Sequence and model | Frozen $\log P$ | Adaptive $\log P$ | $\Delta \log P$ (adaptive − frozen) |
| --- | ---: | ---: | ---: |
| Char unigram, repetitive `"zzzzzzzz"` | −64.2156 | −64.1246 | **+0.0910** |
| Char unigram, diverse `"abcdefgh"` | −29.6553 | −29.6553 | **−0.00003** |
| Char bigram, repetitive `"abababab"` | −34.7165 | −34.7003 | **+0.0162** |
| Char bigram, diverse `"abcdefgh"` | −50.0476 | −50.0476 | **0.0000** |

**Validation passages** (722 passages, $\alpha = 1.0$):

| Tokenizer | Order | Mean $\Delta \log P$ / passage | Mean $\Delta$ NLL / token | Passages where adaptive > frozen |
| --- | ---: | ---: | ---: | ---: |
| Character | 1 | +0.0009 | −0.000006 | 41.7% |
| Character | 2 | +0.0423 | −0.000290 | 43.4% |
| Character | 3 | +0.1348 | −0.000922 | 45.7% |
| Word | 1 | +1.9678 | −0.032329 | 56.9% |
| Word | 2 | +2.1040 | −0.034566 | 51.7% |
| Word | 3 | +1.0220 | −0.016791 | 47.9% |

![Distribution of adaptive minus frozen log-probability across validation passages](results/section2/frozen_vs_adaptive.png)

- **Hypothesis:** Updating posterior counts within a passage should boost sequence probability whenever tokens or contexts repeat, and leave probability unchanged when no context repeats.
- **Theoretical expectation:** In a Dirichlet-Multinomial predictive distribution (a Pólya urn), observing $y_t$ in context $c_t$ raises the numerator for $y_t$ more than the denominator for future visits to $c_t$, so repeated $(c, w)$ pairs get higher probability under adaptive scoring, while novel tokens in a repeated context get slightly lower probability. If every context appears only once, frozen and adaptive are identical.
- **Empirical result:** On the controlled examples, `"zzzzzzzz"` and `"abababab"` gain probability under adaptive updates, diverse `"abcdefgh"` loses a tiny amount under unigram and has exact zero difference under bigram (no repeated context). Across real validation passages, adaptive scoring improves mean log-probability for every model, with a much bigger average gain on word models (`+2.10` nats/passage on word bigram) than character models (`+0.04` nats/passage on char bigram).
- **Why they differ across models and passages:** Two mechanisms explain the right-skewed histogram and the gap between word and character models. First, natural text is bursty: a Shakespeare speech reuses the same rare words, character names, and phrases several times in one passage, so once adaptive Bayes sees a rare word or `<UNK>` once, its second occurrence gets a much higher probability. Second, character contexts already have huge training counts, so adding `+1` barely moves the ratio, whereas sparse word contexts shift noticeably after a single observation. On short passages without repeated rare words, the growing denominator slightly lowers adaptive log-probability, which is why the median is near zero even when the mean gain is clearly positive.
- **NLP takeaway:** Posterior updating acts as a simple online cache model: it adapts immediately to the local topic and vocabulary of the current document, foreshadowing why cache language models and in-context learning work so well on real text.

---

### Reproducing Section 2

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec02_ngrams.py
```

Raw tables and figures are saved under `results/section2/`.
