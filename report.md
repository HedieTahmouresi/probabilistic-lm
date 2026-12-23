# Probabilistic Language Model from Scratch: Report

## 1. Tokenization and Statistical Analysis

### Data Split and Tokenization

I split Tiny Shakespeare (`data/raw/tiny-shakespeare.txt`, `karpathy/char-rnn` commit `370cbcd`) into passages on blank lines (`\n\n`), keeping each trailing blank line attached to its passage so joining the passages recovers the raw file byte for byte. Download commands and SHA-256 checksums for Tiny Shakespeare and the Section 7 Project Gutenberg book are in `README.md`. Before building any vocabulary, I split the 7,222 passages sequentially into 80% train, 10% validation, and 10% test:

| Split | Passages | Characters | Share of corpus |
| --- | ---: | ---: | ---: |
| Train | 5,777 | 928,183 | 83.2% |
| Validation | 722 | 104,802 | 9.4% |
| Test | 723 | 82,409 | 7.4% |

All Section 1 vocabularies and corpus statistics are computed strictly on the unpadded training split, with no `<BOS>` or `<EOS>` tokens added.

Both tokenizers live in `src/probabilistic_lm/tokenization.py` and are lossless on raw text (joining their output tokens reproduces the original string):
- Character tokenizer (`tokenize_chars`): splits text with `list(text)`.
- Word tokenizer (`tokenize_words`): matches `[A-Za-z]+(?:['’][A-Za-z]+)*|\d+|\s+|.` so contractions (`know't`, `we'll`), numbers, whitespace runs, and punctuation stay intact.

Each vocabulary reserves `0 = <BOS>`, `1 = <EOS>`, and `2 = <UNK>`, placing training tokens from ID `3` onward in descending frequency order. Starting in Section 2, `add_boundaries(token_ids, order)` prepends `(order - 1)` `<BOS>` tokens and appends one `<EOS>`. Once a sequence emits `<UNK>`, decoding no longer recovers the exact input string, which becomes important for Bits per Byte in Section 5.

### Marginal Statistics and Passage Lengths

| Tokenizer | Training tokens | Vocabulary size (source types) | Mean length (tokens) | Length variance (tokens²) | Token entropy $H(X)$ (bits) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character | 928,183 | 65 | 160.67 | 48,997.76 | 4.7744 |
| Word | 378,977 | 12,894 | 65.60 | 8,128.38 | 6.5319 |

Space (`" "`) is the most common token in both views: 141,628 occurrences (15.26%) at the character level and 141,597 occurrences (37.36%) as a standalone token at the word level. Passage lengths vary widely because the plays alternate between brief one-line replies and long speeches.

![Training passage length ECDF](results/section1/passage_lengths.png)

### Within-Passage Dependence Across Lags

Before running the lag experiment, I expected nearby tokens to carry much more mutual information than distant ones. Under a short-memory process, $I(X_t; X_{t+k})$ should decay steadily toward 0 as $k$ grows while $H(Y \mid X)$ approaches the right-marginal entropy $H(Y_{\text{lag } k})$. To check this on the training split, I collected all within-passage pairs $(x_i, x_{i+k})$ for $k \in \{1, 2, 3, 4, 5, 6, 8, 10\}$ and computed $H(Y \mid X)$, mutual information $I(X; Y) = H(Y_{\text{lag } k}) - H(Y \mid X)$, and indicator covariance $\text{Cov}(\mathbf{1}[X=x], \mathbf{1}[Y=y]) = P(x, y) - P(x)P(y)$ for each tokenizer's top two tokens: `(" ", "e")` for characters and `(" ", "\n")` for words.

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

At character lag 1, $P(\text{" "}, \text{"e"}) = 0.002059$ and $P(\text{"e"} \mid \text{" "}) = 0.013408$, well below the 8.54% marginal share of `"e"`, giving a negative covariance (-0.011130) because English words rarely begin with `"e"`. At word lag 1, `" "` and `"\n"` cannot appear side by side because `\s+` merges consecutive whitespace into a single token, so $P(\text{" "}, \text{"\n"}) = 0$ and the covariance is -0.021588.

![Mutual information and conditional entropy across lags](results/section1/lag_mi.png)

Characters follow the short-memory prediction cleanly: MI drops from 1.2266 bits at lag 1 down to 0.0412 bits at lag 10. One subtle boundary effect shows up in the sum: $H(Y \mid X) + I(X; Y)$ equals $H(Y_{\text{lag } k})$ rather than the full-corpus $H(X)$. At character lag 10, $4.5491 + 0.0412 = 4.5903$ bits, which sits 0.1841 bits below $H(X) = 4.7744$ because shifting right by $k$ drops the first $k$ characters of every passage (often uppercase speaker labels like `FIRST CITIZEN:`) along with passages shorter than $k + 1$.

The word-level curve breaks the smooth-decay picture completely. Instead of falling monotonically, MI spikes at every even lag (2.7791 at lag 2, 1.8983 at lag 4, 1.4914 at lag 6) and still sits at 1.1693 bits at lag 10. Two separate effects cause this. First, keeping whitespace as its own token makes sequences alternate `word -> " " -> word -> " " -> word`, so even lags pair words with words whereas odd lags mostly pair words with spaces or punctuation. Second, estimating plug-in MI on a sparse $12{,}894 \times 12{,}894$ contingency table from only ~322k–373k pairs introduces substantial upward finite-sample bias. For language modeling, this shows how directly tokenization dictates context width: when spaces occupy their own token slot, a word bigram spends half its transitions conditioning only on `" "`, so a model needs at least trigram context to condition one word directly on the previous word.

### Zipf's Law

Ranking the 12,876 letter-based training words by frequency and fitting OLS to $\log_{10}(\text{frequency})$ against $\log_{10}(\text{rank})$ over ranks 10–1,000 yields a slope of -1.0380 and $R^2 = 0.9945$.

![Zipf's law log-log rank-frequency plot](results/section1/zipf.png)

That result lines up closely with what I expected from Zipf's inverse power law ($f(r) \propto r^{-s}$ with $s \approx 1$, giving a slope near -1 on log-log axes). Still, the plot bends away from the straight line at both ends: ranks 1–25 dip slightly below the fitted line, and the tail flattens into discrete horizontal steps at counts 1, 2, and 3. Unweighted OLS across integer ranks 10–1,000 gives roughly 10× more points to ranks 100–1,000 than to ranks 10–99, so the middle dominates the fit, while speaker names and function words flatten the head and a ~379k-token corpus naturally hits integer-count plateaus in the tail. Because so much of a real vocabulary lives in that heavy low-count tail, any word-level language model has to handle rare and unseen words explicitly through smoothing, priors, vocabulary caps, or subword/character representations.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec01_tokenization.py` (outputs in `results/section1/`).

---

## 2. Statistical N-Gram Language Models

### Model Setup and Unseen-Context Rule

In `src/probabilistic_lm/count_models.py` (`NGramModel`), I implemented sparse unigram, bigram, and trigram models for both tokenizers using one common formula:

$$P(w \mid c) = \frac{\text{count}(c, w) + \text{pseudocount}}{\text{total}(c) + V \cdot \text{pseudocount}}$$

Here $V$ is the number of predictable targets (`<EOS>`, `<UNK>`, and all source tokens; `<BOS>` is context-only with $P(\text{<BOS>}) = 0$, giving $V = 67$ for characters and $V = 12,896$ for words). The three estimators set $\text{pseudocount} = 0$ for MLE, $\alpha - 1$ for MAP (Dirichlet mode, $\alpha \ge 1$), and $\alpha$ for Bayesian Predictive (Dirichlet mean, $\alpha > 0$).

When a context $c$ never appeared in training ($\text{total}(c) = 0$), Bayesian Predictive and MAP ($\alpha > 1$) fall back to the symmetric Dirichlet prior $1/V$ (with the same $1/V$ tie-break for MAP at $\alpha = 1$). Because $0/0$ is undefined for MLE, `NGramModel` uses suffix backoff for MLE: unseen trigrams back off to bigrams and then to unigrams.

### 18-Combination Comparison on Validation

I evaluated all 18 combinations (2 tokenizers × 3 orders × 3 estimators) on the 722 validation passages with a shared prior $\alpha = 2.0$ so MAP (pseudocount 1) and Bayesian (pseudocount 2) differ cleanly:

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

The biggest surprise in this table is how badly word bigrams and trigrams perform at $\alpha = 2.0$. Going in, I expected higher n-gram orders to lower NLL (since conditioning on more history can only reduce true entropy, $H(X_t \mid X_{t-1}, X_{t-2}) \le H(X_t \mid X_{t-1}) \le H(X_t)$) and MAP/Bayesian smoothing to cure MLE's infinite loss on unseen transitions. Characters behave exactly that way: NLL falls from 3.33 to 2.49 to 2.04–2.07 while MLE hits $\infty$ on bigrams and trigrams. On words, however, Bayesian perplexity goes sharply in reverse, rising from 100.36 (unigram) to 338.20 (bigram) to 1,167.37 (trigram), while MLE gets 18.40% zero probabilities on trigrams.

The denominator term $V \cdot \alpha$ explains the reversal. For characters, $67 \times 2 = 134$ is tiny next to observed counts. For words, $12,896 \times 2 = 25,792$ overwhelms small bigram and trigram counts and pulls almost every distribution back toward uniform. On top of that, 9.39% of validation word trigram contexts never appear in training and receive flat uniform probability $1/12,896$ (NLL $= 9.46$). Add-1 or add-2 smoothing is fine for small alphabets, but on large vocabularies it severely over-smooths unless $\alpha$ scales down with $V$.

### Prior Strength $\alpha$, Data Size, and Rare Tokens

As training size $N \to \infty$, unseen contexts should vanish and $V\alpha$ should become negligible next to real counts, making MLE, MAP, and Bayesian estimates converge. With finite data, I expected a much smaller $\alpha$ to rescue the word models, larger training fractions to shrink both NLL and unseen contexts, and smoothing to shift mass from frequent words toward rare and unseen ones.

Sweeping $\alpha \in [10^{-5}, 10]$ for the Bayesian models reveals the U-shaped trade-off directly:

![Validation NLL across Dirichlet prior strengths](results/section2/prior_sensitivity.png)

| Model | Best $\alpha$ on validation | Best Val NLL | Best Val Perplexity |
| --- | ---: | ---: | ---: |
| Character 1-gram | 0.00001 | 3.3341 | 28.05 |
| Character 2-gram | 0.5 | 2.4861 | 12.01 |
| Character 3-gram | 0.1 | 2.0272 | 7.59 |
| Word 1-gram | 2.0 | 4.6088 | 100.36 |
| Word 2-gram | 0.001 | 4.1688 | 64.63 |
| Word 3-gram | 0.001 | 4.5877 | 98.27 |

Dropping $\alpha$ to 0.001 ($V\alpha \approx 12.9$) cuts word bigram perplexity from 338.20 down to 64.63 (comfortably beating the unigram's 100.36) and drops word trigram from 1,167.37 to 98.27. Pushing $\alpha$ even lower to $10^{-5}$ makes both worse again (word 2-gram climbs to 4.3191 and 3-gram to 5.1275) because unseen next words inside seen contexts get punished with tiny probabilities. Even at $\alpha = 0.001$, word trigram still trails word bigram because its 9.39% unseen contexts fall all the way back to uniform $1/V$ instead of backing off to a bigram. Character unigram sees zero unseen targets in validation, so its curve stays flat at 3.3341 and approaches MLE as $\alpha \to 0$.

Growing the training set from 1% (57 passages) to 100% (5,777 passages) at `DATA_SIZE_ALPHA = 1.0`, while holding the 100%-train vocabulary fixed so NLL values remain on the same target space $V$, steadily reduces both validation NLL and unseen-context rates:

![Validation NLL and unseen-context rate vs. training set size](results/section2/data_size_effect.png)

At 1% data, character trigram (NLL 2.98, 7.57% unseen) actually loses to character bigram (2.75), then overtakes it once the training set reaches 5% (2.55 vs. 2.62). Word trigram unseen contexts drop from 39.3% at 1% data to 9.4% at 100% data.

Bucketing word bigram validation targets by training frequency at $\alpha = 2.0$ shows where probability mass moves:

![Word bigram mean assigned probability by frequency bucket](results/section2/rare_tokens.png)

| Frequency bucket | Validation targets | MLE mean prob (zero rate) | MAP ($\alpha=2$) mean prob | Bayesian ($\alpha=2$) mean prob |
| --- | ---: | ---: | ---: | ---: |
| Unseen (`0 / UNK`) | 1,519 | 0.000000 (100.0%) | 0.000023 | 0.000031 |
| Rare (1–5) | 1,514 | 0.000038 (5.7%) | 0.000031 | 0.000034 |
| Medium (6–50) | 3,328 | 0.000358 (2.5%) | 0.000216 | 0.000185 |
| Frequent (>50) | 37,585 | 0.421670 (2.4%) | 0.060398 | 0.037395 |

One detail surprised me in the rare-token breakdown: at $\alpha = 2.0$, smoothing lifts the 1,519 unseen `<UNK>` targets off zero and wipes out the 5.7% zero rate in the rare (1–5) bucket, yet the *mean* probability assigned to rare words actually dips slightly (0.000038 under MLE vs. 0.000031 MAP and 0.000034 Bayesian). That happens because $V\alpha = 25,792$ shrinks observed counts in small contexts harder than $+1$ or $+2$ lifts them, while frequent tokens lose almost an order of magnitude (0.422 down to 0.060 and 0.037). Since ~379k tokens spread across 12,896 word types is nowhere near the asymptotic regime, practical statistical LMs rely on hierarchical backoff or interpolation (as in Section 7's ensemble) rather than a single flat symmetric Dirichlet prior.

### Frozen vs. Adaptive Multi-Token Bayesian Prediction

Multiplying frozen predictive probabilities holds training counts $n_{c, w}$ fixed across a passage. Adaptive Bayesian prediction increments temporary counts $\Delta_{c, w}$ in the active context after each observed token, yielding the exact ordered Dirichlet-Multinomial joint probability:

$$P_{\text{adaptive}}(y_1, \dots, y_T \mid \mathcal{D}_{\text{train}}) = \prod_{t=1}^{T} \frac{n_{c_t, y_t} + \Delta_{c_t, y_t} + \alpha}{N_{c_t} + \Delta_{c_t} + V\alpha}$$

In effect, each context behaves like a Pólya urn: observing $(c, y)$ once raises $y$'s future probability in context $c$, while incrementing $c$'s denominator by 1 slightly lowers the probability of every *other* token in context $c$. Before running the experiment, I expected adaptive scoring to help whenever a sequence repeats tokens in the same context and leave non-repeating contexts unchanged.

Controlled character checks ($\alpha = 1.0$, no `<EOS>`):

| Sequence and model | Frozen $\log P$ | Adaptive $\log P$ | $\Delta \log P$ (adaptive − frozen) |
| --- | ---: | ---: | ---: |
| Char unigram, repetitive `"zzzzzzzz"` | -64.2156 | -64.1246 | +0.0910 |
| Char unigram, diverse `"abcdefgh"` | -29.6553 | -29.6553 | -0.00003 |
| Char bigram, repetitive `"abababab"` | -34.7165 | -34.7003 | +0.0162 |
| Char bigram, diverse `"abcdefgh"` | -50.0476 | -50.0476 | 0.0000 |

All 722 validation passages ($\alpha = 1.0$):

| Tokenizer | Order | Mean $\Delta \log P$ / passage | Mean $\Delta$ NLL / token | Passages where adaptive > frozen |
| --- | ---: | ---: | ---: | ---: |
| Character | 1 | +0.0009 | -0.000006 | 41.7% |
| Character | 2 | +0.0423 | -0.000290 | 43.4% |
| Character | 3 | +0.1348 | -0.000922 | 45.7% |
| Word | 1 | +1.9678 | -0.032329 | 56.9% |
| Word | 2 | +2.1040 | -0.034566 | 51.7% |
| Word | 3 | +1.0220 | -0.016791 | 47.9% |

![Distribution of adaptive minus frozen log-probability across validation passages](results/section2/frozen_vs_adaptive.png)

The controlled strings match the Pólya urn math directly: `"zzzzzzzz"` and `"abababab"` gain probability, bigram `"abcdefgh"` never revisits a context so $\Delta \log P = 0$, and unigram `"abcdefgh"` drops by `-0.00003` because all 8 distinct letters share the single empty context whose denominator grows by 1 each step. Across validation passages, adaptive scoring improves mean log-probability for all six models, with much larger gains on words (+2.10 nats/passage for word bigram) than on characters (+0.04 nats/passage).

Plotted with a log-scale y-axis so rare large gains stay visible alongside the spike near zero, the histogram is clearly two-sided. Real dialogue is bursty: a speech often repeats the same rare words, character names, or `<UNK>` tokens several times, and sparse word contexts shift much faster from a single `+1` count than high-count character contexts do, creating the long positive tail. Conversely, on short passages without repeated pairs in the same context, growing denominators push adaptive log-probability slightly below frozen, explaining why fewer than half of character passages and word trigrams have $\Delta \log P > 0$. This local count-update mechanism is the core principle behind cache language models and document-level domain adaptation.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec02_ngrams.py` (outputs in `results/section2/`).

---

## 3. Trainable Softmax Bigram Model

### Model Setup, Vocabulary Cap, and Loss

In `src/probabilistic_lm/softmax_bigram.py` (`SoftmaxBigramModel`), I parameterized a bigram model with a $V \times V$ logit matrix $W$, where row $i$ holds the unnormalized next-token scores following context $i$. Unlike `NGramModel` in Section 2 (which excludes `<BOS>` from targets and fixes $P(\text{<BOS>}) = 0$), `SoftmaxBigramModel` keeps all $V$ IDs in both rows and columns so finite-logit label smoothing and the full $V^2 \times V^2$ Hessian match standard neural LM layouts. Because `<BOS>` never appears as a target, gradient descent pushes column 0 negative, leaving only tiny positive mass on `<BOS>` at finite steps, and decoding masks `<BOS>` to $-\infty$ during generation.

For characters I kept the full vocabulary ($V = 68$, 0.00% `<UNK>`, 933,960 train pairs, 105,524 val pairs). For words, a dense $12{,}897 \times 12{,}897$ float64 table would require 1.3 GB before storing gradients, so I capped the vocabulary to the top 1,000 training words ($V = 1{,}003$, 7.7 MB, 384,754 train pairs, 43,946 val pairs) and mapped everything else to `<UNK>`. That gives 9.52% train and 11.01% val token `<UNK>` rates (9.37% and 10.83% of bigram targets including `<EOS>`). Because collapsing rare words into one `<UNK>` class makes next-token prediction easier, this capped word NLL is not directly comparable to Section 2's full-vocabulary word models.

With temperature $T > 0$, numerically stable Softmax subtracts the row maximum $m = \max_k(z_k / T)$ before exponentiating:

$$\text{softmax}\!\left(\frac{z}{T}\right)_j = \frac{\exp(z_j / T - m)}{\sum_{k=1}^{V} \exp(z_k / T - m)}$$

For $N$ pairs $\{(x_n, y_n)\}_{n=1}^N$ and label smoothing $\varepsilon \in [0, 1)$, let $q_n(j) = (1 - \varepsilon)\mathbf{1}[j = y_n] + \frac{\varepsilon}{V}$. The cross-entropy loss and analytical gradient are:

$$\mathcal{L}_\varepsilon(W) = -\frac{1}{N}\sum_{n=1}^{N}\sum_{j=1}^{V} q_n(j)\log P_W(j \mid x_n), \qquad \frac{\partial \mathcal{L}_\varepsilon}{\partial W_{i,j}} = \frac{1}{N}\sum_{n:\,x_n = i}\big(P_W(j \mid i) - q_n(j)\big)$$

Since a bigram only conditions on one previous token, summing over pairs is algebraically identical to aggregating training counts once into $C \in \mathbb{R}^{V \times V}$ (with row sums $c_i = \sum_j C_{i,j}$):

$$\frac{\partial \mathcal{L}_\varepsilon}{\partial W_{i,j}} = \frac{c_i P_W(j \mid i) - \tilde{C}_{i,j}}{N}, \qquad \tilde{C}_{i,j} = (1 - \varepsilon)C_{i,j} + \frac{\varepsilon}{V}c_i$$

`loss_and_grad(x, y)` computes the pair-level gradient directly, `fit_sgd` updates active mini-batch rows in place via `np.add.at`, and `fit_gd` uses `loss_and_grad_from_counts(C)` (unit tests check that both paths agree to $10^{-12}$). Setting the gradient to zero shows that at $\varepsilon = 0$, $P_W(j \mid i) = C_{i,j} / c_i = \hat{P}_{\text{MLE}}(j \mid i)$ on every seen context.

### Gradient Checking and Hessian Inspection

Comparing the analytical gradient against central finite differences ($h = 10^{-5}$):

| Check | Entries checked | Max abs error | Max rel error |
| --- | ---: | ---: | ---: |
| Toy model ($V = 5$, pair-level) | 25 (all) | 2.19e-11 | 3.40e-9 |
| Character model ($V = 68$, count matrix) | 12 (random) | 4.25e-11 | 6.60e-4 |

The 6.60e-4 relative error on one character entry comes from dividing ~4.25e-11 finite-difference rounding noise by a very small gradient on a rare coordinate; absolute error stays at $4.25 \times 10^{-11}$.

Because context rows do not couple in the loss, the full $V^2 \times V^2$ Hessian is block-diagonal with one $V \times V$ block per row:

$$H^{(i)} = \frac{\partial^2 \mathcal{L}}{\partial W_{i,:}^2} = \frac{c_i}{N}\big(\operatorname{diag}(p_i) - p_i p_i^\top\big)$$

Before computing eigenvalues, I expected every block to be positive semidefinite (making $\mathcal{L}$ convex), to have one zero eigenvalue from Softmax shift-invariance ($H^{(i)}\mathbf{1} = 0$), and to scale in curvature with the row frequency $c_i / N$. Since $\lambda_{\max}(\operatorname{diag}(p) - pp^\top) \le \frac{1}{2}$ (reached at a 50/50 split between two tokens), each block obeys $\lambda_{\max}(H^{(i)}) \le \frac{c_i}{2N}$. That gives a global GD stability cap $\eta < 2/\lambda_{\max} = \frac{4N}{\max_i c_i}$ of 26.38 for characters ($\max c_i/N = 0.1516$) and 10.87 for capped words ($\max c_i/N = 0.3680$).

On a random $V = 5$ toy model (25 × 25 Hessian), $\lambda_{\min} = -8.67 \times 10^{-18}$ (zero up to floating-point rounding), $\lambda_{\max} = 0.0641$, and 5 eigenvalues are zero (one per row). Inspecting three character rows after 1,000 GD steps shows how extreme the curvature spread becomes on real text:

| Context group | Token | Count $c_i$ | Weight $c_i / N$ | $\lambda_{\max}$ (trained) | Worst-case bound $\frac{c_i}{2N}$ | Safe row LR $< \frac{4N}{c_i}$ | Non-zero condition ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequent | `' '` | 141,628 | 0.1516 | 1.97e-2 | 7.58e-2 | 26.38 | 594.1 |
| Medium | `'O'` | 4,141 | 0.0044 | 6.22e-4 | 2.22e-3 | 902.16 | 43.7 |
| Rare | `'$'` | 1 | 1.07e-6 | 1.61e-8 | 5.35e-7 | 3,735,840 | 1.02 |

![Character row-Hessian spectra by context frequency](results/section3/hessian_spectrum.png)

$\lambda_{\max}$ spans six orders of magnitude, from 1.97e-2 for `' '` down to 1.61e-8 for `'$'`. Even on `' '`, actual curvature stays well below its 50/50 worst-case bound because spaces spread probability across many starting letters (starting at $\frac{c_i}{NV} = 2.23 \times 10^{-3}$ at $W = 0$, rising as probability concentrates, and shrinking back toward 0 if a row becomes nearly deterministic). Because one global learning rate safe for `' '` barely nudges rare tokens like `'$'`, plain full-batch GD crawls on Zipfian vocabularies. That imbalance is a primary reason NLP training relies on mini-batch SGD and per-parameter adaptive optimizers like Adam.

### Full-Batch GD vs. Mini-Batch SGD

Convex optimization theory predicts smooth, monotone descent for full-batch GD whenever $\eta < 2/\lambda_{\max}$, whereas mini-batch SGD trades noisy gradient estimates for $N / B$ parameter updates per pass over the corpus (hovering in a small noise ball around the optimum under a constant learning rate unless $\eta$ decays). I expected mini-batch SGD to make far faster progress per epoch than full-batch GD.

Keeping every step size safely below the Hessian bounds, I compared full-batch GD (`lr = 20.0`, 1,000 steps on char; `lr = 8.0`, 400 steps on word) against mini-batch SGD (`SEED = 42`) at batch sizes 64, 512, and 4,096:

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

Mini-batching wins easily per pass: 5 epochs of $B = 64$ SGD on characters (2.4969 val NLL) beats 1,000 full-batch GD steps (2.5150), and 3 epochs of $B = 64$ SGD on capped words (2.9964) beats 400 GD steps (3.6120) by over 0.61 nats.

One odd pattern jumped out in the word runs: validation NLL is 0.15–0.21 nats *lower* than training NLL in every single optimizer setting (3.6120 vs. 3.8237 for GD, 2.9964 vs. 3.1510 for $B = 64$ SGD). Checking context frequencies clears up why: 83.4% of validation word pairs come from frequent contexts ($\text{count} > 500$) compared with 80.8% in training, mostly because `<UNK>` makes up 10.8% of validation targets vs. 9.4% in training. Because frequent rows converge much faster than rare rows, the validation split happens to land more often on the well-trained rows. Even on a convex problem, taking thousands of cheaper mini-batch steps per epoch outperforms waiting for exact full-corpus gradients.

### Comparison with Empirical MLE and Zero Probabilities

At $\varepsilon = 0$, any pair with $C_{i,j} = 0$ creates a strictly positive gradient $c_i P_W(j \mid i) / N > 0$ that pushes $W_{i,j} \to -\infty$. Exact MLE is therefore only a limit point with infinite logits; after any finite number of gradient steps, $\exp(W_{i,j}) > 0$ guarantees strictly positive probabilities everywhere. I expected finite-step GD to track MLE closely on frequent contexts while avoiding MLE's infinite validation NLL on unseen transitions.

| Tokenizer | MLE train NLL | GD train NLL | Gap | MLE val zero rate | GD val NLL | Mean prob on zero pairs | Min prob on zero pairs | Max $|W_{i,j}|$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 2.4458 | 2.4823 | 0.0365 | 0.14% | 2.5150 | 4.22e-3 | 1.81e-4 | 8.01 |
| Word (cap 1,000) | 2.5391 | 3.8237 | 1.2846 | 0.38% | 3.6120 | 9.70e-4 | 2.45e-5 | 10.53 |

| Tokenizer | Context bucket | Contexts | Weighted TV distance | Weighted KL(MLE $\|$ Softmax) |
| --- | --- | ---: | ---: | ---: |
| Character | Rare (1–1,000) | 12 | 0.5180 | 0.8638 |
| Character | Medium (1,001–10,000) | 33 | 0.1098 | 0.1288 |
| Character | Frequent (>10,000) | 21 | 0.0166 | 0.0173 |
| Word | Rare (1–50) | 514 | 0.9948 | 5.7906 |
| Word | Medium (51–500) | 429 | 0.9894 | 5.0608 |
| Word | Frequent (>500) | 59 | 0.1886 | 0.3513 |

![Weighted KL divergence between empirical MLE and GD-trained Softmax bigram](results/section3/mle_comparison.png)

The bucket breakdown matches the Hessian analysis: frequent character contexts nearly reproduce MLE (TV 0.0166, KL 0.0173), while rare and medium word contexts have barely left uniform initialization (TV $\approx 0.99$). Meanwhile, empirical MLE hits $\infty$ validation NLL from 0.14% zero-count character pairs and 0.38% zero-count word pairs, whereas finite-step GD floors those probabilities at 1.81e-4 (char) and 2.45e-5 (word). Stopping gradient training early acts like implicit smoothing; without early stopping or explicit regularization, unregularized Softmax logits drift toward $-\infty$ and recreate MLE's zero-probability failure.

### Temperature Scaling

Evaluating the GD-trained models across $T \in [0.25, 3.0]$ on validation NLL and mean predictive entropy (in nats):

![Validation NLL and predictive entropy vs. temperature](results/section3/temperature_scaling.png)

| Model | $T = 0.25$ NLL (ent.) | $T = 0.90$ NLL (ent.) | $T = 1.00$ NLL (ent.) | $T = 1.50$ NLL (ent.) | $T = 3.00$ NLL (ent.) | Best $T^*$ on val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 4.7103 (0.738) | 2.5184 (2.397) | **2.5150** (2.570) | 2.6549 (3.248) | 3.1855 (3.975) | **1.0** |
| Word (cap 1,000) | 7.3269 (0.920) | **3.5594** (3.823) | 3.6120 (4.338) | 4.1898 (6.119) | 5.4400 (6.862) | **0.9** |

I assumed smaller $T$ would sharpen rows toward one-hot predictions (entropy $\to 0$), larger $T$ would push them toward uniform ($\log V$: 4.22 nats char, 6.91 nats word), and a converged cross-entropy model would bottom out right at $T^* = 1.0$. Entropy rises monotonically on both models, and the better-converged character model does minimize validation NLL at $T^* = 1.0$ (2.5150). On the 400-step word GD model, however, $T^* = 0.9$ drops validation NLL from 3.6120 to 3.5594 (PPL 37.04 down to 35.14). Because hundreds of word rows are still under-trained and overly flat, slightly sharpening the logits offsets under-confidence without retraining. In practice, post-hoc temperature scaling is a cheap single-parameter fix for global calibration error, and the same knob controls sampling diversity in Section 4.

### Label Smoothing

With $\varepsilon > 0$, the target distribution shifts to $(1 - \varepsilon)\hat{P}_{\text{MLE}} + \frac{\varepsilon}{V} \ge \frac{\varepsilon}{V}$, giving a finite unique optimum (up to row-wise constant shifts) so logits can no longer diverge to $\pm\infty$. I expected label smoothing to cap $\max |W_{i,j}|$ and raise the probability floor, while nudging unsmoothed validation NLL slightly upward if a simple bigram isn't overfitting.

Retraining both models with the same GD budgets across $\varepsilon \in \{0.0, 0.01, 0.05, 0.1, 0.2\}$:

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

Raising $\varepsilon$ from 0 to 0.20 pulls $\max |W_{i,j}|$ down from 8.01 to 5.29 (char) and 10.53 to 8.29 (word) and lifts the minimum seen-row probability roughly 10×, while unsmoothed validation NLL climbs steadily (2.5150 to 2.6259 on char; 3.6120 to 3.7889 on word). Unlike deep neural networks that memorize training examples and turn overconfident, a finite-step bigram has low unseen-pair rates (0.14% char, 0.38% capped word), so spreading probability mass uniformly across all $V$ tokens taxes frequent transitions more than it rescues rare ones. In neural LMs, label smoothing pays off mainly as a regularizer against extreme logit growth and overconfidence.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec03_softmax_bigram.py` (outputs in `results/section3/`).

---

## 4. Text Generation and Decoding

### Decoding Setup

All six decoding strategies live in `src/probabilistic_lm/decoding.py` behind a single `make_logit_fn(model)` wrapper (returning raw `W[ctx]` for `SoftmaxBigramModel`, `log(p)` with `-inf` on zeros for `NGramModel`, or any custom callable). Every method is scored on the exact same untempered, unmasked sequence log-probability:

$$S(w_{1:L}) = \sum_{t=1}^{L} \log P_{\text{model}}(w_t \mid \text{prompt}, w_{<t})$$

Before selection or sampling, `mask_logits` sets disallowed tokens to $-\infty$ (`<BOS>` always banned, `<UNK>` banned by default, and `<EOS>` banned while `step < min_new_tokens`). On the masked logits $z_t$:
- **Greedy:** $\hat{w}_t = \arg\max_w z_{t,w}$ via the shared `pick_greedy_id(scores, rng=None)` helper (deterministic lowest-ID tie-breaking here so `Beam(1)` matches Greedy and the counterexample is reproducible; Section 5 passes an `rng` for uniform random tie-breaking during rollouts).
- **Beam Search (width $B$):** keeps the top-$B$ partial sequences ranked by $S(w_{1:t}) / t^{\gamma}$ ($\gamma = 0$ unnormalized sum, $\gamma = 1$ mean per token).
- **Random / Temperature Sampling:** draws $w_t \sim p_T = \text{softmax}(z_t / T)$ ($T = 1$ for Random).
- **Top-$k$ Sampling:** keeps the top $k$ tokens under $p_T$ and renormalizes.
- **Top-$p$ (Nucleus) Sampling:** keeps the smallest sorted prefix whose cumulative mass reaches $p$ under $p_T$ and renormalizes.

For the equal-length comparison, I fixed `min_new_tokens = max_new_tokens = L` ($L = 160$ chars for char trigram, $L = 50$ tokens for word bigram) starting from `"ROMEO:\n"`.

### Brute-Force Optimality Counterexample

To verify that neither Greedy nor a narrow beam guarantees the globally most likely sequence, `build_counterexample_model()` constructs a 3-token (`a`, `b`, `c`), 2-step Markov model: step 1 has probabilities $[0.40, 0.35, 0.25]$, and step 2 has $[0.35, 0.35, 0.30]$ after `a`, $[0.50, 0.25, 0.25]$ after `b`, and $[0.90, 0.05, 0.05]$ after `c`. Enumerating all $3^2 = 9$ sequences (probabilities sum to 1.0000):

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

This matches my expectation for early pruning: Greedy commits to `a` (0.40) and tops out at `aa` (0.1400), Beam($B = 2$) keeps `a` and `b` but drops `c` before its 0.90 continuation (capping at `ba`, 0.1750), and only Beam($B = 3$) or brute force keeps `c` alive to reach `ca` (0.2250). Exhaustive enumeration matches the theoretical strict ordering $0.1400 < 0.1750 < 0.2250$ with zero discrepancy. Because searching all $V^L$ sequences is intractable for real vocabularies, NLP systems use Beam Search as a practical heuristic that often improves over Greedy without promising global optimality once a winning prefix gets pruned early.

### Six-Strategy Comparison and Probability vs. Perceived Quality

I expected Greedy and Beam Search to achieve artificially low NLL by falling into cheap Markov cycles (`"the "` $\to$ `"the "`), high temperature to scatter into gibberish, and moderate Top-$k$ or Top-$p$ sampling to sit closest to human Shakespeare (which stays in a middle probability band rather than maximizing $\sum \log P$).

I compared all six families on my best validation-tuned Section 2 Bayesian models: character trigram ($\alpha = 0.1$, $L = 160$) and word bigram ($\alpha = 0.001$, $L = 50$), averaging stochastic methods across 20 seeds (42–61). For an approximate human reference, I also scored the first $L$ tokens of real validation passages with length $\ge L$ ($n = 213$ char, $n = 267$ word; real passages start from `<BOS>` and may include `<UNK>`, while generated text continues `"ROMEO:\n"` with `<BOS>`, `<UNK>`, and `<EOS>` masked out).

| Model | Strategy | Mean $\log P$ | Mean NLL / tok | Distinct-1 | Distinct-2 | Distinct-3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Char trigram | Greedy | −161.57 | 1.0098 | 0.031 | 0.031 | 0.032 |
| Char trigram | Beam ($B=2$) | −161.67 | 1.0105 | 0.038 | 0.050 | 0.051 |
| Char trigram | Beam ($B=3$) | −161.67 | 1.0105 | 0.038 | 0.050 | 0.051 |
| Char trigram | Beam ($B=5$) | −160.63 | **1.0040** | 0.044 | 0.044 | 0.044 |
| Char trigram | Temp ($T=0.5$) | −238.73 | 1.4921 | 0.144 | 0.442 | 0.655 |
| Char trigram | Top-$k$ ($k=5$) | −266.03 | 1.6627 | 0.145 | 0.456 | 0.705 |
| Char trigram | Top-$p$ ($p=0.8$) | −272.45 | 1.7028 | 0.162 | 0.555 | 0.816 |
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

Sample continuations from `"ROMEO:\n"` (`SEED = 42`; all 36 settings are saved in `results/section4/samples.json`):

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

In high-temperature and random word-bigram samples, words occasionally glue together (`Whilejudgestain'd`, `Elevendemesnespates...`) because whitespace is a standalone token in the word tokenizer, so sampling from a flattened tail can jump from one word straight to another without emitting `" "`.

![Mean NLL per token vs. Distinct-3 across decoding strategies](results/section4/prob_vs_diversity.png)

![Temperature, Top-k, and Top-p sweeps showing Distinct-3 and Mean NLL](results/section4/parameter_sweeps.png)

The gap between probability and text quality is wide. Greedy and Beam reach roughly half the NLL of real validation passages (1.00–1.01 vs. 2.04 char; 1.71 vs. 4.14 word) while collapsing to Distinct-3 of 0.03–0.06 (`"the the the ..."`). One small quirk appears on characters: `beam_b2` and `beam_b3` actually score slightly worse than Greedy (1.0105 vs. 1.0098) because `"That"` crowds `"The "` off the beam early and pays a slightly higher prefix cost before entering the same `"the "` loop. At the noisy extreme, $T = 1.5$ hits Distinct-3 of 0.983–1.000 with unreadable strings, while Top-$p$ ($p = 0.9$) lands right beside real validation text on both models (NLL 1.8180 / d3 0.877 char; NLL 4.2856 / d3 0.981 word). Open-ended generation therefore leans on Nucleus (Top-$p$) and Top-$k$ sampling to cut off the noisy tail without collapsing onto repetitive modes.

### Unconstrained `<EOS>` and Beam Length Bias

Unnormalized Beam Search ($\gamma = 0$) theoretically favors shorter sequences because every extra token adds a negative $\log P$ term, which `tests/test_decoding.py` verifies on a 5-token toy model where $\gamma = 0$ picks `[EOS]` while $\gamma = 1$ picks `[A, A, A, A]`. I expected to see the same short-sequence bias when freeing `<EOS>` (`min_new_tokens = 0`, `stop_on_eos = True`) from `"ROMEO:\n"` up to the same max lengths (20 seeds for Random):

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

Instead, neither Greedy nor Beam terminates early even once (0% `<EOS>`), while Random stops on 85% of character runs and 45% of word runs. Checking the transition probabilities reveals why: because `split_passages` kept trailing blank lines inside every passage, almost every `<EOS>` in training follows `"\n\n"`. As a result, $P(\text{<EOS>} \mid \text{"\textbackslash n\textbackslash n"}) = 0.9985$ (char) and 0.9978 (word), whereas after `":\n"` or `"the "` it sits near zero (1.42e-5 and 4.31e-6 char; 4.71e-8 and 7.06e-9 word). Greedy and Beam stay trapped in `"the the ..."` and never emit `"\n\n"`, whereas Random occasionally wanders into `"\n\n"` and terminates on the next step. In real decoding pipelines where `<EOS>` has non-trivial probability after normal punctuation, `min_new_tokens` and length normalization remain necessary to keep beams from stopping prematurely.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec04_decoding.py` (outputs in `results/section4/`).

---

## 5. Evaluation Metrics and Context Shift

### Metric Definitions

I implemented the evaluation metrics in `src/probabilistic_lm/evaluation.py` and the Teacher Forcing vs. Autoregressive rollout diagnostics in `src/probabilistic_lm/context_shift.py`. All measurements use the validation split only (722 passages, 104,802 UTF-8 bytes) so the 723-passage test split stays untouched for Sections 7–8. A `make_prob_fn(model)` wrapper converts `NGramModel` (where `<BOS>` has probability 0), `SoftmaxBigramModel` (whose $V \times V$ rows leave a tiny positive mass on `<BOS>`), and custom callables into length-$V$ probability vectors $p_t$.

At each predicted step $(h_t, y_t)$ (with `<BOS>` left-padding and `<EOS>` appended), I compute:
- **NLL (nats):** $-\frac{1}{N}\sum_{t=1}^N \ln p_t(y_t)$, **Cross-Entropy (bits/tok):** $H = \text{NLL}/\ln 2$, and **Perplexity:** $\text{PPL} = e^{\text{NLL}} = 2^H$.
- **Bits per Byte (BPB):** $\frac{\sum_d N_d H_d}{\sum_d B_d}$, where $B_d = \text{len}(\text{raw\_text}_d.\text{encode}(\text{"utf-8"}))$. Both `bits_per_byte` and `evaluate_passages(..., require_bpb=True)` enforce `is_lossless` and raise a `ValueError` whenever any `<UNK>` token appears or round-trip decoding fails.
- **Top-1 and Top-5 accuracy:** expected Top-$k$ credit under uniform random tie-breaking (`top_k_accuracy_step`). If $n_{\text{greater}}$ tokens strictly beat $p_t(y_t)$ and $n_{\text{equal}}$ tie it, the step scores $1$ when $n_{\text{greater}} + n_{\text{equal}} \le k$, $0$ when $n_{\text{greater}} \ge k$, and $(k - n_{\text{greater}}) / n_{\text{equal}}$ otherwise. That prevents an unseen uniform context over $V - 1$ tokens from awarding free hits to low frequency-sorted IDs; instead it receives exact credit $k / (V - 1)$.
- **Multi-class Brier score ($\in [0, 2]$):** $\frac{1}{N}\sum_{t=1}^N \sum_{j=0}^{V-1}(p_t(j) - \mathbf{1}[j = y_t])^2$.

Token-level averages weight each passage by its step count $N_d$, whereas document-level averages weight all $D$ passages equally. Official document-level perplexity is the geometric mean $\exp(\overline{\text{NLL}}_{\text{doc}})$, reported alongside the arithmetic mean and median of per-document $\text{PPL}_d$ to check Jensen's inequality. I evaluated seven training-only models using Section 2's validation-tuned Bayesian priors (`CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}`, `WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}`) plus the Section 3 GD character Softmax bigram (1,000 steps, `lr = 20.0`), so every model's validation NLL and perplexity here match Sections 2 and 3 identically.

### Full-Validation Metrics and Document- vs. Token-Level Averages

| Model | Tok NLL | Doc NLL | Tok CE (bits) | Tok PPL | Doc PPL (geom) | Doc PPL (arith) | Doc PPL (med) | Tok Top-1 | Tok Top-5 | Tok Brier | Doc Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Char unigram | 3.3341 | 3.5227 | 4.8101 | 28.05 | 33.87 | 36.17 | 30.85 | 0.152 | 0.401 | 0.9452 | 0.9551 |
| Char bigram | 2.4861 | 2.4955 | 3.5867 | 12.01 | 12.13 | 12.27 | 11.91 | 0.264 | 0.656 | 0.8525 | 0.8485 |
| Char trigram | 2.0272 | 2.0164 | 2.9246 | 7.59 | 7.51 | 7.98 | 7.36 | 0.390 | 0.764 | 0.7415 | 0.7263 |
| Char softmax bigram | 2.5150 | 2.5299 | 3.6284 | 12.37 | 12.55 | 12.70 | 12.31 | 0.264 | 0.656 | 0.8528 | 0.8488 |
| Word unigram | 4.6088 | 4.6981 | 6.6490 | 100.36 | 109.73 | 117.40 | 102.42 | 0.365 | 0.505 | 0.8596 | 0.8872 |
| Word bigram | 4.1688 | 4.0552 | 6.0142 | 64.63 | 57.69 | 141.56 | 55.79 | 0.419 | 0.552 | 0.6643 | 0.6429 |
| Word trigram | 4.5877 | 4.4905 | 6.6187 | 98.27 | 89.16 | 227.39 | 87.44 | 0.414 | 0.551 | 0.6889 | 0.6776 |

`char_softmax_bigram` reproduces Section 3's validation NLL (2.5150) and nearly matches `char_bigram_bayes` on Top-1 (0.264), Top-5 (0.656), and Brier score (0.8528 vs. 0.8525). Under tie-aware Top-$k$, `word_bigram_bayes` beats `word_trigram_bayes` across every metric because the trigram's 9.39% unseen contexts fall back to uniform $1/12,896$ and earn only $5/12,896$ Top-5 credit.

![Token-level vs. document-level metrics and per-document NLL vs. passage length](results/section5/doc_vs_token_metrics.png)

When passage lengths vary as widely as they do in Shakespeare, token-weighted and document-weighted averages should separate whenever per-document loss correlates with length, and Jensen's inequality guarantees that the arithmetic mean of $\text{PPL}_d$ exceeds $\exp(\overline{\text{NLL}}_{\text{doc}})$ ($\frac{1}{D}\sum \exp(\text{NLL}_d) \ge \exp(\frac{1}{D}\sum \text{NLL}_d)$). I expected both gaps to show up, though I did not expect the length correlation to flip sign across model orders. On unigrams, short passages are harder (`len_nll_corr` = −0.519 char, −0.245 word) because uppercase speaker headers and rare names make up a bigger fraction of short lines, pushing `doc_nll` above `tok_nll` (3.5227 vs. 3.3341 char; 4.6981 vs. 4.6088 word). On conditional word models, the sign flips (`len_nll_corr` = +0.115 on word bigram, `doc_nll` 4.0552 < `tok_nll` 4.1688) because short passages contain a higher share of highly predictable `<EOS>` and whitespace transitions. Jensen's gap is large on sparse word models: word bigram `doc_ppl_arith` (141.56) is 2.45× its geometric mean (57.69, close to the median 55.79), and word trigram jumps 2.55× (89.16 to 227.39) from a handful of short high-loss passages. In NLP evaluation, averaging losses in log-space before exponentiating avoids outlier blowups, and reporting both token-level and document-level scores makes length sensitivity visible.

### Bits per Byte and the Lossless Tokenization Rule

Token perplexity cannot compare a character model against a word model fairly because one character token covers 1 UTF-8 byte while one word token covers ~2.4 bytes. Normalizing total cross-entropy bits by raw UTF-8 bytes ($\text{BPB} = H \cdot N / B$) puts different tokenizers on one compression scale, provided tokenization is strictly lossless. On the full 722-passage validation split (104,802 UTF-8 bytes), character tokenization emits zero `<UNK>` tokens (100% lossless), whereas word tokenization emits 1,519 `<UNK>` tokens across 541 passages (3.51% of the 43,224 non-`<EOS>` word tokens; 43,946 predicted steps including 722 `<EOS>` targets). Because `bits_per_byte` and `evaluate_passages(..., require_bpb=True)` always run `is_lossless`, any attempt to compute word BPB on full validation raises `ValueError: BPB requires lossless tokenization with zero <UNK> tokens`.

| Model | Full val BPB (722 docs, 104,802 B) | Doc BPB (722 docs) | Zero-`<UNK>` subset BPB (181 docs, 13,364 B) | Subset token PPL |
| --- | ---: | ---: | ---: | ---: |
| Char unigram | 4.8433 | 5.1662 | 5.0827 | 32.33 |
| Char bigram | 3.6115 | 3.6562 | 3.5653 | 11.45 |
| Char trigram | **2.9447** | **2.9543** | 2.6104 | **5.96** |
| Char softmax bigram | 3.6534 | 3.7067 | 3.6258 | 11.94 |
| Word unigram | *N/A (lossy: 3.51% `<UNK>`)* | — | 2.8040 | 90.44 |
| Word bigram | *N/A (lossy: 3.51% `<UNK>`)* | — | **2.0476** | 26.83 |
| Word trigram | *N/A (lossy: 3.51% `<UNK>`)* | — | 2.1553 | 31.90 |

To compare character and word BPB when both tokenizers are genuinely lossless on the exact same raw bytes, I ran a secondary check on the 181 validation passages (25.1% of docs, 12.8% of bytes) that have zero word `<UNK>` tokens. Because those passages are much shorter than the full validation set (mean 73.8 B / median 57.0 B vs. 145.2 B / 84.5 B overall) and omit rare words by construction, this subset is selection-biased and is not a full-corpus benchmark.

![Full-validation lossless char BPB vs. secondary zero-UNK subset comparison](results/section5/bpb_comparison.png)

My expectation that token PPL favors character models while lossless BPB flips the picture holds strongly. On full validation, `char_trigram_bayes` achieves 2.9447 BPB, slightly above its 2.9246 char CE even on pure ASCII because `include_eos=True` adds 722 `<EOS>` targets ($2.9246 \times 105{,}524 / 104{,}802 = 2.9447$). On the 181 lossless passages, the ranking reverses completely: `word_bigram_bayes` looks 4.5× worse on token PPL (26.83 vs. 5.96) yet compresses the same bytes far better than `char_trigram_bayes` (2.0476 vs. 2.6104 BPB), and `word_trigram_bayes` (2.1553) beats it as well. Allowing `<UNK>` into BPB would distort that comparison because a word model gets to collapse unseen names and rare words into one shared symbol instead of paying bits to spell them. That is why modern LLMs adopt byte-level BPE with UTF-8 fallback, guaranteeing lossless round-trip encoding so BPB stays comparable across tokenizers.

### Teacher Forcing vs. Autoregressive Rollout and Context Shift

To measure exposure bias, I filtered validation passages with length $\ge m + H$ (540 char passages with $m = 20, H = 30$; 392 word passages with $m = 10, H = 20$) and compared Teacher Forcing (TF) against AR-Greedy, AR-Random ($T = 1.0$), and AR-Top-$p$ ($p = 0.9$) at `SEED = 42`. All true-token metrics (`true_nll`, `true_brier`, `true_top1`, `true_top5`) score the unmasked distribution $P(\cdot \mid h_t)$ against the ground-truth next token so step 1 matches TF identically. During AR rollout, `_pick_ar_token` masks `<BOS>`, `<EOS>`, and `<UNK>` so every rollout finishes the full horizon $H$, and Greedy calls `pick_greedy_id(masked, rng=rng)` to break exact ties uniformly at random rather than favoring low vocabulary IDs.

Once a model feeds its own predictions back as context, any single departure from the reference pushes future contexts off the Teacher Forcing distribution. Going in, I expected two opposite failure modes: Greedy collapsing into a tiny set of repetitive, overconfident contexts (low `self_nll`, large TV/JSD shift vs. TF) and stochastic sampling drifting outward into broader, increasingly unseen contexts.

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

At step $t = 1$, TF and all AR modes match identically since they share the true prompt (for `char_trigram_bayes`: true NLL 1.830, Top-1 0.443). One step later ($t = 2$), `char_trigram_bayes` true NLL jumps from 2.038 (TF) to 4.196 (Greedy), 4.725 (Top-$p$), and 4.825 (Random).

![True-token NLL and Top-1 accuracy across rollout steps](results/section5/tf_vs_ar_horizon.png)

![Context-shift diagnostics across AR modes](results/section5/context_shift.png)

Both predicted failure modes stand out sharply in the table and plots:
- **Greedy collapse:** Self-NLL drops roughly in half across every model (1.993 to 1.028 on char trigram; 4.037 to 1.757 on word bigram; 4.319 to 2.070 on word trigram), unique visited contexts shrink sharply (635 to 234, 997 to 155, 2,403 to 887), TV vs. TF climbs to 0.55–0.83, and word-bigram true-token NLL reaches 12.02 by step 20.
- **Sampling drift:** On dense single-character contexts (`char_softmax_bigram`), Top-$p$ stays close to the TF context distribution (TV 0.065, JSD 0.012 bits, 0% unseen). On sparse `word_trigram_bayes`, however, sampling leaves the training support almost immediately: Random visits 74.4% unseen contexts overall (99.2% by step 20) and Top-$p$ visits 65.3% (94.9% by step 20), collapsing Top-1 from 0.418 down to 0.078 (Random) and 0.098 (Top-$p$) and Top-5 from 0.573 down to 0.107 and 0.133 (at step 20, Top-1 is 0.0001 for Random and 0.003 for Top-$p$).

Two subtle details are worth keeping separate when reading these curves. First, `true_nll` in AR mode blends genuine context shift with benign trajectory branching: even on `char_softmax_bigram` Top-$p$, where context shift is tiny (TV 0.065, JSD 0.012, 0% unseen), `true_nll` still climbs from 2.472 to 4.190 because once the model branches onto a different valid continuation, it is no longer trying to match the original passage's character at step $m + t$. That makes `TV`, `JSD`, `unseen_rate`, and `self_nll` cleaner indicators of exposure bias than `true_nll` alone. Second, on `word_bigram_bayes`, banning `<UNK>` during rollouts actually lowers the AR unseen-context rate (0.024 down to 0.002) because the model can never feed `<UNK>` back into its own history, and the sawtooth pattern in word-bigram TF Top-1 reflects alternating word and space tokens. Strong Teacher Forcing perplexity alone does not guarantee stable generation; pairing TF scores with AR context-shift diagnostics separates next-token fit from long-horizon collapse or drift.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec05_evaluation.py` (outputs in `results/section5/`).

---

## 6. Monte Carlo Estimation and Uncertainty

### Monte Carlo Setup

All Monte Carlo estimators, Importance Sampling helpers, and stochastic gradient checks live in `src/probabilistic_lm/monte_carlo.py`, with unit tests cross-checked against closed-form expressions and `scipy.stats` in `tests/test_monte_carlo.py`. To stay consistent with earlier sections while keeping `test` untouched, I reused two training-fitted models from Tiny Shakespeare:
- **Sequence probability and Importance Sampling:** the Section 2/4/5 character trigram Bayesian model ($\alpha = 0.1$, $V = 68$) continuing Section 4's prompt `"ROMEO:\n"`. For any target sequence $w_{1:L}$, its exact probability is $p^* = \prod_{t=1}^{L} P(w_t \mid \text{prompt}, w_{<t})$.
- **Exact vs. stochastic gradients:** the Section 3 character `SoftmaxBigramModel` ($V = 68$, 4,624 parameters) trained for 300 GD steps (`lr = 15.0`, safely below the 50-passage slice's `26.74` Hessian bound) on the first 50 training passages ($N = 8{,}544$ bigram pairs). Evaluating at a mid-training checkpoint avoids a degenerate case at $W = 0$, where every row is uniform $1/V$, every pair has the same gradient norm $\sqrt{1 - 1/V}$, and gradient-norm Importance Sampling collapses to uniform sampling.

All stochastic sub-experiments derive their RNG streams from base seed `SEED = 42` (`42` for LLN/CLT, `43` for Importance Sampling, `44` for uniform mini-batches, `45` for non-uniform gradients, and `142`–`144` for the three running-average paths).

### Law of Large Numbers, CLT, Bias, and Variance

I estimated $p^* = P(\text{"Th"} \mid \text{"ROMEO:\textbackslash n"}) = 0.087277$ across sample sizes $N \in \{10, 100, 1000, 10000\}$ over 500 independent trials per $N$. Each draw yields $I_m = \mathbf{1}[s^{(m)} = \text{"Th"}] \sim \text{Bernoulli}(p^*)$ and sample mean $\hat{p}_N = \frac{1}{N}\sum_{m=1}^N I_m$.

In theory, $\hat{p}_N$ is unbiased ($\mathbb{E}[\hat{p}_N] - p^* = 0$), its variance shrinks as $p^*(1-p^*)/N$ (giving RMSE slope $-0.50$ on a log-log plot), and $Z_N = (\hat{p}_N - p^*) / \sqrt{p^*(1-p^*)/N}$ converges in distribution to $\mathcal{N}(0, 1)$. At $N = 10$, however, $Np^* = 0.87$ is tiny, so I expected heavy discreteness, right skew, frequent zero estimates, and poor Wald 95% confidence-interval coverage until $N \ge 100$.

| $N$ | Single trial $\hat{p}_N$ | Mean (500 trials) | Bias | Emp. var | Theory var | Emp. RMSE | Theory SE | Zero-hit rate | Wald 95% CI cov. | Skew | Excess kurt. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.0000 | 0.08620 | −0.00108 | 7.93e-3 | 7.97e-3 | 0.08894 | 0.08925 | 39.8% | 59.0% | +1.02 | +0.93 |
| 100 | 0.0500 | 0.08810 | +0.00082 | 8.31e-4 | 7.97e-4 | 0.02880 | 0.02822 | 0.0% | 94.8% | +0.31 | −0.19 |
| 1,000 | 0.0750 | 0.08741 | +0.00013 | 8.90e-5 | 7.97e-5 | 0.00942 | 0.00893 | 0.0% | 93.6% | +0.14 | −0.03 |
| 10,000 | 0.0914 | 0.08744 | +0.00016 | 8.52e-6 | 7.97e-6 | 0.00292 | 0.00282 | 0.0% | 95.2% | −0.02 | −0.30 |

![LLN convergence trajectories and log-log Monte Carlo RMSE scaling](results/section6/lln_convergence.png)

![Standardized sampling distributions vs. standard normal across N](results/section6/clt_histograms.png)

Across all four sample sizes, bias stays near zero, empirical variance drops by roughly 10× per decade, and the log-log RMSE slope is −0.494 against the theoretical −0.500. At $N = 10$, 39.8% of trials hit zero (skew +1.02, excess kurtosis +0.93), which breaks the normal approximation. Whenever $\hat{p}_N = 0$, the plug-in standard error $\sqrt{\hat{p}_N(1-\hat{p}_N)/N}$ collapses to 0, shrinking the Wald 95% interval to $[0, 0]$ and pulling coverage down to 59.0%. By $N = 100$–$10{,}000$, zero-hit trials disappear, skewness settles near −0.02, and coverage sits around 95%. For pass@k or rare-event LM evaluation, $O(1/\sqrt{N})$ convergence means halving the error requires 4× as many rollouts, and naive normal confidence intervals under-cover whenever expected hit counts $Np^*$ are small.

### Importance Sampling for Rare Sequence Probabilities

To test Importance Sampling where naive Monte Carlo struggles, I targeted a rarer 3-character continuation from the same prompt: $p^* = P(\text{"Not"} \mid \text{"ROMEO:\textbackslash n"}) = 0.007730$. Sampling $s^{(m)} \sim q$ with importance weight $w(s) = p(s)/q(s)$ gives the unbiased estimator $\hat{\mu}_{\text{IS}} = \frac{1}{N}\sum_{m=1}^N w_m f_m$, the self-normalized estimator $\hat{\mu}_{\text{SNIS}} = \sum_m w_m f_m / \sum_m w_m$, and Kish effective sample size $\text{ESS} = (\sum_m w_m)^2 / \sum_m w_m^2$. For an indicator $f(s) = \mathbf{1}[s = w^*]$, the exact IS variance simplifies to:

$$\text{Var}_q(\hat{\mu}_{\text{IS}}) = \frac{(p^*)^2}{N}\left(\frac{1}{q(w^*)} - 1\right)$$

I compared three proposals over 200 trials at each $N \in \{10, 100, 1000, 10000\}$: Naive MC ($q = p$, $q^* = 0.007730$), a tilted mixture proposal $q_t = 0.6\,p_t + 0.4\,\mathbf{1}[w = w_t^*]$ ($q^* = 0.189496$, 24.5× more target hits, weights bounded by $0.6^{-3} = 4.63$), and a mismatched temperature proposal ($T = 1.8$, flattening probabilities so $q^* = 0.002951$). I expected the tilted mixture to cut variance by more than an order of magnitude (the closed-form variance ratio is 30.0×), the mismatched temperature proposal to inflate variance above Naive MC, and SNIS to show small-$N$ ratio bias that vanishes at large $N$.

| Proposal | $N$ | IS mean | IS RMSE | Theory SE | SNIS mean | SNIS RMSE | Zero-hit rate | ESS / $N$ | Max weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive MC ($q = p$) | 10 | 0.00500 | 0.02612 | 0.02770 | 0.00500 | 0.02612 | 96.0% | 1.000 | 1.00 |
| Naive MC ($q = p$) | 100 | 0.00700 | 0.00828 | 0.00876 | 0.00700 | 0.00828 | 48.5% | 1.000 | 1.00 |
| Naive MC ($q = p$) | 1,000 | 0.00730 | 0.00255 | 0.00277 | 0.00730 | 0.00255 | 0.0% | 1.000 | 1.00 |
| Naive MC ($q = p$) | 10,000 | 0.00775 | 0.00090 | 0.00088 | 0.00775 | 0.00090 | 0.0% | 1.000 | 1.00 |
| Tilted IS ($\lambda = 0.4$) | 10 | 0.00781 | **0.00479** | 0.00506 | 0.01404 | 0.02159 | 10.0% | 0.300 | 4.07 |
| Tilted IS ($\lambda = 0.4$) | 100 | 0.00773 | **0.00163** | 0.00160 | 0.00808 | 0.00255 | 0.0% | 0.268 | 4.63 |
| Tilted IS ($\lambda = 0.4$) | 1,000 | 0.00771 | **0.00053** | 0.00051 | 0.00772 | 0.00073 | 0.0% | 0.267 | 4.63 |
| Tilted IS ($\lambda = 0.4$) | 10,000 | 0.00776 | **0.00018** | 0.00016 | 0.00775 | 0.00025 | 0.0% | 0.267 | 4.63 |
| Mismatched ($T = 1.8$) | 10 | 0.01048 | 0.05140 | 0.04493 | 0.01057 | 0.05541 | 96.0% | 0.430 | 3.28 |
| Mismatched ($T = 1.8$) | 100 | 0.00747 | 0.01420 | 0.01421 | 0.00755 | 0.01441 | 75.5% | 0.413 | 4.89 |
| Mismatched ($T = 1.8$) | 1,000 | 0.00752 | 0.00437 | 0.00449 | 0.00751 | 0.00439 | 4.5% | 0.411 | 5.28 |
| Mismatched ($T = 1.8$) | 10,000 | 0.00783 | 0.00142 | 0.00142 | 0.00782 | 0.00141 | 0.0% | 0.410 | 5.28 |

![Importance Sampling RMSE across N and N=1,000 diagnostics](results/section6/importance_sampling.png)

At $N = 10$ and $N = 100$, Naive MC misses `"Not"` on 96.0% and 48.5% of trials, whereas Tilted IS hits `"Not"` on 90% of trials even at $N = 10$ and cuts variance by 23×–26× at $N = 1{,}000$–$10{,}000$ (close to the exact 30.0× factor, so 100 tilted draws beat 1,000 naive draws at RMSE 0.00163 vs. 0.00255). Mismatched $T = 1.8$ stays unbiased yet inflates variance by 3.0× at $N = 1{,}000$ because flattening the distribution sends samples away from `"Not"`.

On Tilted IS at $N = 10$, SNIS shows clear $O(1/N)$ ratio bias (mean 0.01404, RMSE 0.02159 vs. 0.00479 for unbiased IS). When a small batch contains several hits, those hits carry small weights $w \approx 0.041$ and shrink the denominator $\sum_m w_m$; by $N = 1{,}000$, that bias disappears (mean 0.00772). Even though Tilted IS cuts variance 69× below Mismatched IS at $N = 1{,}000$ (`2.79e-7` vs. `1.91e-5`), its global `ESS / N` is lower (0.267 vs. 0.411). Kish ESS depends only on weight dispersion $p(s)/q(s)$ over all sequences and ignores where $f(s)$ is nonzero, whereas a targeted rare-event proposal intentionally departs from $p$ to concentrate samples on $f = 1$. Post-training methods such as PPO, GRPO, and off-policy evaluation run into the same importance-ratio tradeoff, where policy mismatch inflates gradient variance and motivates clipping $\pi_\theta / \pi_{\text{old}}$ and constraining KL divergence from the reference policy.

### Exact Full Gradient vs. Mini-Batch Stochastic Estimates

For the 50-passage character `SoftmaxBigramModel` ($N = 8{,}544$ pairs, training loss 2.4057), the exact full gradient $g_{\text{exact}} = \frac{1}{N}\sum_{n=1}^N g_n(W)$ has norm $\|g_{\text{exact}}\|_F = 0.00478$. Each pair $n = (x_n, y_n)$ updates only row $x_n$ by $p_{x_n} - e_{y_n}$, so its squared Frobenius norm equals the multi-class Brier score from Section 5: $\|g_n(W)\|_F^2 = \|p_{x_n} - e_{y_n}\|_2^2$. Under uniform mini-batch sampling of size $B$, the exact expected squared error $\mathbb{E}[\|\hat{g}_B - g_{\text{exact}}\|_F^2]$ is $\sigma^2 / B$ with replacement and $\frac{N - B}{N - 1}\cdot\frac{\sigma^2}{B}$ without replacement, where $\sigma^2 = \frac{1}{N}\sum_n \|g_n\|_F^2 - \|g_{\text{exact}}\|_F^2 = 0.8263$.

I swept $B \in \{1, 4, 16, 64, 256, 1024, 4096, 8544\}$ across 300 trials each, expecting exact $1/B$ scaling for $B \ll N$ and a drop to zero at $B = N$ under without-replacement sampling.

| Batch size $B$ | With repl. MSE | With repl. theory | With repl. cos sim | Without repl. MSE | Without repl. theory | Without repl. cos sim |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.83879 | 0.82633 | 0.0060 | 0.82932 | 0.82633 | 0.0063 |
| 4 | 0.20363 | 0.20658 | 0.0095 | 0.20923 | 0.20651 | 0.0101 |
| 16 | 0.05162 | 0.05165 | 0.0211 | 0.05208 | 0.05156 | 0.0214 |
| 64 | 0.01301 | 0.01291 | 0.0421 | 0.01288 | 0.01282 | 0.0419 |
| 256 | 0.00322 | 0.00323 | 0.0849 | 0.00311 | 0.00313 | 0.0854 |
| 1,024 | 0.000811 | 0.000807 | 0.1667 | 0.000714 | 0.000710 | 0.1775 |
| 4,096 | 0.000200 | 0.000202 | 0.3211 | 0.000105 | 0.000105 | 0.4242 |
| 8,544 ($N$) | 0.000096 | 0.000097 | 0.4398 | **0.000000** | **0.000000** | **1.0000** |

![Exact vs. mini-batch gradient variance and non-uniform gradient estimation](results/section6/gradient_variance.png)

Every empirical MSE matches its theoretical curve within Monte Carlo sampling noise. Both modes sit together through $B = 256$, without-replacement pulls ahead by $B = 1{,}024$ (12% lower MSE) and $B = 4{,}096$ (48% lower), and it hits exact `0.000000` MSE (`cos = 1.0000`) at $B = N$ while with-replacement retains `9.6e-5` error from duplicate draws (`cos = 0.440`). Even at $B = 64$, the average mini-batch gradient has cosine similarity of only 0.042 with $g_{\text{exact}}$. After 300 GD steps, the exact gradient is already small ($\|g_{\text{exact}}\|_F = 0.00478$) compared with a single-example gradient norm of about 0.91, putting the signal-to-noise ratio near $0.00478 / \sqrt{0.0129} \approx 0.042$. SGD still descends because zero-mean noise cancels across steps while the expectation accumulates along $-g_{\text{exact}}$, which is why practical LM training pairs shuffled without-replacement epochs with large batches and momentum or Adam to damp gradient variance.

### Non-Uniform Gradient Estimation

Under a non-uniform sampling distribution $q = (q_1, \dots, q_N)$, drawing $i_b \sim q$ and weighting each example by $1/(N q_{i_b})$ gives an unbiased gradient estimator $\hat{g}_{\text{IS}} = \frac{1}{B}\sum_{b=1}^B \frac{1}{N q_{i_b}} g_{i_b}(W)$ with exact variance:

$$\mathbb{E}\big[\|\hat{g}_{\text{IS}} - g_{\text{exact}}\|_F^2\big] = \frac{1}{B}\left(\frac{1}{N^2}\sum_{n=1}^{N}\frac{\|g_n\|_F^2}{q_n} - \|g_{\text{exact}}\|_F^2\right)$$

By Cauchy–Schwarz, $q_n^* \propto \|g_n\|_F$ minimizes this variance, while omitting the $1/(N q_n)$ weight yields a biased estimator targeting $\sum_n q_n g_n(W) \neq g_{\text{exact}}$. I compared four schemes across $B \in \{16, 64, 256, 1024, 4096\}$ (300 trials each): Uniform ($q_n = 1/N$), Optimal IS ($q_n^* \propto \|g_n\|_F$ with $1/(N q_n)$), Biased non-uniform (same $q_n^*$ without $1/(N q_n)$), and Mismatched IS ($q_n \propto 1/\|g_n\|_F^2$, over-sampling easy bigrams with IS weights). I expected Optimal IS to achieve the lowest MSE at every batch size, Mismatched IS to stay unbiased with much higher variance, and Biased non-uniform to flatten out once its fixed squared bias overtook $O(1/B)$ variance at large $B$. Before inspecting the norm distribution, I expected a larger speedup from Optimal IS than the character bigram actually allows.

Over $T = 300$ finite trials, the raw squared error of the trial mean $\|\bar{g} - g_{\text{exact}}\|_F^2$ has expectation $\text{Bias}^2 + \text{Var}/T$, so even unbiased schemes show positive raw values that shrink as $1/B$ (at $B = 64$, raw $\|\bar{g} - g_{\text{exact}}\|_F^2$ is `4.0e-5` for Uniform and `7.5e-5` for Mismatched IS, and pushes Biased non-uniform from `1.74e-4` up to `2.27e-4`). Subtracting the finite-trial variance term $\hat{\sigma}^2 / T$ gives the unbiased squared-bias decomposition reported below (both raw and unbiased columns are saved in `nonuniform_gradients.csv`).

| Scheme | $B = 64$ MSE (Var / unb. Bias$^2$) | $B = 1{,}024$ MSE (Var / unb. Bias$^2$) | $B = 4{,}096$ MSE (Var / unb. Bias$^2$) | $B = 4{,}096$ cos sim |
| --- | ---: | ---: | ---: | ---: |
| Uniform ($q = 1/N$) | 0.01300 (0.01301 / −3.5e-6) | 0.000803 (0.000803 / +1.1e-7) | 0.000202 (0.000202 / +4.0e-8) | 0.320 |
| Optimal IS ($q \propto \|g_n\|$) | **0.01237** (0.01237 / +1.7e-6) | **0.000772** (0.000772 / −4.0e-8) | **0.000194** (0.000194 / +9.0e-8) | **0.327** |
| Biased non-unif (no $1/Nq$) | 0.01413 (0.01395 / +1.81e-4) | 0.001027 (0.000856 / +1.72e-4) | 0.000389 (0.000214 / **+1.75e-4**) | 0.251 |
| Mismatched IS ($q \propto 1/\|g_n\|^2$) | 0.02654 (0.02655 / −1.3e-5) | 0.001664 (0.001664 / +2.1e-7) | 0.000412 (0.000412 / +5.0e-8) | 0.230 |

Optimal IS stays unbiased (unbiased Bias$^2$ within noise of 0) and beats Uniform at every batch size, Mismatched IS doubles the variance (2.06×) while remaining unbiased, and Biased non-uniform hits a constant squared-bias floor of `1.72e-4`–`1.81e-4` across the tabulated batch sizes ($B \in \{64, 1{,}024, 4{,}096\}$, matching exact theory `0.0001738`; in `nonuniform_gradients.csv`, $B = 256$ gives `1.94e-4` and $B = 16$ gives a noisy `9.8e-5` where $\text{Var}/T = 1.84\text{e-}4$ dominates). By $B = 4{,}096$, that bias accounts for 45% of its MSE and makes it nearly twice as bad as Uniform (`0.000389` vs. `0.000202`).

Optimal IS reduces variance by only 4.2% here (`0.7920` vs. `0.8263` single-sample variance), far smaller than the 23× gain on rare-sequence IS. Because $\|g_{\text{exact}}\|_F^2 = 2.3\text{e-}5$ is negligible, the variance ratio between Uniform and Optimal IS reduces to $1 + \text{CV}(\|g_n\|_F)^2$. On a character bigram with ~2.4 nats of irreducible uncertainty, per-example gradient norms stay clustered around their mean (`min = 0.091`, `mean = 0.890`, `max = 1.310`, `CV = 0.208`), giving $1 + 0.208^2 = 1.043$. In overparameterized neural LMs where easy examples drop toward $\|g_n\| \approx 0$ ($\text{CV} \gg 1$), gradient-norm importance sampling offers larger speedups, and whenever a training pipeline oversamples rare domains or hard tokens, reweighting by $1/(N q_i)$ (or explicitly accepting the shifted objective) is required to avoid drifting toward a biased optimum.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec06_monte_carlo.py` (outputs in `results/section6/`).

---

## 7. Ensemble Modeling, Calibration, and Distribution Shift

### Setup and Split Discipline

All ensemble, variance, calibration, and accept/reject functions live in `src/probabilistic_lm/ensemble.py`, with unit tests checked by hand and against `scipy.optimize.minimize` in `tests/test_ensemble.py`.

To stay consistent with Sections 2 and 5, I built character and word ensembles from the same Bayesian n-gram models fit on Tiny Shakespeare `train` (`CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}`, $V = 68$; `WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}`, $V = 12{,}897$). Ensemble weights were tuned strictly on Tiny Shakespeare `validation` (722 passages; 105,524 character targets and 43,946 word targets including `<EOS>`), keeping `test` untouched until Section 8. Each ensemble fits only two free simplex weights on 44k–105k validation tokens, so validation tuning bias is negligible while keeping a single sealed `test` split for final statistical testing. For out-of-domain evaluation, I loaded Jane Austen's *Pride and Prejudice* from Project Gutenberg (`data/raw/pride-and-prejudice.txt`, stripped of its Project Gutenberg start/end boilerplate markers via `load_gutenberg_text`, yielding 2,509 passages and 737,944 UTF-8 bytes; 731,253 character targets and 284,011 word targets) and encoded it with Shakespeare's training vocabularies. Top-1 greedy tie-breaking uses seeds `42`–`45` across the four models (`SEED + model_index` from `SEED = 42`, matching Section 6's convention); the calibration tables report single-draw greedy accuracy (`greedy_acc`) used to bin predictions, whereas the distribution-shift table reports the exact expected Top-1 accuracy under uniform tie-breaking (`tok_top1`), which accounts for tiny fourth-decimal differences such as 0.4144 vs. 0.4141 on Word Trigram validation.

### Weighted Ensemble and Validation Weight Tuning

A step-level linear mixture combines Unigram, Bigram, and Trigram distributions with simplex weights $w = (w_1, w_2, w_3)$ ($w_m \ge 0$, $\sum_m w_m = 1$):

$$P_{\text{step}}(x_t \mid h_t) = \sum_{m=1}^{3} w_m \, P_m(x_t \mid h_t)$$

Because $-\frac{1}{T}\sum_{t=1}^T \ln(\sum_m w_m P_m(x_t \mid h_t))$ is convex in $w$, standard Expectation–Maximization updates converge from a uniform start to the exact global optimum on validation:

$$w_m^{(k+1)} = \frac{1}{T} \sum_{t=1}^{T} \frac{w_m^{(k)} P_m(x_t \mid h_t)}{\sum_{j=1}^{3} w_j^{(k)} P_j(x_t \mid h_t)}$$

I expected the character ensemble to place almost all weight on the trigram (since character 2-grams are dense, with only 0.1% unseen contexts on validation) and gain only slightly over the standalone trigram, whereas the word ensemble should distribute weight across all three orders and improve sharply by softening the 9.4% unseen word-trigram contexts. I cross-checked EM against a 0.05-step simplex grid (231 points) and ran a diagnostic-only EM refit on *Pride and Prejudice* (never used for evaluation) to see how the optimal weights would move under domain shift.

| Tokenizer | EM weights $(w_1, w_2, w_3)$ | Val NLL (EM) | Val NLL (Grid) | Equal $(1/3)$ | Unigram | Bigram | Trigram | Gutenberg diag. $(w_1, w_2, w_3)$ | Gutenberg NLL (Val $w$ / Diag. $w$) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Char | (0.000, 0.038, 0.962) | **2.0194** | 2.0197 | 2.3291 | 3.3341 | 2.4861 | 2.0272 | (0.013, 0.046, 0.941) | 2.2481 / 2.2443 |
| Word | (0.140, 0.453, 0.407) | **3.6327** | 3.6329 | 3.6814 | 4.6088 | 4.1688 | 4.5877 | (0.309, 0.341, 0.349) | 4.3422 / 4.3042 |

![Validation NLL contour over the ensemble weight simplex](results/section7/ensemble_weights.png)

Both regimes behave as expected. On characters, EM assigns 96.2% weight to the trigram, 3.8% to the bigram, and 0.0% to the unigram, edging out the standalone trigram by 0.0078 nats (2.0194 vs. 2.0272), while equal weights (1/3, 1/3, 1/3) hurt NLL by 0.31 nats because unigram noise drags down strong trigram predictions. On words, EM puts balanced weight on all three models (0.140, 0.453, 0.407) and cuts validation NLL by 0.536 nats below the best single model (Bigram 4.1688 to 3.6327, dropping perplexity from 64.63 to 37.81) and by 0.955 nats below Trigram (4.5877). The 0.05 grid matches EM within 0.0003 nats on both tokenizers: (0.00, 0.05, 0.95) and (0.15, 0.45, 0.40). On Gutenberg, the diagnostic refit barely moves character weights (0.0038 nat gap) but more than doubles the optimal word unigram weight (0.140 to 0.309, saving 0.038 nats) because OOD text triggers far more unseen word bigrams and trigrams. This is the classic Jelinek–Mercer interpolation mechanism in statistical NLP: mixing n-gram orders protects sparse high-order models without throwing away their sharp predictions on seen phrases.

### Law of Total Expectation and Law of Total Variance

For a target token $v^*$ at context $h$, define the binary occurrence indicator $X = \mathbf{1}[x_t = v^*]$. Treating the model index $M \in \{1, 2, 3\}$ as a latent variable with $P(M = m) = w_m$ and $p_m = P_m(X = 1 \mid h) = \mathbb{E}[X \mid M = m]$, the Law of Total Expectation gives $\mathbb{E}[X] = \sum_{m=1}^3 w_m p_m = \bar{p}$, and the Law of Total Variance splits the Bernoulli variance $\text{Var}(X) = \bar{p}(1-\bar{p})$ into within-model (aleatoric) and between-model (epistemic) parts:

$$\bar{p}(1 - \bar{p}) = \underbrace{\sum_{m=1}^{3} w_m \, p_m(1 - p_m)}_{\mathbb{E}[\text{Var}(X \mid M)]} \;+\; \underbrace{\sum_{m=1}^{3} w_m (p_m - \bar{p})^2}_{\text{Var}(\mathbb{E}[X \mid M])}$$

I examined $X = \mathbf{1}[x_t = \text{"e"}]$ for the character ensemble and $X = \mathbf{1}[x_t = \text{"the"}]$ for the word ensemble on four concrete contexts each (seen common, strong disagreement, low-probability dramatic boundary, and unseen trigram) as well as averaged across every position of Shakespeare validation and *Pride and Prejudice*. I expected within-model uncertainty to dominate routine contexts where models agree, while between-model variance should jump whenever a higher-order context contradicts lower orders or falls back to the uniform Dirichlet prior.

| Tokenizer & token | Context | Case | $p_1$ | $p_2$ | $p_3$ | $\bar{p}$ | Total Var | Within Var | Between Var | Between share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Char `'e'` | `'th'` | seen common | 0.0848 | 0.3539 | 0.4626 | 0.4585 | 0.2483 | 0.2478 | 0.0004 | 0.2% |
| Char `'e'` | `'qu'` | disagreement | 0.0848 | 0.0413 | 0.5098 | 0.4919 | 0.2499 | 0.2419 | 0.0080 | 3.2% |
| Char `'e'` | `'ROMEO:\n'` | seen low-prob | 0.0848 | 0.0010 | 0.0002 | 0.0002 | 0.0002 | 0.0002 | 0.0000 | 0.0% |
| Char `'e'` | `'xz'` | unseen trigram | 0.0848 | 0.7481 | 0.0149 | 0.0428 | 0.0410 | 0.0213 | 0.0197 | **48.0%** |
| Word `'the'` | `'of '` | seen common | 0.0113 | 0.0323 | 0.0899 | 0.0528 | 0.0500 | 0.0490 | 0.0010 | 2.0% |
| Word `'the'` | `'in '` | seen common | 0.0113 | 0.0323 | 0.1522 | 0.0782 | 0.0721 | 0.0683 | 0.0038 | 5.3% |
| Word `'the'` | `'ROMEO:'` | seen low-prob | 0.0113 | 0.0000 | 0.0000 | 0.0016 | 0.0016 | 0.0016 | 0.0000 | 1.0% |
| Word `'the'` | `'Pride '` | OOD unseen | 0.0113 | 0.0323 | 0.0001 | 0.0163 | 0.0160 | 0.0158 | 0.0002 | 1.4% |

![Within-model vs. between-model indicator variance on concrete contexts and corpus means](results/section7/total_variance.png)

Every row satisfies $\text{Within} + \text{Between} = \text{Total}$ identically. On `'qu'`, `'e'` rarely follows `'u'` alone ($p_2 = 0.041$) but follows `'qu'` half the time ($p_3 = 0.510$), raising between-model variance 19× above `'th'`. On the unseen character trigram `'xz'`, the bigram sees `'z'` ($p_2 = 0.748$, from words like *citizen* and *seize*) while the trigram falls back to uniform $1/67 = 0.015$, so even with only 3.8% bigram weight, 48.0% of total variance is between-model disagreement. Across full corpora, however, average between-model share stays small: 0.5% for char `'e'` on both validation (0.00028 / 0.05603) and Gutenberg (0.00032 / 0.06219), and 1.9% (0.00020 / 0.01069) vs. 1.7% (0.00021 / 0.01187) for word `'the'`. For a single binary token indicator, intrinsic next-token ambiguity $p(1-p)$ dominates typical positions, while epistemic disagreement spikes locally on rare or mismatched contexts. Deep-ensemble disagreement detectors in neural NLP use this same signal to flag out-of-distribution inputs.

### Sequence-Level vs. Step-Level Model Selection

Choosing one model for an entire passage $x_{1:L}$ gives the sequence-level mixture $P_{\text{seq}}(x_{1:L}) = \sum_{m=1}^3 w_m \prod_{t=1}^L P_m(x_t \mid x_{<t})$, whereas choosing a model independently at each token gives $P_{\text{step}}(x_{1:L}) = \prod_{t=1}^L \sum_{m=1}^3 w_m P_m(x_t \mid x_{<t})$. For a 1-token sequence ($L = 1$), both are identical. On multi-token passages, $\ln P_{\text{seq}}(x_{1:L}) \approx \max_m (\ln w_m + \ln P_m(x_{1:L}))$: the sequence posterior $P(M = m \mid x_{1:L})$ concentrates on whichever single model wins globally on that passage, leaving it unable to back off to bigram or unigram on individual rare contexts inside an otherwise familiar passage. I expected step-level selection to beat sequence-level selection on both tokenizers, with a much larger gap on sparse word passages and on *Pride and Prejudice*.

| Tokenizer & split | Unigram | Bigram | Trigram | Seq mixture | Step mixture | Per-doc oracle | Mean posterior $(M_1, M_2, M_3)$ | Mean $\max_m P(M_m \mid x)$ | Step beats Seq (docs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Char · Val | 3.3341 | 2.4861 | 2.0272 | 2.0267 | **2.0194** | 2.0261 | (0.00, 0.01, 0.99) | 0.997 | 51.4% |
| Char · Gutenberg | 3.3382 | 2.7066 | 2.2565 | 2.2535 | **2.2481** | 2.2521 | (0.01, 0.05, 0.94) | 0.998 | 77.8% |
| Word · Val | 4.6088 | 4.1688 | 4.5877 | 4.0978 | **3.6327** | 4.0824 | (0.14, 0.70, 0.16) | 0.970 | 93.5% |
| Word · Gutenberg | 4.8008 | 5.3255 | 5.6931 | 4.8055 | **4.3422** | 4.7900 | (0.84, 0.15, 0.01) | 0.971 | 99.0% |

![Step-level vs. sequence-level NLL and per-passage gap by length](results/section7/step_vs_sequence.png)

The sequence posterior concentrates almost entirely on one model per passage: the mean maximum posterior sits at 0.970–0.998 across all four datasets, so the sequence-level mixture tracks the per-document single-model oracle within 0.001–0.016 nats (the small $\frac{1}{L}\ln(1/w_{m^*})$ per-token prior penalty). On character validation, the step-level edge is modest (0.0073 nats, winning 51.4% of passages, rising to 77.8% on Gutenberg). On words, step-level mixing beats sequence-level selection by 0.465 nats and the per-document single-model oracle by 0.450 nats on Shakespeare validation (93.5% of passages), and by 0.463 nats and 0.448 nats on *Pride and Prejudice* (99.0% of passages). On Gutenberg word passages, sequence-level selection collapses onto the unigram 83.6% of the time (4.8055, slightly worse than standalone Unigram 4.8008), whereas step-level mixing still uses bigram and trigram counts on common English phrases (4.3422, cutting perplexity from 121.6 to 76.9). Only a small tail of short passages (90% under ~26 words on validation and ~56 on Gutenberg) occasionally favors sequence-level selection when every token in the passage belongs to one model's sweet spot. In modern LMs, this explains why token-level routing (Mixture-of-Experts and token-level ensembling) outperforms document-level model routing whenever predictability varies within a sentence.

### Calibration and Cost-Sensitive Accept/Reject Rules

To measure top-1 calibration, I compared each step's maximum predicted probability $\hat{c}_t = \max_v P(v \mid h_t)$ against empirical correctness $Y_t = \mathbf{1}[\hat{y}_t = x_t]$ across $K = 10$ equal-width confidence bins (saved in `calibration_bins.csv`), computing Expected Calibration Error $\text{ECE} = \sum_b \frac{|B_b|}{N}|\text{acc}(B_b) - \text{conf}(B_b)|$ and Maximum Calibration Error $\text{MCE} = \max_b |\text{acc}(B_b) - \text{conf}(B_b)|$. Under a cost-sensitive selective-prediction setup where accepting a wrong token costs $C_{\text{err}} = 1.0$, accepting a correct token costs $0$, and rejecting (abstaining) costs $C_{\text{rej}} \in \{0.20, 0.35, 0.50\}$, the Bayes-optimal rule accepts iff $C_{\text{err}}(1 - \hat{c}_t) \le C_{\text{rej}}$, giving threshold $\tau^* = 1 - C_{\text{rej}} / C_{\text{err}} \in \{0.80, 0.65, 0.50\}$. Empirical optimal thresholds $\hat{\tau}$ were swept on a 0.01 grid containing all three Bayes thresholds.

I expected the ensemble to improve calibration over individual n-grams on validation, calibration to degrade under Gutenberg shift, and Bayes $\tau^*$ to match $\hat{\tau}$ whenever calibration is tight while incurring a penalty wherever miscalibration appears.

| Tokenizer & split | Model | Mean conf | Greedy acc | Conf − Acc | ECE | MCE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Char · Val | Trigram | 0.4089 | 0.3898 | +0.0192 | 0.0215 | 0.0525 |
| Char · Val | Ensemble | 0.4016 | 0.3901 | +0.0115 | **0.0173** | **0.0385** |
| Char · Gutenberg | Trigram | 0.3700 | 0.3503 | +0.0197 | 0.0235 | 0.2038 |
| Char · Gutenberg | Ensemble | 0.3639 | 0.3558 | +0.0081 | 0.0256 | 0.2462 |
| Word · Val | Trigram | 0.3498 | 0.4144 | −0.0646 | **0.0646** | **0.2188** |
| Word · Val | Ensemble | 0.3353 | 0.4453 | −0.1100 | 0.1100 | 0.2870 |
| Word · Gutenberg | Trigram | 0.2983 | 0.3530 | −0.0547 | **0.0658** | **0.2449** |
| Word · Gutenberg | Ensemble | 0.3013 | 0.4192 | −0.1179 | 0.1179 | 0.3602 |

| Ensemble & split | $C_{\text{rej}}$ ($\tau^*$) | Always accept | Always reject | Bayes cov. | Bayes sel. acc | Bayes cost | Emp. best cost (@ $\hat{\tau}$) | Miscal. penalty |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Char · Val | 0.20 (0.80) | 0.6099 | 0.2000 | 0.068 | 0.879 | 0.1946 | 0.1941 (0.82) | 0.0005 |
| Char · Val | 0.35 (0.65) | 0.6099 | 0.3500 | 0.166 | 0.764 | 0.3312 | 0.3298 (0.69) | 0.0013 |
| Char · Val | 0.50 (0.50) | 0.6099 | 0.5000 | 0.249 | 0.705 | 0.4491 | 0.4491 (0.50) | 0.0000 |
| Char · Gutenberg | 0.20 (0.80) | 0.6442 | 0.2000 | 0.039 | 0.680 | **0.2047** | 0.1991 (0.91) | 0.0055 |
| Char · Gutenberg | 0.35 (0.65) | 0.6442 | 0.3500 | 0.117 | 0.697 | 0.3445 | 0.3440 (0.67) | 0.0005 |
| Char · Gutenberg | 0.50 (0.50) | 0.6442 | 0.5000 | 0.183 | 0.653 | 0.4719 | 0.4719 (0.50) | 0.0000 |
| Word · Val | 0.20 (0.80) | 0.5547 | 0.2000 | 0.165 | 0.963 | 0.1731 | 0.1652 (0.61) | 0.0079 |
| Word · Val | 0.35 (0.65) | 0.5547 | 0.3500 | 0.251 | 0.936 | 0.2780 | 0.2712 (0.36) | 0.0069 |
| Word · Val | 0.50 (0.50) | 0.5547 | 0.5000 | 0.321 | 0.893 | 0.3737 | 0.3555 (0.20) | 0.0182 |
| Word · Gutenberg | 0.20 (0.80) | 0.5808 | 0.2000 | 0.157 | 0.903 | 0.1838 | 0.1796 (0.57) | 0.0042 |
| Word · Gutenberg | 0.35 (0.65) | 0.5808 | 0.3500 | 0.224 | 0.889 | 0.2966 | 0.2809 (0.36) | 0.0157 |
| Word · Gutenberg | 0.50 (0.50) | 0.5808 | 0.5000 | 0.280 | 0.865 | 0.3979 | 0.3751 (0.29) | 0.0228 |

![Reliability diagrams and cost-sensitive accept/reject curves](results/section7/calibration_accept_reject.png)

On Shakespeare validation, the Char Ensemble tightens ECE from 0.0215 to 0.0173, and Bayes $\tau^*$ stays within 0.0013 of the empirical optimum across all three cost ratios. Under Gutenberg shift, Shakespeare-specific high-confidence patterns break down: bin $[0.8, 0.9)$ drops to 63.8% empirical accuracy (mean confidence 0.844 across 20,500 tokens), causing $\tau^* = 0.80$ ($C_{\text{rej}} = 0.20$) to reach only 68.0% selective accuracy and cost 0.2047, worse than always rejecting (0.2000); raising the threshold to 0.91 recovers 0.1991. At the opposite end of the character Gutenberg plot, the sharp red upward jump in bin $[0.0, 0.1)$ (mean confidence 0.029, empirical accuracy 27.5% across 16,993 tokens) explains why Char Ensemble MCE (0.2462) exceeds standalone Trigram MCE (0.2038). On unseen character trigrams ($p_3 = 1/67$), standalone Trigram ties uniformly and guesses randomly (2.8% accuracy), whereas the Ensemble's 3.8% bigram weight breaks the tie in favor of Bigram's argmax (27.5% accuracy) while keeping predicted confidence near 0.03.

Against my initial expectation, the Word Ensemble shows systematic underconfidence: its ECE is higher (0.1100 on validation, 0.1179 on Gutenberg) than standalone Trigram (0.0646 / 0.0658) even though its NLL and Top-1 accuracy are far better. Linearly mixing peaked distributions with flatter backoff distributions pulls down the top-1 peak without changing the argmax. Whenever a rare word triggers an unseen trigram ($p_3 \approx 0$), Bigram ($w_2 = 0.453$) and Unigram ($w_1 = 0.140$) still predict `' '` accurately, holding predicted confidence near 0.35–0.45 while empirical accuracy reaches 62%–65% on validation (64.8% in $[0.3, 0.4)$, 62.4% in $[0.4, 0.5)$) and up to 76.6% in $[0.4, 0.5)$ on Gutenberg. Linear mixing also caps peak confidence near 0.90, leaving bin $[0.9, 1.0]$ completely empty on both word splits. Because the Word reliability curve sits entirely above the diagonal, Bayes $\tau^* = 0.65$ rejects many accurate predictions; the empirical optimum shifts down to $\hat{\tau} = 0.36$, leaving a 0.0042–0.0228 miscalibration penalty across the six word settings. Even with that underconfidence, selective abstention still cuts word cost nearly in half relative to always accepting (0.278 vs. 0.555 on validation; 0.297 vs. 0.581 on Gutenberg). In deployed NLP systems (routing between a small draft model and a large verifier or human reviewer), linear ensembles therefore need post-hoc recalibration such as temperature scaling before plugging confidence directly into a Bayes cost threshold.

### Distribution Shift on Project Gutenberg (*Pride and Prejudice*)

Comparing Shakespeare `validation` against *Pride and Prejudice* tests how dramatic blank verse transfers to 19th-century prose. Because *Pride and Prejudice* contains characters absent from Tiny Shakespeare's training vocabulary (curly quotes `“”‘’`, italics underscores `_`, digits, parentheses, and accented letters like `é`), full-corpus Gutenberg tokenization produces 0.91% character `<UNK>` tokens and 7.74% word `<UNK>` tokens. Following Section 5's lossless BPB rule, full-corpus BPB is invalid on Gutenberg even for character models; I therefore compare full corpora on NLL, Perplexity, Top-1, Top-5, Brier, ECE, `<UNK>` rate, and unseen-context rate, and run a secondary lossless character BPB check on the 487 zero-`<UNK>` Gutenberg passages (19.4% of passages, 130,031 / 737,944 bytes = 17.6%).

I expected higher-order n-grams to suffer the largest NLL and perplexity increases under this domain shift because conditioning on 1–2 preceding tokens breaks more often when vocabulary, character names, and phrasing change. By contrast, Unigram ignores context so its token-level loss should shift only modestly, and the step-level ensemble should limit the word-level degradation by backing off to lower orders on unfamiliar contexts.

| Tokenizer & model | Split | Tok NLL | Doc NLL | PPL | Top-1 | Top-5 | Brier | ECE | `<UNK>` rate | Unseen ctx |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Char · Unigram | Val / Gutenberg | 3.334 / 3.338 | 3.523 / 3.823 | 28.05 / 28.17 | 0.152 / 0.168 | 0.401 / 0.449 | 0.945 / 0.935 | 0.001 / 0.017 | 0.00% / 0.91% | 0.0% / 0.0% |
| Char · Bigram | Val / Gutenberg | 2.486 / 2.707 | 2.496 / 3.031 | 12.01 / 14.98 | 0.264 / 0.247 | 0.656 / 0.629 | 0.853 / 0.872 | 0.009 / 0.024 | 0.00% / 0.91% | 0.0% / 0.9% |
| Char · Trigram | Val / Gutenberg | 2.027 / 2.256 | 2.016 / 2.539 | 7.59 / 9.55 | 0.390 / 0.350 | 0.764 / 0.721 | 0.742 / 0.788 | 0.022 / 0.024 | 0.00% / 0.91% | 0.1% / 2.0% |
| Char · Ensemble | Val / Gutenberg | **2.019 / 2.248** | **2.000 / 2.505** | **7.53 / 9.47** | **0.390 / 0.356** | **0.766 / 0.730** | **0.741 / 0.787** | 0.017 / 0.026 | 0.00% / 0.91% | — |
| Word · Unigram | Val / Gutenberg | 4.609 / 4.801 | 4.698 / 5.421 | 100.36 / 121.60 | 0.365 / 0.407 | 0.505 / 0.496 | 0.860 / 0.835 | 0.021 / 0.062 | 3.51% / 7.74% | 0.0% / 0.0% |
| Word · Bigram | Val / Gutenberg | 4.169 / 5.326 | 4.055 / 6.051 | 64.63 / 205.52 | 0.419 / 0.373 | 0.552 / 0.497 | **0.664** / 0.723 | 0.044 / 0.063 | 3.51% / 7.74% | 3.5% / 7.7% |
| Word · Trigram | Val / Gutenberg | 4.588 / 5.693 | 4.490 / 6.481 | 98.27 / 296.82 | 0.414 / 0.353 | 0.551 / 0.459 | 0.689 / 0.755 | 0.065 / 0.066 | 3.51% / 7.74% | 9.4% / 18.5% |
| Word · Ensemble | Val / Gutenberg | **3.633 / 4.342** | **3.534 / 4.940** | **37.81 / 76.88** | **0.445 / 0.419** | **0.633 / 0.596** | 0.669 / **0.721** | 0.110 / 0.118 | 3.51% / 7.74% | — |

![In-domain vs. Gutenberg NLL and ECE across all models](results/section7/domain_shift.png)

Higher-order models suffer the sharpest shift because their conditioning contexts depend on domain phrasing and formatting: character trigram unseen contexts jump 15× (0.14% to 2.05%, raising ensemble NLL by +0.229 nats), while word bigram and trigram unseen contexts roughly double (3.5% to 7.7% and 9.4% to 18.5%), driving standalone word trigram perplexity from 98.3 up to 296.8 (+1.105 nats). The Word Ensemble limits the word-level drop to +0.710 nats (perplexity 76.9) because step-level interpolation falls back to lower orders on unfamiliar 19th-century phrasing and character names (*Bennet*, *Darcy*, *Bingley*).

Standalone Unigram Top-1 accuracy actually *rises* on Gutenberg (0.152 to 0.168 on characters; 0.365 to 0.407 on words), and on the 487-passage zero-`<UNK>` character subset (`domain_shift_bpb.csv`), Unigram BPB drops from 4.843 to 4.559 while Bigram (3.611 to 3.779), Trigram (2.945 to 3.172), and Ensemble (2.933 to 3.156, +0.223 BPB) all worsen. That is a corpus-structure artifact rather than better generalization: continuous prose has a higher share of plain spaces (`' '`, the unigram's argmax) and lowercase letters than verse plays filled with short lines and ALL-CAPS speaker headers (`ROMEO:\n`). Likewise, the 487 zero-`<UNK>` passages exclude every dialogue passage containing curly quotes, biasing that lossless subset toward short narration paragraphs. Reporting `<UNK>` rate, unseen-context rate, and lossless subset coverage alongside NLL prevents OOD punctuation and subset bias from distorting cross-domain comparisons.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec07_ensemble.py` (outputs in `results/section7/`).

---

## 8. Statistical Validation on Held-Out Test Data

### Frozen Models, Held-Out Test Split, and Direction Convention

All statistical tests, bootstrap routines, power formulas, and dependence diagnostics live in `src/probabilistic_lm/validation.py`, with hand-checked and SciPy-verified tests (`ttest_rel`, `binomtest`, `chi2.sf`, `nct`) in `tests/test_validation.py`.

Here I evaluate Tiny Shakespeare's held-out `test` split for the first time (723 passages; 83,132 character targets and 34,766 word targets including `<EOS>`). Every smoothing prior and ensemble weight stayed frozen at the values selected in Sections 2 and 7 on `train` and `validation` (`CHAR_ALPHAS = {1: 1e-5, 2: 0.5, 3: 0.1}`, EM weights (0.000, 0.038, 0.962); `WORD_ALPHAS = {1: 2.0, 2: 0.001, 3: 0.001}`, EM weights (0.140, 0.453, 0.407)), with zero tuning on `test`.

| Tokenizer | Model | Tok NLL | Doc NLL | Tok PPL | Tok BPB | Top-1 | Top-5 | Brier | `<UNK>` rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Char | Unigram | 3.3709 | 3.5885 | 29.10 | 4.9058 | 0.1468 | 0.3943 | 0.9473 | 0.00% |
| Char | Bigram | 2.4886 | 2.5255 | 12.04 | 3.6218 | 0.2692 | 0.6569 | 0.8487 | 0.00% |
| Char | Trigram | 2.1258 | 2.2503 | 8.38 | 3.0939 | 0.3795 | 0.7496 | 0.7591 | 0.00% |
| Char | Ensemble | **2.1008** | **2.1954** | **8.17** | **3.0573** | **0.3804** | **0.7546** | **0.7577** | 0.00% |
| Word | Unigram | 4.6996 | 4.8724 | 109.91 | — | 0.3510 | 0.4992 | 0.8689 | 4.43% |
| Word | Bigram | 4.3885 | 4.5641 | 80.52 | — | 0.4106 | 0.5432 | **0.6765** | 4.43% |
| Word | Trigram | 4.9903 | 5.3022 | 146.98 | — | 0.3893 | 0.5189 | 0.7150 | 4.43% |
| Word | Ensemble | **3.8327** | **3.9494** | **46.19** | — | **0.4349** | **0.6308** | 0.6855 | 4.43% |

Across every comparison below, loss is per-token negative log-likelihood $-\ln P(x_t \mid h_t)$ in nats (`include_eos=True`) and the subtraction direction is always $\Delta = L_A - L_B$, so negative values mean Model $A$ has lower loss than baseline Model $B$. Following Section 5's lossless rule, word BPB is omitted because the held-out word split has 4.43% `<UNK>` tokens, whereas character tokenization is lossless (0.00% `<UNK>`).

### Block-Level Paired Bootstrap, Paired t-Test, and Bonferroni Correction

Consecutive tokens inside a speech share speakers, vocabulary, and syntax, so treating all 83,132 characters or 34,766 words as independent samples understates variance. I therefore used the $B = 723$ held-out passages as the primary paired blocks. For each pair $(A, B)$, resampling block indices $(b_1, \dots, b_B)$ with replacement ($R = 10{,}000$ replicates, `SEED = 42`) keeps both models paired on the same sampled passages and extracts both 95% and Bonferroni simultaneous percentile intervals from the same replicate distribution:

$$\hat{\Delta}^{*(r)} = \frac{\sum_{i=1}^{B} w_{b_i}\bigl(L_A(b_i) - L_B(b_i)\bigr)}{\sum_{i=1}^{B} w_{b_i}}, \qquad t = \frac{\bar{d}}{s_d / \sqrt{B}}, \qquad d_b = L_A(b) - L_B(b)$$

Setting $w_b = n_b$ (block token count) gives the corpus token-level NLL difference (`Tok Δ`), while $w_b = 1$ gives the unweighted passage-mean difference (`Doc Δ`) tested by the two-sided paired $t$-test ($df = B - 1 = 722$). The paired $t$-test assumes paired block differences $d_1, \dots, d_B$ are approximately independent across passages and that the sampling distribution of $\bar{d}$ is approximately normal (justified by the CLT at $B = 723$). To control the family-wise error rate across all $K = 12$ pre-specified pairwise comparisons (6 character pairs plus 6 word pairs) at $\alpha = 0.05$, I applied Bonferroni correction ($\alpha_{\text{adj}} = 0.05 / 12 = 0.00417$, $p_{\text{adj}} = \min(1, 12 p)$) with matching $(1 - \alpha/12)$ simultaneous bootstrap intervals; per-tokenizer $K = 6$ adjusted $p$-values ($\alpha_{\text{adj}} = 0.00833$) are also saved in `pairwise_comparisons.csv`.

I expected pairing on identical passages to yield tight intervals, parametric $t$ intervals to agree closely with unweighted passage bootstrap intervals at $B = 723$, and hierarchical gaps (Ensemble vs. Bigram, Trigram vs. Bigram) to survive Bonferroni easily, while Char Ensemble vs. Char Trigram should stay statistically detectable yet practically small on the corpus metric `Tok Δ`.

| Tokenizer | Comparison ($A - B$) | Tok $\Delta$ | 95% Boot CI (Tok) | Bonf. CI ($K=12$) | Rel. PPL $\Delta$ | Doc $\Delta$ (Boot 95% CI) | Paired $t$ ($df=722$) | $p_{\text{adj}}$ ($K=12$) | Cohen $d_z$ | Prac. (Tok $\ge 0.05$) |
| --- | --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | :---: |
| Char | Ensemble − Trigram | −0.0251 | [−0.0281, −0.0223] | [−0.0294, −0.0208] | −2.5% | −0.0549 [−0.0606, −0.0495] | −19.33 | 2.4e−66 | −0.72 | No |
| Char | Ensemble − Bigram | −0.3878 | [−0.3959, −0.3796] | [−0.3994, −0.3759] | −32.1% | −0.3301 [−0.3451, −0.3144] | −42.71 | 1.1e−198 | −1.59 | Yes |
| Char | Ensemble − Unigram | −1.2701 | [−1.2861, −1.2559] | [−1.2925, −1.2497] | −71.9% | −1.3931 [−1.4164, −1.3705] | −117.95 | <1e−300\* | −4.39 | Yes |
| Char | Trigram − Bigram | −0.3627 | [−0.3726, −0.3526] | [−0.3769, −0.3478] | −30.4% | −0.2753 [−0.2947, −0.2554] | −27.35 | 1.6e−112 | −1.02 | Yes |
| Char | Trigram − Unigram | −1.2450 | [−1.2599, −1.2315] | [−1.2664, −1.2263] | −71.2% | −1.3382 [−1.3617, −1.3149] | −111.89 | <1e−300\* | −4.16 | Yes |
| Char | Bigram − Unigram | −0.8823 | [−0.8985, −0.8674] | [−0.9068, −0.8608] | −58.6% | −1.0629 [−1.0873, −1.0394] | −86.70 | <1e−300\* | −3.22 | Yes |
| Word | Ensemble − Trigram | −1.1576 | [−1.1926, −1.1257] | [−1.2083, −1.1097] | −68.6% | −1.3528 [−1.3972, −1.3086] | −59.49 | 1.9e−279 | −2.21 | Yes |
| Word | Ensemble − Bigram | −0.5558 | [−0.5775, −0.5348] | [−0.5876, −0.5246] | −42.6% | −0.6147 [−0.6382, −0.5914] | −51.77 | 3.8e−244 | −1.93 | Yes |
| Word | Ensemble − Unigram | −0.8669 | [−0.8865, −0.8481] | [−0.8955, −0.8403] | −58.0% | −0.9230 [−0.9483, −0.8978] | −72.25 | <1e−300\* | −2.69 | Yes |
| Word | Trigram − Bigram | +0.6018 | [+0.5743, +0.6303] | [+0.5622, +0.6421] | +82.5% | +0.7381 [+0.7012, +0.7761] | +38.62 | 9.5e−177 | +1.44 | Yes |
| Word | Trigram − Unigram | +0.2906 | [+0.2431, +0.3384] | [+0.2189, +0.3601] | +33.7% | +0.4298 [+0.3679, +0.4928] | +13.48 | 5.1e−36 | +0.50 | Yes |
| Word | Bigram − Unigram | −0.3112 | [−0.3452, −0.2768] | [−0.3596, −0.2598] | −26.7% | −0.3083 [−0.3498, −0.2669] | −14.62 | 1.6e−41 | −0.54 | Yes |

\*Entries shown as <1e−300 appear as `0.0` in `pairwise_comparisons.csv` because `2 * stats.t.sf(|t|, 722)` underflows float64 below ~1e−323 for $|t| \ge 72.25$.

![Block-level paired bootstrap 95% and Bonferroni simultaneous confidence intervals](results/section8/paired_bootstrap.png)

All 12 comparisons survive Bonferroni at both $K = 12$ and $K = 6$, and unweighted passage bootstrap intervals match parametric $t$ intervals to the fourth decimal place (for example, Word Ensemble − Bigram gives [−0.6382, −0.5914] by bootstrap vs. [−0.6381, −0.5914] by paired $t$). Held-out `test` also flips one ranking from validation: standalone Word Trigram performs worse than Word Unigram by +0.2906 nats (+33.7% perplexity, $p_{\text{adj}} = 5.1 \times 10^{-36}$), reversing its narrow 0.021-nat validation edge because later plays in the sequential `test` split introduce more unseen word pairs and raise the `<UNK>` rate from 3.51% to 4.43%. Meanwhile, on Char Ensemble − Trigram, the unweighted passage difference (−0.0549 nats, tested by `paired_t_test`) is more than double the corpus token-level difference (−0.0251 nats) because short passages contain a higher density of unseen character trigrams (such as new speaker names) where the ensemble's 3.8% bigram weight rescues standalone trigram's uniform 1/67 fallback. Because the 0.05-nat practical threshold is applied to the primary corpus metric `Tok Δ`, Char Ensemble − Trigram stays below threshold despite `Doc Δ` crossing 0.05. Pairing models on identical document blocks and reporting both token-weighted and document-weighted intervals exposes length skew before it can distort a leaderboard.

### Token Dependence: Autocorrelation and Variance Inflation

I hypothesized that per-token loss differences $\delta_t = \ell_{A,t} - \ell_{B,t}$ would show positive short-range autocorrelation (since an unfamiliar word or speaker header causes several consecutive hard transitions) and that block-level standard errors would grow well above the naive token-level SE ($M = 1$). Under i.i.d. tokens, $\hat{\rho}_k \approx 0$ at every lag $k \ge 1$ and the Variance Inflation Factor $\text{VIF}(M) = (\text{SE}_M / \text{SE}_1)^2$ stays near 1.0 across all block sizes; under positive dependence, $\text{VIF}(M)$ rises above 1.0 and shrinks the effective sample size $T_{\text{eff}} = T / \text{VIF}$ below the raw token count $T$. I computed `lag_autocorrelation` ($k = 1, \dots, 20$) on concatenated test passages and compared fixed-size non-overlapping block SEs ($M \in \{1, 10, 50, 200, 1000\}$) and Step 2's natural passage bootstrap SEs against $M = 1$.

| Pair | Unit | Block size $M$ | Blocks $B$ | SE (nats) | VIF $(\text{SE}_M/\text{SE}_1)^2$ | Effective tokens $T_{\text{eff}}$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Char: Ensemble − Trigram | Token ($M=1$) | 1 | 83,132 | 0.00083 | 1.00 | 83,132 |
| Char: Ensemble − Trigram | Fixed block | 50 | 1,662 | 0.00118 | 2.04 | 40,761 |
| Char: Ensemble − Trigram | Passage | 114.98 | 723 | 0.00147 | **3.17** | 26,186 |
| Char: Ensemble − Trigram | Fixed block | 1,000 | 83 | 0.00190 | 5.27 | 15,773 |
| Char: Trigram − Bigram | Token ($M=1$) | 1 | 83,132 | 0.00374 | 1.00 | 83,132 |
| Char: Trigram − Bigram | Passage | 114.98 | 723 | 0.00509 | **1.85** | 44,872 |
| Char: Trigram − Bigram | Fixed block | 1,000 | 83 | 0.00709 | 3.60 | 23,075 |
| Word: Ensemble − Bigram | Token ($M=1$) | 1 | 34,766 | 0.00869 | 1.00 | 34,766 |
| Word: Ensemble − Bigram | Passage | 48.09 | 723 | 0.01092 | **1.58** | 22,035 |
| Word: Ensemble − Bigram | Fixed block | 1,000 | 34 | 0.01240 | 2.03 | 17,092 |

![Loss-difference autocorrelation across lags and block-size variance inflation](results/section8/token_dependence.png)

Lag-1 autocorrelation is strongly positive on all three pairs (+0.316 for Char Ensemble − Trigram, +0.214 for Char Trigram − Bigram, +0.130 for Word Ensemble − Bigram), while Word Ensemble − Bigram dips to −0.081 at lag 2, echoing Section 1's alternating `word -> " " -> word` spacing pattern. At the natural passage scale, naive token-level SE underestimates uncertainty by $\sqrt{3.17} = 1.78\times$ on Char Ensemble − Trigram (shrinking 83,132 raw characters to 26,186 effective tokens), $1.36\times$ on Char Trigram − Bigram, and $1.26\times$ on Word Ensemble − Bigram. Notice that Char Ensemble − Trigram's passage VIF (3.17 at mean length 115) sits above fixed-block $M = 200$ (2.55): because passage lengths are heavily skewed and correlate with loss differences (short speeches have higher unseen-trigram spikes), intact passages retain speech-length heterogeneity that equal-size fixed blocks split and average out.

At $M = 1{,}000$, character VIF climbs further to 5.27 (Ensemble − Trigram) and 3.60 (Trigram − Bigram) even though lag-10 autocorrelation is near zero. Shuffling passage order before concatenation (averaged over 20 permutations) cuts those $M = 1{,}000$ VIFs nearly in half to 2.74 and 1.83, confirming that sequential play and scene drift across adjacent passages drives the extra character variance. On Word Ensemble − Bigram, by contrast, $M = 1{,}000$ leaves only $B = 34$ blocks (dropping 766 trailing tokens) and shuffling shifts its VIF only modestly from 2.03 to 1.64, so the word rise mainly reflects finite-block variance rather than scene drift. Resampling at the document or chapter level, rather than pooling tokens as i.i.d., is what keeps LM confidence intervals from collapsing by nearly 2× on long documents.

### Statistical Power and Required Sample Size

Under $H_1: \mu_d = \delta$ with passage-difference standard deviation $\sigma_d$, the two-sided normal-approximation power and minimum block count for target power $1 - \beta$ at level $\alpha$ are:

$$\text{Power}(B, \delta, \sigma_d, \alpha) = \Phi\!\left(\frac{|\delta|\sqrt{B}}{\sigma_d} - z_{1-\alpha/2}\right) + \Phi\!\left(-\frac{|\delta|\sqrt{B}}{\sigma_d} - z_{1-\alpha/2}\right), \qquad B_{\min} = \left\lceil\left(\frac{(z_{1-\alpha/2} + z_{1-\beta})\sigma_d}{|\delta|}\right)^2\right\rceil$$

Because Word passage differences are 4.2× noisier than Character passage differences ($\sigma_d = 0.3193$ for `Word: Ensemble vs. Bigram` vs. $\sigma_d = 0.0763$ for `Char: Ensemble vs. Trigram`), I expected Word comparisons to require roughly $4.2^2 \approx 17.5\times$ as many blocks to detect the same effect $\delta$, Bonferroni across $K = 12$ tests to inflate $B_{\min}$ by $(z_{1-0.05/24} + z_{0.80})^2 / (z_{0.975} + z_{0.80})^2 = 1.75\times$, and Monte Carlo paired $t$-tests to track the normal formula closely at moderate-to-large $B$ while dipping below it at small $B$ where Student-$t$ critical values are heavier-tailed than $z$. I evaluated $\delta \in \{0.005, 0.01, 0.02, 0.05, 0.10\}$ nats across $B \in [10, 1000]$ and ran 1,000-trial Monte Carlo paired $t$-test checks at both unadjusted $\alpha = 0.05$ and Bonferroni $\alpha / 12 = 0.00417$.

| Scenario ($\sigma_d$) | Effect $\delta$ (nats) | Cohen $d_z$ | $B_{\min}$ (80%, $\alpha=0.05$) | $B_{\min}$ (80%, Bonf. $K=12$) | Power at $B=723$ ($\alpha=0.05$) | Power at $B=723$ (Bonf. $K=12$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Char Ens vs. Tri (0.076) | 0.005 | 0.066 | 1,828 | 3,200 | 42.2% | 13.5% |
| Char Ens vs. Tri (0.076) | 0.010 | 0.131 | 457 | 800 | 94.1% | 74.5% |
| Char Ens vs. Tri (0.076) | 0.020 | 0.262 | 115 | 200 | 100.0% | 100.0% |
| Char Ens vs. Tri (0.076) | 0.050 | 0.655 | 19 | 32 | 100.0% | 100.0% |
| Word Ens vs. Bi (0.319) | 0.010 | 0.031 | 8,002 | 14,009 | 13.4% | 2.2% |
| Word Ens vs. Bi (0.319) | 0.020 | 0.063 | 2,001 | 3,503 | 39.2% | 11.9% |
| Word Ens vs. Bi (0.319) | 0.050 | 0.157 | 321 | 561 | 98.8% | 91.1% |
| Word Ens vs. Bi (0.319) | 0.100 | 0.313 | 81 | 141 | 100.0% | 100.0% |

![Analytical and Monte Carlo statistical power curves for alpha=0.05 and Bonferroni alpha/12](results/section8/power_curves.png)

At large sample sizes, the 1,000-trial Monte Carlo paired $t$-tests agree closely with the closed-form curves: under $\alpha = 0.05$, Char at $\delta = 0.01$ hits 17.5%, 53.5%, and 94.3% vs. 15.3%, 54.5%, and 94.1% theoretical at $B = 50, 250, 723$, and Word at $\delta = 0.05$ hits 17.1%, 66.3%, and 98.6% vs. 19.8%, 69.7%, and 98.8%; under Bonferroni $\alpha / 12$, Char ($\delta = 0.01, B = 723$) gives 74.9% vs. 74.5% and Word ($\delta = 0.05$) gives 33.6% vs. 34.9% at $B = 250$ and 92.3% vs. 91.1% at $B = 723$.

Where the closed-form $z$-formula visibly breaks down is at small $B \lesssim 40$, especially under Bonferroni $\alpha / 12$, because assuming known $\sigma_d$ ignores the heavier tails of the Student-$t_{B-1}$ distribution. At `Char: Ensemble vs. Trigram`, $\delta = 0.05$, and $B = 32$ (where the normal formula predicts 80.0% Bonferroni power), the Monte Carlo paired $t$-test reaches only 72.4% (matching exact noncentral-$t$ power, plotted as the open diamond below the orange dashed curve). To reach an exact 80% paired-$t$ power at $\delta = 0.05$, Char needs 21 blocks ($\alpha = 0.05$) and 36 blocks ($\alpha / 12$) instead of 19 and 32; at $\delta = 0.10$, it needs 7 and 13 instead of 5 and 8. Even accounting for that small-$B$ margin, our 723-passage test set easily resolves a 0.01-nat character difference (94.1% unadjusted, 74.5% Bonferroni) yet needs 321–561 passages just to detect a 0.05-nat word gain, which shows why running many-model ablation sweeps under FWER control requires sizing the held-out benchmark to the noisiest metric up front.

### McNemar's Test: Independent Units vs. Dependent Tokens

For paired binary top-1 correctness $(a_i, b_i) \in \{0, 1\}^2$ on $n$ independent items, McNemar's test examines only the discordant counts $n_{10}$ (Model $A$ right, $B$ wrong) and $n_{01}$ ($A$ wrong, $B$ right), with $m = n_{10} + n_{01}$. Under $H_0: p_{10} = p_{01}$, $n_{10} \mid m \sim \text{Binomial}(m, 0.5)$, giving an exact two-sided $p$-value $p_{\text{exact}} = \min\!\left(1, 2\sum_{k=0}^{\min(n_{10}, n_{01})} \binom{m}{k} 0.5^m\right)$ and continuity-corrected statistic $\chi^2 = (\max(0, |n_{10} - n_{01}| - 1))^2 / m$ with $p_{\chi^2} = \operatorname{erfc}(\sqrt{\chi^2/2})$. Both formulas match `scipy.stats.binomtest` and `scipy.stats.chi2.sf` to machine precision in `tests/test_validation.py`.

I hypothesized that positive token persistence would inflate McNemar's false-positive rate sharply under a true null because the variance of $n_{10} - n_{01}$ grows by $(1 + \rho)/(1 - \rho)$ for a stationary Markov chain with lag-1 persistence $\rho$, driving the nominal 5% Type-I error toward ~50% by $\rho = 0.8$ at fixed $n = 1{,}000$. On real held-out text, I expected sampling one random token per passage ($n = 723$) to restore unit independence at a steep loss of statistical power, while pooling all correlated tokens would mix a huge sample-size jump (115.0× on characters, 48.1× on words) with invalid intra-passage correlation. To separate power from correlation cleanly on the real test set, I compared three accuracy tests on the same four model pairs: (1) valid independent-unit McNemar on one seeded token per passage ($n = 723$), (2) a valid full-corpus passage-level paired $t$-test on per-passage Top-1 accuracies ($B = 723$, reported as $t$ and $t^2$ on the same $\chi^2_1$ scale), and (3) invalid naive all-token McNemar across all 83,132 character or 34,766 word targets.

| Synthetic regime ($n=1{,}000$, 500 trials) | $p_{10}, p_{01}$ | Persistence $\rho$ | Mean $\chi^2$ | Reject rate ($\chi^2$, $\alpha=0.05$) | Reject rate (exact, $\alpha=0.05$) |
| --- | --- | ---: | ---: | ---: | ---: |
| Independent $H_0$ | 0.15, 0.15 | 0.0 | 0.98 | **5.4%** | **5.4%** |
| Dependent Markov $H_0$ | 0.15, 0.15 | 0.3 | 1.71 | 12.8% | 12.8% |
| Dependent Markov $H_0$ | 0.15, 0.15 | 0.6 | 3.98 | 29.8% | 29.8% |
| Dependent Markov $H_0$ | 0.15, 0.15 | 0.8 | 8.35 | **48.0%** | **48.2%** |
| Independent $H_1$ | 0.18, 0.12 | 0.0 | 12.53 | 92.6% | 92.6% |

| Real test pair ($A$ vs. $B$) | Indep. 1/passage ($n=723$): $n_{10}, n_{01}$ | Indep. $\chi^2$ ($p_{\text{exact}}$) | Passage paired-$t$ ($B=723$): $t$ ($t^2$, $p$) | Naive all-token ($n$ ratio): $n_{10}, n_{01}$ | Naive $\chi^2$ (INVALID) |
| --- | --- | ---: | ---: | --- | ---: |
| Char: Ensemble vs. Trigram | 4, 0 | 2.25 (0.125) | +4.45 (19.79, 1.0e−5) | 148, 83 (115.0×) | 17.73 |
| Char: Trigram vs. Bigram | 107, 28 | 45.07 (4.4e−12) | +54.11 (2,927.4, 3.1e−256) | 12,226, 3,043 (115.0×) | 5,521.59 |
| Word: Ensemble vs. Bigram | 23, 7 | 7.50 (0.0052) | +17.04 (290.3, 5.8e−55) | 1,145, 309 (48.1×) | 479.52 |
| Word: Ensemble vs. Trigram | 85, 10 | 57.64 (5.8e−16) | +31.48 (990.8, 1.4e−137) | 2,297, 708 (48.1×) | 839.18 |

![McNemar Type-I error inflation under Markov dependence and real test set accuracy test comparison](results/section8/mcnemar_dependence.png)

In the controlled Markov simulation ($n = 1{,}000$ held fixed), McNemar holds its nominal 5% false-positive rate under independence (5.4% over 500 trials, mean $\chi^2 = 0.98 \approx 1$) and achieves 92.6% power on the $H_1$ check. Turning on positive persistence breaks Type-I error control cleanly: false positives jump to 12.8% at $\rho = 0.3$, 29.8% at $\rho = 0.6$, and 48.0% at $\rho = 0.8$, tracking the theoretical $(1+\rho)/(1-\rho)$ curve closely (sitting just below the uncorrected normal curve because of the −1 continuity correction).

On real test text, where $H_1$ holds for all four pairs, the three bars on the right panel separate sample size from dependence. Sampling 1 token per passage ($n = 723$) makes McNemar valid but throws away 99.1% of character tokens: on `Char: Ensemble vs. Trigram`, only $m = 4$ discordant tokens survive (`n10 = 4, n01 = 0`), where $2 \times 0.5^4 = 0.125 > 0.05$ makes rejecting $H_0$ mathematically impossible at $\alpha = 0.05$ regardless of the true gap. Using all tokens validly through a passage-level paired $t$-test confirms that the +0.09 percentage-point Top-1 accuracy gain is real ($t = 4.45$, $t^2 = 19.79$, $p = 1.0 \times 10^{-5}$). Naive all-token McNemar is still invalid because its variance denominator treats correlated tokens within each speech as independent (inflating `Char: Trigram vs. Bigram` to $\chi^2 = 5{,}521.6$ vs. full-corpus valid $t^2 = 2{,}927.4$ and `Word: Ensemble vs. Bigram` to 479.5 vs. 290.3; on `Word: Ensemble vs. Trigram`, passage-level $t^2 = 990.8$ sits slightly above naive $\chi^2 = 839.2$ because unweighted passage means give more weight to short passages where standalone Trigram struggles). McNemar's test therefore fits independent item-level benchmarks (such as one QA prompt or classification example per item), whereas full-corpus token accuracy on multi-token documents calls for block-level paired bootstrap or a passage-level paired $t$-test.

### Statistical Significance vs. Practical Importance

A tiny $p$-value answers only whether an observed gap is unlikely under sampling noise; it does not say whether the gain is worth extra model complexity or serving cost. Applying a concrete practical threshold of $|\Delta \text{NLL}| \ge 0.05$ nats/token on the primary corpus metric `Tok Δ` (roughly a 5% relative perplexity change) splits our 12 statistically significant held-out results into two clear groups.

Eleven pairs are both statistically significant and practically large. `Word: Ensemble − Bigram` cuts corpus NLL by −0.5558 nats (−42.6% perplexity, from 80.52 down to 46.19; +2.4 percentage points Top-1 accuracy; $p_{\text{adj}} = 3.8 \times 10^{-244}$), and `Char: Trigram − Bigram` cuts corpus NLL by −0.3627 nats (−30.4% perplexity, −0.528 BPB, +11.0 percentage points Top-1; $p_{\text{adj}} = 1.6 \times 10^{-112}$). Gains of that magnitude clearly justify the added model order or mixture weights.

By contrast, `Char: Ensemble − Trigram` is highly significant statistically ($t = -19.33$, $p_{\text{adj}} = 2.4 \times 10^{-66}$; 95% corpus bootstrap CI [−0.0281, −0.0223], well clear of zero; valid passage-level Top-1 $p = 1.0 \times 10^{-5}$) yet practically small on the corpus metric. It trims corpus NLL by only 0.0251 nats (−2.5% perplexity, from 8.38 to 8.17), lowers BPB by 0.0365 bits/byte, and lifts corpus Top-1 accuracy by less than 0.1 percentage point (37.95% to 38.04%). Even though unweighted `Doc Δ` (−0.0549 nats) crosses 0.05 because short passages have more unseen-trigram spikes, a 0.025-nat corpus improvement rarely justifies maintaining a multi-model ensemble if latency or memory matters. Large test sets routinely turn 0.005-nat or 0.1%-accuracy shifts into $p < 10^{-10}$ results, so pairing $p$-values with effect sizes (NLL, relative perplexity, BPB), block-level confidence intervals, and an explicit practical threshold prevents sample size alone from driving model selection.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec08_validation.py` (outputs in `results/section8/`).
