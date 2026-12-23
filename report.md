# Probabilistic Language Model from Scratch: Report

## 1. Tokenization and Statistical Analysis

### Data Split and Tokenization

I split Tiny Shakespeare (`data/raw/tiny-shakespeare.txt`, `karpathy/char-rnn` commit `370cbcd`) into passages at runs of two or more newlines, keeping the separators with their passages so joining the passages recovers the raw file byte for byte. Download commands and SHA-256 checksums for Tiny Shakespeare and the Section 7 Project Gutenberg book are in `README.md`. Before building any vocabulary, I split the 7,222 passages sequentially into 80% train, 10% validation, and 10% test:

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

Before computing eigenvalues, I expected every block to be positive semidefinite (making $\mathcal{L}$ convex), to have one zero eigenvalue from Softmax shift-invariance ($H^{(i)}\mathbf{1} = 0$), and to scale in curvature with the row frequency $c_i / N$. Since $\lambda_{\max}(\operatorname{diag}(p) - pp^\top) \le \frac{1}{2}$ (reached at a 50/50 split between two tokens), each block obeys $\lambda_{\max}(H^{(i)}) \le \frac{c_i}{2N}$. The bound gives a sufficient global step-size limit $\eta < \frac{4N}{\max_i c_i}$ of 26.38 for characters ($\max c_i/N = 0.1516$) and 10.87 for capped words ($\max c_i/N = 0.3680$).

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

| Tokenizer | MLE train NLL | GD train NLL | Gap | MLE val zero rate | GD val NLL | Mean prob on zero pairs | Min prob on zero pairs | Max $\lvert W_{i,j}\rvert$ |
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

With $\varepsilon > 0$, the target distribution shifts to $(1 - \varepsilon)\hat{P}_{\text{MLE}} + \frac{\varepsilon}{V} \ge \frac{\varepsilon}{V}$, giving a finite unique optimum (up to row-wise constant shifts) on observed rows. Every target has positive mass there, so the optimum can be represented with finite relative logits. I expected label smoothing to cap $\max |W_{i,j}|$ and raise the probability floor, while nudging unsmoothed validation NLL slightly upward if a simple bigram isn't overfitting.

Retraining both models with the same GD budgets across $\varepsilon \in \{0.0, 0.01, 0.05, 0.1, 0.2\}$:

| Tokenizer | $\varepsilon$ | Smoothed train loss | Unsmoothed train NLL | Unsmoothed val NLL | Val PPL | Max $\lvert W_{i,j}\rvert$ | Min prob (seen rows) |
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

I implemented the evaluation metrics in `src/probabilistic_lm/evaluation.py` and the Teacher Forcing vs. Autoregressive rollout diagnostics in `src/probabilistic_lm/context_shift.py`. All measurements use the validation split (722 passages, 104,802 UTF-8 bytes). The 723 test passages are reserved for Section 8. A `make_prob_fn(model)` wrapper converts `NGramModel` (where `<BOS>` has probability 0), `SoftmaxBigramModel` (whose $V \times V$ rows leave a tiny positive mass on `<BOS>`), and custom callables into length-$V$ probability vectors $p_t$.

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

All Monte Carlo estimators, Importance Sampling helpers, and stochastic gradient checks live in `src/probabilistic_lm/monte_carlo.py`, with unit tests cross-checked against hand calculations and `scipy.stats` in `tests/test_monte_carlo.py`. To keep the test split untouched while staying consistent with earlier sections, I reused two training-fitted models from Tiny Shakespeare with reproducible RNG streams derived from `SEED = 42`.

For sequence probability estimation and Importance Sampling, I used the Section 2 character trigram Bayesian model ($\alpha = 0.1$, $V = 68$) continuing Section 4's prompt `"ROMEO:\n"`. For any target sequence $w_{1:L}$, the exact probability is $p^* = \prod_{t=1}^{L} P(w_t \mid \text{prompt}, w_{<t})$.

For exact vs. stochastic gradients, I used the Section 3 character `SoftmaxBigramModel` ($V = 68$, 4,624 parameters) trained for 300 GD steps (`lr = 15.0`) on the first 50 training passages ($N = 8{,}544$ bigram pairs). Evaluating at a mid-training checkpoint avoids the degenerate $W = 0$ initialization, where every row is uniform $1/V$, every pair has the same gradient norm $\sqrt{1 - 1/V}$, and gradient-norm Importance Sampling collapses to uniform sampling.

### Law of Large Numbers, CLT, Bias, and Variance

I estimated $p^* = P(\text{"Th"} \mid \text{"ROMEO:\textbackslash n"}) = 0.087277$ across $N \in \{10, 100, 1000, 10000\}$ over 500 independent trials per sample size. Each draw produces $I_m = \mathbf{1}[s^{(m)} = \text{"Th"}] \sim \text{Bernoulli}(p^*)$ and sample mean $\hat{p}_N = \frac{1}{N}\sum_{m=1}^N I_m$.

In theory, $\hat{p}_N$ is unbiased ($\mathbb{E}[\hat{p}_N] - p^* = 0$), its variance decays as $p^*(1-p^*)/N$ (RMSE slope $-0.50$ on a log-log plot), and $Z_N = (\hat{p}_N - p^*) / \sqrt{p^*(1-p^*)/N}$ converges in distribution to $\mathcal{N}(0, 1)$. At $N = 10$, however, $Np^* = 0.87$ is small, so I expected heavy discreteness, visible right skew, and frequent zero estimates until $N \ge 100$.

| $N$ | Single trial $\hat{p}_N$ | Mean (500 trials) | Bias | Emp. var | Theory var | Emp. RMSE | Theory SE | Zero-hit rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.0000 | 0.08620 | −0.00108 | 7.93e-3 | 7.97e-3 | 0.08894 | 0.08925 | 39.8% |
| 100 | 0.0500 | 0.08810 | +0.00082 | 8.31e-4 | 7.97e-4 | 0.02880 | 0.02822 | 0.0% |
| 1,000 | 0.0750 | 0.08741 | +0.00013 | 8.90e-5 | 7.97e-5 | 0.00942 | 0.00893 | 0.0% |
| 10,000 | 0.0914 | 0.08744 | +0.00016 | 8.52e-6 | 7.97e-6 | 0.00292 | 0.00282 | 0.0% |

![LLN convergence trajectories and log-log Monte Carlo RMSE scaling](results/section6/lln_convergence.png)

The shaded band is a normal approximation at each sample size. Its coverage is unreliable at small $N$ and does not apply to the whole path at once.

![Standardized sampling distributions vs. standard normal across N](results/section6/clt_histograms.png)

Across all four sample sizes, bias stays close to zero, empirical variance drops by roughly 10× per decade, and the log-log RMSE slope is −0.494 against the theoretical −0.500. The small gap between empirical and theoretical variance at each $N$ reflects finite-trial sampling noise across 500 repeats. At $N = 10$, 39.8% of trials hit zero, leaving a coarse, right-skewed histogram that deviates sharply from $\mathcal{N}(0, 1)$. Once $N$ reaches 100 to 10,000, zero-hit trials vanish and the standardized histogram aligns closely with the standard normal curve. For pass@k and rollout-based LM evaluation, $O(1/\sqrt{N})$ convergence means cutting estimation error in half requires 4× as many samples, and normal approximations break down whenever expected hits $Np^*$ are near or below 1.

### Importance Sampling for Rare Sequence Probabilities

To test Importance Sampling where naive Monte Carlo struggles, I targeted a rarer 3-character continuation from the same prompt: $p^* = P(\text{"Not"} \mid \text{"ROMEO:\textbackslash n"}) = 0.007730$. Drawing $s^{(m)} \sim q$ with importance weight $w(s) = p(s)/q(s)$ gives the unbiased estimator $\hat{\mu}_{\text{IS}} = \frac{1}{N}\sum_{m=1}^N w_m f_m$. For an indicator $f(s) = \mathbf{1}[s = w^*]$, the exact IS variance is:

$$\text{Var}_q(\hat{\mu}_{\text{IS}}) = \frac{(p^*)^2}{N}\left(\frac{1}{q(w^*)} - 1\right)$$

I compared three proposals over 200 trials at each $N \in \{10, 100, 1000, 10000\}$: Naive MC ($q = p$, $q^* = 0.007730$), a tilted mixture proposal $q_t = 0.6\,p_t + 0.4\,\mathbf{1}[w = w_t^*]$ ($q^* = 0.189496$, 24.5× more target hits, weights bounded by $0.6^{-3} = 4.63$), and a mismatched temperature proposal ($T = 1.8$, which flattens next-token probabilities so $q^* = 0.002951$). By the closed-form variance equation, Tilted IS should cut variance by 30.0× relative to Naive MC while Mismatched $T = 1.8$ should inflate variance by 2.63×.

| Proposal | $N$ | IS mean | IS RMSE | Theory SE | Zero-hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive MC ($q = p$) | 10 | 0.00500 | 0.02612 | 0.02769 | 96.0% |
| Naive MC ($q = p$) | 100 | 0.00700 | 0.00828 | 0.00876 | 48.5% |
| Naive MC ($q = p$) | 1,000 | 0.00730 | 0.00255 | 0.00277 | 0.0% |
| Naive MC ($q = p$) | 10,000 | 0.00775 | 0.00090 | 0.00088 | 0.0% |
| Tilted IS ($\lambda = 0.4$) | 10 | 0.00781 | **0.00479** | 0.00506 | 10.0% |
| Tilted IS ($\lambda = 0.4$) | 100 | 0.00773 | **0.00163** | 0.00160 | 0.0% |
| Tilted IS ($\lambda = 0.4$) | 1,000 | 0.00771 | **0.00053** | 0.00051 | 0.0% |
| Tilted IS ($\lambda = 0.4$) | 10,000 | 0.00776 | **0.00018** | 0.00016 | 0.0% |
| Mismatched ($T = 1.8$) | 10 | 0.01048 | 0.05140 | 0.04493 | 96.0% |
| Mismatched ($T = 1.8$) | 100 | 0.00746 | 0.01420 | 0.01421 | 75.5% |
| Mismatched ($T = 1.8$) | 1,000 | 0.00752 | 0.00437 | 0.00449 | 4.5% |
| Mismatched ($T = 1.8$) | 10,000 | 0.00783 | 0.00142 | 0.00142 | 0.0% |

![Importance Sampling RMSE across N and N=1,000 estimate distributions](results/section6/importance_sampling.png)

At $N = 10$ and $N = 100$, Naive MC misses `"Not"` on 96.0% and 48.5% of trials. Tilted IS hits `"Not"` on 90% of trials even at $N = 10$, cuts empirical variance by 23× at $N = 1{,}000$ and 26× at $N = 10{,}000$ (tracking the 30.0× closed-form ratio within 200-trial noise), and reaches better accuracy with 100 draws (RMSE 0.00163) than Naive MC does with 1,000 draws (0.00255). Mismatched $T = 1.8$ stays unbiased on average, as shown by the overlapping histogram centers at $N = 1{,}000$, yet inflates empirical variance by 3.00× at $N = 1{,}000$ and 2.46× at $N = 10{,}000$ (straddling the theoretical 2.63×) because flattening the distribution sends mass away from `"Not"`. Post-training methods such as PPO, GRPO, and off-policy evaluation encounter this exact tradeoff: when a behavior policy drifts away from high-reward or target sequences, importance ratios $\pi_\theta / \pi_{\text{old}}$ inflate estimator variance, which motivates ratio clipping and KL penalties.

### Exact Full Gradient vs. Mini-Batch Stochastic Estimates

For the 50-passage character `SoftmaxBigramModel` ($N = 8{,}544$ pairs, training loss 2.4057), the exact full gradient $g_{\text{exact}} = \frac{1}{N}\sum_{n=1}^N g_n(W)$ has Frobenius norm $\|g_{\text{exact}}\|_F = 0.00478$. Each pair $n = (x_n, y_n)$ updates only row $x_n$ by $p_{x_n} - e_{y_n}$, so $\|g_n(W)\|_F^2 = \|p_{x_n} - e_{y_n}\|_2^2$. Under uniform mini-batch sampling of size $B$, the exact expected squared error $\mathbb{E}[\|\hat{g}_B - g_{\text{exact}}\|_F^2]$ is $\sigma^2 / B$ with replacement and $\frac{N - B}{N - 1}\cdot\frac{\sigma^2}{B}$ without replacement, where $\sigma^2 = \frac{1}{N}\sum_n \|g_n\|_F^2 - \|g_{\text{exact}}\|_F^2 = 0.8263$.

I swept $B \in \{1, 4, 16, 64, 256, 1024, 4096, 8544\}$ across 300 trials each, expecting exact $1/B$ scaling for $B \ll N$ and a drop to zero at $B = N$ under without-replacement sampling because of the finite-population correction $\frac{N - B}{N - 1}$.

| Batch size $B$ | With repl. MSE | With repl. theory | Without repl. MSE | Without repl. theory |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.83879 | 0.82633 | 0.82932 | 0.82633 |
| 4 | 0.20363 | 0.20658 | 0.20923 | 0.20651 |
| 16 | 0.05162 | 0.05165 | 0.05208 | 0.05156 |
| 64 | 0.01301 | 0.01291 | 0.01288 | 0.01282 |
| 256 | 0.00322 | 0.00323 | 0.00311 | 0.00313 |
| 1,024 | 0.000811 | 0.000807 | 0.000714 | 0.000710 |
| 4,096 | 0.000200 | 0.000202 | 0.000105 | 0.000105 |
| 8,544 ($N$) | 0.000096 | 0.000097 | **0.000000** | **0.000000** |

![Exact vs. mini-batch gradient variance and non-uniform gradient estimation](results/section6/gradient_variance.png)

Every empirical MSE matches its theoretical curve within 300-trial sampling noise. Both sampling modes stay nearly identical through $B = 256$. Without-replacement pulls ahead at $B = 1{,}024$ (12% lower MSE) and $B = 4{,}096$ (48% lower), then reaches zero MSE to numerical precision at $B = N$ while with-replacement retains 9.6e-5 error from duplicate draws. Even at $B = 64$, the gradient noise standard deviation ($\sqrt{0.0129} \approx 0.114$) is roughly 24× larger than $\|g_{\text{exact}}\|_F = 0.00478$, because after 300 GD steps the mean gradient is small compared to per-example gradient norms (mean 0.890). At a fixed checkpoint, the expected mini-batch update points along $-g_{\text{exact}}$. The large noise at $B = 64$ means an individual step can still raise the loss. Larger batches reduce that noise, and shuffling without replacement reduces it further when a batch covers a substantial share of the data.

### Non-Uniform Gradient Estimation

Under a non-uniform sampling distribution $q = (q_1, \dots, q_N)$, drawing $i_b \sim q$ and weighting each example by $1/(N q_{i_b})$ produces an unbiased gradient estimator $\hat{g}_{\text{IS}} = \frac{1}{B}\sum_{b=1}^B \frac{1}{N q_{i_b}} g_{i_b}(W)$ with exact variance:

$$\mathbb{E}\big[\|\hat{g}_{\text{IS}} - g_{\text{exact}}\|_F^2\big] = \frac{1}{B}\left(\frac{1}{N^2}\sum_{n=1}^{N}\frac{\|g_n\|_F^2}{q_n} - \|g_{\text{exact}}\|_F^2\right)$$

By Cauchy–Schwarz, $q_n^* \propto \|g_n\|_F$ minimizes this variance, while omitting the $1/(N q_n)$ weight estimates $\sum_n q_n g_n(W) \neq g_{\text{exact}}$ instead of the true gradient. I compared four schemes across $B \in \{16, 64, 256, 1024, 4096\}$ (300 trials each): Uniform ($q_n = 1/N$), Optimal IS ($q_n^* \propto \|g_n\|_F$ with $1/(N q_n)$), Biased non-uniform (same $q_n^*$ without $1/(N q_n)$), and Mismatched IS ($q_n \propto 1/\|g_n\|_F^2$, oversampling easy bigrams with IS weights). I expected Optimal IS to beat Uniform at every batch size, Mismatched IS to remain unbiased with roughly double the variance, and Biased non-uniform to level off once its fixed squared bias (0.000174, or bias norm 0.01318) overtook $O(1/B)$ variance.

| Scheme | $B = 64$ MSE (Theory) | $B = 1{,}024$ MSE (Theory) | $B = 4{,}096$ MSE (Theory) | $B = 4{,}096$ $\lVert\bar{g} - g\rVert_F$ |
| --- | ---: | ---: | ---: | ---: |
| Uniform ($q = 1/N$) | 0.01300 (0.01291) | 0.000803 (0.000807) | 0.000202 (0.000202) | 0.00084 |
| Optimal IS ($q \propto \lVert g_n\rVert_F$) | **0.01237** (0.01237) | **0.000772** (0.000773) | **0.000194** (0.000193) | 0.00086 |
| Biased non-unif (no $1/Nq$) | 0.01413 (0.01395) | 0.001027 (0.001035) | 0.000389 (0.000389) | **0.01324** |
| Mismatched IS ($q \propto 1/\lVert g_n\rVert_F^2$) | 0.02654 (0.02666) | 0.001664 (0.001666) | 0.000412 (0.000417) | 0.00119 |

Empirical MSE matches theory across all four schemes. For the three unbiased schemes, the trial-mean error $\|\bar{g} - g_{\text{exact}}\|_F$ shrinks steadily toward zero as $B$ grows (down to 0.00084–0.00119 at $B = 4{,}096$), while Mismatched IS inflates variance by 2.06×. Biased non-uniform stays pinned near $\|\bar{g} - g_{\text{exact}}\|_F \approx 0.0132$ (0.01507 at $B = 64$, 0.01320 at $B = 1{,}024$, and 0.01324 at $B = 4{,}096$, matching $\sqrt{0.0001738} = 0.01318$). By $B = 4{,}096$, that squared bias accounts for 45% of its MSE and makes it nearly twice as bad as Uniform (0.000389 vs. 0.000202).

Optimal IS reduces variance by only 4.2% here (0.7920 vs. 0.8263 single-sample variance), much smaller than the 23×–26× gain on rare-sequence IS. Because $\|g_{\text{exact}}\|_F^2 = 2.3\text{e-}5$ is tiny, the variance ratio between Uniform and Optimal IS reduces to $1 + \text{CV}(\|g_n\|_F)^2$. At this checkpoint, the training loss was 2.4057 nats and the per-example gradient norms had a CV of 0.208 (min 0.091, mean 0.890, max 1.310), giving $1 + 0.208^2 = 1.043$. A model with more variable per-example gradient norms can gain more from gradient-norm importance sampling. Whenever a training pipeline oversamples rare domains or hard tokens, reweighting by $1/(N q_i)$ (or explicitly accepting the shifted objective) is required to avoid drifting toward a biased optimum.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec06_monte_carlo.py` (outputs in `results/section6/`).

---

## 7. Ensemble Modeling, Calibration, and Distribution Shift

I fitted the same Bayesian unigram, bigram, and trigram models as in Sections 2 and 5 on the Tiny Shakespeare training split. The training vocabularies have 68 character IDs and 12,897 word IDs. I tuned one set of mixture weights per tokenizer on 722 Shakespeare validation passages and froze those weights before evaluating Jane Austen’s *Pride and Prejudice*. Removing the Gutenberg header and footer left 2,509 passages and 737,944 UTF-8 bytes. I encoded both corpora with the Shakespeare training vocabularies and reserved the Shakespeare test split for Section 8. I used the observed prefix for each prediction and included `<EOS>` among the targets. That gives 105,524 character and 43,946 word targets on validation, compared with 731,253 character and 284,011 word targets on Gutenberg.

### Weighted ensemble and validation tuning

With $p_{tm}=P_m(x_t\mid h_t)$ for model order $m$ and observed history $h_t$, the ensemble assigns the target probability $\sum_m w_m p_{tm}$, where $w_m\ge0$ and $\sum_m w_m=1$. The validation objective $-T^{-1}\sum_t\ln(\sum_m w_m p_{tm})$ is convex in the weights because the negative log is convex and its argument is linear in $w$. I started with equal weights and used EM. Each iteration gives model $m$ a share of the probability assigned to the observed target, then averages that share over the validation targets.

$$r_{tm}=\frac{w_m p_{tm}}{\sum_jw_jp_{tj}},\qquad w_m^{\mathrm{new}}=\frac{1}{T}\sum_t r_{tm}.$$

I expected a small gain from mixing character orders. The character trigram misses only 0.14% of validation contexts, so the bigram has relatively few chances to rescue it. On the word side, I expected the lower orders to carry more weight because 9.39% of trigram contexts are unseen. The learned weights bear out that contrast. All NLLs in this table are in nats per token.

| Tokenizer | EM weights $(w_1,w_2,w_3)$ | EM | Equal | Unigram | Bigram | Trigram |
| --- | --- | --- | --- | --- | --- | --- |
| Char | (0.000, 0.038, 0.962) | 2.0194 | 2.3291 | 3.3341 | 2.4861 | 2.0272 |
| Word | (0.140, 0.453, 0.407) | 3.6327 | 3.6814 | 4.6088 | 4.1688 | 4.5877 |

![Validation NLL by model and validation-tuned EM weights](results/section7/ensemble_weights.png)

The best standalone character model is only 0.0078 nats behind the mixture. A uniform mixture gives the unigram a third of the probability mass and does substantially worse. For words, the bigram has the largest weight and the trigram still gets 40.7%, even though its standalone validation loss is close to the unigram’s. The mixture improves by 0.5361 nats over the bigram. A model can contribute useful conditional predictions on some histories even when its average loss is higher. Since EM sees the validation targets during fitting, I use the validation loss to describe interpolation and the frozen Gutenberg scores to examine transfer. Interpolating language models lets the strongly predictive contexts of a higher-order model contribute alongside the broader coverage of lower orders.

### Within-model and between-model variance

Fix a history and define $X=\mathbf 1[x_t=v]$. I used `e` for characters and `the` for words. Draw the component index $M$ with probabilities $w_m$. If $p_m=P_m(X=1\mid h)$, then $E[X\mid M=m]=p_m$ and $\operatorname{Var}(X\mid M=m)=p_m(1-p_m)$. The law of total expectation gives $\bar p=\sum_m w_m p_m$. Applying the law of total variance to the same indicator gives

$$\bar p(1-\bar p)=\underbrace{\sum_m w_m p_m(1-p_m)}_{\text{within model}}+\underbrace{\sum_m w_m(p_m-\bar p)^2}_{\text{between models}}.$$

I expected the within-model term to dominate ordinary contexts and the between-model share to rise when the orders assign very different probabilities. If all orders agree on $p_m$, the between-model term is zero even when each order is uncertain. The figure gives the share of each stacked bar attributed to between-model disagreement. I also averaged the two terms over positions in each corpus, then divided mean between-model variance by mean total variance. Averaging a share at each position would give equal influence to contexts with tiny total variance and contexts where the indicator itself varies a great deal. The ratio of corpus averages answers how much of the total conditional variance across positions comes from the model draw.

![Within-model and between-model variance for `e` and `the`](results/section7/total_variance.png)

The clearest example is `xz`. The character trigram has never seen that context and gives `e` its uniform fallback probability, $1/67$. The bigram gives `e` probability 0.748 after `z`. That gap makes the between-model share 48.0%, even with only 3.8% of the mixture weight on the bigram. After `th`, the two weighted orders give more similar predictions and the share is 0.2%. Averaged across full corpora, the share is around 0.5% for `e` on both splits and about 1.9% on validation and 1.7% on Gutenberg for `the`. The extreme `xz` example shows what disagreement can reveal at an individual prediction. The corpus averages show why I would also keep the ordinary next-token uncertainty when using model disagreement as a diagnostic.

### Choosing an order per passage or per token

Holding the order fixed means drawing $M$ once per passage. Step-level mixing draws an order independently with the same weights at each position. Their passage probabilities are

$$P_{\mathrm{seq}}(x_{1:L})=\sum_m w_m\prod_{t=1}^L p_{tm},\qquad P_{\mathrm{step}}(x_{1:L})=\prod_{t=1}^L\sum_m w_m p_{tm}.$$

With a single target the expressions coincide. For a longer passage, one very small component probability can spoil the product for that component. I expected step-level mixing to have lower corpus loss, especially on words, because a word trigram can handle a familiar phrase well and then need help from lower orders just a few positions later. I computed the sequence mixture with log-sum-exp. With $\ell_m=\sum_t\ln p_{tm}$, the posterior after seeing the passage is $P(M=m\mid x)=\exp(\ln w_m+\ell_m-\ln P_{\mathrm{seq}}(x))$.

| Tokenizer and split | Best single | Sequence | Step | Mean posterior (uni, bi, tri) | Mean max posterior | Step wins (passages) |
| --- | --- | --- | --- | --- | --- | --- |
| Char · Val | 2.0272 | 2.0267 | 2.0194 | (0.000, 0.015, 0.985) | 0.997 | 51.4% |
| Char · Gutenberg | 2.2565 | 2.2535 | 2.2481 | (0.007, 0.049, 0.943) | 0.998 | 77.8% |
| Word · Val | 4.1688 | 4.0978 | 3.6327 | (0.135, 0.701, 0.164) | 0.970 | 93.5% |
| Word · Gutenberg | 4.8008 | 4.8055 | 4.3422 | (0.836, 0.152, 0.012) | 0.970 | 99.0% |

![Corpus loss and distribution of per-passage loss differences](results/section7/step_vs_sequence.png)

On word validation, the step mixture gains 0.4651 nats per token over the sequence mixture. The Gutenberg gap is 0.4632 nats. The sequence posterior puts 83.6% mean mass on the unigram on Gutenberg, while the step mixture can still borrow probability from context models on familiar strings. The NLL columns are in nats per token, and the two posterior columns average across passages. The step-wins column counts passages with lower step loss. On character validation, the step mixture wins 51.4% of passages despite a lower corpus loss. When one order dominates throughout a passage, the sequence mixture can pay its weight penalty $-\ln w_m$ once and then benefit from that order’s predictions across the passage. The word histogram plots the difference in nats per target for each passage, with positive values favoring the step mixture. That comparison keeps long passages from filling the plot merely because they contain more opportunities for a gain. The corpus loss still weights those passages by their target counts. This is the reason to consider the time scale at which model expertise changes when choosing how to combine language models.

### Calibration and the cost of rejecting a prediction

I grouped the maximum predicted probability $c_t=\max_v P(v\mid h_t)$ into ten equal-width bins. Within each bin I compared the mean confidence to the observed fraction of correct greedy predictions, including a seeded uniform draw on ties. Expected calibration error is the weighted mean of the absolute bin gaps, $\mathrm{ECE}=\sum_b(|B_b|/T)|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|$. The accuracy column below uses expected Top-1 credit over ties. That gives a slightly different number from the seeded greedy accuracy used to compute the reliability curves and costs.

| Tokenizer and split | Model | Mean confidence | Top-1 accuracy | ECE |
| --- | --- | --- | --- | --- |
| Char · Val | Trigram | 0.4089 | 0.3898 | 0.0215 |
| Char · Val | Ensemble | 0.4016 | 0.3901 | 0.0173 |
| Char · Gutenberg | Trigram | 0.3700 | 0.3503 | 0.0235 |
| Char · Gutenberg | Ensemble | 0.3639 | 0.3558 | 0.0256 |
| Word · Val | Trigram | 0.3498 | 0.4141 | 0.0646 |
| Word · Val | Ensemble | 0.3353 | 0.4453 | 0.1100 |
| Word · Gutenberg | Trigram | 0.2983 | 0.3529 | 0.0658 |
| Word · Gutenberg | Ensemble | 0.3013 | 0.4192 | 0.1179 |

I expected mixing to help calibration on validation. This happened for characters, where ECE fell from 0.0215 to 0.0173. The word ensemble improved accuracy and NLL while making confidence worse by this measure. On validation, mean confidence was 0.3353 and expected Top-1 was 0.4453. Mixing a peaked distribution with flatter lower-order predictions can keep the same highest-ranked token and lower its probability. On Gutenberg, the word ensemble’s bin from 0.4 to 0.5 had 76.6% accuracy with mean confidence 0.452. The probability was useful for ranking the token predictions and too low as an estimate of correctness in that bin.

Gutenberg produced errors in both directions for the character ensemble. In the confidence bin from 0.8 to 0.9, the mean prediction was 0.844 and accuracy was 63.8%. In the lowest bin, from 0.0 up to 0.1, mean confidence was only 0.029 and accuracy reached 27.5%. A uniform unseen-trigram distribution leaves all targets tied. The 3.8% bigram weight can break those ties in favor of a likely next character while moving little total mass to the winner. That mechanism can produce useful predictions at low confidence. The bin pools several histories, so its accuracy alone does not identify how many of its correct predictions came from resolving those ties.

For the reject rule, a correct prediction costs zero, an incorrect one costs $C_{\rm err}=1$, and rejection costs $C_{\rm rej}=0.35$. If confidence is calibrated, the expected cost of accepting is $C_{\rm err}(1-c_t)$, so accepting costs no more than rejecting when $c_t\ge 1-C_{\rm rej}/C_{\rm err}=0.65$. I compared that threshold with the lowest observed cost on each split’s threshold grid (spacing 0.01). The empirical minimum uses the outcomes on the split in question and serves as a reference for evaluating the Bayes rule.

| Ensemble and split | Always accept | Always reject | Bayes coverage | Bayes selective acc. | Bayes cost | Empirical threshold | Empirical cost | Cost gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Char · Val | 0.6099 | 0.3500 | 0.1659 | 0.7635 | 0.3312 | 0.69 | 0.3298 | 0.0013 |
| Char · Gutenberg | 0.6442 | 0.3500 | 0.1167 | 0.6974 | 0.3445 | 0.67 | 0.3440 | 0.0005 |
| Word · Val | 0.5547 | 0.3500 | 0.2514 | 0.9362 | 0.2780 | 0.36 | 0.2712 | 0.0069 |
| Word · Gutenberg | 0.5808 | 0.3500 | 0.2236 | 0.8887 | 0.2966 | 0.36 | 0.2809 | 0.0157 |

![Ensemble reliability and accept/reject cost on validation and Gutenberg](results/section7/calibration_accept_reject.png)

At the Bayes threshold, the word ensemble accepts 22.4% of Gutenberg predictions and gets 88.9% of those right. The empirical curve bottoms out at 0.36, with cost 0.2809 against 0.2966 at the Bayes threshold. That larger threshold gap is consistent with the word model’s underconfidence. In the cost plots the circles mark the empirical minima, the stars mark the Bayes-threshold costs, and the horizontal dotted line is the cost of always rejecting. I would evaluate the confidence of a system on its deployment domain before using that confidence to send a prediction to a human or to another model.

### Distribution shift from Shakespeare to Austen

I expected unseen contexts to hurt the higher orders most, and the frozen word ensemble to lose less than its bigram and trigram components. Gutenberg has 0.91% character `<UNK>` and 7.74% word `<UNK>` targets before adding `<EOS>`. Those unknowns prevent reconstructing the original text, so full-corpus Gutenberg bits per byte is invalid for either tokenizer. In the table, each cell gives validation followed by Gutenberg. Token NLL weights passages by target count. Document NLL gives every passage equal weight. The ensemble has no single context order, so its unseen-context cell is blank.

| Tokenizer and model | Token NLL | Doc NLL | PPL | Top-1 | Brier | ECE | Unseen context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Char · Unigram | 3.334 / 3.338 | 3.523 / 3.823 | 28.05 / 28.17 | 0.152 / 0.168 | 0.945 / 0.935 | 0.001 / 0.017 | 0.00% / 0.00% |
| Char · Bigram | 2.486 / 2.707 | 2.496 / 3.031 | 12.01 / 14.98 | 0.264 / 0.247 | 0.853 / 0.872 | 0.009 / 0.024 | 0.00% / 0.90% |
| Char · Trigram | 2.027 / 2.256 | 2.016 / 2.539 | 7.59 / 9.55 | 0.390 / 0.350 | 0.742 / 0.788 | 0.022 / 0.024 | 0.14% / 2.05% |
| Char · Ensemble | 2.019 / 2.248 | 2.000 / 2.505 | 7.53 / 9.47 | 0.390 / 0.356 | 0.741 / 0.787 | 0.017 / 0.026 |   |
| Word · Unigram | 4.609 / 4.801 | 4.698 / 5.421 | 100.36 / 121.60 | 0.365 / 0.407 | 0.860 / 0.835 | 0.021 / 0.062 | 0.00% / 0.00% |
| Word · Bigram | 4.169 / 5.326 | 4.055 / 6.051 | 64.63 / 205.52 | 0.419 / 0.373 | 0.664 / 0.723 | 0.044 / 0.063 | 3.46% / 7.67% |
| Word · Trigram | 4.588 / 5.693 | 4.490 / 6.481 | 98.27 / 296.82 | 0.414 / 0.353 | 0.689 / 0.755 | 0.065 / 0.066 | 9.39% / 18.49% |
| Word · Ensemble | 3.633 / 4.342 | 3.534 / 4.940 | 37.81 / 76.88 | 0.445 / 0.419 | 0.669 / 0.721 | 0.110 / 0.118 |   |

![NLL and ECE on Shakespeare validation and Gutenberg](results/section7/domain_shift.png)

For the word trigram, unseen contexts rise from 9.39% to 18.49% and perplexity climbs from 98.27 to 296.82. The word mixture rises from 37.81 to 76.88 and still beats the best standalone word model on Gutenberg. The validation word bigram has a slightly lower Brier score than the ensemble, even though the ensemble has lower NLL. The scores weigh different errors in the predicted probabilities. Unigram loss changes much less because it makes a single prediction distribution independent of the history. Its Top-1 accuracy even rises on both tokenizations. The unigram predicts a space, so more space targets can raise Top-1 even while the probabilities on the rest of the text give higher NLL. A change from dramatic dialogue to prose can alter token frequencies as well as the usefulness of histories. With one corpus on each side, the comparison leaves those influences entangled. Reporting unseen contexts alongside loss and calibration helps show where a transferred language model is still useful and where its probability estimates have started to fail.

*Reproduce with* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec07_ensemble.py`.

---

## 8. Statistical Validation on Held-Out Test Data

I evaluated the frozen unigram, bigram, trigram, and ensemble models on 723 passages from the sequential Shakespeare test split. The vocabularies and model counts came from training. The smoothing constants from Section 2 and the EM weights from Section 7 were fixed before this evaluation. Negative log-likelihood (NLL) is measured in nats per target, with `<EOS>` included. There were 83,132 character targets and 34,766 word targets. The character tokenizer is lossless here. Word tokenization maps 4.43% of the non-`<EOS>` targets to `<UNK>`, so word BPB is undefined under the lossless rule from Section 5.

The ensemble had the lowest corpus NLL for both tokenizers, at 2.1008 for characters and 3.8327 for words. I use $A-B$ throughout for loss differences, so a negative value favors $A$. A model that wins on corpus NLL can still narrow or lose its lead on another metric. For instance, the word bigram had slightly lower Brier loss (0.6765) than the word ensemble (0.6855). The full metrics are in [test_summary.csv](results/section8/test_summary.csv).

### Paired bootstrap and paired loss test

I expected the large gaps between model orders to survive a multiple-testing correction and the character ensemble to have a smaller edge over the character trigram. Both models in each comparison score the same passages. Pairing keeps the difficulty of a speech shared between the two losses. Resampling individual targets would break up runs of related predictions within a speech. I used a passage as the block and treated blocks as independent for inference. Neighboring speeches can still share a scene or speaker, so this is a working assumption for this split.

Let $d_b=L_A(b)-L_B(b)$ be the difference of mean NLLs on passage $b$, and let $n_b$ be its number of targets. For each of 5,000 bootstrap replicates I sampled $B=723$ passage indices $b_i$ with replacement and computed the token-weighted corpus difference (Tok $\Delta$):

$$\hat{\Delta}^{*}=\frac{\sum_{i=1}^{B} n_{b_i}d_{b_i}}{\sum_{i=1}^{B} n_{b_i}}.$$

The two intervals for a pair use the same draws, with percentile tails at $\alpha/2$ and $\alpha/(2K)$. The paired $t$ test uses the unweighted passage mean (Doc $\Delta=\bar d$) and the statistic $t=\bar d/(s_d/\sqrt B)$, with $B-1=722$ degrees of freedom. The reported family has $K=6$ loss comparisons, so the Bonferroni cutoff is $0.05/6\approx0.00833$ and $p_{\mathrm{adj}}=\min(1,6p)$. This family is narrower than the 12 contrasts examined in the earlier analysis. Interpret these adjusted values within the six reported contrasts.

| Pair ($A-B$) | Tok $\Delta$ | 95% Tok CI | Bonferroni Tok CI | Doc $\Delta$ | Doc $t$ ($p_{\mathrm{adj}}$) |
| --- | ---: | --- | --- | ---: | ---: |
| Char Ensemble − Trigram | −0.0251 | [−0.0280, −0.0224] | [−0.0291, −0.0216] | −0.0549 | −19.33 (1.19e−66) |
| Char Trigram − Bigram | −0.3627 | [−0.3723, −0.3525] | [−0.3754, −0.3491] | −0.2753 | −27.35 (8.24e−113) |
| Char Bigram − Unigram | −0.8823 | [−0.8988, −0.8669] | [−0.9045, −0.8613] | −1.0629 | −86.70 (underflow) |
| Word Ensemble − Bigram | −0.5558 | [−0.5776, −0.5350] | [−0.5852, −0.5280] | −0.6147 | −51.77 (1.88e−244) |
| Word Trigram − Bigram | +0.6018 | [+0.5746, +0.6302] | [+0.5659, +0.6403] | +0.7381 | +38.62 (4.75e−177) |
| Word Trigram − Unigram | +0.2906 | [+0.2429, +0.3401] | [+0.2290, +0.3545] | +0.4298 | +13.48 (2.53e−36) |

![Token-weighted paired bootstrap intervals and the practical band](results/section8/paired_bootstrap.png)

All six Doc tests reject after adjustment, and all six token-weighted intervals exclude zero. The surprise was the word trigram. On validation it led the word unigram by 0.021 nats, and on test it trailed by 0.2906 nats. The later test passages have a higher `<UNK>` rate (4.43% against 3.51% in validation). Sparse word contexts are one plausible reason why the trigram has trouble carrying its validation advantage over to this split. The split leaves that cause open. For a benchmark that will be used on later texts, the ranking on held-out passages is part of the evidence for choosing the order.

### Token dependence

I expected positive short-lag autocorrelation in the loss differences, since neighboring predictions can encounter the same unfamiliar word or recurring speaker cue. I concatenated the passage-level sequences to inspect lags 1 through 12, so the diagnostic includes the joins between passages. I compared standard errors from contiguous blocks of 1, 10, 50, 200, and 500 targets, discarding leftover targets for each fixed size. For passages I used the standard deviation of the token-weighted bootstrap replicates above. If the target losses were independent and had similar variances, the equal-block variance inflation factor $\mathrm{VIF}=(\mathrm{SE}_{M}/\mathrm{SE}_{1})^2$ would stay near one. The quantity $T/\mathrm{VIF}$ expresses the observed precision on the scale of independent targets.

| Pair | Unit | Size (mean for passages) | SE (nats) | VIF | Effective targets |
| --- | --- | ---: | ---: | ---: | ---: |
| Char Ensemble − Trigram | Target | 1 | 0.00083 | 1.00 | 83,132 |
| Char Ensemble − Trigram | Fixed block | 200 | 0.00132 | 2.55 | 32,589 |
| Char Ensemble − Trigram | Fixed block | 500 | 0.00163 | 3.89 | 21,374 |
| Char Ensemble − Trigram | Passage | 114.98 | 0.00146 | 3.14 | 26,450 |
| Word Ensemble − Bigram | Target | 1 | 0.00869 | 1.00 | 34,766 |
| Word Ensemble − Bigram | Fixed block | 200 | 0.01082 | 1.55 | 22,462 |
| Word Ensemble − Bigram | Fixed block | 500 | 0.01177 | 1.83 | 18,953 |
| Word Ensemble − Bigram | Passage | 48.09 | 0.01074 | 1.53 | 22,767 |

![Autocorrelation of loss gaps and standard-error inflation by block size](results/section8/token_dependence.png)

Lag 1 was positive for both comparisons (0.316 for characters, 0.130 for words). Words dipped to −0.081 at lag 2. Alternation between words and standalone spaces could contribute to that pattern. For the character contrast, the passage-level SE was about 1.77 times the single-target SE. The VIF at 500 targets was larger still. Those blocks can span several related speeches, and the fixed-size blocks and variable-length passages also group the data differently. For model comparisons on text, the nominal number of predictions can greatly overstate the information available for an error bar.

### Power for passage-mean differences

I used the two ensemble comparisons to ask how much text would be needed to detect a specified Doc effect $\delta$. With passage-difference SD $\sigma_d$, put $\lambda=|\delta|\sqrt B/\sigma_d$ and $z=z_{1-\alpha/2}$. For a two-sided normal approximation the power at $B$ passages is $\Phi(\lambda-z)+\Phi(-\lambda-z)$. The planning estimate for 80% power rounds up $[(z+z_{0.80})\sigma_d/|\delta|]^2$, using the nearer rejection tail. I plugged in the SD measured on this test set as a sensitivity exercise. I expected the higher-variance word contrast to need many more passages for the same size effect.

| Pair | Doc effect (nats) | Blocks at $\alpha$ | Blocks at $\alpha/6$ | Power at 723, $\alpha$ | Power at 723, $\alpha/6$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Char Ensemble − Trigram | 0.01 | 457 | 705 | 94.1% | 81.2% |
| Char Ensemble − Trigram | 0.02 | 115 | 177 | 100.0% | 100.0% |
| Char Ensemble − Trigram | 0.05 | 19 | 29 | 100.0% | 100.0% |
| Word Ensemble − Bigram | 0.01 | 8,002 | 12,346 | 13.4% | 3.6% |
| Word Ensemble − Bigram | 0.02 | 2,001 | 3,087 | 39.2% | 17.0% |
| Word Ensemble − Bigram | 0.05 | 321 | 494 | 98.8% | 94.2% |

![Normal-approximation power at alpha 0.05 and the Bonferroni cutoff](results/section8/power_curves.png)

The word SD was 0.3193 against 0.0763 for characters. Squaring their ratio gives roughly 17.5 times the passage count at the same target power, before rounding. For a word gap of 0.05 nats, the Bonferroni cutoff raises the estimate from 321 to 494 passages. At the test size, a 0.01-nat word gap would be hard to distinguish from noise even before adjustment. The normal calculation can be optimistic with very few passages because Student's $t$ has heavier tails. For planning a comparison on new text, I would use pilot passages to estimate the SD and size the test for the smaller effects I want to detect.

### McNemar and accuracy

For a pair of Top-1 decisions on one target, $n_{10}$ counts cases only $A$ gets right and $n_{01}$ counts cases only $B$ gets right. Under equal marginal accuracy and independent units, $n_{10}$ conditional on $m=n_{10}+n_{01}$ follows $\mathrm{Binomial}(m,\tfrac12)$. The exact two-sided $p$ doubles the lower binomial tail at $\min(n_{10},n_{01})$, capped at one. The continuity-corrected statistic is $\max(0,|n_{10}-n_{01}|-1)^2/m$ for $m>0$.

I simulated 500 sequences of 1,000 paired decisions per regime. The chain starts from the state probabilities and copies the preceding state with probability $\rho$, otherwise drawing a fresh state. Under $H_0$, $p_{10}=p_{01}=0.15$. The difference score for one decision is $+1$, $-1$, or zero, with lag-$k$ correlation $\rho^k$. The asymptotic variance multiplier is $1+2\sum_{k=1}^\infty \rho^k=(1+\rho)/(1-\rho)$. I expected higher persistence to raise the mean naive $\chi^2$ and the false-positive rate even though both models retain equal marginal accuracy.

![Synthetic McNemar null rejection and mean chi-square against asymptotic reference curves](results/section8/mcnemar_dependence.png)

The continuity-corrected test rejected 5.4% of independent null sequences and 48.0% of null sequences at $\rho=0.8$. The mean statistic rose from 0.98 to 8.35, near asymptotic references one and nine. Finite sequence length, the continuity correction, and simulation variation can account for differences from the reference curves. Under the independent alternative ($p_{10}=0.18$, $p_{01}=0.12$), rejection was 92.6%. The exact binomial version also over-rejected under dependence because it uses the same independence assumption. The five regimes are in [mcnemar_synthetic.csv](results/section8/mcnemar_synthetic.csv).

For real text I sampled one uniform target per passage, including `<EOS>`, and used the same targets for both models in each pair. This gives each passage one vote and avoids within-passage clusters. The independence of different passages is still an assumption. I expected few discordances for the character ensemble and trigram because their overall Top-1 rates are close.

| Pair | $n_{10}$ | $n_{01}$ | Corrected $\chi^2$ | Exact $p$ |
| --- | ---: | ---: | ---: | ---: |
| Char Ensemble − Trigram | 2 | 0 | 0.50 | 0.500 |
| Char Trigram − Bigram | 109 | 28 | 46.72 | 1.74e−12 |
| Word Ensemble − Bigram | 24 | 6 | 9.63 | 0.00143 |

Only two sampled decisions distinguish the character ensemble from the trigram, so the result supplies little evidence of an accuracy gap. Using every target in a naive McNemar test would group dependent decisions and change the weighting toward long speeches. Even with independent targets, a true accuracy gap tends to produce a larger statistic at larger sample sizes, so comparing real-text statistics from the two sample sizes cannot isolate dependence. For full-text accuracy I would resample the paired passages and recompute a token-weighted accuracy gap.

### Practical size of the loss differences

I used an absolute corpus gap of 0.05 nats per target as a practical threshold, about a 5% relative perplexity change since $\mathrm{PPL}_A/\mathrm{PPL}_B=e^{\Delta_{\mathrm{Tok}}}$. Five of the six reported pairs cross that threshold. The word ensemble lowers perplexity from 80.52 to 46.19 over the word bigram. The character ensemble changes it from 8.38 to 8.17 over the trigram and raises Top-1 accuracy by 0.095 percentage points. Its average passage gain, 0.0549 nats, is larger than its corpus gain, 0.0251 nats, because length weighting pulls the measured gain toward zero here. The corpus interval is narrow and sits inside the practical band. On a latency-sensitive character model, I would weigh that corpus gain against serving an extra mixture.

*Reproduce with base seed 42.* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec08_validation.py` (raw results in [results/section8](results/section8/)).
