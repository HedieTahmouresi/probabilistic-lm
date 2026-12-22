# Probabilistic Language Model from Scratch: Report

## 1. Tokenization and Statistical Analysis

### Data Split and Tokenization

I split Tiny Shakespeare (`data/raw/tiny-shakespeare.txt`, `karpathy/char-rnn` commit `370cbcd`) into passages on blank lines (`\n\n`), keeping each blank-line separator at the end of its passage so concatenating the passages reproduces the raw file byte-for-byte. Download commands and SHA-256 checks for Tiny Shakespeare and the Section 7 Project Gutenberg book are in `README.md`. Before building any vocabulary, I split the 7,222 passages sequentially into 80% train, 10% validation, and 10% test:

| Split | Passages | Characters | Share of corpus |
| --- | ---: | ---: | ---: |
| Train | 5,777 | 928,183 | 83.2% |
| Validation | 722 | 104,802 | 9.4% |
| Test | 723 | 82,409 | 7.4% |

All Section 1 vocabularies and statistics come from the unpadded training split only (deterministic, no `<BOS>`/`<EOS>` padding).

Both tokenizers live in `src/probabilistic_lm/tokenization.py` and are lossless (joining their tokens recovers the exact input string):
- Character tokenizer (`tokenize_chars`): splits text with `list(text)`.
- Word tokenizer (`tokenize_words`): matches `[A-Za-z]+(?:['’][A-Za-z]+)*|\d+|\s+|.` so words with apostrophes (`know't`, `we'll`), numbers, whitespace runs, and punctuation are all kept intact.

Each vocabulary reserves `0 = <BOS>`, `1 = <EOS>`, and `2 = <UNK>`, with training tokens starting at ID `3` in descending frequency order. Starting in Section 2, `add_boundaries(token_ids, order)` prepends `(order - 1)` `<BOS>` tokens and appends one `<EOS>`. Any sequence that emits `<UNK>` is no longer lossless, which matters for Bits per Byte in Section 5.

### Marginal Statistics and Passage Lengths

| Tokenizer | Training tokens | Vocabulary size (source types) | Mean length (tokens) | Length variance (tokens²) | Token entropy $H(X)$ (bits) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character | 928,183 | 65 | 160.67 | 48,997.76 | 4.7744 |
| Word | 378,977 | 12,894 | 65.60 | 8,128.38 | 6.5319 |

Space (`" "`) is the most frequent token in both views: 141,628 times (15.26%) at the character level and 141,597 times (37.36%) as its own token at the word level. Passage lengths have huge variance because Shakespeare mixes short one-line replies with long monologues.

![Training passage length ECDF](results/section1/passage_lengths.png)

### Within-Passage Dependence Across Lags

For lags $k \in \{1, 2, 3, 4, 5, 6, 8, 10\}$, I collected all within-passage pairs $(x_i, x_{i+k})$ on the training set and computed $H(Y \mid X)$, mutual information $I(X; Y) = H(Y_{\text{lag } k}) - H(Y \mid X)$, and indicator covariance $\text{Cov}(\mathbf{1}[X=x], \mathbf{1}[Y=y]) = P(x, y) - P(x)P(y)$ for each tokenizer's top two tokens: `(" ", "e")` for characters and `(" ", "\n")` for words.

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

At character lag 1, $P(\text{" "}, \text{"e"}) = 0.002059$ and $P(\text{"e"} \mid \text{" "}) = 0.013408$, well below the 8.54% overall share of `"e"`, giving a negative covariance (-0.011130) because English words rarely start with `"e"`. At word lag 1, `" "` and `"\n"` can never appear next to each other because `\s+` merges adjacent whitespace, so $P(\text{" "}, \text{"\n"}) = 0$ and the covariance is -0.021588.

![Mutual information and conditional entropy across lags](results/section1/lag_mi.png)

My hypothesis was that nearby tokens share much more information than distant ones. In theory, for a short-memory text process, $I(X_t; X_{t+k})$ should decay toward 0 as $k$ grows while $H(Y \mid X)$ approaches the right-marginal entropy $H(Y_{\text{lag } k})$. At the character level, that holds cleanly: MI falls from 1.2266 bits at lag 1 to 0.0412 bits at lag 10. One detail to watch is that $H(Y \mid X) + I(X; Y)$ equals $H(Y_{\text{lag } k})$ rather than the full-corpus $H(X)$—at character lag 10, $4.5491 + 0.0412 = 4.5903$ bits, 0.1841 bits below $H(X) = 4.7744$ because shifting right by $k$ drops the first $k$ tokens of every passage (mostly uppercase speaker headers like `FIRST CITIZEN:`) and passages shorter than $k + 1$.

The word-level curve does not decay monotonically: MI spikes at even lags (2.7791 at lag 2, 1.8983 at lag 4, 1.4914 at lag 6) and stays at 1.1693 bits even at lag 10. Two things cause this difference from theory. First, because whitespace is its own token, sequences alternate `word -> " " -> word -> " " -> word`, so even lags pair words with words while odd lags mostly pair words with spaces or punctuation. Second, with 12,894 word types spread over ~322k–373k pairs, plug-in empirical MI has upward finite-sample bias on a large sparse contingency table. For NLP modeling, this shows how tokenization shapes local context: with separate space tokens, a word bigram often conditions only on `" "`, so you need at least a trigram to condition one word directly on the previous word.

### Zipf's Law

Ranking the 12,876 letter-based training words by frequency and fitting OLS to $\log_{10}(\text{frequency})$ vs. $\log_{10}(\text{rank})$ over ranks 10–1,000 gives a slope of -1.0380 and $R^2 = 0.9945$.

![Zipf's law log-log rank-frequency plot](results/section1/zipf.png)

I expected Shakespeare's word frequencies to follow Zipf's inverse power law ($f(r) \propto r^{-s}$ with $s \approx 1$, slope near -1 on a log–log plot). Overall the fit is very close to linear across ranks 10–1,000, but the data dips below the fitted line at ranks 1–25 and flattens into discrete steps at counts 1, 2, and 3 in the tail. That happens because unweighted OLS over integer ranks 10–1,000 puts ~10× more points in ranks 100–1,000 than in ranks 10–99, while a ~379k-token corpus naturally has low-count plateaus at the tail and speaker names/function words bend the head. In NLP, this heavy tail means a large fraction of words are rare or unseen in training, which is why smoothing, priors, vocabulary caps, or subword/character models are necessary.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec01_tokenization.py` (outputs in `results/section1/`).

---

## 2. Statistical N-Gram Language Models

### Model Setup and Unseen-Context Rule

In `src/probabilistic_lm/count_models.py` (`NGramModel`), I implemented sparse unigram, bigram, and trigram models for both tokenizers using one unified formula:

$$P(w \mid c) = \frac{\text{count}(c, w) + \text{pseudocount}}{\text{total}(c) + V \cdot \text{pseudocount}}$$

Here $V$ counts predictable targets (`<EOS>`, `<UNK>`, and all source tokens; `<BOS>` is context-only, so $V = 67$ for characters and $V = 12,896$ for words). The estimators set $\text{pseudocount} = 0$ for MLE, $\alpha - 1$ for MAP (Dirichlet mode, $\alpha \ge 1$), and $\alpha$ for Bayesian Predictive (Dirichlet mean, $\alpha > 0$).

When a context $c$ was never seen in training ($\text{total}(c) = 0$), Bayesian Predictive and MAP ($\alpha > 1$) return the symmetric Dirichlet prior $1/V$ (with the same $1/V$ tie-break for MAP at $\alpha = 1$). Since $0/0$ is undefined for MLE, `NGramModel` uses suffix backoff for MLE: unseen trigrams back off to bigrams and then to unigrams.

### 18-Combination Comparison on Validation

I evaluated all 18 combinations (2 tokenizers × 3 orders × 3 estimators) on the 722 validation passages using a shared prior $\alpha = 2.0$ so MAP (pseudocount 1) and Bayesian (pseudocount 2) are distinct:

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

Going in, I hypothesized that higher n-gram orders would lower NLL (since in the true distribution $H(X_t \mid X_{t-1}, X_{t-2}) \le H(X_t \mid X_{t-1}) \le H(X_t)$) and that MAP/Bayesian smoothing would fix MLE's infinite NLL on unseen pairs. That happened for characters (NLL drops 3.33 $\to$ 2.49 $\to$ 2.04–2.07, while MLE fails with $\infty$ on bigrams and trigrams), but the **opposite** happened for words at $\alpha = 2.0$: Bayesian perplexity jumps from 100.36 (unigram) to 338.20 (bigram) to 1,167.37 (trigram), while MLE hits 18.40% zero probabilities on word trigrams.

The reason is the prior mass term $V \cdot \alpha$ in the denominator. For characters, $67 \times 2 = 134$ is tiny next to typical counts. For words, $12,896 \times 2 = 25,792$ swamps small bigram and trigram counts and flattens them toward uniform, and 9.39% of validation word trigram contexts are completely unseen (getting uniform $1/12,896$, NLL $= 9.46$). In NLP, add-1 or add-2 smoothing works for small alphabets but breaks down on large word vocabularies unless $\alpha$ is scaled down with $V$.

### Prior Strength $\alpha$, Data Size, and Rare Tokens

Sweeping $\alpha \in [10^{-5}, 10]$ for the Bayesian models shows the full U-shaped tradeoff:

![Validation NLL across Dirichlet prior strengths](results/section2/prior_sensitivity.png)

| Model | Best $\alpha$ on validation | Best Val NLL | Best Val Perplexity |
| --- | ---: | ---: | ---: |
| Character 1-gram | 0.00001 | 3.3341 | 28.05 |
| Character 2-gram | 0.5 | 2.4861 | 12.01 |
| Character 3-gram | 0.1 | 2.0272 | 7.59 |
| Word 1-gram | 2.0 | 4.6088 | 100.36 |
| Word 2-gram | 0.001 | 4.1688 | 64.63 |
| Word 3-gram | 0.001 | 4.5877 | 98.27 |

Dropping $\alpha$ to 0.001 ($V\alpha \approx 12.9$) cuts word bigram perplexity from 338.20 down to 64.63 (beating the unigram's 100.36) and word trigram from 1,167.37 to 98.27. Pushing $\alpha$ lower to $10^{-5}$ hurts again (word 2-gram rises to 4.3191 and 3-gram to 5.1275) because unseen next words in seen contexts get tiny probabilities. Word trigram still trails bigram at $\alpha = 0.001$ because its 9.39% unseen contexts fall back to uniform $1/V$ rather than backing off to a bigram. Character unigram has 0% unseen targets, so its curve stays flat at 3.3341 and approaches MLE as $\alpha \to 0$.

Growing the training set from 1% (57 passages) to 100% (5,777 passages) at `DATA_SIZE_ALPHA = 1.0`—holding the 100%-train vocabulary fixed so NLL values stay on the same target space $V$—reduces both validation NLL and unseen contexts:

![Validation NLL and unseen-context rate vs. training set size](results/section2/data_size_effect.png)

At 1% data, character trigram (NLL 2.98, 7.57% unseen) actually loses to character bigram (2.75), then overtakes it by 5% data (2.55 vs. 2.62). Word trigram unseen contexts fall from 39.3% at 1% data to 9.4% at 100% data.

Bucketing word bigram validation targets by training frequency at $\alpha = 2.0$ shows where probability mass moves:

![Word bigram mean assigned probability by frequency bucket](results/section2/rare_tokens.png)

| Frequency bucket | Validation targets | MLE mean prob (zero rate) | MAP ($\alpha=2$) mean prob | Bayesian ($\alpha=2$) mean prob |
| --- | ---: | ---: | ---: | ---: |
| Unseen (`0 / UNK`) | 1,519 | 0.000000 (100.0%) | 0.000023 | 0.000031 |
| Rare (1–5) | 1,514 | 0.000038 (5.7%) | 0.000031 | 0.000034 |
| Medium (6–50) | 3,328 | 0.000358 (2.5%) | 0.000216 | 0.000185 |
| Frequent (>50) | 37,585 | 0.421670 (2.4%) | 0.060398 | 0.037395 |

In theory, as $N \to \infty$, unseen contexts vanish and $V\alpha$ becomes negligible so MLE, MAP, and Bayesian estimates converge. My hypothesis was that smaller $\alpha$ and more data would lower NLL while smoothing would lift unseen and rare words at the expense of frequent ones. That holds overall, with one subtle twist: at $\alpha = 2.0$, smoothing lifts the 1,519 unseen `<UNK>` targets off zero and cuts the rare-bucket zero rate from 5.7% to 0%, yet the *mean* probability of rare (1–5) words dips slightly (0.000038 MLE $\to$ 0.000031 MAP / 0.000034 Bayesian) because $V\alpha = 25,792$ shrinks observed small-count contexts more than $+1/+2$ adds, while frequent tokens drop sharply from 0.422 to 0.060 / 0.037. Because ~379k word tokens across 12,896 types is still far from the asymptotic regime, practical statistical LMs use hierarchical backoff or interpolation (like Section 7's ensemble) instead of one flat symmetric Dirichlet prior.

### Frozen vs. Adaptive Multi-Token Bayesian Prediction

Multiplying frozen predictive probabilities uses fixed training counts $n_{c, w}$ at every step. Adaptive Bayesian prediction updates temporary counts $\Delta_{c, w}$ in the active context after each observed token, giving the exact ordered Dirichlet–Multinomial joint probability:

$$P_{\text{adaptive}}(y_1, \dots, y_T \mid \mathcal{D}_{\text{train}}) = \prod_{t=1}^{T} \frac{n_{c_t, y_t} + \Delta_{c_t, y_t} + \alpha}{N_{c_t} + \Delta_{c_t} + V\alpha}$$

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

I expected posterior updates to help whenever a sequence repeats tokens in the same context and do nothing when no context repeats. Theoretically, this is a Pólya urn: seeing $(c, y)$ once increases $y$'s future probability in context $c$, while slightly lowering the probability of *other* tokens in context $c$ because the denominator grows by 1. The controlled checks confirm this (`"zzzzzzzz"` and `"abababab"` gain probability; bigram `"abcdefgh"` has exact 0 difference). On validation passages, adaptive scoring improves mean log-probability for every model, with a much larger average gain for words (+2.10 nats/passage on word bigram) than characters (+0.04 nats/passage).

Why the big gap and the two-sided histogram? Real text is bursty—a speech reuses the same rare words and character names (often `<UNK>`) several times—and sparse word contexts shift much faster after +1 count than huge character contexts, creating the large positive tail (+1 to +100+ nats). On short passages without repeated rare pairs, the growing denominator slightly lowers adaptive log-probability, producing the small negative cluster left of zero. In NLP, this is the basic idea behind cache language models and local adaptation to a document's topic.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec02_ngrams.py` (outputs in `results/section2/`).

---

## 3. Trainable Softmax Bigram Model

### Model Setup, Vocabulary Cap, and Loss

In `src/probabilistic_lm/softmax_bigram.py` (`SoftmaxBigramModel`), I parameterized a bigram model with a $V \times V$ logit matrix $W$, where row $i$ holds the unnormalized next-token scores after context $i$. Unlike Section 2, $W$ keeps all $V$ IDs (including `<BOS>` at index 0) in both rows and columns, matching standard neural LMs; training pushes the `<BOS>` column negative since `<BOS>` never occurs as a target, and decoding masks `<BOS>` to $-\infty$ when generating.

For characters I used the full vocabulary ($V = 68$, 0.00% `<UNK>`, 933,960 train pairs, 105,524 val pairs). For words, a dense $12{,}897 \times 12{,}897$ float64 matrix would take 1.3 GB before gradients, so I capped the vocabulary to the top 1,000 training words ($V = 1{,}003$, 7.7 MB, 384,754 train pairs, 43,946 val pairs) and mapped the rest to `<UNK>`. That produces 9.52% train / 11.01% val token `<UNK>` rates (9.37% / 10.83% of bigram targets including `<EOS>`). Since collapsing rare words into one `<UNK>` token makes prediction easier, this capped word NLL cannot be compared directly to Section 2's full-vocabulary word models.

With temperature $T > 0$, stable Softmax subtracts the row maximum $m = \max_k(z_k / T)$ before exponentiating:

$$\text{softmax}\!\left(\frac{z}{T}\right)_j = \frac{\exp(z_j / T - m)}{\sum_{k=1}^{V} \exp(z_k / T - m)}$$

For $N$ pairs $\{(x_n, y_n)\}_{n=1}^N$ and label smoothing $\varepsilon \in [0, 1)$, let $q_n(j) = (1 - \varepsilon)\mathbf{1}[j = y_n] + \frac{\varepsilon}{V}$. The cross-entropy loss and analytical gradient are:

$$\mathcal{L}_\varepsilon(W) = -\frac{1}{N}\sum_{n=1}^{N}\sum_{j=1}^{V} q_n(j)\log P_W(j \mid x_n), \qquad \frac{\partial \mathcal{L}_\varepsilon}{\partial W_{i,j}} = \frac{1}{N}\sum_{n:\,x_n = i}\big(P_W(j \mid i) - q_n(j)\big)$$

Because a bigram depends only on one previous token, summing over pairs is algebraically identical to aggregating training counts once into $C \in \mathbb{R}^{V \times V}$ (with row sums $c_i = \sum_j C_{i,j}$):

$$\frac{\partial \mathcal{L}_\varepsilon}{\partial W_{i,j}} = \frac{c_i P_W(j \mid i) - \tilde{C}_{i,j}}{N}, \qquad \tilde{C}_{i,j} = (1 - \varepsilon)C_{i,j} + \frac{\varepsilon}{V}c_i$$

`loss_and_grad(x, y)` computes the pair-level gradient directly, `fit_sgd` applies the same update in place on active batch rows via `np.add.at`, and `fit_gd` uses `loss_and_grad_from_counts(C)` (unit tests verify both match to 1e-12). Setting the gradient to zero shows that at $\varepsilon = 0$, $P_W(j \mid i) = C_{i,j} / c_i = \hat{P}_{\text{MLE}}(j \mid i)$ on every seen context.

### Gradient Checking and Hessian Inspection

Comparing the analytical gradient against central finite differences ($h = 10^{-5}$):

| Check | Entries checked | Max abs error | Max rel error |
| --- | ---: | ---: | ---: |
| Toy model ($V = 5$, pair-level) | 25 (all) | 2.19e-11 | 3.40e-9 |
| Character model ($V = 68$, count matrix) | 12 (random) | 4.13e-11 | 1.27e-3 |

The 1.27e-3 relative error on one character entry comes from dividing ~4e-11 finite-difference noise by a tiny gradient on a rare coordinate; absolute error stays around 4e-11.

Because context rows do not interact in the loss, the full $V^2 \times V^2$ Hessian is block-diagonal with one $V \times V$ block per row:

$$H^{(i)} = \frac{\partial^2 \mathcal{L}}{\partial W_{i,:}^2} = \frac{c_i}{N}\big(\operatorname{diag}(p_i) - p_i p_i^\top\big)$$

Each block is a scaled categorical covariance matrix, so $H^{(i)} \succeq 0$ (making $\mathcal{L}$ convex), and $H^{(i)}\mathbf{1} = 0$ from Softmax shift-invariance. On a random $V = 5$ toy model (25 × 25 Hessian), $\lambda_{\min} = -8.67 \times 10^{-18}$ (zero up to floating-point rounding), $\lambda_{\max} = 0.0641$, and 5 eigenvalues are zero (one per row).

Three character rows after 1,000 GD steps show how sharply curvature varies with token frequency:

| Context group | Token | Count $c_i$ | Weight $c_i / N$ | $\lambda_{\max}$ (trained) | Worst-case bound $\frac{c_i}{2N}$ | Safe row LR $< \frac{4N}{c_i}$ | Non-zero condition ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequent | `' '` | 141,628 | 0.1516 | 1.97e-2 | 7.58e-2 | 26.38 | 594.1 |
| Medium | `'O'` | 4,141 | 0.0044 | 6.22e-4 | 2.22e-3 | 902.16 | 43.7 |
| Rare | `'$'` | 1 | 1.07e-6 | 1.61e-8 | 5.35e-7 | 3,735,840 | 1.02 |

![Character row-Hessian spectra by context frequency](results/section3/hessian_spectrum.png)

My hypothesis was that every block would be PSD with one zero eigenvalue and curvature proportional to $c_i / N$. Theoretically, $\lambda_{\max}(\operatorname{diag}(p) - pp^\top) \le \frac{1}{2}$ (attained at a 50/50 split between two tokens), so $\lambda_{\max}(H^{(i)}) \le \frac{c_i}{2N}$, which puts the global GD stability limit $\eta < 2/\lambda_{\max}$ at 26.38 for character ($\max c_i/N = 0.1516$) and 10.87 for capped word ($\max c_i/N = 0.3680$). Empirically, $\lambda_{\max}$ spans six orders of magnitude from 1.97e-2 (`' '`) down to 1.61e-8 (`'$'`), staying below the worst-case bound because `' '` spreads mass across many starting letters (starting at $\frac{c_i}{NV} = 2.23\times 10^{-3}$ at uniform $W=0$, peaking near a 50/50 split, and shrinking back toward 0 if a row becomes nearly deterministic). For NLP training, this uneven curvature explains why a single global GD step size safe for `' '` barely moves rare tokens—motivating mini-batch SGD and per-parameter adaptive optimizers like Adam.

### Full-Batch GD vs. Mini-Batch SGD

Using step sizes safely below the Hessian bounds, I ran full-batch GD (`lr = 20.0`, 1,000 steps, 0.79s on char; `lr = 8.0`, 400 steps, 24.27s on word) against mini-batch SGD (`SEED = 42`) at batch sizes 64, 512, and 4,096:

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

I expected full-batch GD to decrease smoothly while mini-batch SGD made much faster progress per pass over the dataset. In theory, convex GD with $\eta < 2/\lambda_{\max}$ decreases monotonically, while mini-batch SGD trades gradient variance for $N/B$ updates per epoch (bouncing in a small noise neighborhood under a constant learning rate unless the learning rate decays). Empirically, 5 epochs of $B=64$ SGD on character (2.4969 val NLL) beats 1,000 steps of GD (2.5150), and 3 epochs of $B=64$ SGD on word (2.9964) beats 400 steps of GD (3.6120) by over 0.61 nats.

One surprise was that capped word validation NLL is 0.15–0.21 nats *lower* than training NLL in every run (e.g., 3.6120 vs. 3.8237 for GD). Checking the context counts explains why: 83.4% of validation pairs come from frequent contexts ($\text{count} > 500$) vs. 80.8% in training (mostly because `<UNK>` is 10.8% of validation contexts vs. 9.4% in train), and frequent contexts converge far faster than rare ones. In real NLP workloads, taking many noisy mini-batch steps per epoch beats waiting for full-corpus gradients even on convex problems.

### Comparison with Empirical MLE and Zero Probabilities

Comparing the GD-trained Softmax models against empirical MLE $\hat{P}_{\text{MLE}}$:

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

I expected the learned probabilities to match MLE closely on frequent contexts while staying strictly positive on zero-count transitions. Theoretically, when $\varepsilon = 0$, any pair with $C_{i,j} = 0$ pushes $W_{i,j} \to -\infty$, so exact MLE is only reached in the limit with infinite logits; after any finite number of steps, $\exp(W_{i,j}) > 0$ prevents zero probabilities. The bucket table confirms the Hessian prediction: frequent character contexts match MLE tightly (TV 0.0166, KL 0.0173), while rare and medium word contexts have barely moved from uniform (TV $\approx 0.99$). As a result, MLE gets infinite validation NLL (0.14% char / 0.38% word zero pairs) while finite-step GD keeps minimum probabilities at 1.81e-4 (char) and 2.45e-5 (word). In NLP, stopping gradient training early acts like implicit smoothing—without it or explicit regularization, unregularized Softmax logits eventually drift toward $-\infty$ and recreate MLE's zero-probability problem.

### Temperature Scaling

Evaluating the GD-trained models across $T \in [0.25, 3.0]$ on validation NLL and mean predictive entropy (nats):

![Validation NLL and predictive entropy vs. temperature](results/section3/temperature_scaling.png)

| Model | $T = 0.25$ NLL (ent.) | $T = 0.90$ NLL (ent.) | $T = 1.00$ NLL (ent.) | $T = 1.50$ NLL (ent.) | $T = 3.00$ NLL (ent.) | Best $T^*$ on val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Character | 4.7103 (0.738) | 2.5184 (2.397) | **2.5150** (2.570) | 2.6549 (3.248) | 3.1855 (3.975) | **1.0** |
| Word (cap 1,000) | 7.3269 (0.920) | **3.5594** (3.823) | 3.6120 (4.338) | 4.1898 (6.119) | 5.4400 (6.862) | **0.9** |

I expected smaller $T$ to sharpen predictions (entropy $\to 0$) and larger $T$ to flatten them toward uniform (entropy $\to \log V$: 4.22 nats char, 6.91 nats word), with optimal validation NLL near $T = 1.0$ for a converged cross-entropy model. Entropy climbs monotonically on both models, and character peaks right at $T^* = 1.0$ (2.5150). On the under-trained 400-step word GD model, however, $T^* = 0.9$ improves validation NLL from 3.6120 to 3.5594 (PPL 37.04 $\to$ 35.14) because many word rows are still too close to uniform initialization and sharpening slightly compensates for under-training. In NLP, temperature scaling gives a cheap one-scalar way to fix global under- or over-confidence without retraining, and controls generation randomness in Section 4.

### Label Smoothing

Retraining both models with the same GD budgets for $\varepsilon \in \{0.0, 0.01, 0.05, 0.1, 0.2\}$ and evaluating unsmoothed validation NLL:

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

My hypothesis was that label smoothing would cap logit growth and raise the minimum probability floor, while hurting unsmoothed validation NLL slightly if the bigram isn't overfitting. Theoretically, any $\varepsilon > 0$ shifts the optimum to $(1 - \varepsilon)\hat{P}_{\text{MLE}} + \frac{\varepsilon}{V} \ge \frac{\varepsilon}{V}$, giving a finite unique optimum (up to row shifts) so logits cannot diverge. Empirically, raising $\varepsilon$ from 0 to 0.20 shrinks $\max |W_{i,j}|$ (8.01 $\to$ 5.29 char; 10.53 $\to$ 8.29 word) and lifts the minimum seen-row probability by ~10×, while unsmoothed validation NLL increases monotonically (2.5150 $\to$ 2.6259 char; 3.6120 $\to$ 3.7889 word). Unlike large neural networks that overfit training targets, a finite-step bigram has very low unseen-pair rates (0.14% char, 0.38% capped word), so spreading probability uniformly across all $V$ tokens costs more on common transitions than it saves on rare ones. In NLP, label smoothing is mainly helpful to keep logits bounded and curb overconfidence in over-parameterized models.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec03_softmax_bigram.py` (outputs in `results/section3/`).

---

## 4. Text Generation and Decoding

### Decoding Setup

I implemented all six decoding methods in `src/probabilistic_lm/decoding.py` behind `make_logit_fn(model)` (raw `W[ctx]` for `SoftmaxBigramModel`, `log(p)` with `-inf` for zeros on `NGramModel`, or any custom callable). Every strategy is scored on the exact same untempered, unmasked sequence log-probability:

$$S(w_{1:L}) = \sum_{t=1}^{L} \log P_{\text{model}}(w_t \mid \text{prompt}, w_{<t})$$

Before selection or sampling, `mask_logits` sets disallowed tokens to $-\infty$ (`<BOS>` always banned, `<UNK>` banned by default, `<EOS>` banned while `step < min_new_tokens`). On the masked logits $z_t$:
- **Greedy:** $\hat{w}_t = \arg\max_w z_{t,w}$.
- **Beam Search (width $B$):** keeps the top-$B$ partial sequences ranked by $S(w_{1:t}) / t^{\gamma}$ ($\gamma = 0$ unnormalized sum, $\gamma = 1$ mean per token).
- **Random / Temperature Sampling:** draws $w_t \sim p_T = \text{softmax}(z_t / T)$ ($T = 1$ for Random).
- **Top-$k$ Sampling:** keeps the top $k$ tokens under $p_T$ and renormalizes.
- **Top-$p$ (Nucleus) Sampling:** keeps the smallest sorted prefix with cumulative mass $\ge p$ under $p_T$ and renormalizes.

For the fair same-length comparison, I set `min_new_tokens = max_new_tokens = L` ($L = 160$ chars for char trigram, $L = 50$ tokens for word bigram) starting from `"ROMEO:\n"`.

### Brute-Force Optimality Counterexample

`build_counterexample_model()` defines a 3-token (`a`, `b`, `c`), 2-step Markov model: step 1 has probabilities $[0.40, 0.35, 0.25]$, and step 2 has $[0.35, 0.35, 0.30]$ after `a`, $[0.50, 0.25, 0.25]$ after `b`, and $[0.90, 0.05, 0.05]$ after `c`. Enumerating all $3^2 = 9$ sequences (probabilities sum to 1.0000):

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

My hypothesis was that committing to the top token at step 1 would trap both Greedy and a narrow beam before seeing a much stronger step-2 transition. Theoretically, Greedy keeps only `a` (0.40) and caps out at 0.1400, Beam($B=2$) keeps `a` and `b` but prunes `c` (capping at 0.1750), and only $B \ge 3$ or brute force keeps `c` alive to find `ca` (0.2250). Exact enumeration matches this hierarchy strictly: $0.1400 < 0.1750 < 0.2250$. Because full search over $V^L$ sequences is intractable for real vocabularies, NLP systems rely on Beam Search as a heuristic—it beats Greedy often, but gives no optimality guarantee once an optimal prefix is pruned early.

### Six-Strategy Comparison and Probability vs. Perceived Quality

I compared all six families on my best validation-tuned Section 2 Bayesian models: character trigram ($\alpha = 0.1$, $L = 160$) and word bigram ($\alpha = 0.001$, $L = 50$), averaging stochastic methods over 20 seeds (42–61). As an approximate reference, I also scored the first $L$ tokens of real validation passages with length $\ge L$ ($n = 213$ char, $n = 267$ word; note that real passages start from `<BOS>` and may contain `<UNK>`, while generated text starts from `"ROMEO:\n"` with `<BOS>`/`<UNK>`/`<EOS>` banned).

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

Sample continuations from `"ROMEO:\n"` (`SEED = 42`; all 36 settings are in `results/section4/samples.json`):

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

High-temperature and random word-bigram outputs occasionally glue words together (`Whilejudgestain'd`, `Elevendemesnespates...`) because whitespace is a separate token in my word tokenizer, so sampling from a flattened tail can jump from word to word without picking `" "` in between.

![Mean NLL per token vs. Distinct-3 across decoding strategies](results/section4/prob_vs_diversity.png)

![Temperature, Top-k, and Top-p sweeps showing Distinct-3 and Mean NLL](results/section4/parameter_sweeps.png)

I expected Greedy and Beam Search to get very low NLL but collapse into repetition, high temperature to produce gibberish, and moderate Top-$k$ / Top-$p$ to land closest to real text. That matches theory—maximizing $\sum \log P$ under a Markov model gets trapped in the cheapest high-probability cycle (`"the "` $\to$ `"the "`), whereas real writing stays in a moderate probability band with steady surprise. Empirically, Greedy and Beam get roughly half the NLL of real Shakespeare (1.00–1.01 vs. 2.04 char; 1.71 vs. 4.14 word) while collapsing to Distinct-3 of 0.03–0.06 (`"the the the ..."`). Interestingly, char `beam_b2` and `beam_b3` even score slightly worse than Greedy (1.0105 vs. 1.0098) because `"That"` crowds `"The "` off the beam early and pays a slightly higher prefix cost before falling into the same `"the "` loop. At the other end, $T = 1.5$ hits Distinct-3 of 0.983–1.000 with unreadable text, while Top-$p$ ($p = 0.9$) sits right near real validation text on both models (NLL 1.8180 / d3 0.877 char; NLL 4.2856 / d3 0.981 word). This is why open-ended NLP generation uses Nucleus (Top-$p$) and Top-$k$ sampling to trim the noisy long tail without collapsing to repetitive modes.

### Unconstrained `<EOS>` and Beam Length Bias

Running with `min_new_tokens = 0` and `stop_on_eos = True` from `"ROMEO:\n"` up to the same max lengths (20 seeds for Random):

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

In theory, unnormalized Beam Search ($\gamma = 0$) prefers shorter sequences because every extra token adds a negative $\log P$ (which `tests/test_decoding.py` verifies on a 5-token toy model where $\gamma = 0$ picks `[EOS]` while $\gamma = 1$ picks `[A, A, A, A]`). On Tiny Shakespeare from `"ROMEO:\n"`, however, neither Greedy nor Beam ever hits `<EOS>` (0%), while Random stops on 85% of char runs and 45% of word runs. That happens because `split_passages` kept blank lines attached to each passage, so almost every `<EOS>` follows `"\n\n"`: $P(\text{<EOS>} \mid \text{"\textbackslash n\textbackslash n"}) = 0.9985$ (char) and 0.9978 (word), while after `":\n"` or `"the "` it is near zero (1.42e-5 / 4.31e-6 char; 4.71e-8 / 7.06e-9 word). Greedy and Beam stay stuck in `"the the ..."` and never generate `"\n\n"`, whereas Random occasionally emits `"\n\n"` and then terminates immediately. In practice, decoders still include `min_new_tokens` and length normalization to prevent early truncation whenever `<EOS>` has non-trivial probability.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec04_decoding.py` (outputs in `results/section4/`).

---

## 5. Evaluation Metrics and Context Shift

### Metric Definitions

I implemented the evaluation metrics in `src/probabilistic_lm/evaluation.py` and the Teacher Forcing vs. Autoregressive rollout diagnostics in `src/probabilistic_lm/context_shift.py`, evaluating all models on the validation split only (722 passages, 104,802 UTF-8 bytes) so the 723-passage test split remains untouched for Sections 7–8. A `make_prob_fn(model)` wrapper converts `NGramModel` (padding $P(\text{<BOS>}) = 0$), `SoftmaxBigramModel`, and callables into length-$V$ probability vectors $p_t$.

At each predicted step $(h_t, y_t)$ (with `<BOS>` left-padding and `<EOS>` appended), I compute:
- **NLL (nats):** $-\frac{1}{N}\sum_{t=1}^N \ln p_t(y_t)$, **Cross-Entropy (bits/tok):** $H = \text{NLL}/\ln 2$, and **Perplexity:** $\text{PPL} = e^{\text{NLL}} = 2^H$.
- **Bits per Byte (BPB):** $\frac{\sum_d N_d H_d}{\sum_d B_d}$, where $B_d = \text{len}(\text{raw\_text}_d.\text{encode}(\text{"utf-8"}))$. `is_lossless` and `bits_per_byte` reject any `<UNK>` token or round-trip mismatch with a `ValueError`.
- **Top-1 and Top-5 accuracy:** expected Top-$k$ credit under uniform random tie-breaking via `top_k_accuracy_step`. If $n_{\text{greater}}$ tokens strictly beat $p_t(y_t)$ and $n_{\text{equal}}$ tie it, the step scores $1$ if $n_{\text{greater}} + n_{\text{equal}} \le k$, $0$ if $n_{\text{greater}} \ge k$, and $(k - n_{\text{greater}}) / n_{\text{equal}}$ otherwise. That way a uniform unseen context over $V - 1$ tokens scores $k / (V - 1)$ instead of awarding free hits to low frequency-sorted IDs.
- **Multi-class Brier score ($\in [0, 2]$):** $\frac{1}{N}\sum_{t=1}^N \sum_{j=0}^{V-1}(p_t(j) - \mathbf{1}[j = y_t])^2$.

Token-level averages weight each passage by its token count $N_d$, while document-level averages weight all $D$ passages equally. Official document-level perplexity is $\exp(\overline{\text{NLL}}_{\text{doc}})$ (geometric mean), alongside the arithmetic mean and median of per-document $\text{PPL}_d$ to check Jensen's inequality. I evaluated seven training-only models: character 1/2/3-gram Bayesian ($\alpha = 0.1$), GD character Softmax bigram (1,000 steps, `lr = 20.0`), and word 1/2/3-gram Bayesian ($\alpha = 0.001$).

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

`char_softmax_bigram` matches Section 3's validation NLL (2.5150) and nearly ties `char_bigram_bayes` on Top-1 (0.264), Top-5 (0.656), and Brier score (0.8528 vs. 0.8526). With tie-aware Top-$k$, `word_bigram_bayes` beats `word_trigram_bayes` across every metric because the trigram's 9.39% unseen contexts fall back to uniform $1/12,896$ and earn only $5/12,896$ Top-5 credit.

![Token-level vs. document-level metrics and per-document NLL vs. passage length](results/section5/doc_vs_token_metrics.png)

I expected token-level and document-level averages to differ whenever passage lengths vary, and the arithmetic mean of document perplexities to exceed $\exp(\overline{\text{NLL}}_{\text{doc}})$ by Jensen's inequality ($\frac{1}{D}\sum \exp(\text{NLL}_d) \ge \exp(\frac{1}{D}\sum \text{NLL}_d)$). Empirically, both effects are clear: for unigrams, short passages have higher loss (`len_nll_corr` = −0.519 char, −0.194 word) because rare speaker names are less diluted, pushing `doc_nll > tok_nll` (3.5227 vs. 3.3341 char; 4.9705 vs. 4.8425 word). For conditional word models, the sign flips (`len_nll_corr` = +0.115 on word bigram, `doc_nll` 4.0552 < `tok_nll` 4.1688) because short passages have a larger share of predictable `<EOS>` and whitespace transitions. Jensen's gap is also huge on sparse word models: word bigram `doc_ppl_arith` (141.56) is 2.45× its geometric mean (57.69, close to median 55.79), and word trigram jumps 2.55× (89.16 $\to$ 227.39) from a handful of short outlier passages. In NLP evaluation, you should always average losses in log-space before exponentiating and report both token-level and document-level averages when document lengths vary widely.

### Bits per Byte and the Lossless Tokenization Rule

On the full 722-passage validation split (104,802 UTF-8 bytes), character tokenization has 0 `<UNK>` tokens (100% lossless), whereas word tokenization emits 1,519 `<UNK>` tokens across 541 passages (3.51% of the 43,224 non-`<EOS>` word tokens; 43,946 predicted steps including 722 `<EOS>` targets). Calling `evaluate_passages(..., require_bpb=True)` on `word_bigram_bayes` raises `ValueError: BPB requires lossless tokenization with zero <UNK> tokens`.

| Model | Full val BPB (722 docs, 104,802 B) | Doc BPB (722 docs) | Zero-`<UNK>` subset BPB (181 docs, 13,364 B) | Subset token PPL |
| --- | ---: | ---: | ---: | ---: |
| Char unigram | 4.8433 | 5.1662 | 5.0827 | 32.33 |
| Char bigram | 3.6136 | 3.6620 | 3.5630 | 11.44 |
| Char trigram | **2.9447** | **2.9543** | 2.6104 | **5.96** |
| Char softmax bigram | 3.6534 | 3.7067 | 3.6258 | 11.94 |
| Word unigram | *N/A (lossy: 3.51% `<UNK>`)* | — | 2.7831 | 87.46 |
| Word bigram | *N/A (lossy: 3.51% `<UNK>`)* | — | **2.0476** | 26.83 |
| Word trigram | *N/A (lossy: 3.51% `<UNK>`)* | — | 2.1553 | 31.90 |

To see how char and word BPB behave when both are genuinely lossless on identical raw bytes, I also ran a secondary check on the 181 validation passages (25.1% of docs, 12.8% of bytes) that have zero word `<UNK>` tokens. Because those passages are much shorter than average (mean 73.8 B / median 57.0 B vs. 145.2 B / 84.5 B overall) and exclude rare words, this subset is selection-biased and is not a full-corpus benchmark.

![Full-validation lossless char BPB vs. secondary zero-UNK subset comparison](results/section5/bpb_comparison.png)

My hypothesis was that token perplexity unfairly favors character models (1 byte per token vs. ~2.4 bytes per word token), while lossless BPB on identical bytes would put both tokenizers on one fair compression scale ($\text{BPB} = H \cdot N / B$). On full validation, only character models are valid for BPB, with `char_trigram_bayes` reaching 2.9447 BPB—slightly above its 2.9246 char CE even on pure ASCII because `include_eos=True` adds 722 `<EOS>` targets ($2.9246 \times 105{,}524 / 104{,}802 = 2.9447$). On the 181 lossless passages, the ranking flips completely: `word_bigram_bayes` looks 4.5× worse on token PPL (26.83 vs. 5.96) yet beats `char_trigram_bayes` on BPB (2.0476 vs. 2.6104), and `word_trigram_bayes` (2.1553) beats it too. Computing BPB when `<UNK>` is present would cheat because `<UNK>` collapses unseen names and rare words into one token instead of paying to spell them. That is why modern LLMs use byte-level BPE with UTF-8 fallback so tokenization is always lossless and BPB stays comparable across tokenizers.

### Teacher Forcing vs. Autoregressive Rollout and Context Shift

To study exposure bias, I filtered validation passages with length $\ge m + H$ (540 char passages with $m = 20, H = 30$; 392 word passages with $m = 10, H = 20$) and compared Teacher Forcing (TF) against AR-Greedy, AR-Random ($T = 1.0$), and AR-Top-$p$ ($p = 0.9$) at `SEED = 42`. All true-token metrics (`true_nll`, `true_brier`, `true_top1`, `true_top5`) score the raw distribution $P(\cdot \mid h_t)$ against the ground-truth next token so step 1 matches TF identically. During AR rollout, `_pick_ar_token` masks `<BOS>`, `<EOS>`, and `<UNK>` to keep every rollout at full horizon $H$ and breaks exact Greedy ties uniformly at random.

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

At step $t = 1$, TF and all AR modes are identical because they share the true prompt (e.g., `char_trigram_bayes` true NLL 1.830, Top-1 0.443). By step $t = 2$, `char_trigram_bayes` true NLL jumps from 2.038 (TF) to 4.196 (Greedy), 4.725 (Top-$p$), and 4.825 (Random).

![True-token NLL and Top-1 accuracy across rollout steps](results/section5/tf_vs_ar_horizon.png)

![Context-shift diagnostics across AR modes](results/section5/context_shift.png)

My hypothesis was that Greedy would collapse into a small set of repetitive, overconfident contexts (low self-NLL, large shift vs. TF) while sampling would drift outward into broader and increasingly unseen contexts. In theory, once a generated token differs from the reference, subsequent contexts diverge from the Teacher Forcing distribution. Empirically, both failure modes appear clearly:
- **Greedy collapse:** Self-NLL drops roughly in half on every model (1.993 $\to$ 1.028 char trigram; 4.037 $\to$ 1.757 word bigram; 4.319 $\to$ 2.070 word trigram), unique contexts shrink sharply (635 $\to$ 234, 997 $\to$ 155, 2,403 $\to$ 887), TV vs. TF reaches 0.55–0.83, and word-bigram true-token NLL hits 12.02 by step 20.
- **Sampling drift:** On dense single-character contexts (`char_softmax_bigram`), Top-$p$ stays close to the TF context distribution (TV 0.065, JSD 0.012 bits, 0% unseen). On sparse `word_trigram_bayes`, sampling leaves the training support fast: Random visits 74.4% unseen contexts overall (99.2% by step 20) and Top-$p$ visits 65.3% (94.9% by step 20), dropping Top-1 from 0.418 to 0.078 (Random) / 0.098 (Top-$p$) and Top-5 from 0.573 to 0.107 / 0.133 (with step-20 Top-1 down to 0.0001 Random and 0.003 Top-$p$).

Two details are worth separating here. First, `true_nll` in AR mode mixes genuine context shift with valid trajectory branching: even on `char_softmax_bigram` Top-$p$ where context shift is tiny (TV 0.065, JSD 0.012, 0% unseen), `true_nll` still jumps from 2.472 to 4.190 simply because sampling onto a different valid continuation means the model is no longer trying to match the exact original passage's character at step $m + t$. That is why `TV`, `JSD`, `unseen_rate`, and `self_nll` are cleaner diagnostics of exposure bias than `true_nll` alone. Second, on `word_bigram_bayes`, banning `<UNK>` actually lowers the AR unseen-context rate (0.024 $\to$ 0.002) because the model cannot feed `<UNK>` into its own context, and the zigzag in word-bigram TF Top-1 comes from alternating words and whitespace tokens. For NLP, this shows why strong Teacher Forcing perplexity alone does not guarantee stable generation—evaluating both TF metrics and AR context-shift diagnostics separates next-token accuracy from long-horizon collapse or drift.

*Reproduce:* `PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python experiments/sec05_evaluation.py` (outputs in `results/section5/`).
