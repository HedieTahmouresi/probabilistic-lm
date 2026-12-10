# Probabilistic language models from scratch

## 1. Tokenization and descriptive statistics

### Corpus and units

We used the pinned UTF-8 Tiny Shakespeare corpus identified in the [data documentation](README.md#corpus-acquisition). The raw byte split targeted 80/10/10 and snapped each cut to the nearest blank-line boundary, breaking ties toward the earlier boundary. The training range was `[0, 892487)` and contained 5,534 passages. The same passages were used for both tokenizers. Each blank-line separator belongs to the preceding passage. The descriptive study used training data only.

The character tokenizer emits one Unicode code point at a time. The word tokenizer groups runs of letters with straight or curly apostrophes between adjacent letters, runs of decimal digits, and runs of whitespace. Other code points are individual tokens. Both preserve case, line endings, and the original normalization form. Joining their source tokens reproduces the input bytes.

Each tokenizer has its own training-only vocabulary. Source-token IDs start at 3 and follow descending training frequency, with ties broken by Unicode order. IDs 0, 1, and 2 represent BOS, EOS, and UNK. The model uses BOS for start context and predicts EOS at the end of each nonempty passage. Unseen source tokens map to UNK, so any span containing that ID fails lossless reconstruction. The descriptive tables include source whitespace and punctuation and exclude model markers.

### Marginal frequencies and passage lengths

Token probabilities divide occurrence counts by the total number of source tokens for that tokenizer. Entropy is measured in bits. Each passage contributes one length to the mean and population variance.

| Tokenizer | Source tokens | Source types | Mean length (tokens) | Length variance (tokens²) | Token entropy (bits) |
|---|---:|---:|---:|---:|---:|
| Character | 892,487 | 65 | 161.27 | 49,680.39 | 4.7744 |
| Word | 364,467 | 12,614 | 65.86 | 8,250.00 | 6.5314 |

Space was the most frequent source token for both tokenizers. It occurred 136,210 times in the character representation (15.26%) and 136,179 times as a standalone space token in the word representation (37.36%). The complete [token frequencies and marginals](results/s1-training-7gxyaexv/tokens.csv) and [passage lengths](results/s1-training-7gxyaexv/passage_lengths.csv) support the table.

![Empirical cumulative distribution of passage lengths for the two tokenizers](results/s1-training-7gxyaexv/lengths.png)

*Figure 1. Each curve gives the fraction of training passages at or below the indicated token length. The horizontal axis is logarithmic.*

### Within-passage dependence

A passage of length $L$ contributes $\max(L-k,0)$ ordered pairs at lag $k$. We divide joint counts by all eligible pairs at that lag and conditional counts by the number of pairs with the specified left token. An observed conditioning token with a missing outcome gives probability zero. A missing conditioning token leaves the conditional probability undefined. For example, at character lag 1, there were 1,831 space-to-`e` pairs. Their joint probability was 0.002064 and their conditional probability given space on the left was 0.013442.

The left and right marginals come from the same eligible pairs. We calculated conditional entropy $H(Y\mid X)$, mutual information $I(X;Y)=H(Y)-H(Y\mid X)$, and the population covariance of two token indicators over those pairs. The indicator is a space on the left for both tokenizers, with `e` on the right for the character tokenizer and a single LF on the right for the word tokenizer. These are the two most frequent source tokens in each representation, in frequency order.

| Lag | Character pairs | Character conditional entropy (bits) | Character MI (bits) | Character covariance | Word pairs | Word conditional entropy (bits) | Word MI (bits) | Word covariance |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 886,953 | 3.5192 | 1.2294 | −0.011134 | 358,933 | 4.7433 | 1.6824 | −0.021596 |
| 2 | 881,419 | 4.1230 | 0.6097 | 0.006607 | 353,399 | 3.6654 | 2.7904 | −0.007445 |
| 3 | 875,885 | 4.3885 | 0.3252 | 0.003393 | 347,865 | 5.0977 | 1.3472 | 0.013066 |
| 4¹ | 870,351 | 4.4882 | 0.2061 | 0.003589 | 342,403 | 4.4839 | 1.9108 | −0.004136 |
| 5 | 864,817 | 4.5308 | 0.1487 | 0.000699 | 336,941 | 5.2231 | 1.2075 | 0.011568 |
| 10 | 837,194 | 4.5500 | 0.0414 | −0.000384 | 310,078 | 5.2382 | 1.1798 | −0.003990 |

¹ Lag 4 was added in the separate [rerun](results/s1-training-gto_jmly/summary.json). The [primary manifest](results/s1-training-7gxyaexv/summary.json) contains both lag marginals' entropies, and the [compressed pair table](results/s1-training-7gxyaexv/lag_pairs.csv.gz) contains each observed pair count, joint probability, and conditional probability.

![Mutual information and eligible pair counts by lag](results/s1-training-7gxyaexv/lag_mi.png)

*Figure 2. The upper panel shows empirical mutual information in bits. The lower panel shows the eligible pair counts for the same lags on a log scale. Lags are measured in each tokenizer's positions.*

Lag-1 mutual information exceeded lag 10 for both tokenizers, as predicted. Character MI declined across the primary grid. Word-token MI peaked at lag 2, where the tokenizer can represent a pattern such as `word → space → word` as a lexical-to-lexical pair. The lag-2 table contained 125,874 lexical-to-lexical pairs, contributing 1.9781 bits when their individual MI terms were summed. At lag 1 that category had no observed pairs. The changed mix of pair types helps explain the peak. The estimates also reflect sample sparsity, especially across a word vocabulary of 12,614 source types. A lag has a different typical span in each representation, and empirical MI alone cannot establish that one tokenizer captures stronger linguistic dependence. The larger word vocabulary and smaller pair sample motivate measuring sparsity and smoothing sensitivity when comparing n-gram orders.

### Lexical rank and frequency

For Zipf analysis we ranked only letter-based word tokens, preserving case. We fitted an ordinary least-squares line to log₁₀ frequency against log₁₀ rank over the planned ranks 10–1,000 with at least five occurrences. All 991 ranks in that window qualified. The slope was **−1.0387**, with **R² = 0.9941** on the log scale. The fitted slope is close to the Zipf reference of −1 over this window. The head and the low-frequency steps in the tail remain visible in the full plot. The fit is a descriptive diagnostic for the selected ranks. [Lexical rank table](results/s1-training-7gxyaexv/lexical_ranks.csv)

![Log–log lexical rank and frequency plot with a fitted line over ranks 10–1,000](results/s1-training-7gxyaexv/zipf.png)

*Figure 3. Points show original-case lexical ranks and counts. The line covers only the fitted rank window.*

### Reproduction

The [reproduction commands](README.md#section-1-training-analysis) use a single [recipe](experiments/tokenization-study.json). The two verification runs matched the [original primary run](results/s1-training-_0vmeqe2/summary.json) and [original lag-4 run](results/s1-training-qxdpsz0v/summary.json) in descriptive results, table contents, and PNG bytes. The added-lag run also reproduced the primary run's shared lag results. Ten offline tests passed, including an integration fixture that checks training-only tokenization, eligible-pair totals, normalized joint probabilities, and figure generation.
