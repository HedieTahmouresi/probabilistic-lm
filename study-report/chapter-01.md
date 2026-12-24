# Tokenization and corpus statistics

How far back is the first word when the second one begins? In “Speak, speak.” the lowercase `s` is seven character positions after the capital `S`. With word tokens, `speak` is three positions after `Speak`. The same stretch of text takes a different number of prediction steps.

<figure class="boundary token-example">
<div class="passage"><strong>Character tokenizer</strong><code><mark>S</mark> · p · e · a · k · , · ␠ · <mark>s</mark> · p · e · a · k · .</code></div>
<div class="passage"><strong>Word tokenizer</strong><code><mark>Speak</mark> · , · ␠ · <mark>speak</mark> · .</code></div>
<figcaption>Gold marks the tokens at the start of each word. ␠ denotes a space.</figcaption>
</figure>

## 1. Split the text and assign IDs

The **character tokenizer** emits one Unicode character at a time. The **word tokenizer** groups letters into words, keeps internal apostrophes, groups consecutive digits and whitespace, and emits remaining characters individually. Both preserve case and order, so joining the tokens recovers the input string.

Each vocabulary orders the observed training tokens by descending frequency, breaking ties by token text. IDs 0, 1, and 2 are reserved for `<BOS>`, `<EOS>`, and `<UNK>`. Unknown tokens map to `<UNK>`, which loses the original spelling. Chapter 2 prepends $n-1$ start markers for an $n$-gram model and appends one end marker. The statistics here use the 5,777 training passages before adding markers.

## 2. Count tokens and measure passage lengths

Draw one token uniformly from all training positions. A type $x$ with count $c(x)$ among $T$ positions has probability $p(x)=c(x)/T$. Its contribution to entropy is $-p(x)\log_2 p(x)$. Summing over observed types gives the average surprise in **bits per token**.

For lengths, draw a **passage** uniformly. With $m$ passages and lengths $L_j$, the mean is $\bar L=\sum_j L_j/m$ and the population variance is $\sum_j(L_j-\bar L)^2/m$. Each passage contributes once, even if it contains only a few tokens.

| Training statistic | Character | Word |
|:--|--:|--:|
| Token occurrences | 928,183 | 378,977 |
| Distinct source types | 65 | 12,894 |
| Mean tokens per passage | 160.67 | 65.60 |
| Length variance (tokens²) | 48,997.76 | 8,128.38 |
| Marginal entropy (bits/token) | 4.7744 | 6.5319 |
| Share of the single-space token | 15.26% | 37.36% |

Grouping letters shortens sequences and gives the word tokenizer a wider vocabulary. Its higher marginal entropy uses a different unit of prediction. Chapter 5 returns to this issue when comparing models on the same raw bytes. [Passage length distributions](../results/section1/passage_lengths.png)

<!-- page -->

# How much does a nearby token tell us?

## 3. Count pairs within passages

At lag $k$, take every valid pair $(X,Y)=(x_i,x_{i+k})$ within a passage. A passage of length $L$ contributes $\max(L-k,0)$ pairs. For pair count $c_k(x,y)$, left count $c_k(x,\cdot)$, and total $M_k$, use

$$p_k(x,y)=\frac{c_k(x,y)}{M_k},\qquad
p_k(y\mid x)=\frac{c_k(x,y)}{c_k(x,\cdot)}.$$

The left and right marginal counts come from summing this same pair table. At character lag 1, space followed by `e` accounts for **0.206% of all pairs**. Among pairs starting with space, **1.34% end in `e`**.

For a specific pair of types, the covariance of their indicator variables is $p_k(x,y)-p_k(x)p_k(y)$. The product is how often the two indicators would occur together under independence. After a space, `e` occurs in 1.34% of pairs, compared with about 8.5% of right positions overall. That gap gives the indicator covariance of **−0.01113**. In the word tokenizer, the single-space and single-newline tokens never occur next to one another: the tokenizer would have merged them into one whitespace run. Their lag-1 covariance is **−0.02159**.

## 4. Measure dependence across all token pairs

Conditional entropy averages the surprise of the right token after observing the left. Mutual information (MI) measures how much that observation reduces uncertainty about the right token.

$$H_k(Y\mid X)=-\sum_{x,y}p_k(x,y)\log_2 p_k(y\mid x),\qquad
I_k(X;Y)=H_k(Y)-H_k(Y\mid X).$$

We computed both at lags 1–6, 8, and 10 using the observed pair frequencies. If the left token carries little information at longer lags, conditional entropy should approach the entropy of the right tokens at that lag.

<figure class="result-figure">
<img src="../results/section1/lag_mi.png" alt="Two plots show mutual information and conditional entropy in bits versus lag. Character MI falls steadily, while word MI peaks at even lags.">
<figcaption>Character dependence falls with lag. Word-token MI peaks at even gaps.</figcaption>
</figure>

<div class="subtle-note">

At character lag 10, $4.5491+0.0412=4.5903$ bits. This is $H_{10}(Y)$, the entropy of tokens that can occur on the right of a lag-10 pair. Those tokens exclude the first ten positions of every passage, often part of a speaker heading, and all positions in passages of ten tokens or fewer. The full training entropy of 4.7744 bits includes those positions.

</div>

<!-- page -->

# Reading the word-token results

Character MI falls from **1.2266 bits** at lag 1 to **0.0412** at lag 10. Word MI reaches **2.7791 bits** at lag 2. In a stretch like `word · ␠ · word`, lag 2 reaches the previous word, while lag 1 reaches the space. The pattern repeats at longer even gaps, though punctuation can interrupt it. For next-word prediction after a space, a trigram can see the preceding word in this pattern. A bigram sees the space alone.

<div class="subtle-note">

**Check the long-lag estimate.** The word tokenizer has 12,894 types and only 322,195 pairs at lag 10. Rare pairs leave a noisy joint table, and plugging its frequencies into the MI formula can give a positive estimate even after breaking the original pairing. Shuffling the right tokens with seed 42 preserves both marginals and gives **1.1513 bits**, close to the observed **1.1693**. That single shuffle shows how much apparent dependence a sparse table can produce from randomized pairs.

</div>

## 5. Rank lexical words and test Zipf’s law

The Zipf fit uses **12,876 letter-based word types**, with case preserved and whitespace, numbers, and standalone punctuation excluded. Sort by decreasing count and assign rank $r$. If $f(r)\propto r^{-s}$, then a log–log plot should show a slope of $-s$. The expected slope is near $-1$.

<figure class="result-figure zipf">
<img src="../results/section1/zipf.png" alt="Log–log rank-frequency plot with a fitted line over ranks 10 to 1,000 and visible count plateaus in the low-frequency tail.">
<figcaption>The middle ranks fit a slope of −1.0380 with R² = 0.9945. The fit uses ranks 10–1,000.</figcaption>
</figure>

The high $R^2$ describes the fitted window. In the tail, many words share counts of one, two, or three, so the curve forms steps. Those rare counts explain why the next chapter asks how much probability a model should give to a word or context it has barely seen.

<!-- page -->

## Methods and source files

| Function or class | What it does here | Source file |
|:--|:--|:--|
| `tokenize_chars` | Emit one token for each Unicode character. | [tokenization.py](../src/probabilistic_lm/tokenization.py) |
| `tokenize_words` | Keep words, digit runs, whitespace runs, and remaining characters as tokens. | [tokenization.py](../src/probabilistic_lm/tokenization.py) |
| `Vocabulary` | Store the mapping between tokens and IDs, including the three reserved markers. | [tokenization.py](../src/probabilistic_lm/tokenization.py) |
| `Vocabulary.from_passages` | Build the mapping from training counts, breaking frequency ties by token text. | [tokenization.py](../src/probabilistic_lm/tokenization.py) |
| `Vocabulary.encode` | Convert tokens to IDs, mapping unseen tokens to the reserved unknown ID. | [tokenization.py](../src/probabilistic_lm/tokenization.py) |
| `add_boundaries` | Add the start and end markers used by the next chapter’s n-gram models. | [tokenization.py](../src/probabilistic_lm/tokenization.py) |
| `count_tokens` | Count occurrences of each token across the training passages. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `token_probabilities` | Divide each count by the total to get an empirical distribution. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `sequence_length_stats` | Compute the mean and population variance of passage lengths. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `entropy` | Measure the average surprise of a distribution in bits. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `count_lag_pairs` | Count token pairs separated by a chosen lag within each passage. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `lag_marginals` | Sum the pair counts separately over the left and right tokens. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `joint_probability` | Find the fraction of all pairs with the specified left and right tokens. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `conditional_probability` | Find the fraction ending in the specified right token among pairs with the specified left token. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `indicator_covariance` | Subtract the product of the marginals from the joint probability for one token pair. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `conditional_entropy` | Measure uncertainty about the right token given the left, averaged over pairs. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `mutual_information` | Measure how many bits knowing the left token saves on average when predicting the right. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `lexical_ranks` | Rank letter-based word types by frequency for the Zipf analysis. | [statistics.py](../src/probabilistic_lm/statistics.py) |
| `fit_and_plot_zipf` | Fit the log–log slope over ranks 10–1,000 and save the plot. | [sec01_tokenization.py](../experiments/sec01_tokenization.py) |
| `analyze_tokenizer` | Collect the training statistics and lag results for one tokenizer. | [sec01_tokenization.py](../experiments/sec01_tokenization.py) |
| `plot_lengths_and_lags` | Save the passage-length and lag-dependence figures. | [sec01_tokenization.py](../experiments/sec01_tokenization.py) |
| `main` | Run both tokenizer comparisons and save the summary and lag table. | [sec01_tokenization.py](../experiments/sec01_tokenization.py) |

[Chapter 0](chapter-00.html) · [Assignment handout](../../internship-statistics-project.pdf) · [Study guide](../../.agents/STUDY_GUIDE.md) · [Results report](../report.md) · [Experiment](../experiments/sec01_tokenization.py) · [Lag table](../results/section1/lag_stats.csv)

<!-- page -->

## Worked example · From tokens to probabilities

Take the two training passages from [Chapter 0](chapter-00.html#worked-example). Write `␠` for a space and `↵` for a newline. Each bracketed entry below is one token, so `[↵↵]` denotes a single whitespace-run token.

| Passage | Character tokens | Word tokens |
|:--|:--|:--|
| `a b\n\n` | `[a] [␠] [b] [↵] [↵]` | `[a] [␠] [b] [↵↵]` |
| `a a\n\n` | `[a] [␠] [a] [↵] [↵]` | `[a] [␠] [a] [↵↵]` |

Training-only character IDs are `↵ → 3`, `a → 4`, `␠ → 5`, `b → 6`, so the first passage encodes to `[4, 5, 6, 3, 3]`. The word tokenizer gives `a` ID 3 and the newline run ID 4. Both map the test passage `c` to `[2]`, the unknown ID.

### Count single tokens

Across the ten character positions, the counts for newline, `a`, space, and `b` are $(4,3,2,1)$. Dividing by ten gives $(0.4,0.3,0.2,0.1)$. For example, `a` contributes $-0.3\log_2(0.3)=0.5211$ bits to the total of **1.8464 bits**. Each passage has five character tokens, so the mean length is five and the variance is zero. In the tiny word rank list, `a` has rank 1 with count 3 and `b` has rank 2 with count 1. Whitespace does not enter this list, and two ranks are too few for the chapter’s fit.

### Count pairs at lag 1

<div class="passage"><strong>Pairs from the first passage · [a][␠][b][↵][↵]</strong><code>[a]→[␠] &nbsp; [␠]→[b] &nbsp; [b]→[↵] &nbsp; [↵]→[↵]</code></div>

| Left token $X$ | Right counts $Y$ | Total |
|:--|:--|--:|
| `a` | space × 2, newline × 1 | 3 |
| Space | `a` × 1, `b` × 1 | 2 |
| `b` | newline × 1 | 1 |
| Newline | newline × 2 | 2 |

- **Joint probability** of `a` then space is $2/8$. **Conditional probability** of space given `a` is $2/3$.
- **Indicator covariance** is $2/8-(3/8)(2/8)=0.15625$. Here $3/8$ is the left marginal for `a`, which uses the pair table as its sample.
- **Conditional entropy** comes from the two uncertain rows. The `a` row has probabilities $(2/3,1/3)$ and the space row has $(1/2,1/2)$. Weighting their entropies by $3/8$ and $2/8$ gives **0.5944 bits**. The right marginal has counts $(4,2,1,1)$, giving $H(Y)=1.75$ bits and **MI = 1.1556 bits**.

At lag 2, only six pairs remain. The right marginal has counts $(4,1,1)$ and the three pairs starting with `a` end in three distinct tokens. All other left-token rows are deterministic, so $H(Y\mid X)=(3/6)\log_2 3=0.7925$ bits. Now $H(Y)=1.2516$ bits and **MI = 0.4591 bits**. The first two positions of each passage now contribute no right tokens.

[Use these counts to fit a bigram in Chapter 2](chapter-02.html#worked-example)
