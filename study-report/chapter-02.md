# Statistical n-gram models

In “Speak, speak.” the word tokenizer puts a comma and a space before the second `speak`. A bigram sees only the space when predicting that word. A trigram sees the comma and the space. An extra token of history can make the prediction more specific, but it also creates a context that may occur only a few times.

| Model | Context when predicting the second `speak` |
|:--|:--|
| Unigram | Empty. One distribution serves every position. |
| Bigram | The last token, a space. |
| Trigram | The last two tokens, a comma and a space. |

## From counts to probabilities

Let $n_{c,w}$ count how often target $w$ follows context $c$, and let $N_c=\sum_w n_{c,w}$. Training stores only observed context–target pairs and their context totals. At the start of a passage, up to two `<BOS>` markers supply the initial context. Here $V$ counts eligible targets: source tokens, `<EOS>`, and `<UNK>`. The start marker can appear in a context only. This gives $V=67$ for characters and $V=12{,}896$ for words.

For a seen context, all three estimators use the same formula. The pseudocount $b$ is the amount added to each target count.

$$P(w\mid c)=\frac{n_{c,w}+b}{N_c+Vb}.$$

### Maximum likelihood (MLE)

Set $b=0$. The estimate matches the observed relative frequencies, so an unobserved continuation in a seen context gets probability zero. If the context itself is unseen, use the longest observed suffix. A trigram can drop its oldest token to use a bigram context, then drop the last token to use the unigram counts.

### Maximum a posteriori (MAP)

A symmetric Dirichlet prior gives each target parameter $\alpha$. Observations change that parameter to $n_{c,w}+\alpha$. The posterior density has exponent $n_{c,w}+\alpha-1$, which gives $b=\alpha-1$ in the mode formula used here. The implementation requires $\alpha\ge1$. At $\alpha=1$, a seen context recovers MLE and can still assign zero probability.

### Bayesian predictive

Average the next-token probability over the posterior. The posterior mean uses the parameters themselves, giving $b=\alpha$ for $\alpha>0$. In an unseen context, Bayesian prediction and MAP both use $1/V$. At $\alpha=1$, MAP uses uniform as a tie-break for the flat prior.

<div class="subtle-note">

**One count row, three answers.** Suppose only three targets are possible and their counts are $(3,1,0)$. For the unobserved target, MLE gives $0$, MAP at $\alpha=2$ gives $1/7$, and Bayesian prediction gives $2/10$. Adding mass to the third target changes the denominator for all three.

</div>

<!-- page -->

# How much smoothing is enough?

We scored all **18 combinations** on 722 validation passages. Mean negative log-likelihood (NLL) averages $-\ln P(w\mid c)$ over target tokens. Perplexity is the exponential of that mean. A single zero probability makes both scores infinite. MAP and Bayesian prediction use $\alpha=2$ here.

| Tokenizer | Order | MLE perplexity | MAP perplexity | Bayesian perplexity | MLE zero rate |
|:--|--:|--:|--:|--:|--:|
| Character | 1 | 28.05 | 28.05 | 28.05 | 0% |
| Character | 2 | ∞ | 12.02 | 12.03 | 0.14% |
| Character | 3 | ∞ | 7.72 | 7.95 | 1.56% |
| Word | 1 | ∞ | 101.10 | 100.36 | 3.46% |
| Word | 2 | ∞ | 249.31 | 338.20 | 5.93% |
| Word | 3 | ∞ | 784.86 | 1,167.37 | 18.40% |

A longer context can be more informative, but its counts are spread across more rows. For Bayesian prediction the uniform prior supplies a fraction $V\alpha/(N_c+V\alpha)$ of the row’s probability mass. At $\alpha=2$, its weight in counts is **134** for characters and **25,792** for words. When a word context has few observations, the uniform component dominates. Perplexity here is useful for comparing orders within a tokenizer, since character and word scores use different token units.

## Vary the prior

We swept $\alpha$ from $10^{-5}$ to $10$ with training counts fixed. Lowering it to $0.001$ cuts Bayesian word bigram perplexity from **338.20 to 64.63** and trigram perplexity from **1,167.37 to 98.27**. Going smaller makes unseen continuations in seen contexts too costly again. The word trigram also encounters unseen full contexts on 9.39% of validation predictions, where its probability stays uniform regardless of $\alpha$.

<figure class="result-figure">
<img src="../results/section2/prior_sensitivity.png" alt="Validation loss across prior strengths. Word bigram and trigram loss rises on both sides of a minimum near alpha 0.001.">
<figcaption>Among the tested values, the word bigram and trigram reach their lowest validation NLL at $\alpha=0.001$.</figcaption>
</figure>

## Vary the amount of training data

We grew the training prefix from 1% to 100% at $\alpha=1$, keeping the full training vocabulary fixed so every run scored the same target space. Unseen word trigram contexts fell from **39.3% to 9.4%**. The character trigram trailed the bigram at 1% of training data and passed it at 5%. [Training-size results](../results/section2/data_size.csv)

<!-- page -->

# Rare targets and repeated contexts

## Check where the probability goes

We grouped validation word-bigram targets by their training frequency. At $\alpha=2$, both smoothed methods gave positive probability to all 1,519 unseen targets mapped to `<UNK>`. In the rare bucket (1–5 training occurrences), MLE gave zero probability to 5.7% of targets. Smoothing removed those zeros, yet mean assigned probability fell from **0.000038** under MLE to **0.000031** under MAP and **0.000034** under Bayesian prediction. The larger denominator can cut probability for a previously observed rare continuation by more than it adds to unseen ones in the same bucket. [Frequency-bucket results](../results/section2/rare_tokens.csv)

## Score a whole passage two ways

**Frozen prediction** multiplies next-token probabilities from the fitted model. The context moves along the passage while the fitted counts stay fixed. **Adaptive prediction** scores each target first, then adds that observation to temporary counts for its context. Those counts start at zero for each passage.

Let $d_{c,w}$ and $d_c$ count earlier observations within the passage. The adaptive factor for the next target is

$$\frac{n_{c,w}+d_{c,w}+\alpha}{N_c+d_c+V\alpha}.$$

Multiplying these factors gives the ordered Bayesian sequence probability. The implementation sums their natural logs. It keeps the updates local, so the next passage starts from the original fitted counts.

<div class="subtle-note">

Return to the toy row $(3,1,0)$ with $\alpha=2$. If the third target occurs, its first factor is $2/10$. If the same context recurs, the third target now receives $3/11$ and the first target falls from $5/10$ to $5/11$. A repeated context can therefore help or hurt the next prediction, depending on which target appears.

</div>

The controlled bigram string `abababab` gained **0.0162 nats** under adaptive scoring. For `abcdefgh`, adaptive and frozen scores matched because each context was used once. Across validation at $\alpha=1$, the word bigram gained **2.10 nats per passage** on average, compared with **0.04** for the character bigram. One extra observation matters more in a low-count context. Gains varied by passage, and only **51.7%** of word-bigram passages improved. [Adaptive scoring results](../results/section2/frozen_vs_adaptive.csv) · [Distribution of gains](../results/section2/frozen_vs_adaptive.png)

<!-- page -->

## Methods and source files

| Function or class | What it does here | Source file |
|:--|:--|:--|
| `NGramModel` | Stores sparse counts and scores targets using one of the three estimators. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.__init__` | Checks order and prior settings and initializes the count tables. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.fit` | Counts observed continuations and keeps shorter suffix counts for MLE. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.get_context` | Extracts the recent history and pads it with start markers when needed. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.active_context` | Chooses the count row, backing off to a seen suffix for MLE. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.is_context_seen` | Checks whether the full requested context occurred in training. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.prob` | Computes a single next-token probability with the chosen estimator. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.log_prob` | Returns the natural log of that probability, with −∞ for zero. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.predict_probs` | Builds a probability array indexed by vocabulary ID, including a zero at the start-marker ID. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.sequence_log_prob` | Sums next-token log probabilities with the training counts fixed. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `NGramModel.bayesian_sequence_log_prob` | Scores a passage using fixed or temporarily updated Bayesian counts. | [count_models.py](../src/probabilistic_lm/count_models.py) |
| `evaluate_model` | Computes validation loss, perplexity, and rates of zeros and unseen contexts. | [sec02_ngrams.py](../experiments/sec02_ngrams.py) |
| `main` | Runs the comparison, prior and data-size sweeps, rare-token analysis, and adaptive experiment. | [sec02_ngrams.py](../experiments/sec02_ngrams.py) |

[Chapter 1](chapter-01.html) · [Assignment handout](../../internship-statistics-project.pdf) · [Study guide](../../.agents/STUDY_GUIDE.md) · [Results report](../report.md) · [Full validation comparison](../results/section2/combos_18.csv) · [Model tests](../tests/test_count_models.py)

<!-- page -->

## Worked example · From training IDs to a sequence score

Use the character-tokenized training passages from [Chapter 1](chapter-01.html#worked-example). For the bigram model, prepend one `<BOS>` and append one `<EOS>` to each passage.

<div class="passage"><strong>After adding boundaries</strong><code>[0, 4, 5, 6, 3, 3, 1]<br>[0, 4, 5, 4, 3, 3, 1]</code></div>

For the space context (ID 5), scan the token immediately after each 5. One passage gives `b` and the other gives `a`. The sparse row is therefore `{6: 1, 4: 1}`, with $N_c=2$. There are six possible targets, including end and unknown markers.

| Estimator | $P(a\mid\text{space})$ | $P(\text{newline}\mid\text{space})$ |
|:--|--:|--:|
| MLE | $1/2$ | $0/2$ |
| MAP, $\alpha=2$ | $(1+1)/(2+6)=1/4$ | $1/8$ |
| Bayesian predictive, $\alpha=2$ | $(1+2)/(2+12)=3/14$ | $2/14$ |

The space context exists, so MLE assigns zero to the unobserved newline and does not back off. If we ask for a prediction **after a comma**, which is outside this toy vocabulary, it gets encoded as `<UNK>`. That context never occurs in training. The bigram MLE uses the unigram counts, where `a` occurs three times among twelve targets including both end markers. MAP and Bayesian predictive use $1/6$ for each target.

### Score `a a a` with the fitted bigram

Use Bayesian prediction at $\alpha=1$ and omit `<EOS>` for this comparison. First predict `a` from `<BOS>`, then advance one token at a time. Each adaptive factor uses only updates made **before** that step.

| Step | Context → target | Frozen factor | Adaptive factor |
|--:|:--|--:|--:|
| 1 | `<BOS>` → `a` | $3/8$ | $3/8$ |
| 2 | `a` → space | $3/9$ | $3/9$ |
| 3 | Space → `a` | $2/8$ | $2/8$ |
| 4 | `a` → space | $3/9$ | $4/10$ |
| 5 | Space → `a` | $2/8$ | $3/9$ |

Multiplying gives **$1/384$** frozen and **$1/240$** adaptive. Step 4 reuses the row from step 2. The adaptive scorer has added one to the `a` → space count and one to the `a` row total, so $3/9$ becomes $4/10$. Step 5 reuses the row from step 3. These updates last only for this passage.
