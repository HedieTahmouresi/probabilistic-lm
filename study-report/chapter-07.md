# Ensembles, calibration, and distribution shift

A word trigram can recognize a familiar phrase and run into an unseen history on the very next word. A unigram gives up the phrase information, but it can score either position using the same vocabulary-wide distribution. An ensemble can use both. The questions are how much weight to give each order, when to combine them, and whether the resulting confidence is reliable enough to act on.

The components are Bayesian unigram, bigram, and trigram models fitted on Tiny Shakespeare training data. Each tokenizer gets its own weights, fitted on 722 Shakespeare validation passages. The weights and training vocabularies are then frozen for 2,509 passages of Austen’s *Pride and Prejudice*. Both evaluations predict from the observed history and include `<EOS>` as a target. The Shakespeare test split is reserved for Chapter 8.

## 1. Fit a weighted next-token distribution

Let $p_{tm}=P_m(x_t\mid h_t)$ be order $m$’s probability for the observed target at position $t$. The ensemble probability is $\sum_m w_m p_{tm}$, with nonnegative weights that sum to one. We minimize mean validation NLL over these weights. This is a convex objective because a negative logarithm is applied to a linear combination of the weights.

Starting with equal weights, expectation–maximization assigns each order a share of the probability of the observed token, then averages those shares over the $T$ targets:

$$
r_{tm}=\frac{w_m p_{tm}}{\sum_j w_jp_{tj}},
\qquad w_m^{\mathrm{new}}=\frac1T\sum_{t=1}^{T}r_{tm}.
$$

An order gains weight when it assigns probability where the mixture needs it. That can happen on a subset of histories even when the order has high loss on its own.

| Tokenizer | Fitted weights (uni, bi, tri) | Equal mixture | Fitted mixture | Best single order |
| --- | --- | ---: | ---: | --- |
| Character | (0.000, 0.038, 0.962) | 2.3291 | 2.0194 | Trigram, 2.0272 |
| Word | (0.140, 0.453, 0.407) | 3.6814 | 3.6327 | Bigram, 4.1688 |

Loss is in nats per target. The character trigram has unseen contexts at only 0.14% of validation positions, so there is relatively little room for a lower order to rescue its predictions. For words the unseen rate is 9.39%. The fitted mixture retains substantial trigram weight while improving on the bigram by 0.5361 nats per target. These validation scores describe the fit. The Austen scores below show how the frozen weights transfer.

# Where does the uncertainty come from?

## 2. Split token-indicator variance by model order

Fix a history and let $X$ indicate whether the next token is a particular token $v$. Draw the order $M$ with probabilities $w_m$. Within order $m$, $X$ is Bernoulli with probability $p_m=P_m(v\mid h)$. Total expectation gives $E[X]=\bar p=\sum_m w_m p_m$. Total variance then gives

$$
\bar p(1-\bar p)=
\underbrace{\sum_m w_m p_m(1-p_m)}_{\text{within orders}}+
\underbrace{\sum_m w_m(p_m-\bar p)^2}_{\text{between orders}}.
$$

The first term measures uncertainty within each order’s prediction. The second measures how far those predictions are from the mixture. If all orders assign the same probability, the second term vanishes even when the first is large.

![Within-order and between-order variance for the character e and the word the, shown for selected histories.](../results/section7/total_variance.png)

After `xz`, the character trigram falls back to $1/67$ for `e`, while the bigram gives it probability 0.748 after `z`. That makes disagreement 48.0% of total variance despite the bigram’s small weight. After `th`, the share is 0.2%. Across each full corpus, disagreement accounts for about 0.5% of the variance for `e`. For `the`, the shares are about 1.9% on validation and 1.7% on Austen. These are ratios of averaged variances. Averaging the share at each position would give quiet and highly uncertain positions equal influence.

## 3. Choose an order per passage or mix at each token

The same weights define two different distributions over a passage. A sequence mixture draws an order once and uses it throughout. A step mixture draws an order afresh at each position.

$$
P_{\mathrm{seq}}(x_{1:L})=\sum_m w_m\prod_{t=1}^{L}p_{tm},
\qquad
P_{\mathrm{step}}(x_{1:L})=\prod_{t=1}^{L}\sum_m w_m p_{tm}.
$$

<ol class="concept-flow" aria-label="Where the order can change"><li><strong>One order per passage</strong><span>Draw the order once → use it for tokens 1 through L.</span></li><li><strong>One order per token</strong><span>Draw at token 1 → draw again at token 2 → repeat.</span></li></ol>

For one token the expressions agree. Over a passage, the sequence mixture rewards an order that does well throughout, charging its weight once. The step mixture can use different orders at different positions. The implementation scores the sequence mixture with log-sum-exp and uses the component scores to recover each order’s posterior weight after the passage.

| Tokenizer and corpus | Sequence NLL | Step NLL | Passages with lower step loss |
| --- | ---: | ---: | ---: |
| Character · Shakespeare validation | 2.0267 | 2.0194 | 51.4% |
| Character · Austen | 2.2535 | 2.2481 | 77.8% |
| Word · Shakespeare validation | 4.0978 | 3.6327 | 93.5% |
| Word · Austen | 4.8055 | 4.3422 | 99.0% |

The word step mixture gains about 0.46 nats per target on both corpora. On Austen the sequence posterior puts an average of 83.6% of its mass on the word unigram. Mixing per token still lets higher orders help on familiar histories within those passages. The loss columns weight by target count, whereas the last column gives each passage one vote. That distinction matters on character validation, where the step mixture’s corpus loss is lower even though it wins only a little over half the passages.

# When is a prediction worth accepting?

## 4. Check confidence against observed accuracy

For each prediction, take the highest predicted token probability $c_t$. Group the predictions into ten equal-width confidence bins. Within each bin $B_b$, compare mean confidence with the fraction of correct greedy choices, breaking ties uniformly with a fixed seed. Expected calibration error weighs the size of each gap by the fraction of targets in its bin:

$$
\mathrm{ECE}=\sum_b\frac{|B_b|}{T}\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|.
$$

| Tokenizer and corpus | Trigram ECE | Ensemble ECE |
| --- | ---: | ---: |
| Character · Shakespeare validation | 0.0215 | 0.0173 |
| Character · Austen | 0.0235 | 0.0256 |
| Word · Shakespeare validation | 0.0646 | 0.1100 |
| Word · Austen | 0.0658 | 0.1179 |

The word mixture improves validation Top-1 accuracy from 0.4141 to 0.4453 while increasing ECE. A flatter component can lower the winning token’s probability while leaving its rank intact. On Austen, the word ensemble’s 0.4–0.5 bin has mean confidence 0.452 and accuracy 0.766. ECE pools the absolute gaps. Use the reliability curve to see which bins are underconfident and which are overconfident.

## 5. Trade prediction errors against rejection cost

Let a correct prediction cost zero, a mistake cost $C_{\mathrm{err}}=1$, and rejection cost $C_{\mathrm{rej}}=0.35$. If confidence estimates the chance of being right, accepting has expected cost $(1-c_t)C_{\mathrm{err}}$. Accept when that cost is at most the cost of rejection:

$$
c_t\ge 1-\frac{C_{\mathrm{rej}}}{C_{\mathrm{err}}}=0.65.
$$

![Reliability and rejection cost on both corpora. Stars mark the 0.65 rule, and circles mark the lowest observed grid costs.](../results/section7/calibration_accept_reject.png)

Always rejecting costs 0.35 per prediction. On Austen, the character ensemble costs 0.3445 at the 0.65 threshold, close to its grid minimum of 0.3440. The word ensemble accepts 22.4% of predictions, gets 88.9% of accepted predictions right, and costs 0.2966. Its grid minimum is 0.2809 at threshold 0.36, consistent with underconfidence. That minimum uses Austen outcomes and is a diagnostic comparison. A deployment threshold would need to be evaluated on data separate from the data used to choose it.

# What changes on Austen?

## 6. Evaluate the frozen models under distribution shift

Evaluate both corpora with the same vocabularies, component models, and mixture weights. Longer contexts were expected to suffer more from unseen histories. Under the Shakespeare vocabulary, 0.91% of Austen character tokens and 7.74% of word tokens are `<UNK>` before adding `<EOS>`. The resulting encodings are lossy, so full-corpus bits per byte cannot be used for this comparison.

| Word model | Shakespeare validation NLL | Austen NLL | Unseen contexts, Shakespeare → Austen |
| --- | ---: | ---: | --- |
| Unigram | 4.609 | 4.801 | 0.00% → 0.00% |
| Bigram | 4.169 | 5.326 | 3.46% → 7.67% |
| Trigram | 4.588 | 5.693 | 9.39% → 18.49% |
| Step ensemble | 3.633 | 4.342 | — |

![The word mixture retains its loss advantage on Austen. The calibration panel shows how confidence changes under the same transfer.](../results/section7/domain_shift.png)

The word trigram’s perplexity rose from 98.27 to 296.82. The mixture also degraded, from 37.81 to 76.88, while retaining lower loss than any standalone word order on Austen. On characters, the mixture’s loss rose from 2.019 to 2.248 nats per target. The unseen-context rates help explain why the word context models struggled, while the smaller unigram change shows that marginal token frequencies shifted too. This experiment compares two specific corpora. It cannot isolate writing style from vocabulary and other corpus differences. Calibration under shift matters separately because a mixture can still give the lowest loss while its confidence becomes less useful for deciding which predictions to accept.

# Methods and source files

| Function or class | Role in this chapter |
| --- | --- |
| [`NGramModel`](../src/probabilistic_lm/count_models.py) | Fits the Bayesian components and supplies conditional probabilities. |
| [`WeightedNGramEnsemble`, `collect_component_probs`, `fit_weights_em`](../src/probabilistic_lm/ensemble.py) | Combines component distributions and fits the mixture weights using observed validation targets. |
| [`indicator_variance_decomposition`, `corpus_indicator_variance`](../src/probabilistic_lm/ensemble.py) | Separates within-order uncertainty from disagreement at a history and summarizes the terms across a corpus. |
| [`sequence_mixture_log_prob`, `step_mixture_sequence_log_prob`, `compare_step_vs_sequence`](../src/probabilistic_lm/ensemble.py) | Scores both passage mixtures and compares their losses and inferred order weights. |
| [`collect_top1_predictions`, `calibration_metrics`](../src/probabilistic_lm/ensemble.py) | Records confidence and correctness, then calculates reliability bins and ECE. |
| [`bayes_accept_threshold`, `accept_reject_metrics`](../src/probabilistic_lm/ensemble.py) | Computes the cost-based threshold and measures coverage, accepted accuracy, and cost. |
| [`evaluate_passages`](../src/probabilistic_lm/evaluation.py) | Computes corpus and passage metrics under the same scoring conventions. |

Run [`sec07_ensemble.py`](../experiments/sec07_ensemble.py) from the model repository with `PYTHONPATH=src .venv/bin/python experiments/sec07_ensemble.py`. The [saved outputs](../results/section7/) include the full domain-shift metrics and threshold comparisons.

## Worked example · Two orders, two positions

Suppose two component orders have equal weights. The first favors the observed token at position 1 and the second favors the observed token at position 2, given the observed history there.

| Order | Target probability at position 1 | Target probability at position 2 | Passage probability |
| --- | ---: | ---: | ---: |
| A | 0.9 | 0.1 | 0.09 |
| B | 0.1 | 0.9 | 0.09 |

Mixing the passage probabilities gives $P_{\mathrm{seq}}=0.5(0.09)+0.5(0.09)=0.09$. Mixing at each position gives $P_{\mathrm{step}}=0.5\times0.5=0.25$. Each step can draw from the order that predicts that position well.

At the first position, the mixture has $\bar p=0.5$ and total indicator variance $0.25$. Each component contributes the same within-order variance, $0.9(0.1)=0.09$. The between-order term is $0.5(0.9-0.5)^2+0.5(0.1-0.5)^2=0.16$. The two terms add to $0.25$. The mixture’s uncertainty at this position is largely due to disagreement over which token is likely.
