# Monte Carlo and uncertainty

Chapter 4 computed a continuation’s probability by multiplying the model probabilities along its path. We can also generate continuations and count how often that path appears. How many draws does that take, and can we get a better estimate by changing what we sample?

## 1. Draw from the model and count hits

The training-fitted character Bayesian trigram ($\alpha=0.1$, vocabulary size 68) continues the prompt `ROMEO:\n`. For a target string $s^*=(w_1,\ldots,w_L)$, the exact probability $p^*$ is the product of the conditional probabilities of its characters:

$$
p^* = p(s^*) = \prod_{t=1}^{L} p(w_t\mid\text{prompt},w_{<t}).
$$

Generate $N$ independent continuations of length $L$. The indicator $I_m$ equals one when draw $m$ matches the whole target. The hit rate estimates $p^*$:

$$
\hat p_N=\frac{1}{N}\sum_{m=1}^{N} I_m,\qquad
E[\hat p_N]=p^*,\qquad
\operatorname{Var}(\hat p_N)=\frac{p^*(1-p^*)}{N}.
$$

Bias is the estimate’s mean minus the exact probability. Variance measures the spread around that mean, and RMSE combines both through $\mathrm{RMSE}^2=\operatorname{Var}(\hat p_N)+\operatorname{Bias}(\hat p_N)^2$. Here the theoretical bias is zero.

The law of large numbers says the estimate converges to $p^*$. The central limit theorem describes the shape across repeated trials. After centering by $p^*$ and dividing by the theoretical standard error, the estimates approach a standard normal distribution. With few expected hits, the possible hit rates are widely spaced and the normal approximation can be poor.

For `Th`, the exact probability was 0.087277. With ten draws, the expected count is just 0.87, and the chance of zero hits is $(1-p^*)^{10}\approx40\%$. The experiment used 500 independent trials per sample size, with random streams derived from seed 42.

| Draws | Mean estimate | Empirical RMSE | Theory SE | Trials with zero hits |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.08620 | 0.08894 | 0.08925 | 39.8% |
| 100 | 0.08810 | 0.02880 | 0.02822 | 0% |
| 1,000 | 0.08741 | 0.00942 | 0.00893 | 0% |
| 10,000 | 0.08744 | 0.00292 | 0.00282 | 0% |

The small offsets of the trial means reflect finite repetition. Across the four sample sizes, the fitted log–log RMSE slope was −0.494, close to the predicted −0.5. For rollout estimates at a fixed event probability, that rate means roughly four times as many samples to halve the standard error.

![Standardized hit-rate estimates for Th across 500 trials per sample size, compared with the standard normal curve.](../results/section6/clt_histograms.png)

# Draw rare continuations more often

## 2. Sample from a proposal and reweight each hit

For `Not`, the exact probability is only 0.007730. Let $q$ be a proposal distribution over continuations with $q(s^*)>0$. A hit under $q$ contributes $p(s^*)/q(s^*)$ and a miss contributes zero. Increasing the hit probability lowers the value of each hit in exactly the proportion needed to preserve the mean:

$$
\hat p_{\mathrm{IS}}=\frac{1}{N}\sum_{m=1}^N
\mathbf{1}\{s^{(m)}=s^*\}\frac{p(s^{(m)})}{q(s^{(m)})},
\qquad s^{(m)}\sim q.
$$

The expected contribution is $q(s^*)[p^*/q(s^*)]=p^*$. Squaring the contribution before taking the expectation gives $(p^*)^2/q(s^*)$. Subtract the squared mean and divide by $N$ to get

$$
\operatorname{Var}_q(\hat p_{\mathrm{IS}})
=\frac{(p^*)^2}{N}\left(\frac{1}{q(s^*)}-1\right).
$$

<ol class="concept-flow" aria-label="Importance sampling for a target continuation"><li><strong>Draw under q</strong><span>Generate a full continuation.</span></li><li><strong>Check the target</strong><span>A miss contributes zero.</span></li><li><strong>Weight each hit</strong><span>Use its full-path ratio p/q.</span></li></ol>

The experiment compared three proposals, using 200 trials at each of the same four sample sizes.

| Proposal | How it draws the next character | $q(\text{Not})$ |
| --- | --- | ---: |
| Naive Monte Carlo | Draw from the original model. Every importance weight is 1. | 0.007730 |
| Tilted | At step $t$, put 40% of the mass on the $t$-th target character and use the original model for the other 60%. | 0.189496 |
| Temperature | Raise the model’s next-character probabilities to power $1/1.8$ and renormalize. | 0.002951 |

The weight uses the **full continuation** probability under each distribution, computed along the sampled history. The tilted proposal should cut variance about 30-fold for this target. The temperature proposal spreads mass away from the target path, so the same formula predicts about 2.63 times the naive variance.

![Tilting toward the target lowers RMSE at every tested sample size. The right panel compares repeated estimates at 1,000 draws.](../results/section6/importance_sampling.png)

With ten draws, the naive sampler missed in 96% of trials and the tilted sampler missed in 10%. The tilted estimate with 100 draws had RMSE 0.00163, below the naive result of 0.00255 with 1,000 draws. At 1,000 draws, the temperature proposal had RMSE 0.00437. Its rarer hits carry larger weights, so a few hits can move the estimate substantially. The empirical error ratios vary across sample sizes because each uses a finite set of trials. For a language-model rollout study, the proposal needs to reach the sequences that contribute to the specific quantity being estimated.

# Estimate a training gradient from fewer pairs

## 3. Draw uniform mini-batches

Chapter 3 used mini-batches to update a softmax bigram. Here the weights stay fixed so every gradient estimate can be compared with the same exact answer. The checkpoint comes from 300 full-batch gradient steps at learning rate 15 on the first 50 training passages, giving $M=8{,}544$ pairs. At zero initialization all pairs have the same gradient norm, so that checkpoint would hide the effect of sampling by norm.

Pair $i=(x_i,y_i)$ contributes a matrix $g_i$ with only row $x_i$ possibly nonzero. That row is $p_{x_i}-e_{y_i}$, where $e_{y_i}$ is the one-hot target vector. The full gradient $g$ and the population spread $S^2$ are

$$
g=\frac1M\sum_{i=1}^M g_i,\qquad
S^2=\frac1M\sum_{i=1}^M\lVert g_i\rVert_F^2-\lVert g\rVert_F^2.
$$

A uniform batch averages $B$ pair gradients. With replacement, the draws are independent and their mean squared Frobenius error is $S^2/B$. Without replacement, the error is multiplied by $(M-B)/(M-1)$. Each distinct draw removes one pair from the remaining pool. A batch covering that pool exactly gives the full gradient.

| Batch size | With replacement MSE | Without replacement MSE |
| ---: | ---: | ---: |
| 64 | 0.01301 | 0.01282 |
| 1,024 | 0.000811 | 0.000714 |
| 4,096 | 0.000200 | 0.000105 |
| 8,544 | 0.000096 | 0 to numerical precision |

The 300 trials per batch size followed the theoretical curves. At batch size 64, RMS gradient error was about 0.114, nearly 24 times the full-gradient norm of 0.00478. The update is correct in expectation at this checkpoint. An individual batch can still point in a direction that raises the full training loss.

## 4. Change which pairs get sampled

Draw $B$ indices independently with probabilities $q_i>0$. The full gradient gives every pair weight $1/M$, so compensate for the sampling probability with $1/(M q_i)$:

$$
\hat g=\frac1B\sum_{b=1}^{B}\frac{g_{i_b}}{M q_{i_b}},
\qquad
E[\hat g]=g.
$$

Its MSE is the single-draw second moment minus the squared mean, divided by the batch size:

$$
E\lVert\hat g-g\rVert_F^2
=\frac1B\left(\frac1{M^2}\sum_i\frac{\lVert g_i\rVert_F^2}{q_i}
-\lVert g\rVert_F^2\right).
$$

Cauchy–Schwarz gives $\sum_i\lVert g_i\rVert_F^2/q_i\ge(\sum_i\lVert g_i\rVert_F)^2$, with equality when $q_i$ is proportional to $\lVert g_i\rVert_F$ for the nonzero gradients. Dropping the correction instead changes the mean to $\sum_i q_i g_i$. In that case MSE includes a squared bias that does not shrink with batch size.

# How much did reweighting help?

The four schemes were evaluated over 300 trials per batch size. The largest tested non-uniform batch gives a clear view of the bias term.

| Scheme | Sampling and weighting | MSE at $B=4{,}096$ |
| --- | --- | ---: |
| Uniform | Equal probability per pair, plain average | 0.000202 |
| Gradient norm | Sample in proportion to $\lVert g_i\rVert_F$, apply $1/(M q_i)$ | 0.000194 |
| Uncorrected gradient norm | Use the same proposal, plain average | 0.000389 |
| Mismatched proposal | Sample in proportion to $1/\lVert g_i\rVert_F^2$, apply $1/(M q_i)$ | 0.000412 |

![Gradient MSE by batch size at a fixed checkpoint. Panels compare uniform sampling with and without replacement and the four non-uniform experiment schemes.](../results/section6/gradient_variance.png)

The norm-based proposal reduced theoretical variance by about 4%. The per-pair norms were fairly close to one another at this checkpoint, with a coefficient of variation of 0.208, so uniform sampling was already close to the variance-minimizing proposal. The mismatched proposal favored small gradients and assigned large weights to the larger gradients it drew less often. Its MSE was about twice the uniform result.

The uncorrected scheme’s squared bias was about 0.000174, accounting for 45% of its MSE at this batch size. A larger batch reduces the random spread around the proposal-weighted mean. Training that oversamples rare or difficult examples faces the same choice between preserving the original objective with weights and changing the objective intentionally.

# Methods and source files

| Function or class | Role in this chapter |
| --- | --- |
| [`NGramModel`](../src/probabilistic_lm/count_models.py) | Supplies conditional character probabilities from the fitted trigram. |
| [`exact_sequence_prob`, `proposal_sequence_prob`](../src/probabilistic_lm/monte_carlo.py) | Multiply conditionals along a fixed continuation under the model or proposal. |
| [`sample_sequences_with_weights`](../src/probabilistic_lm/monte_carlo.py) | Draw continuations and track the model-to-proposal ratio. |
| [`make_tilted_proposal`, `make_temp_proposal`](../src/probabilistic_lm/monte_carlo.py) | Construct the target-tilted and temperature proposals. |
| [`importance_sampling_estimate`, `trial_summary`](../src/probabilistic_lm/monte_carlo.py) | Average weighted outcomes and summarize repeated estimates against the exact value. |
| [`SoftmaxBigramModel`](../src/probabilistic_lm/softmax_bigram.py) | Supplies the checkpoint and the exact batch gradient. |
| [`per_example_grad_norms`, `minibatch_gradient`](../src/probabilistic_lm/monte_carlo.py) | Compute pairwise gradient norms and draw uniform mini-batches. |
| [`weighted_gradient_estimate`, `expected_biased_gradient`](../src/probabilistic_lm/monte_carlo.py) | Compute proposal-sampled estimates and the mean of the uncorrected estimator. |
| [`theoretical_minibatch_variance`, `theoretical_is_grad_variance`](../src/probabilistic_lm/monte_carlo.py) | Compute the uniform and importance-weighted variances used for comparison. |

Run [`sec06_monte_carlo.py`](../experiments/sec06_monte_carlo.py) from the model repository with `PYTHONPATH=src .venv/bin/python experiments/sec06_monte_carlo.py`. The [saved outputs](../results/section6/) include the full sample-size and batch-size sweeps.

## Worked example · One hit under a different sampler

Suppose a toy model gives a two-character target probability $p^*=0.02$. A proposal makes the same target ten times as likely, so $q(s^*)=0.20$. In five draws, suppose the second draw is the only hit.

| Outcome | Model probability | Proposal probability | Contribution to the sum |
| --- | ---: | ---: | ---: |
| Target | 0.02 | 0.20 | $0.02/0.20=0.10$ |
| Any other outcome | — | — | 0 |

The raw proposal hit rate is $1/5=0.20$. The weighted estimate for the model is $(0+0.10+0+0+0)/5=0.02$. This trial happens to recover the exact answer. Over repeated trials, the model sampler would miss on $0.98^5\approx90\%$ of runs. The proposal misses on $0.80^5\approx33\%$. More trials contain a hit, and each hit has a smaller contribution.
