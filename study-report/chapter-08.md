# Statistical validation on held-out text

Chapter 7 used validation data to choose the ensemble weights. Once those weights are frozen, a held-out comparison can ask three different questions. How large is the loss gap, how precisely can we estimate it, and is the gain large enough to matter?

I evaluated the frozen unigram, bigram, trigram, and ensemble models on 723 passages from the sequential Shakespeare test split. The vocabularies and model counts came from training. The smoothing constants from Section 2 and the EM weights from Section 7 were fixed before this evaluation. Negative log-likelihood (NLL) is measured in nats per target, with `<EOS>` included. There were 83,132 character targets and 34,766 word targets. The character tokenizer is lossless here. Word tokenization maps 4.43% of the non-`<EOS>` targets to `<UNK>`, so word BPB is undefined under the lossless rule from Section 5.

The ensemble had the lowest corpus NLL for both tokenizers, at 2.1008 for characters and 3.8327 for words. I use $A-B$ throughout for loss differences, so a negative value favors $A$. A model that wins on corpus NLL can still narrow or lose its lead on another metric. For instance, the word bigram had slightly lower Brier loss (0.6765) than the word ensemble (0.6855). The full metrics are in [test_summary.csv](../results/section8/test_summary.csv).

## 1. Resample paired passages to estimate the corpus gap

The larger gaps between model orders should be easier to distinguish from noise than the smaller character ensemble gain. Both models score the same passages. Subtracting their losses within each speech controls for difficulty shared by the two models. Resampling individual targets would break up runs of related predictions within a speech. I used a passage as the block and treated blocks as independent for inference. Neighboring speeches can still share a scene or speaker, so this is a working assumption for this split.

Let $d_b=L_A(b)-L_B(b)$ be the difference of mean NLLs on passage $b$, and let $n_b$ be its number of targets. For each of 5,000 bootstrap replicates I sampled $B=723$ passage indices $b_i$ with replacement and computed the token-weighted corpus difference (Tok $\Delta$):

$$\hat{\Delta}^{*}=\frac{\sum_{i=1}^{B} n_{b_i}d_{b_i}}{\sum_{i=1}^{B} n_{b_i}}.$$

## 2. Test the mean passage gap and adjust for six comparisons

The ordinary and adjusted bootstrap intervals use the same draws. The adjusted interval takes more extreme quantiles, replacing the tail probability $\alpha/2$ with $\alpha/(2K)$. The paired $t$ test asks whether the mean passage difference is zero. It gives all passages equal weight (Doc $\Delta=\bar d$) and uses $t=\bar d/(s_d/\sqrt B)$, where $s_d$ is the sample standard deviation of the paired passage differences. The reference distribution has $B-1=722$ degrees of freedom. The six reported comparisons form the Bonferroni family, so the cutoff is $0.05/6\approx0.00833$ and $p_{\mathrm{adj}}=\min(1,6p)$. The adjustment applies to this family.

| Pair ($A-B$) | Tok $\Delta$ | 95% Tok CI | Bonferroni Tok CI | Doc $\Delta$ | Doc $t$ ($p_{\mathrm{adj}}$) |
| --- | ---: | --- | --- | ---: | ---: |
| Char Ensemble − Trigram | −0.0251 | [−0.0280, −0.0224] | [−0.0291, −0.0216] | −0.0549 | −19.33 (1.19e−66) |
| Char Trigram − Bigram | −0.3627 | [−0.3723, −0.3525] | [−0.3754, −0.3491] | −0.2753 | −27.35 (8.24e−113) |
| Char Bigram − Unigram | −0.8823 | [−0.8988, −0.8669] | [−0.9045, −0.8613] | −1.0629 | −86.70 (underflow) |
| Word Ensemble − Bigram | −0.5558 | [−0.5776, −0.5350] | [−0.5852, −0.5280] | −0.6147 | −51.77 (1.88e−244) |
| Word Trigram − Bigram | +0.6018 | [+0.5746, +0.6302] | [+0.5659, +0.6403] | +0.7381 | +38.62 (4.75e−177) |
| Word Trigram − Unigram | +0.2906 | [+0.2429, +0.3401] | [+0.2290, +0.3545] | +0.4298 | +13.48 (2.53e−36) |

![All six token-weighted intervals exclude zero. The character ensemble’s interval stays inside the practical band of ±0.05 nats per target.](../results/section8/paired_bootstrap.png)

All six Doc tests reject after adjustment, and all six token-weighted intervals exclude zero. The surprise was the word trigram. On validation it led the word unigram by 0.021 nats, and on test it trailed by 0.2906 nats. The later test passages have a higher `<UNK>` rate (4.43% against 3.51% in validation). Sparse word contexts are one plausible reason why the trigram has trouble carrying its validation advantage over to this split. The split also changes the underlying text, so the higher unknown-token rate alone cannot explain the reversal. For a benchmark that will be used on later texts, the ranking on held-out passages is part of the evidence for choosing the order.

# How much information does a passage contain?

## 3. Check dependence between nearby loss differences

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

![Autocorrelation of loss gaps and standard-error inflation by block size](../results/section8/token_dependence.png)

Lag 1 was positive for both comparisons (0.316 for characters, 0.130 for words). Words dipped to −0.081 at lag 2. Alternation between words and standalone spaces could contribute to that pattern. For the character contrast, the passage-level SE was about 1.77 times the single-target SE. The VIF at 500 targets was larger still. Those blocks can span several related speeches, and the fixed-size blocks and variable-length passages also group the data differently. For model comparisons on text, the nominal number of predictions can greatly overstate the information available for an error bar.

## 4. Estimate power for a passage-mean effect

For the two ensemble comparisons, the power calculation asks how much text would be needed to detect a specified Doc effect $\delta$. With passage-difference SD $\sigma_d$, put $\lambda=|\delta|\sqrt B/\sigma_d$ and $z=z_{1-\alpha/2}$. For a two-sided normal approximation the power at $B$ passages is $\Phi(\lambda-z)+\Phi(-\lambda-z)$. The planning estimate for 80% power rounds up $[(z+z_{0.80})\sigma_d/|\delta|]^2$, using the nearer rejection tail. The calculation uses the measured test-set SD to show how power would change for different effect sizes. I expected the higher-variance word contrast to need many more passages for the same size effect.

| Pair | Doc effect (nats) | Blocks at $\alpha$ | Blocks at $\alpha/6$ | Power at 723, $\alpha$ | Power at 723, $\alpha/6$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Char Ensemble − Trigram | 0.01 | 457 | 705 | 94.1% | 81.2% |
| Char Ensemble − Trigram | 0.02 | 115 | 177 | 100.0% | 100.0% |
| Char Ensemble − Trigram | 0.05 | 19 | 29 | 100.0% | 100.0% |
| Word Ensemble − Bigram | 0.01 | 8,002 | 12,346 | 13.4% | 3.6% |
| Word Ensemble − Bigram | 0.02 | 2,001 | 3,087 | 39.2% | 17.0% |
| Word Ensemble − Bigram | 0.05 | 321 | 494 | 98.8% | 94.2% |

![Normal-approximation power at alpha 0.05 and the Bonferroni cutoff](../results/section8/power_curves.png)

The word SD was 0.3193 against 0.0763 for characters. Squaring their ratio gives roughly 17.5 times the passage count at the same target power, before rounding. For a word gap of 0.05 nats, the Bonferroni cutoff raises the estimate from 321 to 494 passages. At the test size, a 0.01-nat word gap would be hard to distinguish from noise even before adjustment. The normal calculation can be optimistic with very few passages because Student's $t$ has heavier tails. For planning a comparison on new text, I would use pilot passages to estimate the SD and size the test for the smaller effects I want to detect.

# Do the same models get different tokens right?

## 5. Test paired accuracy with McNemar

For a pair of Top-1 decisions on one target, $n_{10}$ counts cases only $A$ gets right and $n_{01}$ counts cases only $B$ gets right. Under equal marginal accuracy and independent units, $n_{10}$ conditional on $m=n_{10}+n_{01}$ follows $\mathrm{Binomial}(m,\tfrac12)$. The exact two-sided $p$ doubles the lower binomial tail at $\min(n_{10},n_{01})$, capped at one. The continuity-corrected statistic is $\max(0,|n_{10}-n_{01}|-1)^2/m$ for $m>0$.

To isolate dependence while keeping the marginal accuracies equal under the null, I simulated 500 sequences of 1,000 paired decisions per regime. The chain starts from the state probabilities and copies the preceding state with probability $\rho$, otherwise drawing a fresh state. Under $H_0$, $p_{10}=p_{01}=0.15$. The difference score for one decision is $+1$, $-1$, or zero, with lag-$k$ correlation $\rho^k$. The asymptotic variance multiplier is $1+2\sum_{k=1}^\infty \rho^k=(1+\rho)/(1-\rho)$. I expected higher persistence to raise the mean naive $\chi^2$ and the false-positive rate even though both models retain equal marginal accuracy.

![Synthetic McNemar null rejection and mean chi-square against asymptotic reference curves](../results/section8/mcnemar_dependence.png)

The continuity-corrected test rejected 5.4% of independent null sequences and 48.0% of null sequences at $\rho=0.8$. The mean statistic rose from 0.98 to 8.35, near asymptotic references one and nine. Finite sequence length, the continuity correction, and simulation variation can account for differences from the reference curves. Under the independent alternative ($p_{10}=0.18$, $p_{01}=0.12$), rejection was 92.6%. The exact binomial version also over-rejected under dependence because it uses the same independence assumption. The five regimes are in [mcnemar_synthetic.csv](../results/section8/mcnemar_synthetic.csv).

## Sample one decision per passage

For real text I sampled one uniform target per passage, including `<EOS>`, and used the same targets for both models in each pair. This gives each passage one vote and avoids within-passage clusters. The independence of different passages is still an assumption. I expected few discordances for the character ensemble and trigram because their overall Top-1 rates are close.

| Pair | $n_{10}$ | $n_{01}$ | Corrected $\chi^2$ | Exact $p$ |
| --- | ---: | ---: | ---: | ---: |
| Char Ensemble − Trigram | 2 | 0 | 0.50 | 0.500 |
| Char Trigram − Bigram | 109 | 28 | 46.72 | 1.74e−12 |
| Word Ensemble − Bigram | 24 | 6 | 9.63 | 0.00143 |

Only two sampled decisions distinguish the character ensemble from the trigram, so the result supplies little evidence of an accuracy gap. Using every target in a naive McNemar test would group dependent decisions and change the weighting toward long speeches. Even with independent targets, a true accuracy gap tends to produce a larger statistic at larger sample sizes, so comparing real-text statistics from the two sample sizes cannot isolate dependence. For full-text accuracy I would resample the paired passages and recompute a token-weighted accuracy gap.

# Are the differences large enough to matter?

## 6. Compare loss gaps with a practical threshold

I used an absolute corpus gap of 0.05 nats per target as a practical threshold, about a 5% relative perplexity change since $\mathrm{PPL}_A/\mathrm{PPL}_B=e^{\Delta_{\mathrm{Tok}}}$. Five of the six reported pairs cross that threshold. The word ensemble lowers perplexity from 80.52 to 46.19 over the word bigram. The character ensemble changes it from 8.38 to 8.17 over the trigram and raises Top-1 accuracy by 0.095 percentage points. Its average passage gain, 0.0549 nats, is larger than its corpus gain, 0.0251 nats, because length weighting pulls the measured gain toward zero here. The corpus interval is narrow and sits inside the practical band. On a latency-sensitive character model, I would weigh that corpus gain against serving an extra mixture.

# Methods and source files

| Function | Role in this chapter |
| --- | --- |
| [`collect_passage_nlls`](../src/probabilistic_lm/validation.py) | Collects mean passage NLL and target counts for pairing and weighting. |
| [`paired_bootstrap_ci`](../src/probabilistic_lm/validation.py) | Resamples paired observations and forms percentile intervals, with target counts supplied as weights for corpus NLL. |
| [`paired_t_test`, `bonferroni_correction`](../src/probabilistic_lm/validation.py) | Tests the mean paired passage difference and adjusts the reported family of comparisons. |
| [`block_means`, `lag_autocorrelation`, `block_se_and_vif`](../src/probabilistic_lm/validation.py) | Groups consecutive losses and measures dependence and its effect on standard errors. |
| [`paired_test_power`, `required_blocks_for_power`](../src/probabilistic_lm/validation.py) | Estimate two-sided power and the passage count needed for a specified effect. |
| [`mcnemar_test`](../src/probabilistic_lm/validation.py) | Counts discordances and returns exact and chi-square results for paired correctness decisions. |
| [`evaluate_passages`](../src/probabilistic_lm/evaluation.py) | Reports held-out loss, perplexity, accuracy, and other predictive metrics. |

Reproduce with base seed 42 using [`sec08_validation.py`](../experiments/sec08_validation.py). From the model repository, run `PYTHONPATH=src .venv/bin/python experiments/sec08_validation.py`. The [saved outputs](../results/section8/) contain the full comparisons and diagnostics.

## Worked example · Keep the speech together

Suppose three passages have the following paired mean losses. The last column is the contribution to the numerator of the token-weighted difference.

| Passage | Targets $n_b$ | Loss A | Loss B | Difference $d_b$ | $n_b d_b$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 1.8 | 2.0 | −0.2 | −2 |
| 2 | 30 | 2.1 | 2.0 | +0.1 | +3 |
| 3 | 10 | 1.7 | 2.0 | −0.3 | −3 |

The mean passage gap is $(-0.2+0.1-0.3)/3=-0.1333$ nats per target. The corpus gap is $(-2+3-3)/50=-0.040$ nats per target. Passage 2 favors B and contains most of the targets, so the corpus estimate gives it more influence.

<ol class="concept-flow" aria-label="The resampling unit"><li><strong>Keep one record per passage</strong><span>Target count, loss A, and loss B travel together.</span></li><li><strong>Draw passage records</strong><span>A record can appear more than once.</span></li><li><strong>Recompute the corpus gap</strong><span>Divide the sampled total loss gap by the sampled target count.</span></li></ol>

For one bootstrap draw, take passage indices $(2,2,3)$. The corpus gap for this replicate is $(3+3-3)/(30+30+10)=+0.0429$ nats per target. That replicate favors B. The interval comes from the distribution across many such draws, using the same sign convention each time.
