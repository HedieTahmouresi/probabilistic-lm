# Evaluation metrics and context shift

In Chapter 4, greedy decoding gave the character trigram a low loss on its own continuation, even as it repeated `the the the`. Evaluation starts by asking whose tokens we score. When the target comes from Shakespeare, we measure how well the model predicts the text. When the model chooses its own next token, we can also ask where those choices take it.

## 1. Score the observed token

Let $p_t$ be the model's probability vector for step $t$, and let $y_t$ be the observed target. The negative log-likelihood at that step is $-\ln p_t(y_t)$. Every halving of the target's probability adds one bit of loss. Probability 1 costs nothing, while probability zero gives infinite loss. For $N$ targets, average the step losses to obtain $L$ in nats per token. Changing the logarithm to base 2 gives empirical cross-entropy $H$ in bits per token:

$$L=-\frac{1}{N}\sum_{t=1}^N\ln p_t(y_t),\qquad H=L/\ln 2.$$

Perplexity is $\exp(L)=2^H$. A model that assigns each observed target probability $1/8$ has perplexity 8. Perplexity gives the same ranking as mean NLL on the same targets, on a scale that can be read as an effective number of equally likely choices.

## 2. Check the target's rank

Top-1 asks whether the target is the highest-ranked token. Top-5 gives credit when it falls among the first five. To handle ties, count $g$ tokens strictly above the target and $e$ tokens tied with it, including the target itself. If $g\ge k$, the credit is zero. If $g+e\le k$, it is one. Otherwise, the tied group shares the remaining slots and the credit is $(k-g)/e$. An unseen word-trigram context that assigns equal mass to 12,896 eligible IDs thus gives a supported target only $5/12{,}896$ Top-5 credit. Vocabulary order cannot turn that tie into a guaranteed hit.

## 3. Check the whole probability vector

The multiclass Brier score at a step is the squared distance between the probability vector and a vector that puts all its mass on $y_t$:

$$\operatorname{BS}_t=\sum_j\big(p_t(j)-\mathbf{1}[j=y_t]\big)^2.$$

It is 0 for a perfect prediction and 2 for a fully confident wrong prediction. With the first token as the target, both $(0.6,0.4,0)$ and $(0.6,0.2,0.2)$ give the same Top-1 credit and NLL. Their Brier scores are $0.32$ and $0.24$ because the second prediction spreads its incorrect mass out. Average the step scores to report Brier over a passage or split.

<!-- page -->

# What changes when each passage gets one vote?

For passage $d$, let $N_d$ be the number of scored targets and $m_d$ its mean step metric. In the token average, each target gets one vote. In the document average, each passage gets one vote.

$$\bar m_{\mathrm{tok}}=\frac{\sum_d N_d m_d}{\sum_d N_d},\qquad \bar m_{\mathrm{doc}}=\frac{1}{D}\sum_d m_d.$$

The full evaluation scores 722 Shakespeare validation passages. We use the fitted Bayesian unigram, bigram, and trigram for each tokenizer and the character softmax bigram from Chapter 3. The history comes from the observed passage, padded with `<BOS>` where needed. Every passage adds an `<EOS>` target. The test split is reserved for Chapter 8.

| Model | Token NLL | Doc NLL | Token PPL | Top-1 | Top-5 | Brier |
|:--|--:|--:|--:|--:|--:|--:|
| Character unigram | 3.3341 | 3.5227 | 28.05 | 0.152 | 0.401 | 0.9452 |
| Character bigram | 2.4861 | 2.4955 | 12.01 | 0.264 | 0.656 | 0.8525 |
| Character trigram | 2.0272 | 2.0164 | 7.59 | 0.390 | 0.764 | 0.7415 |
| Character softmax bigram | 2.5150 | 2.5299 | 12.37 | 0.264 | 0.656 | 0.8528 |
| Word unigram | 4.6088 | 4.6981 | 100.36 | 0.365 | 0.505 | 0.8596 |
| Word bigram | 4.1688 | 4.0552 | 64.63 | 0.419 | 0.552 | 0.6643 |
| Word trigram | 4.5877 | 4.4905 | 98.27 | 0.414 | 0.551 | 0.6889 |

NLL is in nats per target. The last three columns are token averages. The [full results](../results/section5/metrics_full_val.csv) also give their document averages and cross-entropy in bits.

The averages separate when loss varies systematically with passage length. For the character unigram, loss falls as passages get longer (correlation $-0.519$), so giving long passages more weight lowers mean NLL. A rare speaker name can make up much of a short passage. The word bigram shows the reverse pattern (correlation $+0.115$). Predictable whitespace and ending transitions can make up a larger share of short passages when the model conditions on context.

Document perplexity is $\exp(\bar L_{\mathrm{doc}})$, the geometric mean of the passage perplexities. Averaging the perplexities directly gives each high-loss outlier more influence because exponentiation is convex. For the word bigram, the geometric mean is 57.69 and the arithmetic mean is 141.56. Both use one weight per passage. The difference is when the exponential is applied.

[Passage length and aggregation plots](../results/section5/doc_vs_token_metrics.png)

<!-- page -->

# Compare tokenizers on the same bytes

A word token can cover several UTF-8 bytes, so exponentiating its average loss answers a different question from exponentiating character loss. Bits per byte uses the original text as the denominator. If $B_d$ is the raw byte count and $H_d$ is the mean cross-entropy in bits per target for passage $d$, then

$$\mathrm{BPB}_{\mathrm{corpus}}=\frac{\sum_d N_d H_d}{\sum_d B_d}.$$

The document-level BPB in the saved results averages each passage's own ratio $N_d H_d/B_d$. The corpus ratio weights by bytes.

## Check that the text survives

Chapter 0 kept the original passage separators, so we know the byte count before tokenizing. The evaluator checks that decoding reproduces each raw passage and that no `<UNK>` was used. Otherwise, distinct spellings can become the same ID and the bit total leaves out information needed to recover the text. Full validation has 104,802 bytes. Character tokenization passes the check, while the word tokenizer replaces 1,519 tokens with `<UNK>` (3.51% before counting `<EOS>`).

| Model | Full validation BPB | Shared subset BPB | Shared subset token PPL |
|:--|--:|--:|--:|
| Character trigram | 2.9447 | 2.6104 | 5.96 |
| Word bigram | Unavailable | 2.0476 | 26.83 |
| Word trigram | Unavailable | 2.1553 | 31.90 |

The shared subset contains 181 passages and 13,364 bytes. Both tokenizers reproduce those exact bytes. The word bigram needs fewer bits per byte than the character trigram there, even though its perplexity per token is higher. The comparison applies to those 181 passages. They average about 74 bytes compared with 145 on full validation, and the selection favors passages whose words already have IDs.

The full-validation character trigram scores 2.9246 bits per target and 2.9447 bits per byte. The extra cost comes from 722 `<EOS>` targets. They contribute to the numerator, while the original text still has 104,802 bytes.

[Lossless subset results](../results/section5/bpb_lossless_subset.csv) · [BPB comparison plot](../results/section5/bpb_comparison.png)

<!-- page -->

# Feed back the reference or the prediction

**Teacher forcing (TF)** feeds the observed next token into the history after scoring it. **Autoregressive rollout (AR)** feeds in the decoder's pick. Both begin with the same observed prefix, so the first-step distribution and true-token scores agree. After that, their contexts can differ.

The experiment compares TF with greedy, random, and top-$p$ ($p=0.9$) rollout using seed 42. Character runs take a 20-token prompt and score the next 30 steps on 540 qualifying passages. Word runs take 10 prompt tokens and score 20 steps on 392 passages. These filters and fixed horizons explain why the TF means here differ from the full-validation means. AR masks `<BOS>`, `<EOS>`, and `<UNK>` for token selection and breaks exact greedy ties at random. Scoring always uses the original model distribution, as in Chapter 4.

<figure class="first-feedback">
<svg viewBox="0 0 590 108" role="img" aria-labelledby="feedback-title" xmlns="http://www.w3.org/2000/svg">
<title id="feedback-title">Character trigram true NLL before and after the first feedback token</title>
<text x="95" y="22" text-anchor="middle" class="diagram-label">Step 1 · shared prompt</text>
<text x="399" y="22" text-anchor="middle" class="diagram-label">Step 2 · histories can differ</text>
<circle cx="95" cy="66" r="4" fill="#243b65"/>
<path d="M102 66 H230 L314 46 H330 M230 66 L314 87 H330" fill="none" stroke="#657587" stroke-width="1.5"/>
<text x="86" y="70" text-anchor="end">1.830</text>
<text x="339" y="51">Teacher forcing · 2.038</text>
<rect x="331" y="69" width="151" height="28" rx="4" fill="#f2e4d0"/>
<text x="339" y="88">Greedy rollout · 4.196</text>
</svg>
<figcaption>True NLL in nats per target across the 540 character-trigram prompts. The paths split after the first token is fed back.</figcaption>
</figure>

## Score both targets at the same step

**True NLL** scores the original passage's token at that position under the current history. True Top-1, Top-5, and Brier use that same target. **Self NLL** scores the token actually appended to the history. The two losses coincide under TF. Under AR, a plausible alternative continuation can put the reference token out of place. True NLL then measures how poorly the generated history predicts that specific reference, which can rise even when the new context is familiar to the model.

## Count the contexts each method visits

We track the number of distinct contexts and the fraction of visits to contexts absent from training. Those measures capture different behavior. A repetitive loop can revisit a few familiar contexts and have a low unseen rate.

Normalize the context counts for TF and AR to get empirical distributions $P$ and $Q$. Total variation is half the total absolute change in mass across contexts. Jensen–Shannon divergence (JSD) measures how far each distribution is from their midpoint $M$:

$$\mathrm{TV}(P,Q)=\tfrac12\sum_c|P(c)-Q(c)|,$$
$$\mathrm{JSD}(P,Q)=\tfrac12 D_{\mathrm{KL}}(P\Vert M)+\tfrac12 D_{\mathrm{KL}}(Q\Vert M),\qquad M=(P+Q)/2.$$

JSD uses base-2 logs here. Both measures are zero when the context proportions match. They can detect a shift among familiar contexts even when the unseen-context rate stays at zero.

<!-- page -->

# Greedy revisits familiar contexts while sampling can leave them

We expected greedy to concentrate visits in a few familiar contexts and sampling to visit a wider range. With the character trigram, greedy cuts self NLL from 1.993 to 1.028 nats and cuts the number of distinct contexts from 635 to 234. The unseen rate is zero, yet TV from teacher forcing reaches 0.825. Greedy repeatedly gives itself high-probability targets in a narrow set of histories.

The word trigram shows what happens when a sampler reaches contexts whose counts are sparse. Its unseen-context rate rises from 6.9% under teacher forcing to 65.3% with top-$p$ and 74.4% with random sampling. By step 20, random reaches 99.2%. When a context falls back to nearly uniform predictions, the original next token gets little probability and little Top-5 credit. Low-order models behave differently: banning `<UNK>` can reduce the word bigram's unseen rate by preventing an unknown token from being fed back.

Top-$p$ on the character softmax bigram shows why reference loss alone is hard to interpret. True NLL rises from 2.472 to 4.190 even though every context is seen in training and context TV is only 0.065. Different histories can visit familiar contexts at similar rates while putting them in a different order. A token from the original passage can then be unlikely at a given step.

[Rollout summary](../results/section5/tf_vs_ar_summary.csv) · [Scores across the horizon](../results/section5/tf_vs_ar_horizon.png) · [Context comparisons](../results/section5/context_shift.png)

## Methods and source files

| Function or class | What it does here | Source file |
|:--|:--|:--|
| `make_prob_fn` | Give count models, the softmax bigram, and callables a common probability interface. | [evaluation.py](../src/probabilistic_lm/evaluation.py) |
| `nll_from_prob`, `cross_entropy_from_prob`, `perplexity` | Score the true token and convert between units and scales. | [evaluation.py](../src/probabilistic_lm/evaluation.py) |
| `top_k_accuracy_step`, `brier_score_step` | Score target rank with ties and score the full probability vector. | [evaluation.py](../src/probabilistic_lm/evaluation.py) |
| `is_lossless`, `bits_per_byte` | Check the round trip before normalizing total bits by raw bytes. | [evaluation.py](../src/probabilistic_lm/evaluation.py) |
| `evaluate_passages` | Score observed passages and aggregate by target or passage. | [evaluation.py](../src/probabilistic_lm/evaluation.py) |
| `rollout_mode`, `compare_tf_vs_ar` | Run matched trajectories and summarize their scores and contexts. | [context_shift.py](../src/probabilistic_lm/context_shift.py) |
| `total_variation`, `jensen_shannon` | Compare normalized counts of contexts visited. | [context_shift.py](../src/probabilistic_lm/context_shift.py) |

[Assignment handout](../../internship-statistics-project.pdf) · [Study guide](../../.agents/STUDY_GUIDE.md#section-5--evaluation-metrics--context-shift) · [Results report](../report.md#5-evaluation-metrics-and-context-shift) · [Experiment](../experiments/sec05_evaluation.py) · [Tests](../tests/test_evaluation.py)

<!-- page -->

## Worked example · Change the weights, then change the history {#worked-example}

Take two ASCII passages, `a` and `abab`, with one character per token and an extra `<EOS>` target per passage. Suppose the model assigns the following probabilities to their successive observed targets.

| Passage | Target probabilities, ending with `<EOS>` | Total bits | Bits per target | Raw bytes |
|:--|:--|--:|--:|--:|
| `a` | $1/4,\ 1/4$ | 4 | 2 | 1 |
| `abab` | $1/2,\ 1/2,\ 1/2,\ 1/2,\ 1/2$ | 5 | 1 | 4 |

Each $1/4$ costs 2 bits and each $1/2$ costs 1 bit. The token mean is $9/7$ bits per target ($0.891$ nats), yielding perplexity $2^{9/7}\approx2.44$. Giving the passages equal weight produces $(2+1)/2=1.5$ bits per target ($1.040$ nats) and perplexity $2^{1.5}\approx2.83$. The longer passage has easier targets, so weighting by target count lowers the loss. On the lossless encoding, corpus BPB is $9/(1+4)=1.8$.

### Roll out from the first `a` of `abab`

For a separate rollout trace on the same reference, use a toy bigram with $P(a\mid a)=1/2$, $P(b\mid a)=1/2$, and $P(a\mid b)=3/4$. Give the rest of row `b` to `<EOS>`. Break the tie after `a` in favor of `a` for this hand trace. Step 1 scores the reference `b` at $1/2$ on both paths. The next reference target is `a`.

<figure class="history-diagram">
<svg viewBox="0 0 610 168" role="img" aria-labelledby="history-title history-desc" xmlns="http://www.w3.org/2000/svg">
<title id="history-title">The first feedback token changes the second-step context</title>
<desc id="history-desc">Starting from a, teacher forcing appends the reference b, then scores the reference a at three quarters. Greedy appends a, then scores the same reference a at one half.</desc>
<text x="10" y="28" class="diagram-label">Feedback at step 1</text>
<text x="270" y="28" class="diagram-label">Bigram context</text>
<text x="440" y="28" class="diagram-label">Step 2 score for reference a</text>
<rect x="8" y="43" width="202" height="45" rx="4" fill="#e7ecf0"/>
<rect x="268" y="43" width="102" height="45" rx="4" fill="#e7ecf0"/>
<rect x="8" y="103" width="202" height="45" rx="4" fill="#e7ecf0"/>
<rect x="268" y="103" width="102" height="45" rx="4" fill="#f2e4d0"/>
<path d="M218 65 H259 M252 60 L259 65 L252 70 M378 65 H429 M422 60 L429 65 L422 70 M218 125 H259 M252 120 L259 125 L252 130 M378 125 H429 M422 120 L429 125 L422 130" fill="none" stroke="#657587" stroke-width="1.5"/>
<text x="20" y="70">Teacher forcing appends b</text>
<text x="20" y="130">Greedy appends a</text>
<text x="319" y="70" text-anchor="middle">b</text>
<text x="319" y="130" text-anchor="middle">a</text>
<text x="440" y="70">P(a | b) = 3/4</text>
<text x="440" y="130">P(a | a) = 1/2</text>
</svg>
<figcaption>The reference target stays fixed at step 2. The row used to score it changes.</figcaption>
</figure>

Step 2 true NLL is $-\ln(3/4)\approx0.288$ under teacher forcing and $-\ln(1/2)\approx0.693$ on the greedy path. The gap appears even though the model has a probability row for both contexts.

[Back to Chapter 4's decoding example](chapter-04.html#worked-example)
