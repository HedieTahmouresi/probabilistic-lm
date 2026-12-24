# Text generation and decoding

After `ROMEO:\n`, the character model gives each possible next character a probability. Once the decoder chooses a character, that choice changes the context for the next prediction. A continuation can start with a less likely character and still have a higher probability by the time it ends. How much of that future should the decoder consider before it commits?

## Score a continuation

For a prompt $x$ and $L$ generated tokens $w_1,\ldots,w_L$, the chain rule multiplies the successive next-token probabilities. Taking logs turns that product into a sum:

$$S(w_{1:L})=\sum_{t=1}^{L}\log P_{\mathrm{model}}(w_t\mid x,w_{<t}).$$

Each term uses the prompt and the generated prefix. Maximizing $S$ also maximizes the sequence probability because the logarithm preserves order. An exact search over $V$ choices at each of $L$ steps can require scoring $V^L$ continuations. Greedy commits to one prefix. Beam search keeps several in play. The sampling methods draw a token from a distribution at each step.

## Choose a token, then score it under the model

Chapter 3 supplies the logits directly from a softmax bigram row. A count model supplies $z_i=\log P(i\mid x,w_{<t})$, with $z_i=-\infty$ for zero probability. The adapter gives both models the same interface.

Before selection, a mask excludes `<BOS>` and `<UNK>` and blocks `<EOS>` until the minimum length is reached. A sampler renormalizes over the candidates it can draw. The score $S$ still uses the original model probabilities. If the only allowed tokens have model probabilities 0.4 and 0.1, the sampler draws the first with probability 0.8, but the sequence score adds $\ln(0.4)$. This keeps scores comparable across decoders using the same model.

<!-- page -->

# Six ways to choose the next token

## 1. Greedy

Take the allowed token with the largest score and append it to the prefix. The experiment breaks ties by lowest token ID. One choice can put the model into a cycle: if a familiar context leads back to itself, greedy makes the same choices each time it returns.

## 2. Beam search

At each step, expand the surviving prefixes and keep the best $B$ candidates. Here each prefix contributes at most its best $B$ allowed extensions. Rank each candidate by $S(w_{1:t})/t^\gamma$, where $\gamma=0$ uses the cumulative log probability and $\gamma=1$ uses the mean. For candidates of equal length, the denominator is the same, so both settings give the same ranking. With width 1 and the experiment's tie rule, beam search makes the same choices as greedy. A prefix that falls off the beam cannot re-enter it.

## 3. Random sampling

Draw from the model probabilities after masking and renormalizing, then append the draw and recompute the next distribution. Even an allowed token with small positive probability can be drawn. A fixed seed makes one run reproducible.

## 4. Temperature sampling

Apply softmax to the allowed logits divided by $T>0$:

$$q_T(i)=\frac{\exp(z_i/T)}{\sum_{j\in A}\exp(z_j/T)},\qquad i\in A,$$

where $A$ is the set of allowed tokens. At $T=1$ this gives random sampling. Lowering $T$ widens relative logit gaps and concentrates mass on higher-scoring tokens. Raising it flattens the distribution over tokens with positive model probability.

## 5. Top-$k$ sampling

Keep the $k$ highest-probability candidates and renormalize their mass before drawing. The cutoff is a count. A fixed $k$ can keep most of the probability in one context and much less in another. With $k=2$, it keeps two candidates whether their combined mass is 0.99 or 0.40.

## 6. Top-$p$ sampling

Sort candidates by probability and keep the smallest prefix whose cumulative mass reaches $p$. Then renormalize and draw. For probabilities $(0.70,0.20,0.10)$ and $p=0.80$, keep the first two candidates. Their sampling probabilities are $0.70/0.90$ and $0.20/0.90$. With a more concentrated row, the same threshold could keep just one token.

<!-- page -->

# High probability can produce a loop

We expected search to find high-scoring repetitions and high temperature to increase diversity. All six strategies continued the same prompt, `ROMEO:\n`, within each model. The character Bayesian trigram ($\alpha=0.1$) generated 160 character tokens and the word Bayesian bigram ($\alpha=0.001$) generated 50 word-tokenizer tokens, including spaces and punctuation. Stochastic settings used 20 seeds, 42–61.

Mean NLL is $-S/L$ in nats per token. Distinct-3 divides the number of distinct token triples by the number of overlapping three-token windows in a continuation. The table averages that ratio over trials. Read each model's columns together. Their tokens and generation lengths differ.

| Strategy | Char NLL | Char distinct-3 | Word NLL | Word distinct-3 |
|:--|--:|--:|--:|--:|
| Greedy | 1.0098 | 0.032 | 1.7116 | 0.062 |
| Beam ($B=5$) | 1.0040 | 0.044 | 1.7116 | 0.062 |
| Random ($T=1$) | 2.1452 | 0.916 | 5.5344 | 0.988 |
| Temperature ($T=1.5$) | 3.1294 | 0.983 | 9.3202 | 1.000 |
| Top-$k$ ($k=20$) | 2.0281 | 0.901 | 2.4095 | 0.831 |
| Top-$p$ ($p=0.9$) | 1.8180 | 0.877 | 4.2856 | 0.981 |
| Real validation excerpts | 2.0441 | 0.897 | 4.1427 | 0.964 |

Character greedy starts `The the the the the …`. Each trip around the loop adds familiar transitions with little new text. With beams of width 2 and 3, `That` pushes `The ` out of the search early. Both beams reach the same loop, but their opening costs them 1.0105 nats per character token overall versus 1.0098 for greedy.

At $T=1.5$, the word runs round to a distinct-3 of 1.000, yet a sample begins `Elevendemesnespatesconcord…`. Spaces are separate tokens, so a draw can jump directly from one word token to another. Distinct-3 rewards new triples even when they are hard to read.

Top-$p$ at 0.9 lands near the validation excerpts on both metrics for both models. The excerpts are the first 160 character tokens of 213 validation passages or the first 50 word-tokenizer tokens of 267 passages. They start from `<BOS>` and can contain `<UNK>`, so they give a reference range under different starting and masking conditions. These numbers tell us about probability and repetition. The sample text shows where those measures miss readability.

[Full comparison](../results/section4/comparison.csv) · [Probability and diversity plot](../results/section4/prob_vs_diversity.png) · [Parameter sweeps](../results/section4/parameter_sweeps.png) · [Sample continuations](../results/section4/samples.json)

<!-- page -->

# Why the beam kept going

When completed and unfinished sequences of different lengths compete, cumulative log probability can favor an early stop. Every extra token adds a nonpositive term. Dividing by length changes that comparison. The unit test isolates the effect: with width 3, the unnormalized beam returns `[EOS]`, while normalization returns four `A` tokens in the same toy model.

The corpus experiment allowed `<EOS>` from the first step and kept the same length caps. The toy result suggested an early-stop effect in the unnormalized beam. Both beam settings reached the cap on both models, as did greedy.

| Strategy | Character mean length | Character stop rate | Word mean length | Word stop rate |
|:--|--:|--:|--:|--:|
| Greedy | 160 | 0% | 50 | 0% |
| Beam ($B=5,\gamma=0$) | 160 | 0% | 50 | 0% |
| Beam ($B=5,\gamma=1$) | 160 | 0% | 50 | 0% |
| Random ($T=1$) | 85.55 | 85% | 37.85 | 45% |

Chapter 0's passage splitter keeps the blank-line separator at the end of each passage. That puts `<EOS>` immediately after the separator in training. After `\n\n`, the learned stop probability was about 0.999 for the character trigram and 0.998 for the word bigram. After the context ending in `the `, it was about $4.3\times10^{-6}$ and $7.1\times10^{-9}$, respectively. Search stayed in the loop. Random draws sometimes reached the blank-line context where stopping was likely. Length normalization changes how the beam ranks endings it has found. The contexts it reaches determine which endings are available to rank.

[Stopping results](../results/section4/eos_length_bias.csv) · [Transition diagnostics](../results/section4/summary.json)

## Methods and source files

| Function or class | What it does here | Source file |
|:--|:--|:--|
| `make_logit_fn`, `mask_logits` | Share a score interface and enforce token exclusions. | [decoding.py](../src/probabilistic_lm/decoding.py) |
| `pick_greedy_id`, `greedy_decode` | Choose one allowed token, with a reproducible tie rule. | [decoding.py](../src/probabilistic_lm/decoding.py) |
| `beam_search_decode` | Expand, score, and prune prefixes, retaining finished candidates. | [decoding.py](../src/probabilistic_lm/decoding.py) |
| `sample_decode`, `logits_to_probs` | Build the sampling distribution and draw a token. | [decoding.py](../src/probabilistic_lm/decoding.py) |
| `top_k_probs`, `top_p_probs` | Filter by token count or cumulative mass and renormalize. | [decoding.py](../src/probabilistic_lm/decoding.py) |
| `build_counterexample_model`, `brute_force_decode` | Build the toy model and check the best complete sequence. | [decoding.py](../src/probabilistic_lm/decoding.py) |
| `distinct_ngram_ratio` | Measure how many generated token windows are unique. | [decoding.py](../src/probabilistic_lm/decoding.py) |

[Assignment handout](../../internship-statistics-project.pdf) · [Study guide](../../.agents/STUDY_GUIDE.md#section-4--text-generation--decoding) · [Results report](../report.md#4-text-generation-and-decoding) · [Experiment](../experiments/sec04_decoding.py) · [Tests](../tests/test_decoding.py)

<!-- page -->

## Worked example · The best first token can lose {#worked-example}

Use the existing two-step model with tokens `a`, `b`, and `c`. Read each group from the first-token probability through the conditional probabilities to the joint scores. Each leaf multiplies its two branch probabilities.

<figure class="probability-tree">
<svg viewBox="0 0 630 262" role="img" aria-labelledby="tree-title tree-desc" xmlns="http://www.w3.org/2000/svg">
<title id="tree-title">All nine two-token continuations</title>
<desc id="tree-desc">First-token probabilities for a, b, and c are 0.40, 0.35, and 0.25. Width two prunes c, whose continuation ca has the highest joint probability, 0.2250.</desc>
<rect x="279" y="8" width="72" height="27" rx="4" fill="#e7ecf0"/>
<text x="315" y="26" text-anchor="middle">Prompt</text>
<path d="M315 35 V49 H111 V67" fill="none" stroke="#718092"/>
<rect x="45" y="67" width="132" height="30" rx="4" fill="#e7ecf0"/>
<text x="111" y="87" text-anchor="middle">a · 0.40</text>
<path d="M111 97 V118 H51 V142" fill="none" stroke="#718092"/>
<text x="51" y="158" text-anchor="middle" class="branch-prob">0.35</text>
<text x="51" y="187" text-anchor="middle" class="leaf-token">aa</text>
<text x="51" y="205" text-anchor="middle">0.1400</text>
<path d="M111 97 V118 H111 V142" fill="none" stroke="#718092"/>
<text x="111" y="158" text-anchor="middle" class="branch-prob">0.35</text>
<text x="111" y="187" text-anchor="middle" class="leaf-token">ab</text>
<text x="111" y="205" text-anchor="middle">0.1400</text>
<path d="M111 97 V118 H171 V142" fill="none" stroke="#718092"/>
<text x="171" y="158" text-anchor="middle" class="branch-prob">0.30</text>
<text x="171" y="187" text-anchor="middle" class="leaf-token">ac</text>
<text x="171" y="205" text-anchor="middle">0.1200</text>
<text x="111" y="244" text-anchor="middle" class="tree-note">Greedy picks aa</text>
<path d="M315 35 V49 H315 V67" fill="none" stroke="#718092"/>
<rect x="249" y="67" width="132" height="30" rx="4" fill="#e7ecf0"/>
<text x="315" y="87" text-anchor="middle">b · 0.35</text>
<path d="M315 97 V118 H255 V142" fill="none" stroke="#718092"/>
<text x="255" y="158" text-anchor="middle" class="branch-prob">0.50</text>
<text x="255" y="187" text-anchor="middle" class="leaf-token">ba</text>
<text x="255" y="205" text-anchor="middle">0.1750</text>
<path d="M315 97 V118 H315 V142" fill="none" stroke="#718092"/>
<text x="315" y="158" text-anchor="middle" class="branch-prob">0.25</text>
<text x="315" y="187" text-anchor="middle" class="leaf-token">bb</text>
<text x="315" y="205" text-anchor="middle">0.0875</text>
<path d="M315 97 V118 H375 V142" fill="none" stroke="#718092"/>
<text x="375" y="158" text-anchor="middle" class="branch-prob">0.25</text>
<text x="375" y="187" text-anchor="middle" class="leaf-token">bc</text>
<text x="375" y="205" text-anchor="middle">0.0875</text>
<text x="315" y="244" text-anchor="middle" class="tree-note">Width 2 picks ba</text>
<path d="M315 35 V49 H519 V67" fill="none" stroke="#718092" stroke-dasharray="5 4"/>
<rect x="453" y="67" width="132" height="30" rx="4" fill="#e7ecf0"/>
<text x="519" y="87" text-anchor="middle">c · 0.25</text>
<path d="M519 97 V118 H459 V142" fill="none" stroke="#718092"/>
<text x="459" y="158" text-anchor="middle" class="branch-prob">0.90</text>
<rect x="430" y="168" width="58" height="49" rx="4" fill="#efdcc0"/>
<text x="459" y="187" text-anchor="middle" class="leaf-token">ca</text>
<text x="459" y="205" text-anchor="middle">0.2250</text>
<path d="M519 97 V118 H519 V142" fill="none" stroke="#718092"/>
<text x="519" y="158" text-anchor="middle" class="branch-prob">0.05</text>
<text x="519" y="187" text-anchor="middle" class="leaf-token">cb</text>
<text x="519" y="205" text-anchor="middle">0.0125</text>
<path d="M519 97 V118 H579 V142" fill="none" stroke="#718092"/>
<text x="579" y="158" text-anchor="middle" class="branch-prob">0.05</text>
<text x="579" y="187" text-anchor="middle" class="leaf-token">cc</text>
<text x="579" y="205" text-anchor="middle">0.0125</text>
<text x="519" y="244" text-anchor="middle" class="tree-note">Width 2 drops c at step 1</text>
</svg>
<figcaption>Each leaf gives the joint probability. The dashed branch marks where width 2 prunes the path to the winner.</figcaption>
</figure>

After greedy chooses `a`, the next row ties `a` and `b`. The lower ID breaks the tie in favor of `aa`. Width 2 also keeps the `b` prefix, so it can find `ba`. The prefix it drops is the one whose strong second step would pay off: $P(ca)=0.25\times0.90=0.2250$. Exhaustive search checks all nine leaves, and width 3 finds the same winner because all three first tokens survive.

[Exact enumeration](../results/section4/counterexample.csv) · [Back to Chapter 3's softmax example](chapter-03.html#worked-example)
