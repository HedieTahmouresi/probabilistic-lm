# Trainable softmax bigram

In Chapter 2’s toy corpus, a space is followed once by `a` and once by `b`. A count bigram reads those two counts directly. A softmax bigram starts with an adjustable score for every possible next token. A space followed by `b` trains the space row. The same target after a comma would train the comma row.

## Turn scores into probabilities

The model stores a $V\times V$ matrix $W$. Here $V$ counts every vocabulary ID, including the start marker. Chapter 2 counted eligible targets only. Context ID $i$ selects a row $z=W_{i,:}$ of scores called **logits**. Softmax turns the row into one probability distribution. At temperature $T>0$, it uses

$$p_{ij}=\frac{\exp(z_j/T-m)}{\sum_k\exp(z_k/T-m)},\qquad m=\max_k z_k/T.$$

Subtracting $m$ preserves the ratios and makes the largest exponent zero. To score targets, `log_softmax` computes the log probabilities directly, so a very small probability can still have a finite log score even if exponentiating it would round it to zero.

## Which logits should move?

For an observed target $y$, the loss is $-\ln p_{iy}$. More generally, cross-entropy is $-\sum_j q_y(j)\ln p_{ij}$. With label smoothing, $q_y(j)=(1-\varepsilon)\mathbf{1}[j=y]+\varepsilon/V$. At $T=1$, the derivative of the log normalizer gives $p_{ij}$ and the target term contributes $-q_y(j)$. Gradient descent subtracts this difference, so a logit rises when its probability falls below the target mass.

Let $C_{ij}$ count transitions and $c_i$ be the total in row $i$. Since every pair with context $i$ uses the same distribution, we can group its contributions. With $N$ training pairs, the gradient is

$$\frac{\partial\mathcal L}{\partial W_{ij}}=\frac{c_i p_{ij}-[(1-\varepsilon)C_{ij}+\varepsilon c_i/V]}{N}.$$

## What curvature tells us about training

Each loss term depends on one row, so derivatives between different rows vanish. At $T=1$, row $i$ has Hessian block $(c_i/N)(\operatorname{diag}(p_i)-p_ip_i^\top)$. The matrix in parentheses is a covariance matrix of a one-hot draw, so its curvature is nonnegative. Shifting every logit together leaves the probabilities unchanged, giving a zero-curvature direction. The largest row eigenvalue is at most $c_i/(2N)$. This gives a sufficient step-size range for decreasing the full-batch loss away from stationary points: $0<\eta<4N/\max_i c_i$.

For a seen row, setting the gradient to zero asks softmax to match the empirical proportions $C_{ij}/c_i$ when $\varepsilon=0$. If some counts are zero, the optimum in probability space lies on the boundary. Finite logits assign strictly positive probabilities in exact arithmetic, so the model can approach that optimum as some relative logits tend to $-\infty$. Smoothing gives every column positive target mass and makes the optimum attainable with finite logits.

<!-- page -->

# From training pairs to weight updates

## 1. Make the pairs and cap the word vocabulary

Add one start and one end marker per passage, then pair each token with the next one. The character model uses all **68 IDs**. The word model keeps the **1,000 most frequent training token types** plus the three reserved IDs. This cuts the dense float64 matrix from about 1.3 GB to 7.7 MiB. The discarded types map to `<UNK>`, which changes the prediction task from Chapter 2’s full-vocabulary word model.

The logit matrix includes a `<BOS>` column. It never receives an observed target count. Unsmoothed training pushes its score down in seen rows, and Chapter 4 masks it during generation.

## 2. Check the slope and curvature

To check a derivative, perturb one weight by $+h$ and $-h$ with $h=10^{-5}$. Divide the difference in losses by $2h$ and compare it with the gradient at the original weights. Check every entry in a small model and a sample of entries in the character model. Inspect the full Hessian for the small model and separate context blocks for the character model.

## 3. Train with full batches or mini-batches

**Full-batch gradient descent** builds the count matrix once. Each step subtracts the learning rate times the exact gradient of the full training loss. **Mini-batch stochastic gradient descent (SGD)** shuffles the raw pairs with seed 42 and uses one batch per step. Contributions from repeated context IDs are added to the same row. Rows absent from the batch receive no update.

<div class="subtle-note">

In either path, a row’s weight is its share of the pairs used for the update. One SGD epoch passes through all pairs using many updates. Full-batch GD makes one update from the whole count table.

</div>

## 4. Compare trained rows with counts

Normalize each seen count row to get the empirical MLE reference. Group contexts by training frequency to see which rows are closest. Also check validation pairs whose transition count was zero. A context can be familiar even when its observed continuation is new.

## 5. Change the temperature or the training labels

To test **temperature**, keep the learned logits fixed and rescale them before softmax. Lower temperatures sharpen a row, and higher temperatures flatten it. To test **label smoothing**, retrain from zero logits with different $\varepsilon$ values under the same GD budgets. Score both sweeps using ordinary NLL on the observed validation targets.

<!-- page -->

# What changed on validation?

## Frequent and rare rows have different curvature

The maximum absolute discrepancy was **$2.19\times10^{-11}$** across all 25 toy weights and **$4.25\times10^{-11}$** across 12 sampled character weights. The toy Hessian had one zero eigenvalue per row. In the trained character model, the largest row eigenvalue was **$1.97\times10^{-2}$** for space and **$1.61\times10^{-8}$** for `$`. The weighted row gradient can be much smaller for rare contexts, so the same full-batch step may move those rows very little. [Hessian spectra](../results/section3/hessian_spectrum.png)

## Batch 64 finished with the lowest validation loss

| Validation NLL (nats per target) | Character | Capped word |
|:--|--:|--:|
| Full-batch GD (1,000 / 400 updates) | 2.5150 | 3.6120 |
| SGD, batch 64 (5 / 3 epochs) | 2.4969 | 2.9964 |
| SGD, batch 512 (5 / 3 epochs) | 2.5039 | 3.2066 |
| SGD, batch 4,096 (5 / 3 epochs) | 2.5325 | 3.7838 |

Batch 64 finished with the lowest validation NLL for both tokenizers. It took **72,970** character updates and **18,036** word updates. The runs use different learning rates and training budgets, and full-batch GD reuses precomputed counts. The table compares the settings tested. Capped-word validation also has more pairs in frequent contexts than training (83.4% versus 80.8%), which helps explain why validation NLL was lower than training NLL. [Optimizer curves](../results/section3/gd_vs_sgd.png)

## Positive probabilities and sharper predictions

| Comparison | What the experiment showed |
|:--|:--|
| Empirical MLE and finite-step GD | MLE gives zero probability to 0.14% of character and 0.38% of capped-word validation pairs. The smallest GD probabilities on those pairs were $1.81\times10^{-4}$ and $2.45\times10^{-5}$. Frequent character rows were close to MLE (weighted total variation 0.0166), while rare word rows were still far away (0.9948). |
| Temperature at prediction time | Higher $T$ increased entropy in both models. The best tested character setting was $T=1$. Sharpening the capped-word GD model to $T=0.9$ lowered validation NLL from 3.6120 to 3.5594. |
| Label smoothing during training | With $\varepsilon=0.20$, the largest absolute logits fell from 8.01 to 5.29 for characters and from 10.53 to 8.29 for words. The minimum seen-row probability rose, while ordinary validation NLL increased to 2.6259 and 3.7889. |

[MLE comparison](../results/section3/mle_comparison.csv) · [Temperature sweep](../results/section3/temperature_scaling.png) · [Label smoothing sweep](../results/section3/label_smoothing.png)

<!-- page -->

## Methods and source files

| Function or class | What it does here | Source file |
|:--|:--|:--|
| `extract_bigram_pairs` | Adds boundary markers and returns aligned context and target ID arrays. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `bigram_count_matrix` | Accumulates the pairs into counts indexed by context and target. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `softmax` | Converts logits to probabilities along the last axis, with optional temperature. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `log_softmax` | Computes the log probabilities directly in a numerically stable form. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `_smoothed_targets` | Builds the target distribution for each pair by mixing its one-hot label with uniform mass. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel` | Represents a bigram as a trainable matrix of logits. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel.__init__` | Creates the square matrix and initializes all logits to zero. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel.predict_probs` | Returns the probabilities for a selected row or all rows. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel.loss_and_grad` | Computes mean cross-entropy and its gradient from raw pairs. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel.loss_and_grad_from_counts` | Computes the equivalent loss and gradient directly from the count matrix. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel.evaluate_nll` | Scores observed targets with unsmoothed mean NLL. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel.fit_gd` | Updates the logits using the full count matrix and records the loss history. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `SoftmaxBigramModel.fit_sgd` | Shuffles pairs and accumulates each batch’s updates into its active rows. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `numerical_gradient` | Estimates derivatives by perturbing coordinates on both sides of the current weight. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `row_hessian` | Builds the weighted curvature block for one context. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `full_hessian` | Assembles the row blocks into a full Hessian for a small model. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `mle_transition_matrix` | Normalizes seen rows of counts and marks which rows were seen. | [softmax_bigram.py](../src/probabilistic_lm/softmax_bigram.py) |
| `check_grad` | Runs the analytical and numerical checks and summarizes their error. | [sec03_softmax_bigram.py](../experiments/sec03_softmax_bigram.py) |
| `loss_only` | Adapts the model loss to accept a perturbed matrix during the check. | [sec03_softmax_bigram.py](../experiments/sec03_softmax_bigram.py) |
| `main` | Runs the checks, optimizer comparison, MLE comparison, and the two sweeps. | [sec03_softmax_bigram.py](../experiments/sec03_softmax_bigram.py) |

[Assignment handout](../../internship-statistics-project.pdf) · [Study guide](../../.agents/STUDY_GUIDE.md) · [Results report](../report.md) · [Model tests](../tests/test_softmax_bigram.py)

<!-- page -->

## Worked example · From logits to one gradient update

Take the two space-context transitions from [Chapter 2](chapter-02.html#worked-example). Both context IDs select the same row, even though the targets differ.

<figure class="training-flow">
<svg viewBox="0 0 660 132" role="img" aria-labelledby="training-flow-title training-flow-description" xmlns="http://www.w3.org/2000/svg">
<title id="training-flow-title">Two training pairs make one update to the space row</title>
<desc id="training-flow-description">Both pairs have context ID 5. Softmax on row 5 gives the prediction p. Targets 6 and 4 give mean target q. Subtract q from p and use that gradient to update row 5.</desc>
<defs>
<marker id="training-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
<path d="M0 0 L8 4 L0 8 Z" fill="#536575"/>
</marker>
</defs>
<g fill="#fff" stroke="#bbc7d1">
<rect x="2" y="38" width="138" height="56" rx="5"/>
<rect x="182" y="4" width="176" height="48" rx="5"/>
<rect x="182" y="80" width="176" height="48" rx="5" fill="#f7ecdd" stroke="#c7a67d"/>
<rect x="405" y="38" width="110" height="56" rx="5"/>
<rect x="550" y="38" width="108" height="56" rx="5" fill="#23354c" stroke="#23354c"/>
</g>
<g fill="none" stroke="#536575" stroke-width="1.6" marker-end="url(#training-arrow)">
<path d="M140 57 H160 V28 H178"/>
<path d="M140 76 H160 V104 H178"/>
<path d="M358 28 H380 V54 H401"/>
<path d="M358 104 H380 V78 H401"/>
<path d="M515 66 H546"/>
</g>
<g text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#23354c">
<text x="71" y="55" font-weight="700">Training pairs</text>
<text x="71" y="71">space (5) → b (6)</text>
<text x="71" y="86">space (5) → a (4)</text>
<text x="270" y="23" font-weight="700">Shared context ID 5</text>
<text x="270" y="40">p = softmax(W[5, :])</text>
<text x="270" y="99" font-weight="700">Targets 6 and 4</text>
<text x="270" y="116">q = mean one-hot target</text>
<text x="460" y="60" font-weight="700">Row gradient</text>
<text x="460" y="79">g = p − q</text>
<text x="604" y="60" font-weight="700" fill="#fff">Update row 5</text>
<text x="604" y="79" fill="#fff">W[5, :] − ηg</text>
</g>
</svg>
<figcaption>The common context selects the prediction row. The two targets determine the average it learns from.</figcaption>
</figure>

Set the logit of `a` in that row to $\ln 2$ and the rest to zero. Use $T=1$, no label smoothing, and learning rate $\eta=1$.

### Forward pass

Subtracting the row maximum $\ln 2$ gives an exponential weight of 1 for `a` and $1/2$ for each of the other six IDs. The weights sum to 4, so $p(a)=1/4$ and $p(b)=1/8$. The mean NLL is

$$-\frac{\ln(1/8)+\ln(1/4)}{2}=1.7329\text{ nats per target}.$$

### Gradient and update

Both pairs use the same row. Their mean one-hot target is $1/2$ on `a`, $1/2$ on `b`, and zero elsewhere. Subtract that target distribution from the row’s probabilities to get the batch gradient.

| Column | Start logit | Probability | Mean target | Gradient | Updated logit |
|:--|--:|--:|--:|--:|--:|
| `a` (ID 4) | $\ln 2$ | $1/4$ | $1/2$ | $-1/4$ | $\ln 2+1/4$ |
| `b` (ID 6) | $0$ | $1/8$ | $1/2$ | $-3/8$ | $3/8$ |
| Each of the other five IDs | $0$ | $1/8$ | $0$ | $1/8$ | $-1/8$ |

The `b` logit rises more because its starting probability was farther below the shared target frequency of $1/2$.

### Score the same batch again

After applying softmax to the updated row, $p(a)$ rises to **0.3044** and $p(b)$ to **0.1725**. The other five IDs each get about **0.1046**. The batch NLL falls to **1.4734 nats per target**. Aggregating these same two pairs into a count matrix gives exactly the same update.
