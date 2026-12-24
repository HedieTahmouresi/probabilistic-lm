# Preparing the data

Tiny Shakespeare opens with a speech that ends “hear me speak.” A blank line follows before the next speaker. That blank line ends the first passage. When we build training pairs, “All:” starts with a fresh context.

## Which text goes where?

**Tiny Shakespeare** supplies training, validation, and test data. We use the UTF-8 file from `karpathy/char-rnn` at commit `370cbcd448eb7daf32f21a6be560b70e0b33c4e3`. **Pride and Prejudice** (Project Gutenberg ebook 1342) supplies prose for Chapter 7’s distribution-shift experiment. The loader takes the text between Gutenberg’s start and end markers and trims leading line breaks. [Download commands and SHA-256 checksums](../README.md#datasets)

## Make passages without losing text

A run of two or more newlines ends a passage. We keep the run with the block it closes. Single newlines stay inside the block. Any leading blank lines stay with the first passage.

<figure class="boundary">
<div class="passage"><strong>Passage 1</strong><code>First Citizen:↵<br>Before we proceed any further, hear me speak.<mark>↵↵</mark></code></div>
<div class="passage"><strong>Passage 2</strong><code>All:↵<br>Speak, speak.<mark>↵↵</mark></code></div>
<figcaption>↵ represents one newline. Gold marks the separators kept with each passage.</figcaption>
</figure>

Joining the passages and encoding them as UTF-8 reproduces the Shakespeare file byte for byte. Chapter 5 needs that original byte count for bits per byte, and it separately checks whether tokenization preserves the text.

## Split first, then fit

We keep passages in source order and cut after $\lfloor 0.8N\rfloor$ and $\lfloor 0.9N\rfloor$, with $N=7{,}222$. The resulting blocks cover about 80%, 10%, and 10% of the passages. Training takes **83.2% of the bytes** because its passages are longer on average.

| Split | Passages | UTF-8 bytes | Role |
|:--|--:|--:|:--|
| Train | 5,777 | 928,183 | Build vocabularies and fit models |
| Validation | 722 | 104,802 | Choose settings |
| Test | 723 | 82,409 | Score the fixed models in Chapter 8 |

<div class="subtle-note">

A test-only word maps to `<UNK>`. Giving it an ID before training leaks information about which words appear in test. It also increases the denominator in a smoothed count model, which changes probabilities even if the new ID has zero counts.

</div>

## Methods and source files

| Function or class | What it does here | Source file |
|:--|:--|:--|
| `load_text` | Read the source file as UTF-8 text. | [data.py](../src/probabilistic_lm/data.py) |
| `load_gutenberg_text` | Extract the text between Gutenberg’s markers and trim leading line breaks. | [data.py](../src/probabilistic_lm/data.py) |
| `split_passages` | Cut at blank-line runs and retain the separators so the text can be reassembled. | [data.py](../src/probabilistic_lm/data.py) |
| `split_train_val_test` | Slice the passages in source order into training, validation, and test blocks. | [data.py](../src/probabilistic_lm/data.py) |
| `load_shakespeare` | Run the Shakespeare setup and return the raw splits, tokens, IDs, and training-only vocabularies. | [common.py](../experiments/common.py) |

[Assignment handout](../../internship-statistics-project.pdf) · [Study guide](../../.agents/STUDY_GUIDE.md#setup--data-split) · [Results report](../report.md) · [Data code](../src/probabilistic_lm/data.py)

<!-- page -->

## Worked example · From raw text to a split

Here `\n` denotes one newline and each character occupies one UTF-8 byte.

<figure class="boundary">
<div class="passage"><strong>Raw text</strong><code>&quot;a b&#92;n&#92;na a&#92;n&#92;nb a&#92;n&#92;nc&quot;</code></div>
<div class="passage"><strong>Passage strings</strong><code>[&quot;a b&#92;n&#92;n&quot;, &quot;a a&#92;n&#92;n&quot;, &quot;b a&#92;n&#92;n&quot;, &quot;c&quot;]</code></div>
<figcaption>Cut after each blank-line run. Each run stays in the passage on its left.</figcaption>
</figure>

For this **50/25/25 split**, cut after passages $\lfloor 0.50\times4\rfloor=2$ and $\lfloor 0.75\times4\rfloor=3$.

| Split | Strings in source order | Passages | Bytes |
|:--|:--|--:|--:|
| Train | `"a b\n\n"`, `"a a\n\n"` | 2 | 10 |
| Validation | `"b a\n\n"` | 1 | 5 |
| Test | `"c"` | 1 | 1 |

The separators account for six bytes. Dropping them would change both the model’s input and the byte count used in Chapter 5. The final `c` appears only in test, so it will map to `<UNK>` in Chapter 1.

[Continue with the same corpus in Chapter 1](chapter-01.html#worked-example)
