# How smart is luax? — an honest evaluation

Everything below was measured with `./llm eval`, `./llm prompt` and
`python3 tools/report.py`; no numbers are estimated. Short version:

> **It is an excellent parrot and a hopeless reasoner.** It compresses its
> 1.7 KB training corpus ~500x better than an n-gram model (0.015 bits/byte),
> reproduces whole passages verbatim from a 2–6 byte prompt, and is worse than
> guessing a random byte (11.5–14.9 bits/byte vs 8.0) on text it has never seen.
> It cannot count past five, add 2 + 2, follow an instruction, or name the
> capital of France. Nothing about the world is inside it — only
> `data/tiny.txt` is.

## The subject

Trained with the defaults: 2 layers, 4 heads, 64 dims, context 64, 137k
parameters, 1200 steps (~75 s on 2 CPU cores) on the 1,740-byte
`data/tiny.txt` (1,566 bytes train / 174 bytes held out). Byte-level tokens, so
one token = one byte and "bits/byte" is directly comparable to any compression
baseline.

## 1. Quantitative: bits per byte

Lower is better. 8.0 = no idea (uniform over 256 bytes). 0.0 = perfect.

| model | train set | held out |
| --- | ---: | ---: |
| uniform, guess a byte | 8.000 | 8.000 |
| 0-gram (unigram) | 4.312 | 4.485 |
| 1-gram | 3.503 | 3.723 |
| 2-gram | 3.183 | 3.485 |
| 3-gram | 2.993 | 3.335 |
| 4-gram | 2.864 | 3.232 |
| 6-gram | 2.682 | 3.091 |
| 8-gram | 2.553 | 2.993 |
| **luax (137k params, ctx 64)** | **0.015** | **1.740** |

The n-gram rows are interpolated with a hierarchical Dirichlet prior, which is
generous to them; plain counts would be far worse.

* On data it has seen: **0.015 bits/byte** — that is 170x better than the best
  n-gram, i.e. it has the corpus essentially memorised.
* On the 174-byte held-out tail: **1.74 bits/byte** (perplexity 3.3, top-1
  next-byte accuracy 82%). Still clearly better than an 8-gram's 2.99, which is
  a genuine (small) generalisation result: it learned some of the corpus's
  grammar, not just a copy.
* It is *not* a compressor of English: on text outside its corpus it pays
  **11.5 bits/byte** (this README) and **14.9 bits/byte** (`src/main.cpp`).
  Being worse than 8.0 means it is **confidently wrong** — it predicts more
  corpus-like text with high confidence and every unfamiliar byte is a
  surprise.

## 2. Memorisation: can it continue a known line?

Greedy continuation of 26 bytes from a prefix that occurs in the corpus:

| prompt | corpus | model | agrees |
| --- | --- | --- | ---: |
| `the cat sat on the mat.` | `\nthe cat sat on the mat.\nt…` | `\nthe cat sat on the mat.\nt…` | 26/26 |
| `the fish swam in the` | ` pond.\n\na small model lear…` | ` pond.\n\na small model lear…` | 26/26 |
| `one, two, three, four` | `, five.\none, two, three, f…` | `, five.\none, two, three, f…` | 26/26 |
| `a small model learns` | ` a small text.\na small mod…` | ` a small text.\na small mod…` | 26/26 |
| `the rain falls on the` | ` roof.\nthe wind blows thro…` | ` roof.\nthe wind blows thro…` | 26/26 |
| `hello, little model.` | `\nhello again.\n\nthe cat sat…` | `\nhello again.\n\nthe cat sat…` | 26/26 |
| `hello world.` | `\nhello there.\nhello, littl…` | `\nhello little model.\nhow a…` | 7 |
| `the moon is` | ` out.\nthe moon is bright.\n…` | ` bright.\n\none word at a ti…` | 1 |
| `goodbye for` | ` now.\n` | `d, then one more word, the…` | 0 |

7/10 agree byte-for-byte for at least 8 bytes. Two of the misses are really
ambiguities (the corpus contains both "the moon is out." and "the moon is
bright."), but `goodbye for` is a genuine failure: the model has seen
"goodbye for now." exactly once and prefers a longer, more frequent pattern
instead. One occurrence is not enough to learn something.

## 3. Does it know anything about anything?

Greedy continuations, verbatim from `tools/report.py`:

```
[counting in-corpus] prompt 'one, two, three, '
    four, five.
    one, two, three, four, five.
    the rai
```
It can count to five *because those bytes are in the file*, and it immediately
returned to the corpus afterwards.

```
[counting past the corpus] prompt 'one, two, three, four, five, six, '
    given.

    one is falls on the roof.
    the wind blows
```
"six" is not in the corpus, and the whole thing collapses: it answers `given.`
then switches to a different sentence.

```
[arithmetic] prompt '2 + 2 = '
    isa quiet.

    hello world.
    hello little model.
    how
```
```
[world knowledge] prompt 'the capital of France is '
    ame oup.
    the stars fam away.
    the sun went down a
```
```
[instruction following] prompt 'write a poem about the sea: '
    llteand the moon came up.
    the stat son the mat a
```
```
[another language] prompt 'bonjour, comment '
    is out.
    the moon is bright.
    the stars are small
```
The tokeniser handles any byte, so French input is not an error — the model just
ignores it and emits English nursery-rhyme text.

```
[code] prompt 'int main('
     the pond.

    a small model learns a small text.
```
```
[a novel sentence] prompt 'the dog sat on the mat'
     and the dog sat on the log.
```
That last one is the clearest failure of understanding: the corpus has "the cat
sat on the mat" and "the dog sat on the log". Given a *mix* it produces
"the dog sat on the mat and the dog sat on the log" — it patches together
memorised fragments instead of representing meaning.

```
[a novel sentence] prompt 'a cat can fly and'
    on the roog, a bird, fish.
    a mat, a log, a bird,
```
```
[prompt with a typo] prompt 'helo wrld'
    .
    hello little model.
```
It recovers from the typo (`helo wrld` → newline → `hello little model.`), but
only because the corpus starts with a run of "hello" lines.

## 4. Temperature: how far can you push it before it stops speaking English?

Prompt `hello`, 90 bytes, full vocabulary (`--topk 0`):

* **0.0, 0.5, 0.85** — identical output: `hello again.\n\nthe cat sat on the
  mat.\nthe dog sat on the log.…` The distribution is so peaked that sampling
  barely leaves the memorised path. (The default `--temp 0.85` is therefore
  already quite conservative.)
* **1.2** — still identical for the first 90 bytes.
* **1.5** — starts to wander: `hello again.\nthe cat sat on the mat.\nthe model
  learns the moon came  upond.` Note `upond`: it is inventing near-words now,
  which it never does at low temperature.
* **2.5** — bytes the corpus does not contain, including invalid UTF-8:
  `\xe7\xc7l!the modell.G\x8a\x8dho\xa9 …`
* **4.0** — uniform noise: `r\x98\xd2\xd4,\xb3=5r\x85,'.`

So below ~1.3 it can only recite; the ability to produce anything *new* only
appears at temperatures where the output also stops being text.

## 5. Repetition and vocabulary

400 bytes generated with the full vocabulary:

| temp | 4-grams that exist verbatim in the corpus | lines / distinct |
| ---: | ---: | ---: |
| 0.85 | 393/397 (99%) | 19 / 17 |
| 1.2 | 375/397 (94%) | 20 / 17 |

At the default temperature, **99% of what it writes in 4-byte chunks is copied
straight out of the file**, and every byte it emits exists in the file. Longer
runs (400+ bytes) cycle through corpus blocks and then loop back to the start
of a sentence — it has no notion of an ending, a topic, or a plan.

## 6. Is it the code or the corpus? (a 64 KB experiment)

Same binary, same commands, but trained on 64,568 bytes of real text — this
repo's own C++ sources plus the README — with 4 layers, 6 heads, 96 dims
(503k params), context 64, 1500 steps:

```console
$ cat src/*.hpp src/*.cpp README.md > /tmp/code.txt
$ ./llm train /tmp/code.txt --steps 1500 --layers 4 --dmodel 96 --heads 6 \
      --ctx 64 --batch 12 --eval-every 250 --out /tmp/code.bin
```


| model | train set | held out (6.4 KB) |
| --- | ---: | ---: |
| 0-gram | 4.782 | 5.580 |
| 2-gram | 2.645 | 4.640 |
| 4-gram | 2.162 | 4.423 |
| 8-gram | 1.822 | 4.327 |
| **luax (503k params)** | **1.240** | **4.756** |

Now it is a *worse* generaliser than an 8-gram on unseen text. With 64 KB and
~20 passes over the data, the model memorises rather than abstracts (train
1.24 vs held-out 4.76 bits/byte); the n-gram's local statistics transfer
better, while the transformer's advantage needs orders of magnitude more data
(and regularisation this implementation does not have — no dropout).

What it *did* learn is syntax. Generated from `void matmul(`:

```cpp
void matmul(c.k.layel.data(), N, C, C, C, M, N);
     }
    return lse;
    }

/// ------------------------------------------------------------
```

From `int main(`:

```cpp
int main("model.begin(), sizeof(int32_t), 1, 5, f) = 5) {
                const float m model.binit("brain");
          for (int k == 0; print printf(stderrr, "luax: nodes tep ctop sis ample end o the pa len luax fil
```

It has the vocabulary, the indentation, the function-call shape, `for (`, `int`,
`const float`, `printf(stderr` — and no idea what any of it means. Note the
invented identifiers: `layel`, `binit`, `stderrr`, `upond`. That is
character-level understanding, not comprehension.

## Summary scorecard

| capability | verdict |
| --- | --- |
| Compress / memorise a small corpus | **excellent** — 0.015 bits/byte, 170x better than an 8-gram |
| Continue a line it has seen | **very good** — 7/10 exact for 26 bytes; needs >1 occurrence |
| Generalise to held-out text from the same corpus | **modest** — 1.74 vs 2.99 bits/byte (8-gram) on 174 bytes |
| Learn the *syntax* of a larger corpus | **yes, superficially** — plausible C++, invented identifiers |
| Beat an n-gram on unseen text at 64 KB of data | **no** — 4.76 vs 4.33 bits/byte |
| Produce novel grammatical sentences | **barely** — only at temperature ≥ 1.5, where quality collapses |
| Count, add, reason, follow instructions | **no** — nothing past the literal corpus |
| Know of anything outside its corpus | **no** — 11–15 bits/byte, confidently wrong |
| Handle arbitrary input bytes | **yes** — byte tokeniser, never an "unknown token" error |

## What would make it smarter

In rough order of impact, and all of them are data/training changes, not code
bugs:

1. **More data.** 1.7 KB teaches it nothing general; even 64 KB is far too
   little. Hundreds of MB is where a model this shape starts to be interesting.
2. **A bigger model** — the CLI takes `--layers/--dmodel/--heads`. At 137k–500k
   parameters the capacity is not the bottleneck on tiny corpora; it memorises.
3. **Regularisation** (dropout is the obvious missing piece) — it exists to
   close the train/held-out gap you can see above.
4. **Early stopping / smaller LR schedule** — validation loss bottomed out
   long before training ended on the code corpus (`best val 3.203`).
5. **BPE tokeniser** — byte-level makes long-range structure expensive to
   represent; that is a real limitation at this scale.

If you want the honest one-liner for the current checkpoint: it is a
1.7 KB-memorising Markov chain wearing a transformer costume, and it is
*delightfully* stupid outside its file.

---

---

# Round 2: the same code on a real corpus (1.1 MB of Shakespeare)

Everything above tested a 137k-parameter model that had seen 1,740 bytes. The
obvious fix is data, so `tools/get_data.sh` pulls tiny-Shakespeare (1,115,394
bytes, 65 distinct bytes, unigram entropy 4.78 bits/byte) and the model is
retrained: 4 layers, 4 heads, 128 dims, context 128 — **875,264 parameters**,
2,900 steps in two cosine cycles (~4.5 M tokens, ~4 epochs, ~29 minutes on two
CPU cores), dropout 0.1, gradient clipping 1.0.

```console
$ ./tools/get_data.sh
$ ./llm train data/shakespeare.txt --steps 1300 --layers 4 --dmodel 128 --heads 4 \
      --ctx 128 --batch 12 --dropout 0.1 --out model.bin
$ ./llm train data/shakespeare.txt --resume model.bin --steps 1600 --lr 1.5e-3 \
      --warmup 30 --dropout 0.1 --out model.bin
```

What changed in the code to make that possible:

* **~2x faster kernels.** `dA = dC·Bᵀ` used to read `B` column-wise (one cache
  line per float) and `dW` re-read `dC` K times; both are now transposed and
  blocked, and rows are processed four at a time (23–34 GFLOP/s on two cores).
* **Dropout** on the residual branches (embedding, attention output, MLP),
  inverted, off at inference — verified by the gradient check with frozen masks.
* **Gradient-norm clipping** (global L2, default 1.0).
* **Best-checkpoint restore**: the last step is not the best step, so the
  weights with the lowest validation loss are what gets saved.
* **`--resume`** to continue a checkpoint, and validation that logs whenever it
  runs (previously the number was computed and then not printed).

## Quantified against the same baselines

Bits per byte on the held-out 111,540-byte tail — identical text for every row,
same evaluation settings (`./llm eval`, 2,028 predictions, full 128-token
context):

| model | held out | top-1 | notes |
| --- | ---: | ---: | --- |
| uniform | 8.000 | 0.4% | 1 in 256 |
| 0-gram | 4.829 | — | unigram frequency |
| 2-gram | 2.980 | — | |
| 4-gram | 2.523 | — | |
| 6-gram | 2.428 | — | |
| 8-gram | 2.403 | — | strongest baseline |
| **luax, 2.0 M tokens (round 1)** | 2.843 | 41.6% | underfit |
| **luax, 4.5 M tokens (round 2)** | **2.517** | **47.9%** | still underfit |

Top-5 next-byte accuracy went 75.8% → 80.8%; perplexity 7.17 → 5.72.

So, in one round of honest work: **2.843 → 2.517 bits/byte** (−11%, perplexity
−20%). It has passed the 4-gram (2.523) and sits 4.7% behind the 8-gram (2.403)
— while the n-gram is at its ceiling and the transformer was still improving
when the budget ran out (validation loss fell at every single evaluation:
2.008 → 1.996 → 1.922 → 1.900 → 1.863 → 1.828 → 1.812 nats).

## Is it composing or copying?

600 bytes sampled at temperature 0.8, checked against the training corpus:

| overlap | rate |
| --- | ---: |
| 4-grams present verbatim | 97.5% |
| 8-grams | 45.3% |
| 12-grams | 5.1% |
| 20-grams | 0.5% |
| longest span copied | **21 bytes** |
| generated words that exist in the corpus | 86.2% |

Compare with round 1, where 99% of 4-grams were verbatim and whole sentences
were reproduced byte for byte. This model is not retrieving: it invents 14% of
its words and, beyond ~20 bytes, every sentence is new. Most of those invented
words are morphologically plausible nonsense: `excer`, `haveriage`, `parsence`,
`pardinchards`.

## What it writes

`ROMEO:`, temperature 0.8:

```
ROMEO:
I am, would the stating of that helcome,
Ence you heave the herest and clack and his blood
Auring and we with of well nath the be purbly him;
What you see a me resence, so chast cannot not so
this ca
```

`QUEEN MARGARET:`, temperature 0.9:

```
QUEEN MARGARET:
What? after the striant soon,
But put by execks, and for and me reming fears,
And sinch haveriage, be not me to bust by hight.
And Sorry, break they be beart inself,
How thou not
```

Unprompted, temperature 0.8:

```

Sir,
But with a say not mean excer,
And to my fetch have me his exposs bands,
And see pardinchards of your bloody.

DUKE VINCENTIO:
With her, be will her with tell as your parsence.

LUCIO:
What, you there eyes you so mast hather
That your a compaint ston
And wade to is partion; that here bear, my,
```

It has learned, purely from bytes: speaker names in capitals followed by a
colon, blank lines between speeches, verse-length lines, punctuation habits
(`?`, `,`, `;`, line-final commas), and a large working vocabulary of real
English words. It has not learned grammar: `That your a compaint ston` is not a
sentence, and greedy decoding still degenerates
(`To be, or not to be the the the the the …`) — the classic under-trained
transformer failure.

## Scorecard after round 2

| capability | round 1 (1.7 KB) | round 2 (1.1 MB, 4.5 M tokens) |
| --- | --- | --- |
| held-out bits/byte | 1.74 (on its toy corpus) | **2.52** (on Shakespeare) |
| out-of-domain bits/byte | 11.5–14.9 | far out of its depth, but ~4x closer |
| beats an 8-gram on held-out text | was not tested | **no** — 2.52 vs 2.40 (beats the 4-gram) |
| memorises instead of generalising | yes (0.015 bits/byte train) | **no** — train 2.42, held-out 2.52 |
| composes new text instead of copying | no (whole lines verbatim) | **yes** — 5% of 12-grams, 21 bytes max |
| learns format with no supervision | n/a | **yes** — speakers, verse, punctuation |
| coherent English | no | not yet; real words, unreal grammar |
| still improving at the end of the run | n/a | **yes** — val fell at every eval |

## The honest bottom line

The model is no longer *stupid* in the round-1 sense — it stopped memorising,
it composes, and it learns structure. It is simply **small and barely trained**:
4.5 M tokens is roughly 1–2% of what this architecture normally sees, and it
still has not caught an interpolated 8-gram, which is a very strong baseline on
a repetitive corpus like Shakespeare. Two things would actually change that,
and both are measurable engineering, not magic:

1. **More tokens.** The validation curve never flattened. On two CPU cores that
   means hours, not minutes; on a GPU it is a coffee break.
2. **A better tokeniser.** Byte-level wastes most of the context: `the` costs
   three tokens and each token is only 8 bits of alphabet. A 1–4k merge BPE
   would give the same model 3–4x more effective context and far fewer
   parameters spent on spelling.

---

# Round 3: swapping the substrate — a spiking neural network

Everything above is a dense, float, attention-based transformer. Round 3 asks a
different question: can the *same* next-byte task be learned by a network of
**leaky integrate-and-fire neurons** — no attention, no float activations
between layers, only binary spikes, one time step per byte?

```console
$ ./llm snn train data/shakespeare.txt --steps 10000 --hidden 128 --layers 2 \
      --ctx 128 --batch 16 --sparsity 0.05 --out model_snn.bin
$ ./llm snn prompt "QUEEN MARGARET:" --model model_snn.bin --len 601 --temp 0.8
$ ./llm snn eval data/shakespeare.txt --model model_snn.bin --skip 1003853 --ctx 128
```

## The network

Per layer `l` and time step `t` (one byte per step):

```
I_t = W_in·x_t + W_rec·s_{t-1} + b          incoming current (spikes in)
v_t = beta·v_{t-1} + I_t - theta·s_{t-1}    leak + subtractive reset
s_t = Theta(v_t - theta)                    spike: 0 or 1, nothing else
y_t = W_out·[s_t^layer0 ; s_t^layer1] + b_out
```

* 2 layers x 128 neurons = **147,968 parameters** (578 KB) — 5.9x fewer than the
  transformer's 875,264.
* `beta = 0.9`, `theta = 1.0`, subtractive reset, one step per byte: a 128-byte
  window is 128 *sequential* steps, and the only state carried across them is
  the membrane potential and the last spike.
* Layer 0 reads the one-hot byte; layer 1 reads layer 0's spikes at the same
  step. The readout is linear over **every** layer's spikes (a skip path: the
  top layer alone would have to compress the whole past into one binary code).
* Training is BPTT through the reset, the leak and the recurrence, with the
  surrogate `lambda(x) = 0.5/(1+|x|)^2` standing in for the (nonexistent)
  derivative of the Heaviside step. Adam, clipping 1.0, cosine schedule.
* A firing-rate penalty `0.05 * mean(s)` keeps the code sparse. Without it a
  cross-entropy-trained net drifts to **75% of neurons firing at every step**,
  which is not a sparse code. With 0.3 (my first guess) it starves the same
  network to 2.5% of neurons firing for the same loss — sparse, but nearly
  silent, which defeats the point.

## Is the gradient right?

Hard spikes are differentiable nowhere (`dTheta/dx = 0` almost everywhere), so a
finite-difference check on the trained network would be meaningless. The same
BPTT code therefore also runs in a `soft` mode where `Theta` is replaced by
`sigma(x) = 0.5 + 0.5·x/(1+|x|)`, whose derivative *is* the surrogate used in
hard mode. `make test` differentiates that numerically, element by element
(2 layers, T=6, B=2, sparsity penalty on, 608 parameters, every one of them):

| param | checks | analytic | numeric | worst rel |
| --- | ---: | ---: | ---: | ---: |
| `w_out` (both layer halves) | 256 | -0.003989 | -0.003989 | 0.04% |
| `b_out` | 16 | -0.044946 | -0.044946 | 0.00% |
| `w_in` (layer 0) | 128 | 0.006064 | 0.006063 | 2.12% |
| `w_rec` (layer 0) | 64 | 0.003381 | 0.003381 | 0.22% |
| `b` (layer 0) | 8 | 0.024451 | 0.024452 | 0.01% |
| `w_in` (layer 1) | 64 | 0.016050 | 0.016050 | 0.23% |
| `w_rec` (layer 1) | 64 | 0.020758 | 0.020759 | 0.08% |
| `b` (layer 1) | 8 | 0.078472 | 0.078475 | 0.01% |

608 of 608 partial derivatives agree (loss 2.9676 nats, ln 16 = 2.77); the
worst relative error is 2.1% and most are below 0.25%. Small gradients carry a
larger relative probe error, so the pass criterion is absolute-plus-relative and
the printed values are what matters: they agree to four or five significant
digits.

This test earned its keep: the first run failed on the bias. The forward pass
added `b` at threshold time (`s = Theta(v + b - theta)`) while the header
documents `I_t = ... + b`, i.e. the bias belongs to the membrane. That made
`dB = sum_t dv_t` wrong by up to 8x. Fixing the forward to match the documented
dynamics made the check exact — a good argument for writing the equations down
before the code.

A gradient check only proves the algebra, not that the thing learns, so
`make test` also trains a 26-way *copy the byte you were shown* task for 150
steps and requires **< 0.5 bits/byte** (it reaches 0.08). If BPTT were broken,
that test would stall.

## Results — matched protocol

Held-out slice: bytes 1,003,854..1,023,854 (20 KB, never trained on), stride 64,
**313 predictions**, identical for every row.

| model | distinct contexts (or params) | bits/byte | top-1 | top-5 |
| --- | ---: | ---: | ---: | ---: |
| uniform | 0 | 8.000 | 0.4% | 2.0% |
| 0-gram | 1 (over 256 symbols) | 4.831 | — | — |
| 1-gram | 65 | 3.600 | — | — |
| 2-gram | 1,380 | 2.953 | — | — |
| 4-gram | 48,539 | 2.480 | — | — |
| 8-gram | 559,503 | **2.345** | — | — |
| transformer (round 2) | 875,264 params | 2.4175 | 47.9% | 82.4% |
| **spiking LIF (round 3)** | **147,968 params** | **3.5546** | **29.7%** | **63.9%** |

The n-gram column counts the distinct k-byte contexts actually observed in the
1 MB training set — which also explains why the 8-gram is so hard to beat here:
559k observed 8-grams is two thirds the transformer's entire parameter count.

Full held-out tail, 111,541 bytes, 1,743 predictions at stride 64:

| model | bits/byte | perplexity | top-1 | top-5 | spikes |
| --- | ---: | ---: | ---: | ---: | ---: |
| transformer | 2.6153 | 6.13 | 44.5% | 79.2% | — |
| spiking LIF | 3.6637 | 12.67 | 25.5% | 63.5% | **14.3% of neurons fire per step** |

The same measurement on a 20 KB window of the text they *did* train on:

| model | on 20 KB of training text | on 20 KB of held-out text | gap |
| --- | ---: | ---: | ---: |
| transformer | 2.4381 | 2.4175 | -0.02 |
| spiking LIF | 3.6585 | 3.6637 | +0.01 |

Both models behave the same way, and it is the good way: the two windows are
equally hard, so nothing is being memorised. (Windows of natural text differ in
difficulty by more than these gaps, which is why the numbers move in both
directions.) The round-2 conclusion stands for round 3 as well — the limit here
is not overfitting. It is that the model stops improving at 3.7 bits/byte and
has nowhere to go.

## The validation curve plateaus

Held-out loss in bits/byte, evaluated every 500 steps on the tail:

```
step    500   1000   1500   2000   3000   3500   5000   7500  10000
bits   3.82   3.75   3.73   3.73   3.72   3.69   3.71   3.70   3.69
```

Compare the transformer, which was still visibly falling at 1,600 steps. Here
the model stops improving after ~3,500 steps and then spends the remaining
6,500 steps — another 13 M tokens, 13 more epochs — oscillating inside 0.02
bits. **This is not an undertrained model; it is an architecture at its
ceiling.** More compute would not move it.

## Where the capacity went

Mean firing rates measured over 20 KB of text, per layer:

| | mean rate | busiest neuron | silent neurons |
| --- | ---: | ---: | ---: |
| layer 0 | 21.8% | 58.6% | 2% |
| layer 1 | 6.8% | 100.0% | **83%** |

Two facts fall out. First, the code really is sparse — 14% of neurons fire per
step, so a "128-neuron layer" emits ~18 spikes, not 128 floats. Second,
the top layer is mostly **dead**: 83% of its neurons never fire, and one has
learned to fire at every single step (a constant, contributing nothing). A dead
neuron's surrogate gradient is exactly zero, so it cannot come back. The
effective top layer is ~20 units, which is where the capacity went — not into
overfitting, but into units that stopped participating.

## Ablations

Every row: same corpus, same 2,000 steps, same batch/ctx, held-out tail
(yes, I tried the obvious things):

| change | held-out bits/byte |
| --- | ---: |
| readout from the top layer only | 3.81 |
| **readout over every layer** (the final design) | **3.71** |
| firing-rate penalty 0.15 (10% of neurons firing) | 3.72 |
| firing-rate penalty 0.05 (39%, used for the long run) | 3.73 |
| firing-rate penalty 0.02 (50%) | 3.73 |
| 2-byte input window, pairs directly visible | 3.95 |
| threshold-balanced init, top layer alive from step 1 | 3.75 |

The readout over every layer is worth roughly a factor of two in steps: with the
top layer only, 4,000 steps got to 3.75; with the skip path, 2,000 steps got to
3.73 and 10,000 to 3.69.

and on the 1.7 KB toy corpus, where memorisation is the test: `beta = 0.95` /
`0.98` instead of `0.9` → no change (2.24 vs 2.11 bits); surrogate slope 2 / 4 /
8 instead of 1 → no change (2.09–2.35 bits). Sharpening the surrogate, lengthening
the membrane and reviving the dead layer all did nothing, which is what pointed
at "the signal has nowhere to go" rather than "the signal is too small".

## Samples

Greedy (`--temp 0`) degenerates, exactly like the transformer:

```
QUEEN MARGARET:
I the the the the the the the the the the the the the the the the the the the ...
```

`--temp 0.8` produces syllabic pseudo-Elizabethan that is clearly better than
noise and clearly worse than round 2:

```
QUEEN MARGARET:
PRKhof, wer the m cice hes igr hak.

KIISCorofff m hather aren er s n fthes here hin gerarexfforis w othathang m
d ofaghid atonoucu er, m lano t tele t hathe, er myodisthadiss odo re hor
arelea tot t stereveay cay that I araredeme cono te bre tofithenot ve anos?
y isul'louriteche in s chellorthinquthend win t hy HYo th aker otise pury
hend IUS: Ance mousthas w inoun hevecint tore nd hy nind inoner w tllof m
yors thththat be VI' bee te thesher, m win oteit ardoute burer ith.
```

Speaker tags, capitals after newlines, question marks, apostrophes and colons
— the *shape* of dramatic text is there. The words mostly are not: `PRKhof`, `KIISCorofff`, `myodisthadiss`, `chellorthinquthend`.

Composition, same measurement as round 2 (601-byte sample at temp 0.8):

| (601-byte sample, temp 0.8) | 4-grams in corpus | 8-grams in corpus | 12-grams | longest copied span |
| --- | ---: | ---: | ---: | ---: |
| transformer | 97.5% | 45.3% | 5.1% | 21 B |
| **spiking LIF** | 59.4% | 1.9% | 0.0% | 10 B |

So it composes less and recycles shorter fragments: it has the shape of English
(letters, spaces, capitals, punctuation, some real words — `the`, `her`, `that`)
without holding on to long phrases.

## Throughput

20.5 M tokens in 17.6 minutes on 2 CPU cores: **19.4k tokens/s end to end**
(validation passes included) and ~37k tokens/s inside the training loop, against
**2.8k tokens/s** for the 875k-parameter transformer on the same machine — 7-13x
faster per token, at a sixth of the parameters. The advantage is structural: no
K-by-K attention, mostly H-by-H matmuls, and no dense float activations to write
between layers. It buys speed; it does not buy quality, which is the whole
result of this round.

## The honest bottom line

The spiking network works and is a real SNN — binary spike states, a surrogate
gradient derived by hand, 14% mean firing rate, one time step per byte — but it
lands at **3.55 bits/byte**. It beats a unigram (3.60) by 1.3% and loses to a
**bigram** (2.95) by 20%. The round-2 transformer is 1.05 bits/byte better (2.1x
lower perplexity) while being 5.9x larger *and* having seen 4.5x fewer tokens
(4.5 M vs 20.5 M): the spiking network was given more data, more steps and every
tuning knob I could turn, and it still lost by a bit per byte.

Why, in the order I believe it:

1. **State, not compute.** Attention carries 128 positions at full float
   precision and can address any of them. An LIF layer carries one 128-float
   membrane and one 128-bit binary code, ~14% dense, with a ~10-step leak. The
   information simply is not there to read out.
2. **Dead units.** 83% of the top layer never fires. In a ReLU network a dead
   unit is a known pathology; in an SNN it is worse, because the surrogate
   gradient is exactly zero once the membrane stops approaching threshold, so
   there is no way back.
3. **Surrogate gradients are a blunt approximation.** The true derivative is a
   delta at threshold; we substitute a bump whose width I could tune freely
   without changing the outcome, which is evidence that the limit is where the
   signal can travel, not how large it is.

What I would try next, in order, if this were the goal rather than a
demonstration: more neurons (512 of them reached 2.01 bits/byte instead of 2.11
on the toy corpus, for 16x the compute — a real but expensive gain), several
time steps per byte with temporal coding instead of one step per byte, adaptive
thresholds (ALIF) to spread the code over time, and a population-coded input
instead of a one-hot byte.

None of that changes the headline: **on this task, at this scale, on this CPU,
the spiking substrate buys event-driven sparsity and a cheaper forward pass and
pays for it with about one bit per byte.**

---

# Round 4: make it weird — a brain first, the language later

Round 3 ended with a working spiking language model at 3.55 bits/byte and a
suspicion that the substrate was out of road: 83% of the top layer's neurons
never fired, and every tuning knob moved the number by a few percent.

So round 4 changes the target. The brief was one sentence — *"make it behave
like a real brain, let the language come later"* — which means next-byte
accuracy is explicitly demoted to a secondary metric, and the primary result is
whether the thing exhibits **brain-like dynamics** and whether I can **measure**
them instead of asserting them.

## 1. What was added

| mechanism | biology it stands for | implementation |
| --- | --- | --- |
| spike-frequency adaptation | a neuron that just fired is harder to fire again (Ca²⁺-activated K⁺ currents) | per-neuron trace `A_t = ρA_{t-1} + s_t`, subtracted from the current with weight `α` (`--adapt`, `--adapt-rho`) |
| inhibition + E/I balance | ~20% of cortical neurons are GABAergic | `--inhibit` makes a fraction of each layer's neurons inhibitory; their outgoing synapses are negative |
| Dale's law | a neuron releases one transmitter, so one sign for all its synapses | `apply_dales_law()` projects each row onto its neuron's sign, every step (`--dale`) |
| homeostasis | cortical circuits hold mean rate in a band over hours | threshold-side (`--homeo`, moves `θ` per neuron) **and** weight-side (`--scaling`, multiplicative synaptic scaling) controllers toward `--target-rate` |
| neuromodulation | gain control by acetylcholine/dopamine | one global `--gain` multiplier on the total input current |
| spontaneous activity | cortex fires without a stimulus | measurable, and measured: cut the input and see what survives |

All of it is hand-written in `src/spiking.cpp`; no library, no autodiff. The
`--brain` preset (adaptation 1.5, 25% inhibition, Dale's law, gain 1.0,
homeostasis 0.005, scaling 0.02, target 15%) is one flag, and every part of it
can be overridden or switched off individually.

## 2. Is the gradient still right?

Two new checks in `tests/snncheck.cpp`, plus the existing finite-difference
gradient check re-run in brain mode:

```
--- gradient check (624 parameters) ---
plain LIF    624/624 agree, worst 1.69%
brain mode   624/624 agree, worst 6.84% (a near-zero entry; b 0.26%, θ 0.24%)
--- Dale's law ---
inhibitory fraction 29% of 128 neurons: ok
violations after init 0, after sabotage 1, after projection 0: ok
--- homeostasis ---
firing rate 32.1% -> 8.0% (target 10%): ok
```

The Dale test sabotages the weights on purpose and checks the projection repairs
them. The homeostasis test starts an over-driven network at 32% firing and
checks the local rules bring it to within 2 points of target — a mechanism that
*works* rather than merely *runs*.

Three bugs the tests and the ASan build caught, all worth recording because each
one would have silently produced plausible-looking numbers:

1. **The bias bypasses the gain.** `gain` multiplies the synaptic current, so the
   bias term has to come out of the pre-gain sum; using the gain-scaled value
   for `b`'s gradient gave a 23% finite-difference mismatch.
2. **The controller fought the optimiser and lost.** Letting Adam update `θ`
   alongside the homeostat means drive always outruns threshold: the rate
   saturated at the top of `θ`'s range and the model collapsed on LR decay.
   Fix: exclude `θ` from the optimiser, narrow its band to
   `[0.25θ₀, 4θ₀]`, and add the weight-side controller.
3. **A measurement artifact that would have been published.** The branching
   ratio σ is computed from `A_{t+1}/A_t`. Computing it on the trace *averaged
   across trials* gave `σ = 1.00 ± 0.00` — perfectly critical, and meaningless,
   because averaging flattens every fluctuation. Computed per trial and then
   averaged, the same network gives `σ = 1.02 ± 0.00` at gain 1 but `1.41` at
   gain 0.1. The first number looked like a discovery; it was arithmetic.

## 3. What the brain costs

Same corpus, same 128×2 layer size, same protocol as round 3, `--brain` on. The
language is now a *constraint*, not the objective:

| | transformer (round 2) | spiking (round 3) | **brain mode (round 4)** | unigram baseline |
| --- | ---: | ---: | ---: | ---: |
| parameters | 875,264 | 147,968 | 148,224 | — |
| held-out bits/byte (20 KB slice, stride 64) | **2.418** | 3.555 | 4.335 | 3.60 |
| held-out bits/byte (full tail, 111 KB) | 2.615 | 3.664 | 4.418 | — |
| top-1 next byte | 47.9% | 29.7% | 21.4% | — |
| top-5 next byte | 82.4% | 63.9% | 50.8% | — |
| neurons firing per step | — | **14.3%** | 31.0% | — |
| tokens trained on | 4.5 M | 20.5 M | 8.2 M | — |

**The brain network is worse than counting letters** (4.34 vs a unigram's 3.60).
That is the honest headline of round 4 and it is the intended trade: the
mechanisms that make the dynamics interesting — inhibition, adaptation,
homeostatic pressure, one transmitter sign per neuron — are all constraints
applied to a network that was already capacity-limited.

Where the cost comes from, measured by removing one mechanism at a time (3000
steps, everything else identical):

| removed from `--brain` | bits/byte (20 KB slice) | Δ | neurons firing | silent units (L0 / L1) |
| --- | ---: | ---: | ---: | --- |
| nothing — all mechanisms on | 4.250 | — | 34.2% | 0 / 0 |
| Dale's law | 4.078 | −0.17 | 26.3% | 0 / **45** |
| inhibition (0% inhibitory) | 4.121 | −0.13 | 37.4% | 0 / 0 |
| adaptation | 4.059 | −0.19 | 49.5% | 0 / 2 |
| both homeostats | **3.574** | **−0.68** | 72.3% | 0 / 2 |

All five runs are identical except the named mechanism (3000 steps, ctx 128,
batch 16, 2×128, same seed) — single seed each, so treat ±0.05 as noise and the
ordering as the signal. The headline model above is the 4000-step run; on this
slice it lands at 4.335, i.e. 1000 extra steps moved it *backwards*, which is
the homeostat winning ground from the task.

**Two thirds of the entire cost is the homeostat**, and that is the least
surprising result in the round: it is the one mechanism whose whole purpose is
to hold the firing rate down. Without it the network drifts to 72% of neurons
firing (94% mid-training) — the exact failure mode round 3's `--sparsity`
penalty was invented to paper over. And note what it buys back: at 3.574
bits/byte and 72% firing it ties round 3's 3.555 at 14% firing. Round 3's sparse
code and round 4's dense one carry the same information; they differ by 5x in
spikes, and therefore in energy. The sparsity penalty was doing the homeostat's
job, badly.

Dale's law and adaptation are each worth ~0.17-0.19 bits, inhibition 0.13 —
but those are not independent prices. The three of them summed (−0.49) is less
than the single largest effect, removing the homeostats (−0.68), and the
mechanisms interact directly: inhibition and adaptation both pull the rate down,
and Dale's law changes what a given rate costs. Individual ablations do not
compose; only the ordering is meaningful, and even that is one seed.

One side effect worth reporting: **turning Dale's law off resurrects 45 silent
neurons in layer 1.** With it on, no unit in either layer is ever silent; with
it off, a third of the top layer goes dark — round 3's dead-unit pathology
reappears. A plausible reading is that the sign projection keeps the recurrent
matrix balanced so no neuron is starved of current, but that is a single-seed
observation, not a mechanism I have isolated.

And a null result that constrains the whole story: **every ablation, including
the dense 72%-firing one, holds the up state after the input is cut** (σ between
1.00 and 1.01 in all four). The attractor is not a homeostat artifact — it is
excitatory recurrence plus the learned bias. That is the specific thing that
would have to change before subcritical dynamics or avalanches could be
measured.

## 4. What the network does

`./llm snn stats` drives the model with text for 256 steps, cuts the input, and
measures the population for another 256. Full output:

```console
$ ./llm snn stats data/shakespeare.txt --model model_brain.bin --ctx 256 --trials 24
brain state   model_brain.bin
dynamics      2 LIF layers x 128 neurons, beta 0.90, theta 1.00, gain 1.00
adaptation    alpha 1.50, rho 0.90 (spike-frequency adaptation on)
populations   191 excitatory / 65 inhibitory (25% I), Dale's law enforced
stimulus      data/shakespeare.txt, 24 trials of 256 driven + 256 silent steps

firing
  layer 0         37.0% of neurons spike   E  37.6%   I  35.2%   silent  0/128
  layer 1         29.1% of neurons spike   E  28.7%   I  30.2%   silent  0/128
  population 84.6 spikes per step, CV 0.22 (0 = metronome, 1 = Poisson)

rhythm
  dominant frequency 0.0586 cycles/step  (= 5.9 Hz if a step is 10 ms)
  peak power 80.0x the average of the spectrum

criticality (input cut after 256 steps)
  activity right after the cut  83.9 spikes/step
  decay time constant           none: activity persists, the network has an
                                intrinsic up state (spontaneous activity)
  branching ratio sigma         1.02 +/- 0.00  (1 = critical, <1 dies, >1 grows)
  avalanches                    not measurable: only 24 avalanches, because the
                                network never goes silent between them

gain sweep (same synapses, only the neuromodulatory gain changes)
  gain    driven rate        sigma  after the cut
  0.10           1.5%        1.41  keeps firing
  0.25           2.0%        1.32  keeps firing
  0.40           2.8%        1.31  keeps firing
  0.50           4.1%        1.32  keeps firing
  0.75          10.0%        1.30  keeps firing
  1.00          33.1%        1.02  keeps firing
  1.25          87.6%        1.00  keeps firing
  1.50          93.8%        1.00  keeps firing

energy (estimate, not measured on silicon)
  spikes            84.6 per byte  (33% of all neurons per step)
  spiking           76 pJ/byte at 0.9 pJ per spike (best case), 2030 pJ/byte at
                    24 pJ per spike (Loihi 1's measured cost per synaptic event)
  transformer       8052 nJ/byte  at 1750528 MACs x 4.6 pJ  (105704x to 3966x more)
```

Reading it honestly, line by line:

* **E/I balance is real, and it is the best result in this round.** Excitatory
  and inhibitory populations fire at the same rate (37.6% vs 35.2%, 28.7% vs
  30.2%). Nothing in the loss asks for this; it is a consequence of Dale's law
  plus a shared homeostatic target. That is the signature cortical circuit
  physiologists look for, and it emerged rather than being imposed.
* **The dead-unit problem is gone.** Round 3 had 83% of the top layer silent and
  no way back (a dead neuron's surrogate gradient is exactly zero). Here **no
  neuron in either layer is silent** under stimulation. Inhibition and
  adaptation spread the load; the homeostat keeps everyone in range. Same
  substrate, different mechanics, and it fixed the specific pathology that
  round 3 blamed for the capacity limit — while costing 0.78 bits/byte on the
  language.
* **CV = 0.22** says the population is more regular than Poisson (CV 1) and less
  regular than a metronome (CV 0). Driven by byte sequences whose statistics are
  stationary over a 256-step window, that is unsurprising; it is not evidence of
  the irregular, balanced "asynchronous" regime of real cortex, which usually
  needs σ_I ≫ σ_E and much faster inhibition than I can express with one time
  step per byte.
* **A 5.9 Hz rhythm** (0.0586 cycles/step, if a step is a 10 ms gamma-band tick)
  with peak power 80× the mean of the spectrum. With adaptation ρ = 0.9 the
  natural period of a burst-and-recover cycle is ~10 steps, and 6 Hz is what
  that predicts. The rhythm is real; the "Hz" label is a convention until the
  time step is tied to a physical clock.
* **It is not critical, and the measurement says so itself.** σ ≥ 1 in *every*
  gain setting, and the activity never returns to zero, so there are no
  avalanches to fit — the moment the input is cut the network settles into a
  self-sustained **up state** of ~84 spikes/step and stays there for 256+ steps.
  A homeostat that defends a band of firing rates produces exactly this: a
  stable attractor, not the marginally-stable critical point. σ = 1.02 is not
  "criticality achieved"; it is "the state is being restored from below", which
  is a different thing, and the avalanche protocol correctly refuses to report
  an exponent.
* **The gain sweep is the interesting failure.** Same synapses, only a global
  excitability multiplier changes: 1.5% firing at gain 0.1, 94% at gain 1.5, and
  the system never falls off the "up" branch. Real cortex can be silenced;
  this network cannot, because the learned bias plus recurrent excitation is
  enough to sustain a low-rate attractor even at gain 0.1. If I wanted a
  bifurcation diagram rather than a demonstration, the bias would need its own
  homeostatic controller.
* **The energy argument is a range, not a number, and I got that wrong first.**
  The first version of this section quoted 0.9 pJ per spike and therefore
  105,704×. 0.9 pJ is what event-driven silicon costs in the *best* published
  cases; a Loihi 1 core costs ~24 pJ per synaptic event, and TrueNorth ~26 pJ.
  At the real constant the same network is 2030 pJ/byte against the
  transformer's 8052 nJ/byte: **~4,000× less, not 100,000×.** That is still the
  strongest quantitative argument in the project, but only if it is quoted
  honestly, so the command now prints both ends of the range. Three caveats on
  top: the 4.6 pJ/MAC figure assumes 45 nm with DRAM traffic in the loop (an
  energy-optimal 7 nm accelerator gets nearer 0.2 pJ and shrinks the gap by
  ~20×); it is arithmetic, not a measurement; and it is dominated by the firing
  rate — at round 3's 14% instead of 33% the spiking cost drops to 860 pJ/byte.
  Round 3's sparser network had the better energy number; round 4's richer one
  spends it on dynamics.

## 5. Dreaming

Cutting the input during generation and sampling from the readout anyway is the
cheapest way to see whether the internal state means anything:

```console
$ ./llm snn prompt "" --dream --model model_brain.bin --len 200 --temp 0.9 --topk 40
luax snn: dreaming (input cut, sampling from spontaneous activity)

nNslLmrvsdsdo ls dmALpsta aSdvrTolbLe mE .f  igpp aOoitdee saanmwaa oy
wIr O e uTaoforcdSithdmlnAuemia
dys
```

It keeps the punctuation-and-capitals shape, loses most word structure: 4-gram
overlap with the corpus falls from 32.1% (driven) to 10.7% (dreaming), longest
verbatim copy from 8 B to 6 B. Structurally that is what a network running its
own attractor instead of tracking an input should do — the readout is reporting
the internal state, and the internal state is a limit cycle rather than
Shakespeare's statistics. It is not evidence of imagination, and I will not
pretend otherwise.

## 6. Is it a brain?

| | real cortex | round 4 in `src/spiking.*` |
| --- | --- | --- |
| units | neurons, many cell types | single-compartment LIF, E/I only |
| signalling | spikes, temporal codes, rate codes | binary spikes, one step per byte |
| excitatory/inhibitory | ~80/20, Dale's law | 75/25, Dale's law enforced every step |
| adaptation | Ca²⁺-activated K⁺, seconds | one exponential trace, ~10 steps |
| homeostasis | hours, multiple mechanisms | two controllers, thousands of steps |
| spontaneous activity | up/down states, self-initiated | **yes**: self-sustained up state |
| learning | local plasticity, STDP, three-factor rules | **backprop-through-time with a surrogate** |
| structure | dendrites, cortical layers, thalamus | none |

Six of eight are biology-flavoured. The one that matters most is the seventh:
**the learning is still not local.** Every synapse is updated from a global
error signal by a hand-derived BPTT gradient. That is the difference between a
network that *looks* like tissue and one that *learns* like tissue, and it is
the honest boundary of what round 4 demonstrates. The dynamics are real,
measured, and in two cases (E/I balance, no dead units) better than round 3's;
the plasticity is still machine learning.

## 7. Where this leaves the project

Round 4 delivers what it was asked for and pays for it in the currency the
earlier rounds were optimising:

* **brain-like dynamics**: adaptation, E/I balance under Dale's law, two-rate
  homeostasis, spontaneous up state, a 6 Hz rhythm — all measured, all in one
  `./llm snn stats` command;
* **language quality**: 4.34 bits/byte, down from 3.55, i.e. worse than a
  unigram. Explicitly accepted, not hidden;
* **the honest caveat**: the learning rule is still BPTT. Making *that* local —
  STDP with a reward-modulated third factor, or equilibrium propagation — is the
  next real step, and it would cost language quality again.

The order I would do it in: (1) a local three-factor rule for the readout only,
keeping BPTT for the recurrent weights, to see how much of the gap is the
learning rule; (2) several time steps per byte with temporal coding, so "Hz"
means something; (3) a bias homeostat, to get the network off the up-state
branch and into a regime where the avalanche protocol can report an exponent;
(4) an event-driven sparse forward pass, to turn the pJ/byte estimate into a
measurement.

---

# Round 5: put the language back in front — and ask it what it knows

Round 4 ended at 4.335 bits/byte, worse than a unigram, by design: the network
was asked to be tissue first. Round 5 reverses the priority. Two questions:

1. can the same network get back to (or past) round 3's 3.555 bits/byte while
   keeping the biology that made round 4 interesting?
2. can it answer questions about simple concepts — not just produce English-
   shaped noise?

## 1. What changed

`--lang` is the same animal as `--brain` with the emphasis moved:

| | `--brain` (round 4) | `--lang` (round 5) |
| --- | ---: | ---: |
| inhibitory neurons / Dale's law | 25% / on | 25% / on |
| adaptation α | 1.5 | 0.5 |
| homeostatic target rate | 15% | 35% |
| homeostasis / scaling rate | 0.005 / 0.02 | 0.002 / 0.01 |
| firing-rate penalty | 0 | 0 |
| readout | instantaneous spikes | leaky synaptic trace (τ 0.6) |

The one new mechanism is the last row. Real synapses integrate: a spike arrives
and the postsynaptic current decays with a time constant, so downstream cells
see a *rate* rather than a coin flip. Round 3-4 read the instantaneous binary
code. `--readout-tau τ` gives the readout the trace `r_t = τ·r_{t-1} + s_t`
instead, and the backward pass walks that recurrence as well — checked by the
same finite-difference test:

```console
$ ./tests/snncheck
--- gradient check: synaptic readout (soft spikes) ---
624 of 624 partial derivatives agree (worst relative error 1.13%)
```

## 2. The language comes back, and the filter buys sparsity rather than bits

Every run below is 6000 steps, 2 layers, ctx 128, batch 16, measured on the same
20 KB held-out slice with the same stride-64 protocol as rounds 2-4:

| model | biology | bits/byte | top-1 | neurons firing |
| --- | --- | ---: | ---: | ---: |
| transformer (round 2) | — | 2.418 | 47.9% | — |
| round 3 SNN | none | **3.555** | 29.7% | 14.3% |
| round 4 `--brain` | full, target 15% | 4.335 | 21.4% | 31.0% |
| round 5 `--lang` | Dale + E/I + mild adaptation, target 35% | 3.660 | 25.9% | **30.2%** |
| round 5 `--lang --readout-tau 0` | ditto, instantaneous readout | 3.659 | 27.5% | 39.6% |
| round 5 `--lang --hidden 192` | ditto, twice the neurons | 3.709 | 23.6% | 25.8% |

Three things, one of them a negative result I did not expect:

* **Most of the 0.68 bits round 4 lost came back.** Loosening the homeostatic
  target from 15% to 35% and softening adaptation (α 1.5 → 0.5) recovers
  4.335 → 3.660 while keeping Dale's law and the E/I split intact.
* **The synaptic filter changes the language by 0.001 bits** — 3.6599 against
  3.6586, i.e. nothing, well inside seed noise. What it does change is the
  firing rate at which that quality is reached: **30.2% instead of 39.6% for
  the same bits.** A synapse integrates a spike train; the readout sees a rate
  instead of a coin flip, so it needs fewer spikes to say the same thing. That
  is an efficiency result, not an accuracy result, and the energy line in
  `snn stats` is where it shows up (roughly 70 vs 100 pJ/byte at the
  constant used there).
* **Twice the neurons made it worse** (3.709). The binding constraint is not
  capacity — as in round 3, giving this substrate more room buys nothing,
  because the information is limited by what one binary code per step can
  carry, not by the number of units computing it.


## 3. A corpus for "basic concepts", and how it is marked

The second half of the brief was "understand basic concepts". That needs a task
whose answer is checkable, so `tools/make_concepts.py` builds one:

* 56 subjects in 6 categories — 15 animals, 8 fruits, 8 colours, 9 numbers, 8
  vehicles, 8 body parts;
* the model reads facts as statements ("a cat is an animal.", "a cat is a kind
  of animal.", "we call a cat an animal."), and some of them again as questions
  ("what is a cat? an animal.") and as true/false pairs ("is a cat a fruit? no.");
* **one subject in five is never asked anything during training** — its
  statements are in the corpus, its questions only in the test file. That is the
  measurement: on those subjects the model must answer from a fact it has only
  ever read as a statement;
* 403 training lines (11 KB), 95 test questions, plus a *terse* variant whose
  cue is a single word ("cat?") instead of a sentence, to separate "the cue
  decayed out of the membrane" from "the model never had the concept".

Marking is multiple choice, not sampling. Greedy decoding is the wrong
instrument on a small model: it collapses onto the most frequent byte ("a a a
a") and reports 0% even when the conditional preference is right. Instead the
model is teacher-forced on "question + candidate" and the log-probability of the
candidate bytes is summed; the candidate it likes best is its answer:

```console
$ ./llm snn qa data/concepts_test.txt --model concepts.bin
/tmp/concepts.bin: 16/95 correct (17%), mean margin 1.25 nats
  retrieve_heldout     0/11       0%
  retrieve_seen        0/45       0%
  yesno_heldout        3/11      27%
  yesno_neg_heldout   13/28      46%
```

## 4. What the numbers say: it retrieves nothing, and it does not understand

| model | answers about subjects it was asked about | about subjects it only read about | yes/no |
| --- | ---: | ---: | ---: |
| chance | 17% (6-way) | 17% | 50% |
| spiking `--lang` (2×128, 7.7 M tokens) | **0/45** | 0/11 | 27% / 46% |
| spiking, terse cue ("cat?"), `--lang` | **0/45** | 0/11 | 45% / 64% |
| spiking, terse cue, no biology | **0/45** | 0/11 | 55% / 71% |
| transformer (2 L, 64 dim, 700 steps) | 56% | 18% | 27% / 96% |
| transformer (2 L, 64 dim, 2500 steps) | **76%** | 18% | 100% / 4% |

Read it carefully, because the headline number flatters the transformer:

* **The spiking network cannot do it at all.** Not on the questions it saw, not
  on the terse cue, not without the brain mechanics. It never once prefers the
  right category: after a "?" it prefers "yes." or "no." regardless of the
  subject. Removing the biology to rule it out (third row) does not help, so
  this is the substrate's learning capacity, not the tissue.
* **The transformer retrieves pairs it has seen** — 76% of the questions whose
  answer it read in training — **and nothing more.** On the subjects it only
  read about as statements it scores 18%, which is the 6-way chance rate. It
  memorised the question-answer strings; it did not bind subject to category.
* **The yes/no columns are degenerate**, in opposite directions in the two
  transformer runs (96% then 4% on the same negatives). A constant answer scores
  50% averaged over positives and negatives, so those columns are a calibration
  artefact, not knowledge. I am reporting them because leaving them out would
  make the model look better.
* **The terse rows kill the memory explanation.** I expected the verbose
  question to fail because the subject's identity had decayed out of a β = 0.9
  membrane before the answer started — so I built a corpus where the cue is the
  bare word and the answer begins immediately. 0/45. The spiking network is not
  forgetting the concept; it never forms it.

## 5. The representation is a little better than the behaviour

The `encode` command dumps each subject's mean filtered spike vector while the
network reads "<subject> is"; `tools/concept_probe.py` centres each neuron
across subjects and asks whether codes cluster by category:

```console
$ ./llm snn encode data/concepts_probe.txt --model concepts.bin --layer 1 > /tmp/probe.txt
$ python3 tools/concept_probe.py /tmp/probe.txt
subjects   56 in 6 categories: animal 15, body part 8, colour 8, fruit 8, number 9, vehicle 8
centred per neuron across subjects
similarity within category  +0.171   between  -0.043   gap +0.214
nearest neighbour          16/56 same category  (29%, chance 27%)
nearest centroid (LOO)     18/56 correct  (32%, chance 27%)
```

There *is* a category signal — codes for animals are more alike than codes for
animals and vehicles (gap +0.214, and the sign is consistent across layers) —
but it is far too weak to decode: a nearest-centroid readout gets 32% against
27% chance. The network represents *something* about the words; it cannot use
it.

## 6. Speaking a little English

The transformer on the concept corpus is the one place in this project where
the output is plainly English, so here it is, uncut, mistakes and all
(`./llm prompt "a cat is an animal." --model concepts.bin --temp 0.6`):

```
a cat is an animal.
a pig is a kind of fruit.            <- wrong: a pig is an animal
is green an animal? yes.             <- wrong: green is a colour
a nose is a body part? yes.
what kind of thing is a boat? a vehicle.
a horse is what? an animal.
what kind of thing is a snake? an animal.
a nose is a body part, isn't
```

Two facts wrong out of seven, fluent template English, correct punctuation and
capitalisation, and it keeps the topic. This is what 11 KB of simple English and
a 551 KB transformer buy: a small, mostly-reliable parrot of the shapes it
learned.

The spiking network, same corpus, same prompt:

```
a cat is a is ma kis a it? a alod a y at a at? a a ca a ar.
is an a a a a a pat? is ve a it? a is pa is ve? an a a is a at a it? is
```

That is the gap in one line. Same task, same data, same epoch count; the
transformer composes, the spiking network does not.

## 7. Round 5 in one paragraph

The language came back: 4.335 → **3.660 bits/byte** (25.9% top-1, 30.2%
firing), a tenth of a bit behind round 3's biology-free model while keeping Dale's
law and the excitatory/inhibitory split. The synaptic filter is
accuracy-neutral (3.6599 vs 3.6586) and buys a 25% lower firing rate for the
same bits; doubling the neurons made it worse. On concepts, the honest answer is
negative and measurable: the spiking network scores **0/45** on questions about
subjects it was trained on and 0/11 on held-out ones; the transformer scores
**76%** and **18%** — memorisation, then chance. The concept signal *is* present
in the spiking population code (within-category similarity +0.171 vs −0.043
between) and decodable at 32% against 27% chance, i.e. present but useless.

What would change it, in order of expected value: (1) train the spiking model on
a couple of orders of magnitude more text, since 11 KB is far below what its
2.9 bits/byte suggests it needs; (2) several time steps per byte, so a word can
be carried as a *sequence* of codes rather than a single decaying membrane; (3)
a spiking readout with its own recurrent state instead of a linear map on a
filtered trace; (4) attention-like addressing over the spike history, which is
what the transformer has and the reason it wins here.

---

# Round 6: getting it off the coin flip

Round 5 ended with the spiking network at **0/45** on questions it had been
trained on and 0/11 on held-out subjects, and the transformer at 76% / 18% —
memorisation, then chance. "At chance" is a diagnosis, not a law, so this round
asks what it takes to beat it.

## 1. Three things were wrong, and only one of them was the model

1. **The corpus was too small to induce a rule.** 56 subjects in 6 categories,
   45 of them ever asked. A model can memorise 45 pairs; it cannot infer "answer
   with the category of the thing in the question" from so few examples.
   `tools/make_concepts.py --big` now builds 183 subjects in 12 categories
   (1282 lines, 35 KB, 310 test questions, 36 subjects held out of every
   question, chance = 1/12 = 8%).
2. **The training objective was wrong for the task.** Raw text continuation
   spends most of the gradient on predicting the *question*, which is
   irreducible noise. `./llm snn fit` trains on cue → answer pairs with a loss
   mask that covers only the answer bytes (`forward_backward(..., mask)`; the
   masked path has its own finite-difference check — 624/624 partials, worst
   1.63%).
3. **The facts reached the model through one kind of cue only.** A subject that
   is never asked in training still has statement cues, so those statements are
   now training pairs too: `"a cow is" → "an animal."`, `"we call a cow" →
   "an animal."`, and the questions for the subjects that do get asked. That is
   what makes the held-out split a test of *transfer across cue types* rather
   than of memorising question-answer strings.

## 2. The result

```console
$ ./llm snn fit data/concepts_qa.txt --steps 9000 --batch 16 --ctx 64 --out qa.bin
$ ./llm snn qa data/concepts_test.txt --model qa.bin --candidates data/concepts_candidates.txt
/tmp/fit3.bin: 256/310 correct (83%), mean margin 3.41 nats
  retrieve_heldout    22/36      61%
  retrieve_seen      144/147     98%
  yesno_heldout       19/36      53%
  yesno_neg_heldout   71/91      78%
```

| training | questions it was trained on | subjects it only read about as statements | yes / no |
| --- | ---: | ---: | ---: |
| **chance** | 8% (12-way) | 8% | 50% |
| round 5: raw text, 56 subjects | 0/45 | 0/11 | — |
| raw text, 183 subjects, 9.2 M tokens | **0/147** | **0/36** | 75% / 46% |
| `snn fit`, 4.1 M tokens (4000 steps) | 80% | 33% | 17% / 88% |
| `snn fit`, 9.2 M tokens (9000 steps) | **98%** | **61%** | 53% / 78% |
| transformer, raw text, same corpus | 62% | 19% | 8% / 90% |

The second and fourth rows are the same corpus, the same model, the same
9.2 M-token budget. **The only difference is what the loss is computed on**:
0% → 98% on trained questions and 0% → 61% on held-out subjects, which is 7.6x
chance. The spiking network now beats the transformer on this task by a wide
margin, and the transformer is doing the same raw-text training that failed for
the SNN.

Two things this says, and one it does not:

* **Most of the "it can't" was the task setup, not the substrate.** I was
  computing a loss over questions the model had no way to predict, then
  measuring its answers. That is a self-inflicted 0%.
* **Label-free text is a weak teacher for a query task.** Every bit of
  supervision that is not the answer is gradient spent on things the model will
  never be asked to produce.
* It does *not* say the network understands. It says it can bind 183 words to 12
  categories from statements and then answer about them in a template it was
  taught, including for words it was never asked about. That is retrieval with
  generalisation across cue types, not inference.

## 3. What it still gets wrong

The misses on held-out subjects are confident and specific, not near-misses:

```
MISS  what is a badger?      -> a drink.        expected: an animal.
ok    what is a camel?       -> an animal.
MISS  what is a plum?        -> an instrument.  expected: a fruit.
ok    what is a cherry?      -> a fruit.
MISS  what is a banana?      -> a vehicle.      expected: a fruit.
ok    what is a melon?       -> a fruit.
ok    what is green?         -> a colour.
MISS  what is black?         -> a weather.      expected: a colour.
```

22/36 on unseen subjects means roughly one in three held-out words is assigned
the wrong category outright. And yes/no is still the weak task: 53% on true
pairings, 78% on false ones — balanced accuracy 66%, versus 61% for retrieval.
Asking "is a badger an animal?" requires *comparing* a claimed pairing against
memory, which is a different operation from recalling a category, and the model
is worse at it. Retrieval is the part that now works.

## 4. Reusable form

```console
$ python3 tools/make_concepts.py --big          # corpus, pairs, candidates, probe
$ ./llm snn fit data/concepts_qa.txt --out qa.bin
$ ./llm snn qa data/concepts_test.txt --model qa.bin \
      --candidates data/concepts_candidates.txt --show
```

`snn fit` takes any `cue<TAB>answer` file, so the same machinery applies to
arithmetic drill, translation pairs, or a keyword-extraction task — anything
where the interesting loss is on the answer and not on the question.

---

# Round 7: "what's 1+1"

The obvious next question after round 6 is whether any of this is *about
anything*, so: ask it arithmetic.

The concept model (round 6) has never seen a digit in its life:

```console
$ ./llm snn prompt "what is 1+1? " --model qa.bin --temp 0
what is 1+1? olour...........
$ ./llm snn qa one.txt --model qa.bin --candidates data/concepts_candidates.txt
MISS  what is 1+1?  -> an instrument.   expected: 2.
```

It parses "what is …" perfectly and maps the cue into the only answer space it
has. That is the honest picture of a language model with no arithmetic in it: a
slot-filling machine, not a calculator.

So teach it. `tools/make_arith.py` builds 100 single-digit sums as `cue ⇥ answer`
pairs and `snn fit` takes them unchanged — no code changed, only the data.

## The split is the experiment

**Split A — hold out every carry.** Training = the 55 sums below ten. Test = the
45 sums that need a carry (7+6, 8+9, …), whose cue looks exactly like a training
cue. Greedy decoding, no multiple choice:

| | correct | rate |
| --- | ---: | ---: |
| sums it was trained on (15 sampled) | 15/15 | **100%** |
| carry sums, never seen | 0/45 | **0%** (19-way chance 5%) |

```console
$ ./llm snn prompt "what is 1+1? " --model arith.bin --temp 0   →  2.
$ ./llm snn prompt "what is 3+4? " --model arith.bin --temp 0   →  7.
$ ./llm snn prompt "what is 7+6? " --model arith.bin --temp 0   →  9.   (13)
$ ./llm snn prompt "what is 8+9? " --model arith.bin --temp 0   →  9.   (17)
```

It is a lookup table over the 55 facts it was given, and it does not extend to a
region it has never seen. The multiple-choice marking gives the same answer
(15/15 and 0/45), so this is not a decoding artefact: offered "13." as a
candidate, it still does not pick it.

**Split B — hold out 20% of *all* pairs at random.** Now carries are in the
training set, just not these particular pairs:

| | correct | rate |
| --- | ---: | ---: |
| held-out pairs (20) | 8/20 | **40%** (chance 5%) |
| e.g. | 4+8→12 ✓, 8+9→17 ✓, 9+3→12 ✓, 6+7→13 ✓ | |
| misses | 6+9→17, 4+7→12, 8+3→10, 9+7→11 | |

And the misses are *near*: off by one or two, not random. That is the signature
of a learned approximate function rather than a table.

## What this pair of results means

* **Generalisation is interpolation, not extrapolation.** Show it the whole
  domain sparsely and it fills in the gaps (40% on unseen pairs, 8x chance).
  Cut off a region entirely and it has nothing to interpolate from (0%).
* **No arithmetic, in the sense a calculator has arithmetic.** Nothing carries,
  nothing composes; the two-digit answers it gets right are ones whose region it
  has seen.
* **The same code did the concept task and this one.** `snn fit` is twelve lines
  of data format and a loss mask; the concept corpus (183 words → 12 categories)
  and 100 sums are the same shape of problem to it.

Which is the round-6 lesson restated in a harsher light: the spiking network
learns whatever mapping the loss points at, and generalises inside the region
that loss covers. Whether that mapping is "animals" or "addition" makes no
difference to it — and outside the covered region, for either, it is guessing.

```console
$ python3 tools/make_arith.py            # split A: train sums < 10, test the carries
$ python3 tools/make_arith.py --random   # split B: random 80/20 of all pairs
$ ./llm snn fit data/arith_qa.txt --steps 6000 --ctx 32 --out arith.bin
$ ./llm snn qa data/arith_test.txt --model arith.bin --sample
```

---

# Round 7: the structure, and the gap it does not close

Rounds 1–6 built a network that *looks* like tissue — LIF neurons, E/I balance,
Dale's law, adaptation, homeostasis — but whose wiring was still three boring
things: dense random `W_rec`, one leak constant for all 128 neurons, and one
clock tick per byte. This round replaces all three, on the principle that a
claim about "brain-like structure" is only worth something if it can be turned
on and measured against a network that has it turned off.

## What was added

Six mechanisms, all off by default. With every one of them at its default the
model is bit-for-bit the round-3..6 network, and the round-6 checkpoint still
loads.

| mechanism | flag | what changes |
| --- | --- | --- |
| conduction delays | `--delay 4` | `W_rec` becomes `delay` taps: `I_t += Σ_d W_rec[d]·s_{t-1-d}`. Activity *travels* instead of appearing everywhere at once. |
| heterogeneous cells | `--hetero 0.3` | `β_i` and `θ_i` drawn log-normal per neuron (`β_i = β·e^{ξ/2}`, `θ_i = θ·e^{ξ}`). Breaks the symmetry that makes 128 identical units into 128 copies of one detector. |
| sparse, clustered wiring | `--connect 0.2 --clusters 8` | a fraction `conn` of recurrent synapses exist; within a cluster they are `cluster_boost` times more likely. Density is held exactly at `conn` by choosing `p_out = conn/(1+(boost−1)/K)`. |
| two timescales | `--adapt-slow 0.4` | a second adaptation trace with its own decay (0.98 ≈ 50 ticks) beside the fast one (0.9 ≈ 10). |
| top-down feedback | `--topdown` | a descending fibre `W_top[l]`: layer `l+1` at `t−1` drives layer `l` at `t`. The stack becomes a loop. |
| ticks per byte | `--substeps 4` | each input byte is held for four ticks. The clock inside the network stops being the clock of the corpus. |

The interesting one to derive is the feedback. With a descending fibre, layer
`l` at time `t` depends on `(l+1, t−1)`, while `(l+1, t)` depends on `(l, t)` —
the graph is no longer a DAG in *either* axis alone. The backward pass therefore
had to be reordered: **time on the outside, layers on the inside**. Then
`(l+1, t−1)` is reached in the block *after* the one that needs it, which is
exactly where that term belongs, and the gradient of `W_top` is exact rather
than truncated. Both loops (forward and backward) run in that order now.

Structural sparsity is a projection, not an initialisation: the mask is applied
to the value *and* the gradient after every optimiser step, because Adam's
gradient at a pruned weight is not zero and would happily grow it back.

## Verification

`make test` covers each piece separately, and the checks are the reason to
believe the numbers below:

```
plain LIF            624/624      brain mode          624/624
synaptic readout     624/624      answer-only mask    624/624
delays               880/880      heterogeneous       624/624
two timescales       624/624      top-down loop       688/688
all of it            816/816
```

plus four behavioural checks:

```
tap 0: first echo at t=1, expected 1   tap 1: 2, expected 2   tap 2: 3, expected 3
recurrent density 0.249 (asked 0.25); pruned synapses revived by Adam: 0
per-neuron leak spread 0.613..0.999
scored positions 9 (one per answer byte); positions that predict the byte already shown: 0
```

The delay check is the one that matters: inject a pulse at `t=0`, cut the input,
and the echo must appear at exactly `t = tap+1`. The last one came from a bug
(below).

## The test I said would justify the work

Before building any of this I wrote that the criterion should be *"does it buy a
capability the current network provably lacks"*, and named one: **a gap the
network cannot bridge**.

> show a word, blank out 20–30 ticks, then ask for its category. Current
> network: it will fail, because its state decays in ~10 ticks and nothing else
> holds the word.

So: the round-6 concept corpus (183 subjects → 12 categories, chance 8%),
trained by `snn fit` for 4000 steps at T=192, with `--blank 0` and
`--blank 24`. A blank tick is a tick where the layer-0 current is *cut* — not a
filler byte, no input at all — which is why `forward`/`forward_backward` now take
a per-tick, per-column `drive` mask.

The first version of this experiment turned both new axes on at once and read
10% against the plain network's 18%. That is not an answer: "the kit" bundles
six mechanisms with two sub-steps, and the sub-steps alone change the task (the
cue now spans three times as many ticks, and only one tick in three carries a
loss). So the table below is the full 2×2 on each axis, 4000 steps each, four
hours of CPU between them.

| | seen (147) | held out (36) | yes/no held | yes/no neg | overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **no gap** | | | | | |
| plain (round 6) | 78% | **53%** | 17% | 86% | 218/310 = **70%** |
| + five structural mechanisms, `substeps 1` | **86%** | 39% | 47% | 55% | 208/310 = 67% |
| + `substeps 3` only | 40% | 17% | 19% | 65% | 131/310 = 42% |
| + both | 27% | 6% | 14% | 81% | 120/310 = 39% |
| **24-tick silent gap** | | | | | |
| plain | **18%** | 11% | 22% | 86% | 117/310 = 38% |
| + structure, `substeps 1` | 11% | 11% | 39% | 68% | 96/310 = 31% |
| + `substeps 3` only | 0% | 0% | 36% | 64% | 71/310 = 23% |
| + both | 10% | 8% | 50% | 53% | 84/310 = 27% |

Four things to read off it:

1. **The gap does break the plain network**, exactly as predicted: 78% → 18% on
   questions about subjects it was trained on.
2. **The anatomy is free.** Delays, heterogeneity, clustered sparsity, two
   timescales and feedback together cost 3 points of overall accuracy
   (70% → 67%) while *raising* seen-subject accuracy to 86% — the best in the
   table. Whatever else is true, this is not a network that lost language or
   retrieval by gaining structure.
3. **The clock is not free.** Three ticks per byte costs 28 points at zero gap
   (70% → 42%) on its own. The reason is structural rather than mysterious: only
   one tick in three is scored, so the gradient per byte is a third of what it
   was, and a cue that used to span 15 ticks now spans 45 — the same memory, over
   three times the distance.
4. **Nothing bridges the gap.** At a 24-tick silence the best result in the
   table is the *plain* network at 18% seen / 11% held out (chance 8%), and every
   structured variant is at or below it. Sub-steps at a gap are 0% — the word is
   gone before the answer starts.

The mechanism is visible in the dynamics section below: the structured network's
population rhythm is *faster* in bytes (0.20 cycles/tick vs 0.09), i.e. its state
is shorter-lived, not longer. Delays made the wiring travel; they did not make
the memory last. Feedback made it a loop; a loop with a 1-tick delay and a leaky
membrane still decays.

## A bug this experiment found

The first structured runs "converged" to an answer loss of 0.000 with a mean
candidate margin of 0.00 and sampled `aaaaaaaa`. Cause: with `substeps > 1` the
scored tick was one tick early — it asked the network to predict the *last tick
of the byte it was currently being shown*, i.e. "echo the byte", which is
trivially learnable from the input and teaches nothing. The scoring position is
now the tick that *finishes* a byte (`pair_scored()`), and there is a check for
exactly this failure mode (`scored positions that predict the byte already
shown: 0`). Every structured answer-task number above is from after the fix.

## Does the structure cost language?

Same corpus, same budget (1500 steps × 192 ticks × batch 8 = 2.3 M bytes), the
`--lang` preset as the control:

| model | val bits/byte | spikes | wall clock |
| --- | ---: | ---: | ---: |
| `--lang` (control) | **3.92** | 36.9% | 287 s |
| + all six structural mechanisms | 3.93 | 39.8% | 409 s |
| + `--substeps 4` (6000 steps, same 2.3 M bytes) | **3.91** | 17–24% | 565 s |

So: 0.01 bits/byte, which is noise at this budget. The structure is free in
quality and costs ~40% wall clock (four delay taps, one more gemm) — and
sub-steps at equal bytes seen are free too, at 4× the ticks. That is a good
outcome for the language model and irrelevant to the capability question: the
network on Shakespeare never had to hold anything across a gap.

## What the structure does change

`snn stats` on the three:

| | spikes/step | CV | rhythm | branching σ |
| --- | ---: | ---: | ---: | ---: |
| `--lang` | 94.5 | 0.21 | 0.090 cycles/tick (11.1 ticks) | 1.08 |
| + structure | 90.5 | 0.18 | **0.203 cycles/tick (4.9 ticks)** | 1.04 |
| + substeps 4 | 110.1 | 0.25 | 0.063 cycles/tick (16 ticks = 4 bytes) | 1.03 |

The structured network oscillates at twice the frequency — a 5-tick period
instead of 11 — and its gain sweep collapses from 13.6% firing at `gain 0.40`
to 3.3%: the same drive now recruits a fifth of the population, because five
sixths of the recurrent synapses are gone. And its rhythm, once converted to
bytes, is 0.2 cycles/byte against 0.09 for the plain model: **the structure made
it faster, and a faster network has a shorter memory.** Two timescales and
feedback were meant to buy the opposite; neither does at 128 neurons.

## What this says about the plan

The honest summary is that tier 1 of the round-7 plan bought *texture* — a
different rhythm, a sparser and quieter network, delays that demonstrably delay
— at no cost in language quality and 3 points on the concept task, and bought
**no capability at all**. The gap task is still unsolved, and the one change in
the kit that is *not* free is the one that stretches the clock.

Which points at the one mechanism I listed and did not build: **short-term
synaptic plasticity**. Every mechanism added here stores memory in the same
place — the membrane and the spike history — and every one of them leaks. STP
stores it in the *synapse* (a depressing synapse forgets a word in 200 ms, a
facilitating one holds it in "how recently was I active" rather than "how
depolarised am I"), which is a memory that does not decay with `β`. That is the
next thing to try, and it now has a benchmark that separates it from a network
with a shorter attention span: 18% seen at a 24-tick gap is the number to beat.

```console
$ ./llm snn fit data/concepts_qa.txt --steps 4000 --ctx 192 --batch 16 \
      --blank 24 --delay 4 --hetero 0.3 --connect 0.3 --clusters 8 \
      --adapt-slow 0.4 --adapt-rho-slow 0.98 --topdown --substeps 3 --out weird.bin
$ ./llm snn qa data/concepts_test.txt --model weird.bin --candidates data/concepts_candidates.txt
$ ./llm snn train data/shakespeare.txt --lang --delay 4 --hetero 0.3 \
      --connect 0.2 --clusters 8 --adapt-slow 0.3 --topdown --ctx 192 --steps 1500
```

---

# Round 8: two models on top of the spikes

Round 7 changed the substrate under the readout and left the readout itself
alone: a single linear map from the spike trace to the logits. That made the
limitation easy to state — *every* mechanism added so far stored memory in the
membrane or in the spike history, and all of them leak with `β` — and easy to
test, because a linear readout cannot hold anything at all.

So: keep the spiking network exactly as it is and hang two genuinely different
models on top of it. They differ in *where the state lives*, which is the whole
point.

| head | state lives in | what it is |
| --- | --- | --- |
| `--head linear` | nothing | the round-3..7 readout: `logits = W_out·r_t` |
| `--head liquid` | a vector of leaky units | a liquid time-constant network, τ set by the input |
| `--head fast` | a matrix of decaying weights | Hebbian key-value memory, queried linearly |

## Head A — liquid time-constant (LTC)

Not a leaky integrator with a fixed time constant: the time constant is a
function of what the network is reading. Per unit `i`, with `x` the spike trace
and `z` the head state,

```
f_i = σ(−(w_fx_i·z + w_fi_i·x + b_f_i))        a gate
A_i = tanh(w_ax_i·z + w_aI_i·x + b_a_i)        a target
s_i = 1 + w_τi·x                              = 1/τ_i, computed from x
z_i ← (z_i + dt·f_i·A_i) / (1 + dt·(s_i + f_i))
```

The last line is the semi-implicit Euler solution of
`dz/dt = −(1/τ + f)·z + f·A`. It is implicit in `z` and explicit in the drive,
so the denominator is always `≥ 1`: the head cannot blow up however large the
driving term gets, and `τ` is never a parameter that has to be kept positive.
`dt = 0.1`, 32 units.

## Head B — fast weights

A decaying outer-product memory. The spikes write it and the spikes read it:

```
k_t = tanh(W_k·x_t)     q_t = tanh(W_q·x_t)     v_t = W_v·x_t
logits_t = M_{t-1}·q_t           M_t = λ·M_{t-1} + v_t ⊗ k_tᵀ
```

`M` is `256 × 8`, updated every tick, and read *before* the tick's own write, so
the input can never be its own answer. This is memory stored in a matrix of
synapses — Hebbian on the way in (`v⊗k`), linear on the way out — with exactly
one scalar standing between it and a perfect tape recorder: `λ = 0.98`, a
half-life of ~34 ticks, chosen to be longer than the 24-tick gap.

Both heads are trained end-to-end through the spikes by the same BPTT, and both
receive `∂L/∂x_t` and hand it back to the network exactly where the linear
readout would have.

## Verification

The gradient checks now cover the heads, and they are the reason to believe the
numbers: the liquid head's τ derivative enters all eight of its tensors, and the
fast-weight head's memory recursion is a matrix carried across ticks, so an
off-by-one in `dM` would show up in `g_v`/`g_k`.

```
liquid head           1016/1016 partial derivatives agree (worst 4.1%)
fast-weight head       976/976   partial derivatives agree (worst 0.7%)
liquid head, weird     1110/1110  (on the round-7 structure)
fast head, weird        968/968   (ditto)
```

## The test: a 24-tick silent gap

Same corpus, same budget as round 7 (4000 steps, T=192, batch 16), chance 8%:

| head | gap | seen (147) | held out (36) | yes/no held | yes/non neg | overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linear (round 7) | 0 | 78% | 53% | 17% | 86% | 218/310 = 70% |
| linear (round 7) | 24 | 18% | 11% | 22% | 86% | 117/310 = 38% |
| liquid 32 | 0 | 24% | 22% | 31% | 75% | 122/310 = 39% |
| liquid 32 | 24 | 25% | 19% | 33% | 69% | 119/310 = 38% |
| **fast weights 8, λ 0.98** | **24** | **71%** | **31%** | **56%** | **54%** | **184/310 = 59%** |

**The fast-weight head closes most of the gap.** With 24 silent ticks between
the question and the answer it retrieves 71% of the subjects it was trained on
— against 18% for the linear readout on the same task, and 78% for the linear
readout with *no gap at all*. Two thirds of the damage the gap does is undone by
putting the memory in the weights instead of the membrane.

Its yes/no answers are also the only balanced ones in the project's history
(56% / 54%, against 22% / 86% — i.e. the others answer "no" to everything): a
head that can hold the subject can also hold a negation.

And the liquid head fails, for a reason worth naming: 38% at a gap and 39% with
no gap is the same number twice. It is not remembering *and losing* the cue; its
output barely depends on the cue in the first place. It is a 32-unit bottleneck
(16 K weights against the linear readout's 65 K) with `1/τ ≥ 1`-ish dynamics, so
it behaves as a fast, input-driven filter over local statistics. The liquid head
as built is a *smaller* model, and it lost on capacity before memory ever came
into it.

## What the memory actually does

The model above was trained with a 24-tick gap and asked with gaps it never saw:

| ticks of silence | 0 | 4 | 8 | 16 | 24 | 32 | 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| accuracy | 27% | 25% | 28% | 46% | **59%** | 50% | 48% |

A sharp peak where it was trained, and 48–50% — six times chance — still there
at twice the gap. Read together with `λ = 0.98` (34-tick half-life) that is the
signature of two separate things: the *memory* is a slow decay that survives 48
ticks, and the *read* is timed by where the answer started in training. It
remembers; it does not know when to look.

## Where this leaves the project

Round 7's conclusion was that the substrate was not where the memory should
live. Round 8 confirms it in the most direct way available: leave the spiking
network untouched, change only what sits on top, and the 24-tick gap goes from
unanswerable to 71% on seen subjects. The mechanism is a matrix of weights
written by outer products — which is, almost exactly, the short-term synaptic
plasticity that round 7 predicted would be the next thing to matter, just
implemented as a readout rather than as `H²` per-synapse state.

What is still missing is the timing: a readout that knows *when* to look would
not need the gap to match the training gap. That is a positional or
oscillator-based query, not more memory.

```console
$ ./llm snn fit data/concepts_qa.txt --steps 4000 --ctx 192 --batch 16 \
      --blank 24 --head fast --head-units 8 --head-decay 0.98 --out h.bin
$ ./llm snn qa data/concepts_test.txt --model h.bin \
      --candidates data/concepts_candidates.txt            # 59% overall
$ ./llm snn qa data/concepts_test.txt --model h.bin --blank 48 \
      --candidates data/concepts_candidates.txt            # 48% two gaps away
```

# Round 10: strange machinery, on purpose

> Numbering note: the previous section is round 8 in these pages and round 9 in
> the source (it is what `--head` lives under in `spiking.cpp`). This round is
> called round 10 everywhere in the code, so the test output quoted below says
> "round 10" while the section before it says "round 8".

The previous section closed with a plan for something more useful. This round
does the opposite, on request: **weird machinery for its own sake**. Mechanisms
that are allowed to help, to hurt, or to do nothing at all, chosen because the
biology is strange and the code is cheap. Not an ablation study, not a "does it
help" question — and the results below are reported as they came out, including
the two mechanisms that cost 23 and 48 points and the baseline that this round
could not reproduce.

## What was added

| flag | mechanism | where the weirdness lives |
| --- | --- | --- |
| `--nested` | nested clocks | layer *l* only updates every 2^l ticks |
| `--noise X` | membrane noise | a Gaussian current on every neuron, every tick |
| `--astro X` | a glial field | 32 transmitter cells per layer, written by spikes, diffused, decayed, read back as a gain |
| `--wta K` | winner-take-all | only the K most excited neurons of a column may fire |
| `--apoptosis-every N --apoptosis-frac F` | cell death | the least-driven F of neurons are killed and regrown mid-training |
| `--in-gain X` | sensory gain | the input current alone, scaled — the knob that makes a stimulus sub-threshold |

**Nested clocks.** Not every neuron on the same tick. Layer *l* is awake when
`t & (2^l − 1) == 0`: layer 0 every tick, layer 1 every second tick, layer 2 every
fourth, capped at 32. A sleeping layer does not integrate, does not reset and does
not spike — its membrane is frozen solid (`β = 1`, no reset, `s = 0`) and holds
that value until it wakes. The layers above see a hierarchy of clocks rather than
a stack of layers, and the fast layer's silence on its off-ticks *is* its output.

**Glial field.** A third element with its own physics, sitting between the neurons
and the code that trains them. Each layer carries a coarse `8 × 4 = 32`-cell grid,
each cell covering `H/32` neurons. Spikes release transmitter into a cell (`s/B`
per tick), it decays by 2% per tick, and one in-place 5-point Laplacian sweep
diffuses it to the four neighbours. Neurons *read* the field as a multiplicative
gain on their incoming current, `gain = 1 − a·tanh(conc)`, clamped at zero. It is
deliberately one-way: the glia listen and modulate, and no gradient flows back
through them.

**k-winner-take-all.** The layer has a firing budget: on every tick only the `k`
neurons with the highest pre-threshold voltage `x` in a column may fire, however
far above threshold the others were. The losers' spikes are zeroed — silenced for
that tick, not killed, since their membranes keep integrating.

**Apoptosis.** Every `N` steps the `F` fraction of neurons in each layer with the
smallest incoming weight norm (the `L2` norm of the cell's column of `w_in` plus
all of its rows of `w_rec`) are killed: incoming and recurrent weights redrawn
from `N(0, 0.5/√H)`, bias zeroed, threshold reset, then Dale's law and the
structural mask reapplied. The network has to keep working around a nervous system
that is being renovated — 2% of 128 neurons per layer every 500 steps, four cells
per event.

**Noise, and the instrument to see it with.** Membrane noise on its own is a
regulariser at best. The interesting claim about noise is stochastic resonance —
that a sub-threshold input becomes *detectable* at a particular noise amplitude —
and a claim like that needs a measuring instrument rather than a loss curve, so
`snn noise` was written for it.

## Verification: off means off

Every mechanism is a branch on a config field whose default is the previous
value, so with no flags the forward pass is the pass that was there before. That
is checked rather than asserted:

* The pre-round binary and this one, given the same command
  (`snn fit data/concepts_qa.txt --steps 300`), write **byte-identical
  checkpoints**: all 593,924 bytes of tensors, per-neuron leaks and structural
  mask agree after 300 Adam steps.
* Every gradient check that existed before this round prints exactly the numbers
  it printed before it, and they are all still in `make test`.
* A new behavioural block (`--- round 10: strange machinery ---`) asserts each
  mechanism does what it claims: a sleeping layer is silent and keeps its
  membrane (wake pattern 11/6/3 over 12 ticks), wta caps a column at `k` where the
  same net with no budget fires 8, the glial field is written, decays and changes
  the logits, noise moves the answer and a rewound stream reproduces it,
  apoptosis replaces exactly 25% of neurons without breaking the sign rule, and
  with no flags two runs are identical.

The checkpoint format went to v8, carrying seven extra floats
(`nested, noise, astro, astro_decay, astro_diffuse, wta, input_gain`). The loader
sizes the header by version, so v7 files still load and score identically:

```
nested clocks       624/624 partial derivatives agree (worst 1.14%)
noise               624/624                            (worst 2.06%)
input gain          624/624                            (worst 2.02%)
glia                579/579   (45 entries skipped)    (worst 34.94%)
wta                 614/614   (10 entries skipped)     (worst 0.45%)
all of round 10    1120/1120  (16 entries skipped)     (worst 20.36%)
```

The skipped entries are the honest part. The glial field and the winner-take-all
selection are deliberately stop-gradient, so a finite difference that changes the
field or crosses a wta cut is measuring a path that was intentionally not
differentiated. The check detects that case — the field or the mask actually
moved — and counts it separately instead of calling the derivative wrong. Every
entry that is not on a discontinuity agrees. (The printed worst-relative-error is
informational, as in every earlier round: pass/fail uses absolute-plus-relative
tolerance, `2e-3 + 5%·scale`, and the big percentages land on entries whose
gradients are near zero — round 8's own checks print 38.8% the same way.)

## Experiment 1 — the gap the project keeps failing

Same corpus and budget as the two previous rounds: 4000 steps, `T=192`, batch 16,
chance 8%. First trained *with* a 24-tick silent gap between cue and answer:

| gap 24, trained with the gap | seen (147) | held out (36) | yes/no held | yes/no non | overall | val loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 0/147 = 0% | 0/36 = 0% | 53% | 47% | 62/310 = 20% | 0.36 b/b |
| + nested clocks | 0% | 0% | 31% | 76% | 80/310 = 26% | 0.33 |
| + noise 0.3 | 0% | 0% | 42% | 68% | 77/310 = 25% | 0.45 |
| + glia 0.5 | 0% | 0% | 36% | 65% | 72/310 = 23% | 0.33 |
| + apoptosis 2%/500 | 0% | 0% | 28% | 56% | 61/310 = 20% | 0.36 |
| + all of it | 0% | 0% | 28% | 79% | 82/310 = 26% | 2.34 |

**Nothing retrieves, and the loss curve explains why.** Every model in the table
gets 0/147 on subjects it was trained on while its *answer loss on held-out pairs*
drops to 0.33–0.45 bits per byte. Those two facts are not in conflict: with the
cue 24 ticks away the network has learned the marginal distribution of answers —
which is highly predictable, 12 categories with favourites — and the loss rewards
it for that. The yes/no columns show the same thing from the other side: 53%/47%
for the plain model is a coin flip, and the mechanisms only move *which* degenerate
answer wins.

The same models asked with **no gap at evaluation time** are still at 19–28%
(`--blank 0`), so they did not learn a cue-dependent answer and lose it only when
the gap is inserted. The gap, during training, is what breaks it.

The interesting comparison is therefore at a gap of zero, where the network can do
the task:

| gap 0, trained with no gap | seen (147) | held out (36) | yes/no held | yes/no non | overall | val loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 122/147 = 83% | 19/36 = 53% | 39% | 69% | 218/310 = 70% | 0.29 b/b |
| + nested clocks | 120/147 = 82% | 11/36 = 31% | 19% | 80% | 211/310 = 68% | 0.31 |
| + glia 0.5 | 75/147 = 51% | 12/36 = 33% | **50%** | 44% | 145/310 = 47% | 0.36 |
| + apoptosis 2%/500 | **134/147 = 91%** | 18/36 = 50% | 44% | 65% | **227/310 = 73%** | **0.25** |
| + wta 32 | 0/147 = 0% | 0/36 = 0% | 42% | 59% | 69/310 = 22% | 2.15 |
| + all of it | 0% | 0% | 6% | 89% | 83/310 = 27% | 2.43 |

Three honest readings:

* **Nested clocks are nearly free.** 68% against 70%, 82% against 83% on seen
  subjects: a network in which half the neurons literally cannot fire on half the
  ticks learns this task as well as one in which every tick is a tick. It buys
  nothing, and it costs nothing — which is itself the sort of fact worth having.
* **Apoptosis is the only mechanism that helps**, and barely: 73% against 70%,
  91% against 83% seen, and the best held-out loss in the whole round (0.25
  against 0.29 bits/byte). On 310 items with 36 held-out retrievals this is not a
  result I would defend; it is a hint that killing the least-used 2% of cells every
  500 steps acts like noise on the weights.
* **Winner-take-all does not degrade the model, it destroys it.** A budget of 32
  spikes per column per tick leaves the answer loss at 2.15 bits/byte against the
  plain model's 0.29, so it never learns the task at all. The failure is in the
  optimisation, not in the reading of the answer, and the wta gradient check shows
  why: the entries it prints for the first layer's `w_in`, `w_rec`, `b` and `theta`
  are `0.000000`, because a probed cell that loses the cut is silenced on every
  tick of the probe and its gradient really is zero.

### The baseline this round could not reproduce

The plain gap-24 row above (62/310 = 20%, 0% seen) is the same command that
produced 117/310 = 38% with 18% seen in the round-7 table, and it does not come
close to it. Before blaming that on this round's code I checked the obvious way,
training the *previous* binary and this one side by side at `--blank 24`:

| | answer loss at 1200 steps | QA (310 items) |
| --- | ---: | ---: |
| pre-round-10 binary, its own checkpoint | 0.605 | 62/310 = 20%, 0% seen |
| this binary, that same v7 checkpoint | 0.605 | 62/310 = 20%, 0% seen |
| this binary, its own v8 checkpoint | 0.605 | 62/310 = 20%, 0% seen |

Identical loss, identical scores, three ways. So the difference is not something
this round introduced: I cannot reproduce round 7's 38% for `snn fit --blank 24`
from the code and the corpus that are committed now, and I could not reconstruct
the flags that produced it. Rather than quietly compare my numbers against a
number I cannot re-derive, **every comparison in this section is made against the
round-10 baseline in the tables above.** Anyone repeating round 7's gap claim
should treat it as unreproduced.

## Experiment 2 — stochastic resonance, measured

`snn noise` holds a single byte constant on every tick: a stimulus with no timing
in it at all, nothing to learn, only a level. It scales the sensory gain down
until the network is sub-threshold, then measures how well two held bytes can be
told apart from the population response of a layer, as d′ against noise
amplitude. d′ is the distance between the two mean population vectors divided by
their spread along the separating direction, averaged over all input pairs (28
pairs for eight probe bytes). Chance is d′ = 0; 1 is a weak but real separation.

At the model's own operating point there is no effect to find: d′ is 0.35 with no
noise and 0.6–0.7 at every amplitude up to 1.2, with no peak. The reason is in
`snn stats` — this network has an intrinsic up state (branching ratio σ = 1.00,
activity that does not decay when the input is cut, 129 spikes per step across the
population) — so it is already generating its own noise. You cannot buy
detection with noise in a system that is already noisy.

So take the noise out of the threshold instead (`--theta-scale 3 --in-gain 0.05`,
which raise the per-neuron thresholds in place and cut the drive):

```console
$ ./llm snn noise --model qa.bin --in-gain 0.05 --theta-scale 3 --layer 0 \
      --trials 12 --ticks 96 --sigmas 0,.1,.2,.3,.4,.5,.6,.8,1,1.5,2
   sigma  spikes/tick   silence      d'     (pairwise, mean over 28 pairs)
   0.00        0.000    100.0%     0.00
   0.10        0.000    100.0%     0.15
   0.20        0.000     99.2%     1.17
   0.30        0.001     93.4%     2.64
   0.40        0.002     76.7%     3.77
   0.50        0.005     51.9%     4.10
   0.60        0.010     29.9%     4.40
   0.80        0.023      8.1%     3.95
   1.00        0.037      2.4%     3.24
   1.50        0.073      0.0%     2.05
   2.00        0.107      0.0%     1.60
```

**Noise is the signal.** At triple the threshold the static input alone produces
*nothing* — the layer is silent for the whole trial, so d′ is exactly zero and the
input is not in the answer at any gain. Add a little noise and the two inputs
separate (d′ 1.2 at σ = 0.2, one spike per thousand neuron-ticks); add the right
amount and they are four standard deviations apart (d′ 4.40 at σ = 0.6, on 1% of
neurons firing, with 30% of ticks still silent); add more and the noise buries the
signal again (d′ 1.60 at σ = 2). The inverted U, with its maximum in the middle, in
a network whose weights were trained by backprop. The mechanism is the textbook
one: noise sometimes pushes the membrane over a threshold it could not reach
alone, and how often that happens rises monotonically with σ while the fraction of
it that is the *input's* fault does not.

At `--theta-scale 2` the peak comes earlier and lower (d′ ≈ 3.4 at σ = 0.2) — the
closer the network starts to threshold, the less noise it needs and the sooner the
noise dominates. That is the whole shape of the effect, and it is what makes the
`--in-gain`/`--theta-scale` pair part of the instrument rather than a trick: the
peak is a property of the distance to threshold, not of σ alone.

## Experiment 3 — the rhythm of the clocks

`snn stats` on the trained gap-24 models (256 driven steps, then the input cut):

| model | spikes/step | CV | dominant freq | branching σ |
| --- | ---: | ---: | ---: | ---: |
| plain | 128.8 | 0.16 | 0.062 /tick | 1.00 |
| + nested clocks | 76.3 | 0.56 | **0.492** | 1.61 |
| + noise 0.3 | 166.9 | 0.10 | 0.075 | 1.00 |
| + glia 0.5 | 82.1 | 0.38 | 0.064 | 1.03 |
| + apoptosis | 124.1 | 0.17 | 0.068 | 1.00 |
| + all of it | 43.3 | 0.27 | 0.489 | 1.16 |

The nested clocks are visible in the spectrum, which is a satisfying thing to be
able to say: the dominant frequency moves from 0.062 cycles/tick to **0.492** — a
period of two ticks, the clock itself — and the population stops being a metered
6 Hz hum and becomes irregular (CV 0.16 → 0.56), because half the neurons
literally cannot fire on half the ticks. Its branching ratio goes from 1.00 to
1.61, i.e. supercritical: activity grows after the input is cut. The glia do the
opposite of what a gain would suggest — they *halve* the firing rate (129 → 82
spikes/step) while leaving the rhythm alone, because the field is written by
spikes and so any excess activity is fed back as inhibition. Membrane noise raises
the rate (167) and *sharpens* the rhythm (CV 0.10, the most metronome-like number
in the project's history): noise on a threshold is a clock.

## What this round adds up to

The mechanisms are inert when off (byte-identical checkpoints, unchanged gradient
checks), they are differentiable where they can be and honestly stop-gradient
where they cannot, and they change the dynamics exactly as advertised: a nested
clock puts a line at half a cycle per tick in the spectrum, a glial field halves
the firing rate, apoptosis renovates 2% of two layers every 500 steps and the
network survives it, a 32-spike budget stops it learning.

None of it makes the network smarter at the thing the project cares about. At the
gap it has always failed, it still retrieves nothing (0/147 seen, and now I know
why: the loss is satisfied by the marginal). On the task it can do, the full kit
costs 43 points and one mechanism buys three. That is not a surprise — the kit was
built to be strange, not to be good — but it is worth writing down plainly,
because "weird mechanisms" is exactly the kind of claim that would otherwise get
quietly presented as progress.

The one real result is physics, not accuracy: stochastic resonance, measured, with
its inverted U and its peak at σ = 0.6, in a backprop-trained network. It needed a
sub-threshold operating point to appear, and the reason it needs one is the same
reason the network is interesting at all — it is already noisy by itself.

# Round 11b: training the gap away, and measuring what the debias buys

Round 11 showed that a better memory does not rescue the concept task, because no
training signal asks for the cue. Round 11b asks the next question: does training
*through* a variable gap make the network retrieve, and if it does not, is the
yes/no-shaped answer distribution the whole story? Everything here is at 4000 steps
on `data/concepts_qa.txt` (957 pairs, 862 train / 95 val), scored on
`data/concepts_test.txt` (310 items) with the same candidates as before.

## What was added

- `snn fit --blank-span N`: each training pair gets a gap drawn from `[blank, blank+N]`;
  validation always uses the nominal gap. Layouts are cached per (pair, gap).
- Checkpoint **v9**: `blank_span` and heads 3 (attention over the trace) and 4 (mlp on
  the trace) are stored in the header. A reload restores the head kind, its width and
  its blank span, and reproduces the logits bit for bit (`check_heads_roundtrip`).
- `snn qa --debias λ`: scores `logp(answer | cue) − λ·logp(answer | no cue)`, where the
  second term is the same answer after the question has been removed, cached per answer.
  It is a diagnostic: it asks how much of the ranking is the marginal shortcut, and it is
  not a fix (it is a weighting the network never saw in training).
- `tests/snncheck.cpp`, `check_heads()`: for the attention head, weights are a
  distribution over the past only, and a tick near the start moves the last tick's
  logits (0.204 at the last tick from a change at tick 1). The mlp control moves by
  **exactly zero** under the same probe, because it has no way to name a tick.

`make test`: SNN checks PASSED, including the head round trip and the causality check.

## Cells run

| cell | trained gap | val answer loss (4000) | its own gap: total / seen / held |
| --- | --- | ---: | --- |
| linear, seed 7 | 24 | 0.205 | 22% · 1/147 · 0/36 |
| linear, seed 99 | 24 | 0.277 | 23% · 0/147 · 0/36 |
| mlp on trace | 24 | 0.358 | 11% · 0/147 · 0/36 |
| attention over trace | 24 | 0.948 | 27% · 12/147 · 1/36 |
| attention, span 24–48 | 24 (drawn from 24–48) | **2.641 (flat)** | 29% · 0/147 · 0/36 |
| attention, control | **0** | 0.313 | 55% · 84/147 · 11/36 |

Held = the cue's subject word never appears in the training file (36 items); seen = the
question appears in the training file (147). **Seen therefore measures memorisation and
held measures generalisation across subjects.** Both are reported separately on purpose:
the round-10 headline "0/147 seen" is a memorisation failure, not a retrieval failure.

## Failure curve over the gap

Accuracy on seen questions, asked at gap 0 / 24 / 48 (no debias):

| trained at | gap 0 | gap 24 | gap 48 |
| --- | ---: | ---: | ---: |
| gap 0 (attention) | **57%** | 4% | 1% |
| gap 24 (attention) | 2% | 8% | 4% |
| gap 24 (linear s7) | 0% | 1% | 0% |
| gap 24 (linear s99) | 1% | 0% | 0% |
| gap 24 (mlp) | 0% | 0% | 0% |
| span 24–48 (attention) | 0% | 0% | 0% |

A model that has seen the answers with no gap loses 53 points the moment the gap
appears. Training with a gap in the mix recovers at most a few points, and only for the
attention head. That is the round-10 finding again, now with a head that could in
principle look back, and it still does not look back far enough.

## The span run did not converge

The span-trained attention model's validation answer loss sits at 2.7 from step 250 to
step 3250 and only reaches 2.64 at the end, where the fixed-gap attention reaches 0.95.
At this budget random gaps of 24–48 ticks are **not learnable** by this model; the
"train the gap away" hypothesis is therefore untested, not refuted. Its QA numbers
(91/310 at every gap, all the same "no") are the degenerate answer of a model that has
not learnt the task. The next step is a longer run, a higher learning rate, or a curriculum
that starts at gap 0 and widens, not more cells at this budget.

## Debias: a sweep, and why it is not a result

Debiased accuracy on the gap-24 models (λ = 0.25 / 0.5 / 0.75 / 1.0), seen and held counts:

| model | λ=.25 | λ=.5 | λ=.75 | λ=1.0 |
| --- | --- | --- | --- | --- |
| linear s7 | 27% seen · 4/36 held | 30% · 6/36 | 18% · 6/36 | 14% · 5/36 |
| linear s99 | 5% · 1/36 | 10% · 5/36 | 8% · 3/36 | 8% · 3/36 |
| mlp | 6% · 4/36 | 7% · 5/36 | 6% · 3/36 | 6% · 5/36 |
| attention | 6% · 7/36 | 6% · 5/36 | 6% · 5/36 | 6% · 5/36 |
| attention span | 0% · 0/36 | 11% · 0/36 | **46% · 8/36** | **59% · 15/36** |
| attention, gap-0 control | 10% | 6% | 5% | 7% |

Three things are true at once and they pull in different directions. (a) The debias does
not help a stable set of models: the linear seed 7 and seed 99 give 27% and 5% at the
same λ. (b) The attention-span result at λ = 1 (59% seen, 42% held, 15/36 unseen
subjects against a chance level of 8%) is large and would be interesting if it
replicated, but it is one seed of a model whose training loss never fell, and a
weighting that subtracts the answer prior can pick up surface regularities rather than
memory. (c) The gap-0 control, which *does* have the memory, does not improve under
debias at all, so debias is not finding something that was already there.

So the debias is recorded as a diagnostic and not as an accuracy claim. Replicating the
attention-span λ = 1 result across seeds, and checking it against a surface-overlap
baseline, is the specific test that would turn (b) into a finding.

## Verdict for round 11b

- Training through a gap, as implemented here (random gap in [24, 48], 4000 steps), does
  not converge. Whether it would help with more budget is open; this round does not know.
- The failure curve is unchanged: the gap-0 model is 57% on seen questions and collapses
  to 4% at gap 24, and no gap-trained model beats 8% on seen questions at gap 24 with a
  stable effect.
- The one striking number (59% seen and 42% held under λ = 1 debias, for the span model)
  is a single non-converged seed. It is the first candidate for a real effect on unseen
  subjects in this project, and it is not yet a result.
- Not done: the full 3-seed × 2-gap × 3-head grid in the plan. Six cells were run
  (two linear seeds, one mlp, one attention at gap 24, one span run, one gap-0 control)
  because each cell costs about 15 minutes at two lanes.
