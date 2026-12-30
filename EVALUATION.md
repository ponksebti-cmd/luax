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
