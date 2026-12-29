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
