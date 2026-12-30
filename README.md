# luax

A small GPT-style language model written **from scratch in C++** — no PyTorch, no
TensorFlow, no BLAS, no dependencies at all. One binary, two commands:

```console
$ ./llm train data/tiny.txt
$ ./llm prompt "hello"
```

Forward pass, backward pass, Adam, sampling and the checkpoint format are all
hand written. The only thing it takes from the standard library is `std::vector`
and `<cmath>`.

```console
$ ./llm prompt "the cat" --len 120 --temp 0
the cat sat on the mat.
the cat sat on the mat.
the dog sat on the log.
the dog slept by the fire.
the bird sat on the wire.
...
```

## Build

```console
make            # builds ./llm  (g++, C++17, -O3)
make test       # numeric gradient check of the backward pass
make OPENMP=0   # if your compiler has no OpenMP
```

Anything with a C++17 compiler works; `g++`/`clang++` are both fine:

```console
clang++ -O3 -std=c++17 -Isrc src/*.cpp -o llm
```

## Quick start

```console
$ make
$ ./llm train data/tiny.txt          # ~70 s on 2 CPU cores, default settings
  corpus     data/tiny.txt  (1.7 KB, 1740 tokens)
  model      2 layers, 4 heads, 64 dims, ctx 64, vocab 256
  params     136960 (535 KB fp32)
  training   1200 steps, batch 12, lr 3.0e-03, weight decay 0.010
  device     CPU, 2 thread(s)

  step    1/1200 | loss 5.549 | ppl  257.0 | lr 5.00e-05 | 11870 tok/s
  step  101/1200 | loss 1.778 | ppl    5.9 | lr 2.99e-03 | 13049 tok/s
  ...
  step 1200/1200 | loss 0.085 | ppl    1.1 | lr 3.00e-04 | 12307 tok/s

  done in 71.6s (921600 tokens seen, 0.12 bits/byte)
  saved model.bin (535 KB)

$ ./llm prompt "hello" --len 200
hello again.

the cat sat on the mat.
the cat sat on the mat.
the dog sat on the log.
...
```

Curious how good that actually is? `EVALUATION.md` has the measurements: it
memorises its corpus to 0.015 bits/byte, beats an 8-gram model on held-out text
(1.74 vs 2.99), and pays 11–15 bits/byte — worse than a random byte — on text it
has never seen.

## Commands

### `./llm train <file.txt>`

Trains on a plain text file (any bytes: the tokeniser is byte-level, so there is
nothing to fit and no character can be "unknown"). Prints the loss, perplexity,
learning rate and throughput as it goes, saves a checkpoint at the end, and
prints a sample so you can see what it learned.

| flag | default | meaning |
| --- | --- | --- |
| `--steps N` | 1200 | optimisation steps |
| `--batch N` | 12 | sequences per step |
| `--ctx N` | 64 | context length in tokens |
| `--layers N` | 2 | transformer blocks |
| `--heads N` | 4 | attention heads |
| `--dmodel N` | 64 | embedding width |
| `--lr X` | 3e-3 | peak learning rate |
| `--warmup N` | 60 | linear warmup steps |
| `--weight-decay X` | 0.01 | AdamW decoupled decay |
| `--dropout X` | 0.10 | residual-branch dropout at train time |
| `--clip X` | 1.0 | global gradient-norm clipping (`0` = off) |
| `--patience N` | 0 (off) | early stop after N evaluations without improvement |
| `--out FILE` | model.bin | where to write the checkpoint |
| `--seed N` | 1337 | RNG seed |
| `--log-every N` | 10 | log every N steps |
| `--eval-every N` | 100 | validation loss on the held-out 10% of the corpus (`0` = off) |
| `--no-sample` | | skip the sample printed after training |

### `./llm prompt [text]`

Loads `model.bin` (or `--model FILE`), feeds the prompt, and samples a
continuation.

| flag | default | meaning |
| --- | --- | --- |
| `--model FILE` | model.bin | checkpoint to load |
| `--len N` | 240 | tokens to generate |
| `--temp X` | 0.85 | temperature, `0` = greedy/argmax |
| `--topk N` | 40 | keep the k most likely tokens (`0` = all) |
| `--seed N` | 7 | sampling seed |

### `./llm eval <file.txt>`

Scores the model on any text: mean cross-entropy, **bits per byte**,
perplexity, and top-1 / top-5 next-byte accuracy. This is how you tell a good
model from a parrot — point it at text outside the corpus and watch the loss
exceed 8.0 bits/byte, i.e. worse than guessing.

| flag | default | meaning |
| --- | --- | --- |
| `--model FILE` | model.bin | checkpoint to load |
| `--stride N` | up to 2000 positions | evaluate every Nth position (`1` = every position) |
| `--skip N` | 0 | start at byte N |
| `--limit N` | end of file | stop at byte N |

```console
$ ./llm eval data/tiny.txt --skip 1566
file        data/tiny.txt
range       bytes 1566..1740
bytes       174
predicted   173 tokens, context 64 (stride 1)
loss        1.2064 nats
bits/byte   1.7404
perplexity  3.34
top-1       82.1%  (142/173)
```

### `./llm info`

Prints the architecture and training metadata stored inside a checkpoint.

## What is inside

```
tokens ──► wte[token] + wpe[pos]
              │
              ├─► LayerNorm ─► causal multi-head self-attention ─► + residual
              │
              ├─► LayerNorm ─► Linear(4C) ─► GELU ─► Linear(C) ──► + residual
              │        (repeated n_layer times)
              ▼
          LayerNorm ─► lm_head ─► logits over the vocabulary
```

* Byte-level tokeniser: 256 symbols, lossless, nothing to train.
* Learned token and position embeddings, pre-norm residual blocks (GPT-2 style).
* Multi-head causal self-attention with a triangular mask and 1/√d scaling.
* GELU (tanh approximation) MLP at 4x width.
* Tied-free output head, mean cross-entropy loss, Adam optimiser with linear
  warmup + cosine decay, decoupled weight decay.

| file | contents |
| --- | --- |
| `src/tensor.hpp` | `Param` struct, matmul kernels (`matmul`, `matmul_dA`, `matmul_dB`), LayerNorm, GELU, Adam |
| `src/model.hpp` | `Config`, the transformer weights, and the `GPT` class |
| `src/model.cpp` | forward pass, hand-derived backward pass, sampling, checkpoint I/O |
| `src/tokenizer.hpp` | byte-level encode/decode |
| `src/main.cpp` | CLI: `train`, `prompt`, `info`, `help` |
| `tests/gradcheck.cpp` | finite-difference gradient check + checkpoint round trip |
| `data/tiny.txt` | the small demo corpus |
| `tools/report.py` | n-gram baselines + memorisation and behaviour probes (no dependencies) |
| `EVALUATION.md` | measured report card: what the model can and cannot do |

## The backward pass

Every gradient is derived by hand and accumulated into `Param::g`; there is no
autodiff framework anywhere. The pieces:

* **Cross entropy**: `dlogits = softmax(logits) - onehot(target)`, divided by the
  number of predicted tokens.
* **Linear**: `dW = xᵀ·dy`, `db = Σ dy`, `dx = dy·Wᵀ`.
* **LayerNorm**: `dx = rstd·(dx̂ - mean(dx̂) - x̂·mean(dx̂·x̂))` where
  `dx̂ = dy·g` — computed in two passes without materialising `dx̂`.
* **GELU**: analytic derivative of the tanh approximation.
* **Attention**: `dprobs = dout·vᵀ`, softmax backward
  `dscores = p·(dprobs - Σ p·dprobs)`, then `dq = dscores·k/√d` and
  `dk = dscoresᵀ·q/√d`, `dv = pᵀ·dout`. Heads are scattered back into the
  interleaved `[B,T,C]` layout.
* **Residuals**: gradient flows through the identity path and adds to the branch.
* **Embeddings**: the gradient of the first hidden state is scattered into the
  rows of `wte` and `wpe`.

`make test` verifies all of it: it perturbs ~224 randomly chosen weights of a
tiny 2-layer model by ±ε, compares the finite differences against the analytic
gradients, and checks a checkpoint round trip:

```console
$ make test
loss = 3.4998 (ln vocab = 3.4657)

param        checks       analytic        numeric  worst rel
wte               7  +5.353108e-02  +5.351290e-02  1.90e-03
...
wq                6  -4.810713e-05  -4.782927e-05  6.78e-03
...
lmhead            7  +5.342324e-02  +5.342323e-02  1.21e-06

checked 224 partials, 0 failures (worst rel.err 1.47e-01 on bq)
checkpoint round trip: ok
gradient check PASSED
```

`python3 tools/report.py` re-runs the evaluation above against n-gram baselines
and prints a transcript of the model's behaviour.

## Making it actually smarter

`data/tiny.txt` is a 1.7 KB toy; the model memorises it and knows nothing. For a
real (if still small) language model:

```console
$ ./tools/get_data.sh                 # tiny-Shakespeare, 1.1 MB
$ ./llm train data/shakespeare.txt --steps 1300 --layers 4 --dmodel 128 \
      --heads 4 --ctx 128 --batch 12 --dropout 0.1 --out model.bin
$ ./llm prompt "QUEEN MARGARET:" --len 200 --temp 0.9
```

1,300 steps is ~2 M tokens and about 14 minutes on two cores, for 875k
parameters; `--resume model.bin` continues from a checkpoint, and two cosine
cycles (~4.5 M tokens, ~29 minutes) bring the held-out loss to **2.52
bits/byte**, 47.9% top-1 next-byte accuracy — it writes speaker tags, blank
verse and punctuation it was never told about:

```
DUKE VINCENTIO:
With her, be will her tell as your parsence.

LUCIO:
What, you there eyes you so mast hather
That your a compaint ston
```

Only 5% of its 12-byte sequences exist in the training corpus (longest copied
span: 21 bytes), so it composes rather than recites — unlike the 1.7 KB toy
model, which reproduced whole lines. It still invents ~14% of its words and it
is 4.7% behind an 8-gram model (2.40 bits/byte), which is the honest state of a
875k-parameter model trained on 4.5 M tokens in half an hour on a laptop CPU.
Details, baselines and sample transcripts: `EVALUATION.md`.

## Making it bigger

The defaults are tuned so `train` finishes in about a minute on a laptop and the
loss visibly drops on a ~2 KB corpus. For a real (if still small) model:

```console
$ ./llm train data/tiny.txt --steps 4000 --layers 4 --dmodel 96 --heads 6 --ctx 96 --out big.bin
```

Rough throughput on 2 CPU cores (OpenMP on): ~13k tokens/s at 137k parameters,
~4k tokens/s at 506k parameters. The kernels are plain triple loops, so scaling
to millions of parameters on CPU is not going to be fast — that is the honest
limit of a dependency-free implementation.

## Limitations (on purpose)

* Byte-level tokenisation only — no BPE, so long-range structure costs context.
* CPU only, single precision, no KV cache during sampling (each new token
  re-runs the whole context; fine at `ctx ≤ 256`).
* Dropout is the only regulariser — no weight tying, no mixed precision, no
  fused attention kernel.
* Trained on a tiny corpus it memorises it — that is expected; use
  `--eval-every` to watch the held-out loss, and give it more text to get more
  than a fancy echo.

## License

Public domain / CC0 — do whatever you like with it.
