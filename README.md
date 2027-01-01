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

There is also a **spiking** version — the same next-byte task on a recurrent
network of leaky integrate-and-fire neurons that communicate in binary spikes,
trained with a hand-derived surrogate gradient through BPTT:

```console
$ ./llm snn train data/shakespeare.txt --steps 10000 --hidden 128 --layers 2 --ctx 128
```

Round 4 pushes it toward something tissue-like: `--brain` adds spike-frequency
adaptation, a quarter inhibitory neurons bound by Dale's law, and two homeostatic
controllers that defend a firing rate — and `./llm snn stats` measures the
consequence (rates per population, E/I balance, rhythm, branching ratio,
avalanche exponents, energy) rather than asserting it. It costs language quality
on purpose: 4.34 bits/byte against the plain spiking model's 3.55.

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
make test       # gradient checks for both models + SNN spike/learning tests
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

For the other two models:

```console
$ ./llm snn train data/shakespeare.txt --steps 3000 --hidden 128 --layers 2 --ctx 128 --brain
$ ./llm snn stats data/shakespeare.txt --model snn.bin     # rates, rhythm, criticality, energy
$ ./llm snn prompt "" --dream --model snn.bin              # sample with the input cut
```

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

### `./llm snn <train|prompt|eval|stats|qa|encode|noise|info>`

The spiking model: a different network, the same byte-level task and the same
flags where they make sense.

| flag (`snn train`) | default | meaning |
| --- | --- | --- |
| `--steps N` | 800 | optimisation steps |
| `--batch N` | 8 | sequences per step |
| `--ctx N` | 64 | time steps (bytes) per sequence |
| `--layers N` | 2 | recurrent LIF layers |
| `--hidden N` | 128 | neurons per layer |
| `--beta X` | 0.9 | membrane leak (1 = never forgets) |
| `--theta X` | 1.0 | firing threshold |
| `--sparsity X` | 0.05 | firing-rate penalty, `0` = let it fire freely |
| `--slope X` | 1.0 | surrogate sharpness (`λ(0) = slope/4`) |
| `--input-bytes N` | 1 | bytes summed into the layer-0 current |
| `--lr X` / `--warmup N` / `--clip X` / `--patience N` | as `train` | |
| `--brain` | off | the brain preset: adaptation, 25% inhibition, Dale's law, homeostasis |
| `--lang` | off | the language preset: same tissue, loose homeostat (target 35%), mild adaptation, synaptic readout |
| `--readout-tau X` | 0 (0.6) | readout reads a leaky trace of spikes: `r_t = X·r_{t-1} + s_t` |
| `--adapt X` | 0 (1.5) | spike-frequency adaptation strength: each spike raises that neuron's threshold |
| `--adapt-rho X` | 0.9 | how fast the adaptation trace decays |
| `--inhibit X` | 0 (0.25) | fraction of neurons that are inhibitory |
| `--dale 0/1` | 0 (1) | Dale's law: project every synapse onto its neuron's sign |
| `--gain X` | 1.0 | global excitability (neuromodulation, in effect) |
| `--homeo X` | 0 (0.005) | homeostasis rate: pull the firing rate toward `--target-rate` |
| `--scaling X` | 0 (0.02) | synaptic scaling rate (the weight-side homeostat) |
| `--target-rate X` | 0.05 (0.15) | the firing rate the homeostats defend |
| `--nested` | off | nested clocks: layer *l* updates every 2^l ticks |
| `--noise X` | 0 | Gaussian current on every membrane every tick |
| `--astro X` | 0 | glial field strength (with `--astro-decay`, `--astro-diffuse`) |
| `--wta K` | 0 (off) | firing budget: K spikes per column per tick |
| `--in-gain X` | 1.0 | the sensory current alone |
| `--apoptosis-every N` | 0 (off) | kill and regrow neurons every N steps (`--apoptosis-frac`, 0.02) |
| `--head linear\|liquid\|fast` | linear | what sits on top of the spikes |
| `--out FILE` | snn.bin | where to write the checkpoint |

`./llm snn eval` prints bits/byte, perplexity, top-1/top-5 and the **firing
rate** — the fraction of neurons that spiked, which is the number that decides
whether this is really a sparse, event-driven model.

```console
$ ./llm snn train data/tiny.txt --steps 400
luax - spiking neural network trainer (LIF, surrogate gradients)
  corpus     data/tiny.txt  (1.7 KB, 1740 tokens)
  network    2 recurrent LIF layers x 128 neurons, beta 0.90, theta 1.00, ctx 64
  sparsity   firing-rate penalty 0.050
  params     147968 (578 KB fp32)
  step  200/400 | loss 2.019 | ppl    7.5 | lr 1.31e-03 | spikes 51.3% | val 2.399 (3.46 bits/byte)
  step  400/400 | loss 1.888 | ppl    6.6 | lr 2.00e-04 | spikes 51.5% | val 2.349 (3.39 bits/byte)
```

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
| `src/spiking.hpp` | `SpikingConfig`, `SpLayer`, and the `SpikingLM` class (LIF dynamics, surrogate) |
| `src/model.cpp` | forward pass, hand-derived backward pass, sampling, checkpoint I/O |
| `src/spiking.cpp` | LIF forward, BPTT through the reset/leak/recurrence, spiking sampler |
| `src/tokenizer.hpp` | byte-level encode/decode |
| `src/main.cpp` | CLI: `train`, `prompt`, `eval`, `info`, and the `snn` subcommands |
| `tests/gradcheck.cpp` | finite-difference gradient check + checkpoint round trip |
| `tests/snncheck.cpp` | spiking gradient check (soft spikes), spike sanity, learning test |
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

## The spiking version

The transformer above computes with floats and attention. `src/spiking.*` answers
a different question: can the same task be learned by **leaky integrate-and-fire
neurons** that communicate only in binary spikes, one time step per byte?

```
I_t = W_in·x_t + W_rec·s_{t-1} + b        incoming current (all spikes, 0 or 1)
v_t = beta·v_{t-1} + I_t - theta·s_{t-1}  leak + subtractive reset
s_t = Theta(v_t - theta)                  the only thing that leaves the layer
y_t = W_out·[s_t^0 ; s_t^1] + b_out       linear readout on spikes
```

* 2 layers x 128 neurons = **147,968 parameters**; `beta = 0.9`, `theta = 1.0`.
* Layer 0 reads the one-hot byte, layer 1 reads layer 0's spikes; the readout
  reads every layer's spikes (a skip path, without it the top layer has to
  compress the entire past into one binary code and training got worse).
* `Theta` is a step: its derivative is zero almost everywhere, so the backward
  pass substitutes the surrogate `lambda(x) = 0.5/(1+|x|)^2`. The gradient check
  therefore grades a `soft` mode where `Theta` is replaced by the smooth
  `sigma(x)` whose derivative *is* that surrogate — see `tests/snncheck.cpp`.
* A firing-rate penalty (`--sparsity`) keeps the code sparse. Untuned, a
  cross-entropy-trained LIF network drifts to 75% of neurons firing every step.

It writes the shape of Shakespeare without the words — speaker tags, capitals,
punctuation, and the occasional real word:

```console
$ ./llm snn prompt "QUEEN MARGARET:" --model model_snn.bin --len 200 --temp 0.8
QUEEN MARGARET:
PRKhof, wer the m cice hes igr hak.

KIISCorofff m hather aren er s n fthes here hin gerarexfforis w othathang m
```

Measured on the same Shakespeare split as round 2 (details in `EVALUATION.md`):

| | transformer | spiking |
| --- | ---: | ---: |
| parameters | 875,264 | 147,968 |
| held-out bits/byte (20 KB slice, stride 64) | **2.418** | 3.555 |
| bits/byte on its own training text | 2.438 | 3.659 |
| top-1 next byte | 47.9% | 29.7% |
| neurons firing per step | — | **14.3%** |
| training throughput (2 cores, end to end) | 2.8k tok/s | 19.4k tok/s |

3.55 bits/byte beats a unigram (3.60) and loses to a bigram (2.95): on this task,
at this scale, the spiking substrate buys a sparse event-driven state and a much
cheaper per-token forward pass, and pays about **one bit per byte** for it. The
validation curve stops improving after ~3,500 steps, and 83% of the top layer's
neurons never fire at all — it is not undertrained, it is out of road. Same
honesty applies to both models: measure, then say so.

### Brain mode — language later

Round 4 asks a different question: not "how low can bits/byte go", but "does it
behave like a piece of tissue". `--brain` turns the network into this:

```
A_t = rho*A_{t-1} + s_t                         adaptation trace (per neuron)
v_t = beta*v_t + gain*(W_in x_t + W_rec s_{t-1} + b) - theta*s_{t-1} - alpha*A_{t-1}
s_t = Theta(v_t - theta_t)                      threshold rises with recent firing
W_rec, W_out  projected so that                      Dale's law, after each step
   row_h >= 0 if neuron h is excitatory, <= 0 if inhibitory
theta_t, W    nudged every step by a homeostat toward a target firing rate
```

* **Heterogeneity**: 25% of neurons are inhibitory and obey Dale's law (one
  transmitter sign per neuron, checked and re-projected every step).
* **Adaptation**: a spike raises that neuron's own threshold for ~10 steps
  (`alpha 1.5`, `rho 0.9`), so sustained input produces a burst then a trickle.
* **Homeostasis**: a threshold-side and a weight-side controller both pull the
  population rate toward `--target-rate`. They are slower than backprop on
  purpose; on the toy corpus they cost 1.2-1.7 bits/byte, which is the tradeoff
  this round is about.
* **Statistics**: `./llm snn stats` cuts the sensory input after 256 steps and
  reports what the network does on its own — rates per population, the power
  spectrum of the population rate, the branching ratio, avalanche exponents,
  and an energy estimate.

```console
$ ./llm snn stats data/shakespeare.txt --model model_brain.bin --ctx 256
firing
  layer 0         37.0% of neurons spike   E  37.6%   I  35.2%   silent  0/128
  layer 1         29.1% of neurons spike   E  28.7%   I  30.2%   silent  0/128
  population 84.6 spikes per step, CV 0.22 (0 = metronome, 1 = Poisson)
rhythm
  dominant frequency 0.0586 cycles/step  (= 5.9 Hz if a step is 10 ms)
criticality (input cut after 256 steps)
  branching ratio sigma         1.02 +/- 0.00  (1 = critical, <1 dies, >1 grows)
  decay time constant           none: activity persists, the network has an
                                intrinsic up state (spontaneous activity)
```

It is a working piece of tissue in one specific sense: with the input cut it
**keeps firing on its own** — an intrinsic up state that the text modulates
rather than drives. Sweeping the gain (same synapses) takes the population rate
from 1.5% to 94% without ever silencing it, σ staying at or above 1: this
network lives in the "up" state and cannot be put down, so the classical
avalanche protocol (which needs silence between avalanches) does not apply to it.
That is a result, not a success: it says the homeostat is holding the rate in a
band, not that the network sits at a critical point.

Because it now has to be a brain *and* a language model on the same synapses,
the language gets worse — the point of the round:

| | transformer | spiking (round 3) | **brain mode** | unigram |
| --- | ---: | ---: | ---: | ---: |
| held-out bits/byte (20 KB slice) | **2.418** | 3.555 | 4.335 | 3.60 |
| top-1 next byte | 47.9% | 29.7% | 21.4% | — |
| neurons firing per step | — | 14.3% | 31.0% | — |
| 4-gram overlap with the corpus | 97.5% | 59.4% | 32.1% | — |

Ablated one mechanism at a time, two thirds of that cost is the homeostat — the
one thing whose job is to keep the rate down. Remove it and the same network
recovers 3.57 bits/byte, at 72% of neurons firing instead of 34%: round 3's
sparse code and this dense one carry the same information, and differ by 5x in
spikes. Dale's law and adaptation cost ~0.17 bits each, and turning Dale's law
off brings back round 3's dead units (45 of 128 silent in the top layer).

And with its sensory input cut entirely, it still talks to itself
(`./llm snn prompt "" --dream --model model_brain.bin`):

```
nNslLmrvsdsdo ls dmALpsta aSdvrTolbLe mE .f  igpp aOoitdee saanmwaa oy
wIr O e uTaoforcdSithdmlnAuemia
```

Less English than the driven model and more structure than noise — which is
roughly what you would expect from a network that is running its own dynamics
instead of tracking the text.

**What is still not a brain**, stated plainly, because it is the difference
between a demonstration and a claim: learning is still backprop-through-time
with a surrogate derivative, not local plasticity (no STDP, no three-factor
rule); there is one time step per byte, so "5.9 Hz" is a convention, not a
measured rhythm; neurons are single-compartment, with no dendrites, no
neuromodulators, no distinct cell types beyond E/I; and the readout is a dense
linear layer, the least biological part of the whole thing. What round 4 does
have is the *dynamics*: adaptation, E/I balance, Dale's law, homeostatic
regulation, and spontaneous activity — measured, not asserted.

Full numbers, ablations and the gain sweep: `EVALUATION.md`, round 4.

### Language back in front — and asking it what it knows

Round 5 reverses the priority again: `--lang` keeps the tissue (Dale's law, 25%
inhibitory, mild adaptation) but loosens the homeostat and lets the readout read
a leaky synaptic trace instead of the instantaneous spike vector. The language
comes back from 4.335 to **3.660 bits/byte**, a tenth of a bit behind round 3's
biology-free model:

| | transformer | round 3 SNN | round 4 `--brain` | round 5 `--lang` |
| --- | ---: | ---: | ---: | ---: |
| held-out bits/byte (20 KB slice) | **2.418** | 3.555 | 4.335 | 3.660 |
| top-1 next byte | 47.9% | 29.7% | 21.4% | 25.9% |
| neurons firing per step | — | 14.3% | 31.0% | 30.2% |

The synaptic filter is accuracy-neutral (3.6599 vs 3.6586 for the same run with
`--readout-tau 0`) but holds 30% firing instead of 40% for those bits, and
doubling the neurons to 192 made it worse — capacity is not the constraint.

Then the question that decides whether any of this is "understanding": a
generated corpus of 56 subjects in 6 categories (`tools/make_concepts.py`), with
one subject in five never asked anything during training. `snn qa` marks answers
by log-probability, not by sampling, because greedy decoding collapses:

```console
$ ./llm snn qa data/concepts_test.txt --model concepts.bin
  retrieve_seen        0/45       0%      <- questions it read in training
  retrieve_heldout     0/11       0%      <- subjects only read about
$ ./llm qa data/concepts_test.txt --model concepts_tf.bin
  retrieve_seen       34/45      76%      <- the transformer memorises them
  retrieve_heldout     2/11      18%      <- ...and is at chance on these
```

So: **the transformer recalls question-answer pairs (76%) but does not bind
facts to categories (18% = chance); the spiking network cannot do either, even
with a one-word cue and even without the brain mechanics.** The concept signal
does exist in the spiking code — within-category similarity +0.171 against
−0.043 between — but a nearest-centroid readout gets 32% against 27% chance, so
it is present and unusable. Numbers, corpora and the two probes:
`EVALUATION.md`, round 5.

What it *can* speak is templated English, if you use the transformer
(`./llm prompt "a cat is an animal." --model concepts_tf.bin --temp 0.6`):

```
a cat is an animal.
a pig is a kind of fruit.            <- wrong, and it says so confidently
is green an animal? yes.             <- wrong
a nose is a body part? yes.
what kind of thing is a boat? a vehicle.
```

The same prompt on the spiking model produces
`a cat is a is ma kis a it? a alod a y at a at?` — which is the whole round in
one line.

## Getting it off the coin flip

0/45 was a diagnosis, not a law. Three things were wrong, and only one was the
network:

1. the corpus was too small to induce any rule (56 subjects, 45 ever asked);
2. the objective was raw text continuation, so most of the gradient went on
   predicting the *question*, which is irreducible noise;
3. facts reached it through one kind of cue only, so a subject that was never
   asked was simply unknown.

`./llm snn fit` trains on `cue<TAB>answer` pairs with a loss mask covering only
the answer bytes, and the corpus generator now provides statements as cues too
(`"a cow is" → "an animal."`), 183 subjects in 12 categories:

| training | questions it saw | subjects it only read about | yes / no |
| --- | ---: | ---: | ---: |
| chance | 8% | 8% | 50% |
| raw text, same corpus, same tokens | 0/147 | 0/36 | 75% / 46% |
| **`snn fit`, 9.2 M tokens** | **98%** | **61%** | 53% / 78% |
| transformer, raw text, same corpus | 62% | 19% | 8% / 90% |

Two runs, same corpus, same model, same compute — the only difference is what
the loss is computed on, and it is the difference between 0% and 98% on the
questions, 0% and 61% (7.6x chance) on the ones it was never asked. The spiking
network now beats the transformer on this task, and the transformer is doing
the training that fails for the SNN.

That is retrieval with generalisation across cue types — bind 183 words to 12
categories from statements, then answer in a template it was taught. Not
inference, and one in three held-out words still comes out as the wrong
category outright. Details, misses and the yes/no weakness:
`EVALUATION.md`, round 6.

```console
$ python3 tools/make_concepts.py --big
$ ./llm snn fit data/concepts_qa.txt --out qa.bin
$ ./llm snn qa data/concepts_test.txt --model qa.bin \
      --candidates data/concepts_candidates.txt --show
```

Because `snn fit` takes any `cue⇥answer` file, the same code also learns
arithmetic — and the two ways of splitting the data say exactly what kind of
knowledge it is:

```console
$ ./llm snn prompt "what is 1+1? " --model arith.bin --temp 0
what is 1+1? 2.
```

| training split | sums in training | sums never seen |
| --- | ---: | ---: |
| all 55 sums below ten (test = the carries) | 100% | **0/45** |
| random 80% of all 100 pairs | — | **40%** (chance 5%) |

Show it the whole domain sparsely and it fills the gaps in, with misses that are
off by one or two. Cut off a region and it has nothing to interpolate from. It
interpolates; it does not extrapolate. `tools/make_arith.py` builds both splits.

## Weirder structure, and the gap it does not close

The wiring was the last boring thing about it: a dense random `W_rec`, one leak
constant for 128 neurons, one clock tick per byte. Six mechanisms replace that,
all off by default — `--delay 4` (conduction delays, `W_rec` as a stack of taps),
`--hetero 0.3` (log-normal leak and threshold per neuron), `--connect 0.2
--clusters 8` (structural sparsity, clustered), `--adapt-slow 0.4` (a second,
slow adaptation trace), `--topdown` (a descending fibre that turns the stack into
a loop — the backward pass had to be reordered time-outside/layer-inside for its
gradient to be exact), and `--substeps 4` (four ticks per byte, so the network's
clock stops being the corpus's clock).

The test was fixed in advance: show a word, cut the input for 24 ticks, ask for
its category. Chance is 8%. Each cell is 4000 steps.

| | no gap | 24-tick silent gap |
| --- | ---: | ---: |
| plain (round 6) | 70% | **38%** |
| + the five anatomical mechanisms | 67% | 31% |
| + sub-steps only (3 ticks/byte) | 42% | 23% |
| + both | 39% | 27% |

The gap breaks the plain network, as predicted (70% → 38%, and 78% → 18% on
subjects it was actually trained on). Two things the table settles: the anatomy
is **free** — delays, heterogeneity, clustered sparsity, two timescales and a
descending loop cost 3 points overall and *raise* seen-subject accuracy to 86%,
the best in the table — while the clock is not (three ticks per byte costs 28
points, because only a third of the ticks carry a loss and the cue now spans
three times the distance). And nothing bridges the gap: feedback and delays make
the wiring travel, they do not make the memory last.

On Shakespeare the structure is free (3.93 vs 3.92 bits/byte) and costs 40% wall
clock, and it changes what the activity looks like — twice the population rhythm,
one fifth the recruitment at the same gain — while `snn stats` says the state is
now shorter-lived in bytes, not longer.

```console
$ ./llm snn fit data/concepts_qa.txt --steps 4000 --ctx 192 --blank 24 \
      --delay 4 --hetero 0.3 --connect 0.3 --clusters 8 --adapt-slow 0.4 \
      --adapt-rho-slow 0.98 --topdown --substeps 3 --out weird.bin
$ ./llm snn qa data/concepts_test.txt --model weird.bin \
      --candidates data/concepts_candidates.txt
```

`EVALUATION.md`, round 7: the derivations, the 4 000 derivatives that check them,
the sub-step scoring bug the experiment found, and why the next mechanism to try
is short-term plasticity rather than more anatomy.

## Two models on top of it

Round 7 ended with a claim: the memory should live in the synapses, not in the
membrane. Round 8 tests it by leaving the spiking network alone and replacing
only what sits on top of the spikes.

| `--head` | state lives in | what it is |
| --- | --- | --- |
| `linear` | nothing | the round-3..7 readout `W_out·r_t` |
| `liquid` | a vector of leaky units | a liquid time-constant net — `τ` computed from the input |
| `fast` | a matrix of weights | decaying Hebbian key-value memory, `M ← λM + v⊗k`, read as `M·q` |

Both are trained end-to-end through the spikes, and both are gradient-checked
against finite differences (`1016/1016`, `976/976`).

| head | no gap | 24-tick silent gap |
| --- | ---: | ---: |
| linear | 70% | 38% (18% on subjects it was trained on) |
| liquid 32 units | 39% | 38% |
| **fast weights, λ 0.98** | — | **59% (71% on trained subjects)** |

**The gap closes.** A 24-tick silence takes the linear readout from 78% to 18%
on subjects it was trained on; the fast-weight head answers 71% of them through
the same silence, and it is the first model in the project whose yes/no answers
are balanced (56% / 54%) instead of "no" to everything.

The liquid head does not, and the two numbers say why: 38% with a gap and 39%
without it are the same number, so its output barely depends on the cue at all.
32 units against the readout's 65 K weights makes it a smaller model, and it
lost on capacity before memory ever came into it.

Asked with gaps it never trained on, the fast-weight model peaks where it was
taught (59% at 24) and still answers 48% at 48 ticks — the memory decays slowly
with λ, but the *read* is timed by training. It remembers; it does not know when
to look.

```console
$ ./llm snn fit data/concepts_qa.txt --steps 4000 --ctx 192 --blank 24 \
      --head fast --head-units 8 --head-decay 0.98 --out h.bin
$ ./llm snn qa data/concepts_test.txt --model h.bin \
      --candidates data/concepts_candidates.txt
```

## Strange machinery, on purpose

Everything above was added to make the network better at something. This round is
not that: six mechanisms were added because they are strange, they are cheap, and
the dynamics are fun to watch. They are allowed to help, to hurt, or to do
nothing.

| flag | mechanism |
| --- | --- |
| `--nested` | nested clocks: layer *l* updates only every 2^l ticks, and its silence between ticks is its output |
| `--noise X` | a Gaussian current on every membrane, every tick |
| `--astro X` | a glial field — 32 cells per layer, written by spikes, diffused, decayed, read back as a gain on the incoming current |
| `--wta K` | only the K most excited neurons of a column may fire on a tick |
| `--apoptosis-every N --apoptosis-frac F` | kill the least-driven F of neurons every N steps and regrow them |
| `--in-gain X` | the sensory current alone, scaled — the knob that makes a stimulus sub-threshold |

All of it is off by default, and "off" is not approximate: with no flags the
previous binary and this one write byte-identical checkpoints after 300 Adam
steps, and the two stop-gradient mechanisms (the glial field, the winner-take-all
cut) have their discontinuities counted and reported separately by the gradient
check rather than waved through — `1120/1120 agree, 16 entries skipped`.

On the concept task the kit changes nothing that matters. Trained with a 24-tick
silent gap it retrieves nothing, from any model in the family: 0/147 on subjects
it was trained on, for every one of them (chance 8%), because at that gap the loss
is satisfied by the *marginal* distribution of answers. At a gap of zero, where
the plain network scores 70%, nested clocks cost 2 points, apoptosis gains 3, a
glial field costs 23, and a firing budget of 32 spikes per column per tick stops
learning altogether (70% → 22%, answer loss 0.29 → 2.15 bits/byte). What the
mechanisms do change is visible in the physics: a nested clock moves the dominant
frequency of the population from 0.062 to 0.492 cycles per tick — the clock itself
— and takes the branching ratio from 1.00 to 1.61.

The mechanism with a real result attached is the noise, and it needed its own
instrument. `snn noise` holds a single byte constant on every tick (a stimulus with
no timing in it, nothing to learn, only a level), turns the sensory gain and the
thresholds up until the network is sub-threshold, and measures how well two held
bytes can be told apart from the population response, as d′ against noise
amplitude:

```console
$ ./llm snn noise --model qa.bin --in-gain 0.05 --theta-scale 3 --layer 0 \
      --trials 12 --ticks 96 --sigmas 0,.1,.2,.3,.4,.5,.6,.8,1,1.5,2
   sigma  spikes/tick   silence      d'     (pairwise, mean over 28 pairs)
   0.00        0.000    100.0%     0.00
   0.20        0.000     99.2%     1.17
   0.40        0.002     76.7%     3.77
   0.60        0.010     29.9%     4.40
   0.80        0.023      8.1%     3.95
   1.00        0.037      2.4%     3.24
   2.00        0.107      0.0%     1.60
```

**Noise is the signal.** At triple the threshold the static input alone produces
nothing — the layer is silent for a whole trial, so d′ is exactly zero and the
input is not in the answer at any gain. Add a little noise and the two inputs
separate (d′ 1.2 for one spike per thousand neuron-ticks); add the right amount and
they are four standard deviations apart (d′ 4.4, on 1% of neurons firing); add more
and the noise buries the signal again (d′ 1.6 at σ = 2). Stochastic resonance, with
its inverted U, in a network whose weights were trained by backprop.

It only appears below threshold. At the model's own operating point the same sweep
is flat (d′ 0.35 with no noise, no peak anywhere), because `snn stats` says this
network already has an intrinsic up state — branching ratio 1.00, activity that
does not decay when the input is cut. You cannot buy detection with noise in a
system that is already noisy; you can only do it once you have taken the noise out
of the threshold.

```console
$ ./llm snn fit data/concepts_qa.txt --steps 4000 --ctx 192 --batch 16 \
      --nested --noise 0.2 --astro 0.4 --wta 32 --out strange.bin
$ ./llm snn fit data/concepts_qa.txt --steps 4000 --apoptosis-every 500 \
      --apoptosis-frac 0.02 --out dying.bin
```

`EVALUATION.md`, round 10: the mechanisms, the byte-for-byte "off means off"
check, the gap table, and the baseline from round 7 that this round could not
reproduce.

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
* The spiking model is a demonstration, not a better model: it is ~1 bit/byte
  behind the transformer on the same data, and two thirds of its top layer is
  dead neurons that never fire.

## License

Public domain / CC0 — do whatever you like with it.

## Round 11b: training through the gap, and a debias diagnostic

Training with a random silent gap (`snn fit --blank-span N`) does not converge in 4000
steps for the attention head (answer loss flat at 2.7); the gap-0 model is 57% on seen
questions and 4% at gap 24. `snn qa --debias λ` subtracts the cue-free score of each
answer; it helps one linear seed and hurts another, so it is a diagnostic, not a fix.
The attention-span model at λ = 1 reaches 59% on seen and 42% on unseen subjects, from a
single non-converged seed: a candidate to replicate, not a result. Checkpoint v9 stores
the head kind and the blank span, and `check_heads()` in `tests/snncheck.cpp` verifies
that attention is causal and addressable while the mlp control is not. See EVALUATION.md,
Round 11b.
