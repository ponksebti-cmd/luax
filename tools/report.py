#!/usr/bin/env python3
"""Score luax against simple baselines and probe its behaviour.

    python3 tools/report.py [--model model.bin] [--data data/tiny.txt]

Part 1  quantitative: bits/byte on the training split, on the held-out tail,
        and on out-of-domain text, next to order-0..4 n-gram baselines.
Part 2  memorisation: does it reproduce the corpus verbatim from a prefix?
Part 3  behaviour: counting, arithmetic, instructions, other languages,
        temperature sweep.

No third-party packages; drives the ./llm binary through its CLI.
"""

import argparse
import math
import os
import subprocess
import sys
from collections import defaultdict

LLM = "./llm"


def run(args):
    p = subprocess.run([LLM] + args, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode("utf-8", "replace"))
        raise SystemExit(f"command failed: {LLM} {' '.join(args)}")
    # At high temperature the model can emit any byte, so never assume UTF-8.
    return p.stdout.decode("utf-8", "backslashreplace")


# ---------------------------------------------------------------------------
# n-gram baselines
# ---------------------------------------------------------------------------
def build_tables(train, order):
    """Counts for contexts of length 0..order."""
    tables = []
    for k in range(order + 1):
        c = defaultdict(lambda: defaultdict(int))
        if k == 0:
            for ch in train:
                c[()][ch] += 1
        else:
            for i in range(len(train) - k):
                c[bytes(train[i:i + k])][train[i + k]] += 1
        tables.append(c)
    return tables


def ngram_prob(tables, k, hist, w, V=256, lam=1.0):
    """Interpolated n-gram: each context adds lam*V pseudo-counts of the next
    lower order. Smooth, normalised, and degenerate contexts back off."""
    if k == 0:
        c0 = tables[0][()]
        return (c0.get(w, 0) + 1) / (sum(c0.values()) + V)
    c = tables[k].get(hist)
    if not c:
        return ngram_prob(tables, k - 1, hist[1:], w, V, lam)
    return (c.get(w, 0) + lam * V * ngram_prob(tables, k - 1, hist[1:], w, V, lam)) / (
        sum(c.values()) + lam * V)


def ngram_bits_per_byte(train, test, order, lam=1.0):
    tables = build_tables(train, order)
    total, n = 0.0, 0
    for j in range(len(test)):
        k = min(order, j)  # context comes from the test text, like the transformer
        p = ngram_prob(tables, k, bytes(test[j - k:j]), test[j], lam=lam)
        total -= math.log2(max(p, 1e-12))
        n += 1
    return total / n


# ---------------------------------------------------------------------------
# helpers that talk to the model
# ---------------------------------------------------------------------------
def generate(prompt, length=60, temp=0.0, topk=0, model="model.bin"):
    out = run(["prompt", prompt, "--len", str(length), "--temp", str(temp),
               "--topk", str(topk), "--model", model])
    if not out.startswith(prompt):
        raise SystemExit("unexpected output: prompt not echoed")
    tail = out[len(prompt):]
    return tail[:-1] if tail.endswith("\n") else tail  # trailing newline is ours


def bits_per_byte(datafile, skip=0, limit=None, stride=1, model="model.bin"):
    args = ["eval", datafile, "--stride", str(stride), "--model", model]
    if skip:
        args += ["--skip", str(skip)]
    if limit:
        args += ["--limit", str(limit)]
    out = run(args)
    for line in out.splitlines():
        if line.startswith("bits/byte"):
            return float(line.split()[1])
    return float("nan")


def common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def show(text, indent="      "):
    return indent + text.replace("\n", "\n" + indent).rstrip(indent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.bin")
    ap.add_argument("--data", default="data/tiny.txt")
    ap.add_argument("--ctx", type=int, default=64)
    args = ap.parse_args()

    raw = open(args.data, "rb").read()
    n_train = max(args.ctx + 2, int(len(raw) * 0.9))  # mirrors the trainer
    train, val = raw[:n_train], raw[n_train:]

    print("=" * 72)
    print("1. QUANTITATIVE: bits per byte (lower is better, 8.0 = no idea)")
    print("=" * 72)
    print(f"corpus {args.data}: {len(raw)} bytes "
          f"({len(train)} train / {len(val)} held out)")

    rows = [("uniform (guess a byte)", 8.0, 8.0)]
    for order in (0, 1, 2, 3, 4, 6, 8):
        rows.append((f"{order}-gram (interpolated)",
                     ngram_bits_per_byte(train, train, order),
                     ngram_bits_per_byte(train, val, order)))
    rows.append(("-" * 26, float("nan"), float("nan")))
    rows.append(("luax (137k params, ctx 64)",
                 bits_per_byte(args.data, 0, n_train, model=args.model),
                 bits_per_byte(args.data, n_train, None, model=args.model)))

    print(f"\n{'model':<28}{'train set':>12}{'held out':>12}")
    for name, a, b in rows:
        if math.isnan(a):
            print(f"{name:<28}")
        else:
            print(f"{name:<28}{a:>12.3f}{b:>12.3f}")

    print("\nout-of-domain, same model:")
    for path, label in ((args.data, "its own training corpus"),
                        ("README.md", "English prose it never saw"),
                        ("src/main.cpp", "C++ source")):
        if os.path.exists(path) and os.path.getsize(path) > 200:
            b = bits_per_byte(path, 0, 2000, stride=1, model=args.model)
            print(f"  {label:<34}{b:>12.3f} bits/byte   ({path})")

    # -----------------------------------------------------------------
    print("\n" + "=" * 72)
    print("2. MEMORISATION: greedy continuation of a known prefix")
    print("=" * 72)
    probes = ["hello world.", "the cat sat on the mat.", "the dog slept by",
              "one, two, three, four", "the moon is", "the fish swam in the",
              "a small model learns", "goodbye for", "the rain falls on the",
              "hello, little model."]
    exact = 0
    for p in probes:
        idx = raw.find(p.encode())
        if idx < 0:
            print(f"  prompt {p!r}  (not in this corpus, skipped)")
            continue
        truth = raw[idx + len(p):idx + len(p) + 26].decode("utf-8", "replace")
        got = generate(p, length=26)
        match = common_prefix_len(got, truth)
        exact += (match >= 8)
        print(f"  prompt {p!r}")
        print(f"    corpus +{truth!r}")
        print(f"    model  +{got!r}   (agrees for {match} bytes)")
    print(f"\n  {exact}/{len(probes)} probed continuations agree with the corpus "
          f"for >= 8 bytes")

    # -----------------------------------------------------------------
    print("\n" + "=" * 72)
    print("3. BEHAVIOUR PROBES (greedy unless stated)")
    print("=" * 72)
    cases = [
        ("counting in-corpus", "one, two, three, ", {}),
        ("counting past the corpus", "one, two, three, four, five, six, ", {}),
        ("arithmetic", "2 + 2 = ", {}),
        ("world knowledge", "the capital of France is ", {}),
        ("instruction following", "write a poem about the sea: ", {}),
        ("another language", "bonjour, comment ", {}),
        ("code", "int main(", {}),
        ("a novel sentence", "the dog sat on the mat", {}),
        ("a novel sentence", "a cat can fly and", {}),
        ("prompt with a typo", "helo wrld", {}),
    ]
    for kind, prompt, _ in cases:
        out = generate(prompt, length=48)
        print(f"\n  [{kind}] prompt {prompt!r}")
        print(show(out))

    # -----------------------------------------------------------------
    print("\n" + "=" * 72)
    print("4. TEMPERATURE SWEEP  (prompt 'hello', 90 bytes)")
    print("=" * 72)
    for temp in (0.0, 0.85, 1.5, 2.5, 4.0):
        out = generate("hello", length=90, temp=temp, topk=0)
        print(f"\n  temp {temp}")
        print(show(out))

    # -----------------------------------------------------------------
    print("\n" + "=" * 72)
    print("5. REPETITION AND VOCABULARY OVER 400 GENERATED BYTES")
    print("=" * 72)
    for temp in (0.85, 1.2):
        out = generate("\n", length=400, temp=temp, topk=0)
        corpus_4grams = {raw[i:i + 4] for i in range(len(raw) - 3)}
        grams = [out.encode("utf-8", "replace")[i:i + 4] for i in range(len(out) - 3)]
        seen = sum(1 for g in grams if g in corpus_4grams)
        unique = len(set(out.splitlines()))
        lines = len(out.splitlines())
        outside = sorted({c for c in out if c not in set(raw.decode("utf-8", "replace"))})
        print(f"\n  temp {temp}: {seen}/{len(grams)} 4-grams seen in the corpus "
              f"({100.0 * seen / max(1, len(grams)):.0f}%)")
        print(f"  {lines} lines, {unique} distinct")
        if outside:
            print(f"  bytes never seen in the corpus: {outside!r}")
        else:
            print("  every byte it emitted exists in the corpus")


if __name__ == "__main__":
    main()
