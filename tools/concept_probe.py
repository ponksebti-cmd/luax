#!/usr/bin/env python3
"""Do the network's internal codes organise by concept?

Reads the output of

    ./llm snn encode data/concepts_probe.txt --model concepts.bin --layer 1

which is one line per input line: "subject|category<TAB>v1,v2,...,v128", where
the vector is the mean filtered spike rate of every neuron in the layer while
the network read "a cat is". Nothing in training ever told the model that cat
and dog belong together; if the two codes land near each other anyway, the
population is representing the concept rather than the word.

Prints: within- vs between-category similarity, a nearest-neighbour table, and
leave-one-out 1-nearest-neighbour accuracy (chance = the largest category's
share of the set).
"""

import sys
from collections import defaultdict


def load(path):
    rows = []
    for line in open(path):
        line = line.rstrip("\n")
        if "\t" not in line:
            continue
        label, vec = line.split("\t", 1)
        word, _, cat = label.partition("|")
        rows.append((word, cat, [float(x) for x in vec.split(",")]))
    return rows


def cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return num / (na * nb) if na > 1e-9 and nb > 1e-9 else 0.0


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/probe.txt"
    rows = load(path)
    if len(rows) < 6:
        print("not enough rows to say anything")
        return

    # The raw vectors are dominated by a common component (every neuron has a
    # baseline rate), so every pair looks alike and the cosines say nothing.
    # Centre each neuron across subjects before comparing: this asks whether the
    # *differences* between codes carry the category.
    dims = len(rows[0][2])
    mean = [sum(r[2][d] for r in rows) / len(rows) for d in range(dims)]
    rows = [(w, c, [v[d] - mean[d] for d in range(dims)]) for w, c, v in rows]

    cats = sorted({c for _, c, _ in rows})
    counts = defaultdict(int)
    for _, c, _ in rows:
        counts[c] += 1

    within, between = [], []
    correct = 0
    neighbours = {}
    for i, (w1, c1, v1) in enumerate(rows):
        sims = []
        for j, (w2, c2, v2) in enumerate(rows):
            if i == j:
                continue
            s = cos(v1, v2)
            sims.append((s, w2, c2))
            (within if c1 == c2 else between).append(s)
        sims.sort(reverse=True)
        best = sims[0]
        neighbours[w1] = best
        correct += 1 if best[2] == c1 else 0

    n = len(rows)
    chance = 100.0 * max(counts.values()) / n
    print(f"subjects   {n} in {len(cats)} categories: "
          + ", ".join(f"{c} {counts[c]}" for c in cats))
    w_mean, b_mean = sum(within) / len(within), sum(between) / len(between)

    # Nearest-centroid with leave-one-out: for each subject, average the codes of
    # its own category excluding itself and of every other category, then pick
    # the closest. This is the standard cheap readout that asks "is the category
    # linearly present in this code", which 1-NN on single subjects is too noisy
    # to answer.
    centroid_correct = 0
    for i, (w1, c1, v1) in enumerate(rows):
        best_c, best_s = None, -2.0
        for c in cats:
            members = [r[2] for j, r in enumerate(rows) if r[1] == c and j != i]
            if not members:
                continue
            cent = [sum(m[d] for m in members) / len(members) for d in range(len(v1))]
            sc = cos(v1, cent)
            if sc > best_s:
                best_s, best_c = sc, c
        centroid_correct += 1 if best_c == c1 else 0

    print("centred per neuron across subjects")
    print(f"similarity within category  {w_mean:+.3f}   between  {b_mean:+.3f}"
          f"   gap {w_mean - b_mean:+.3f}")
    print(f"nearest neighbour          {correct}/{n} same category"
          f"  ({100.0 * correct / n:.0f}%, chance {chance:.0f}%)")
    print(f"nearest centroid (LOO)     {centroid_correct}/{n} correct"
          f"  ({100.0 * centroid_correct / n:.0f}%, chance {chance:.0f}%)\n")
    print("  subject     nearest neighbour")
    for w, (s, w2, c2) in neighbours.items():
        cat1 = dict((x[0], x[1]) for x in rows)[w]
        print(f"  {w:<11} {w2:<11} sim {s:+.3f}   {'same' if c2 == cat1 else 'different'}"
              f"  [{cat1} -> {c2}]")


if __name__ == "__main__":
    main()
