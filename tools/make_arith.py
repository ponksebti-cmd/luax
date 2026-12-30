#!/usr/bin/env python3
"""Build a tiny addition corpus for `./llm snn fit`.

The split is the interesting part. The model is taught single-digit sums that
stay under ten (3+4, 2+5, ...) and is asked about the ones that carry
(7+6, 8+9, ...). A model that memorised its training pairs scores zero on the
second half; a model that learned to add does not care which half the question
comes from. Nothing in the two halves looks different at the byte level - both
are "what is 7+6?" - so this is a clean test of whether it computed something
or just stored the answers.

Writes data/arith_qa.txt (training pairs), data/arith_test.txt (held-out
questions, tab separated, with a tag), and data/arith_candidates.txt (the 19
possible answers, for the multiple-choice marking).
"""

import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    # --random: hold out 20% of *all* pairs at random instead of all the carries.
    # That changes the question from "can it add" to "does it memorise", and the
    # two splits together say which it is doing.
    import random
    import sys

    rng = random.Random(5)
    random_split = "--random" in sys.argv

    train, test = [], []
    everything = [(f"what is {a}+{b}?", f"{a + b}.") for a in range(10) for b in range(10)]
    if random_split:
        rng.shuffle(everything)
        cut = len(everything) * 4 // 5
        for i, (q, ans) in enumerate(everything):
            if i < cut:
                train.append((q, ans))
            else:
                test.append((q, ans, "heldout_random"))
    else:
        for a in range(10):
            for b in range(10):
                q = f"what is {a}+{b}?"
                ans = f"{a + b}."
                if a + b < 10:
                    train.append((q, ans))
                    if (a + b) % 4 == 0:  # a few seen questions to measure the ceiling
                        test.append((q, ans, "no_carry_seen"))
                else:
                    test.append((q, ans, "carry_heldout"))

    with open(os.path.join(root, "data", "arith_qa.txt"), "w") as f:
        for q, ans in train:
            f.write(f"{q}\t{ans}\n")
    with open(os.path.join(root, "data", "arith_test.txt"), "w") as f:
        for q, ans, tag in test:
            f.write(f"{q}\t{ans}\t{tag}\n")
    with open(os.path.join(root, "data", "arith_candidates.txt"), "w") as f:
        for n in range(19):
            f.write(f"{n}.\n")

    print(f"train {len(train):3d} pairs" + (" (random 80%)" if random_split else " (single digit, sum < 10)"))
    print(f"test  {len(test):3d} questions "
          f"({sum(1 for t in test if t[2] == 'carry_heldout')} with a carry, never seen)")


if __name__ == "__main__":
    main()
