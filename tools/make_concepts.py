#!/usr/bin/env python3
"""Build a small English corpus for testing whether luax learns *concepts*.

The task is deliberately narrow so that success means something:

  * every subject belongs to exactly one category (a cat is an animal);
  * the model reads the fact as a statement  ->  "a cat is an animal."
  * it is asked to retrieve it as a question  ->  "what is a cat?"      -> "a cat is an animal."
  * and to accept or reject a pairing          ->  "is a cat a fruit?"  -> "no."

One fifth of the subjects never appear inside a question during training -
their statements are in the training text, their questions only in the test
file. So on those subjects the model has to answer a question about a fact it
has only ever read as a declaration. That gap (seen questions vs unseen ones)
is the measurement: a model that has memorised surface strings scores zero on
the held-out half, a model that has bound subject -> category scores about the
same on both.

The yes/no pairs also hold out *pairings*, not just subjects: "is a horse a
fruit?" is answerable only if the model compares what it knows about horses
with what it was just asked.

Usage:  python3 tools/make_concepts.py            -> data/concepts_train.txt
                                                     data/concepts_test.txt
"""

import os
import random

random.seed(11)

CATEGORIES = {
    "animal": ["cat", "dog", "horse", "cow", "sheep", "goat", "pig", "fox",
               "wolf", "bear", "mouse", "frog", "snake", "rabbit", "lion"],
    "fruit": ["apple", "pear", "plum", "peach", "grape", "lemon", "cherry", "banana"],
    "colour": ["red", "blue", "green", "yellow", "black", "white", "brown", "grey"],
    "number": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
    "vehicle": ["car", "bus", "train", "bike", "boat", "plane", "ship", "truck"],
    "body part": ["hand", "foot", "eye", "nose", "ear", "mouth", "arm", "leg"],
}

# Colours and numbers are read without an article ("red is a colour"), the
# rest take a/an ("a cat is an animal").
BARE = {"colour", "number"}


def article(word):
    return "an" if word[0] in "aeiou" else "a"


def np(word):
    """Noun phrase for a subject: 'a cat' / 'an apple' / 'red'."""
    for cat, members in CATEGORIES.items():
        if word in members and cat in BARE:
            return word
    return f"{article(word)} {word}"


def category_np(cat):
    return f"{article(cat)} {cat}"


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_train = os.path.join(root, "data", "concepts_train.txt")
    out_test = os.path.join(root, "data", "concepts_test.txt")

    subjects = [(w, cat) for cat, members in CATEGORIES.items() for w in members]
    by_word = {w: cat for w, cat in subjects}

    # 1 in 5 subjects is held out of every question during training
    random.shuffle(subjects)
    heldout = {w for w, _ in subjects[: len(subjects) // 5]}

    train = []
    # a little ordinary English so generated text is not pure template
    train += [
        "the sky is blue.",
        "the sun is hot.",
        "the sea is deep.",
        "a cat has four legs.",
        "a dog has four legs.",
        "a bird has two legs.",
        "water is wet.",
        "fire is hot.",
        "a stone is hard.",
        "the moon is white.",
        "a tree is tall.",
        "a mouse is small.",
        "a horse is big.",
        "a fish can swim.",
        "a bird can fly.",
        "a cat can run.",
    ]

    test = []

    # Every binding is stated and asked in several surface forms, so the model
    # sees the same fact many times in different clothes. One form per fact is
    # not enough supervision to bind 56 words to 6 categories.
    def statements(word, cat):
        s_np, c_np = np(word), category_np(cat)
        forms = [f"{s_np} is {c_np}."]
        if cat not in BARE:
            forms.append(f"{s_np} is a kind of {cat}.")
            forms.append(f"we call {s_np} {c_np}.")
        return forms

    def questions(word, cat):
        s_np, c_np = np(word), category_np(cat)
        forms = [f"what is {s_np}? {c_np}."]
        if cat not in BARE:
            forms.append(f"what kind of thing is {s_np}? {c_np}.")
            forms.append(f"{s_np} is what? {c_np}.")
        return forms

    for word, cat in by_word.items():
        s_np = np(word)
        c_np = category_np(cat)
        declaration = f"{s_np} is {c_np}."
        for st in statements(word, cat):
            train.append(st)

        # The answer is the category itself, not a copy of the sentence: the
        # question measures whether the model has bound subject -> category,
        # without also demanding that it copy a long string back out of a
        # 128-neuron population code (which is a different, much harder task).
        question = f"what is {s_np}?"
        answer = f"{c_np}."
        for qa in questions(word, cat):
            if word in heldout:
                continue  # this subject is never asked during training
            train.append(qa)
        if word in heldout:
            test.append((question, answer, f"retrieve_heldout:{cat}"))
        else:
            test.append((question, answer, f"retrieve_seen:{cat}"))

        # yes / no, same category and a random wrong one
        same = f"is {s_np} {c_np}?"
        if word in heldout:
            test.append((same, "yes.", f"yesno_heldout:{cat}"))
        else:
            train.append(f"{same} yes.")
            train.append(f"{s_np} is {c_np}, isn't it? yes.")

    # negatives: half the subjects, pairing with a category that is not theirs
    words = sorted(by_word)
    random.shuffle(words)
    for i, word in enumerate(words):
        cat = by_word[word]
        others = [c for c in CATEGORIES if c != cat]
        other = random.choice(others)
        q = f"is {np(word)} {category_np(other)}?"
        a = "no."
        if i % 2 == 0:
            train.append(f"{q} {a}")
            second = random.choice(others)
            train.append(f"is {np(word)} {category_np(second)}? no.")
        else:
            test.append((q, a, f"yesno_neg_heldout:{other}"))

    # stimulus file for the representation probe: "cat|animal<TAB>a cat is"
    probe = sorted((w, c) for w, c in by_word.items())
    with open(os.path.join(root, "data", "concepts_probe.txt"), "w") as f:
        for w, c in probe:
            f.write(f"{w}|{c}\t{np(w)} is\n")

    # --- terse variant -----------------------------------------------------
    # Same facts, same held-out subjects, but the question is the bare word
    # followed by "?" instead of a full English sentence. If the verbose test
    # fails only because the cue has decayed out of the membrane by the time the
    # answer starts, this one should succeed; if the model has no concept at
    # all, it should fail here too.
    terse_train, terse_test = [], []
    for line in train:
        terse_train.append(line)
    for word, cat in by_word.items():
        s_np, c_np = np(word), category_np(cat)
        cue = f"{word}?" if cat not in BARE else f"{word}?"
        ans = f"{c_np}."
        if word in heldout:
            terse_test.append((cue, ans, f"terse_heldout:{cat}"))
        else:
            terse_train.append(f"{cue} {ans}")
            terse_test.append((cue, ans, f"terse_seen:{cat}"))
        yn = f"{word} {cat}?"
        if word in heldout:
            terse_test.append((yn, "yes.", f"terse_yes_heldout:{cat}"))
        else:
            terse_train.append(f"{yn} yes.")
            other = random.choice([c for c in CATEGORIES if c != cat])
            terse_train.append(f"{word} {other}? no.")
            terse_test.append((f"{word} {other}?", "no.", f"terse_no:{other}"))

    random.shuffle(terse_train)
    with open(os.path.join(root, "data", "concepts_terse_train.txt"), "w") as f:
        f.write("\n".join(terse_train) + "\n")
    with open(os.path.join(root, "data", "concepts_terse_test.txt"), "w") as f:
        for q, a, tag in terse_test:
            f.write(f"{q}\t{a}\t{tag}\n")

    random.shuffle(train)
    with open(out_train, "w") as f:
        f.write("\n".join(train) + "\n")
    with open(out_test, "w") as f:
        for q, a, tag in test:
            f.write(f"{q}\t{a}\t{tag}\n")

    body = "\n".join(train)
    print(f"train  {len(train):4d} lines  {len(body):5d} bytes  -> {out_train}")
    print(f"test   {len(test):4d} questions            -> {out_test}")
    print(f"held out from every question: {len(heldout)} of {len(by_word)} subjects")


if __name__ == "__main__":
    main()
