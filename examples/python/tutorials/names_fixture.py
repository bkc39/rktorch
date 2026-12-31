"""Writes examples/tutorials/fixtures/names/: twenty names in each of three
invented languages, one file per language as the tutorial's data has."""

import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = os.path.join(HERE, "..", "..", "tutorials", "fixtures", "names")

LANGUAGES = {
    "Elmish": (["el", "la", "li", "mi", "ne", "sé"], ["a", "iel", "wen"]),
    "Gorn": (["gor", "kra", "dug", "zog", "bur", "tok"], ["k", "g", "zd"]),
    "Tavi": (["ta", "vo", "ti", "vu", "o", "ny"], ["vi", "'ovo", "-to"]),
}

rng = random.Random(0)
os.makedirs(NAMES, exist_ok=True)
for language, (syllables, endings) in LANGUAGES.items():
    names = set()
    while len(names) < 20:
        stem = "".join(rng.choice(syllables) for _ in range(rng.randint(1, 3)))
        names.add((stem + rng.choice(endings)).capitalize())
    path = os.path.join(NAMES, language + ".txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(names)) + "\n")
