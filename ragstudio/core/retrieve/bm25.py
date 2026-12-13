"""BM25 over chunk texts, with the two knobs Czech needs.

Czech inflects heavily ("ledvina", "ledviny", "ledvinami"), so an exact-word
match misses most forms. Two cheap answers, both switchable to measure:
folding diacritics (people type without them) and prefix stemming, which keeps
only the first N letters of each word. A real stemmer can come later if the
experiments say prefixes are not enough.
"""

import math
import re
import unicodedata
from collections import Counter

import numpy as np

_WORD = re.compile(r"\w+")


def fold(text: str) -> str:
    """'Příliš žluťoučký' -> 'Prilis zlutoucky'."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokenize(text: str, folding: bool, stem: int) -> list[str]:
    text = text.lower()
    if folding:
        text = fold(text)
    words = [w for w in _WORD.findall(text) if len(w) > 1 or w.isdigit()]
    return [w[:stem] for w in words] if stem else words


class Bm25:
    """Term statistics for a fixed list of texts; k1 and b are given per query."""

    def __init__(self, texts: list[str], folding: bool, stem: int):
        self.folding, self.stem = folding, stem
        self.counts = [Counter(tokenize(text, folding, stem)) for text in texts]
        self.lengths = np.array([sum(c.values()) for c in self.counts], dtype=np.float64)
        self.average = float(self.lengths.mean()) if len(self.lengths) else 0.0
        self.postings: dict[str, list[int]] = {}
        for index, counter in enumerate(self.counts):
            for term in counter:
                self.postings.setdefault(term, []).append(index)

    def scores(self, query: str, k1: float, b: float) -> np.ndarray:
        result = np.zeros(len(self.counts), dtype=np.float64)
        if not self.counts:
            return result
        n = len(self.counts)
        norm = k1 * (1 - b + b * self.lengths / (self.average or 1))
        for term in set(tokenize(query, self.folding, self.stem)):
            docs = self.postings.get(term)
            if not docs:
                continue
            idf = math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for index in docs:
                tf = self.counts[index][term]
                result[index] += idf * tf * (k1 + 1) / (tf + norm[index])
        return result
