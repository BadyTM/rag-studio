"""Answering from numbered sources, and reading the citations back out.

The model sees sources numbered [1]..[n] and cites those numbers. Which PDF,
which page and which passage a number means is decided here, from the
source's raw span, never by the model.
"""

import re

from .retrieve.bm25 import tokenize

NOT_FOUND = "NOT_FOUND"

SYSTEM = """You answer questions from a library of documents, using only the numbered sources given with each question.

Rules:
- Back every statement with the number of the source it comes from, in square brackets: [2], or [1][3] for several.
- {strictness}
- If the sources do not contain the answer, reply with exactly {not_found} and nothing else.
- Answer in the language of the question, even when the sources are in another language. Quote sources word for word, untranslated, when you quote.
- Be concise: answer the question, then stop."""

STRICT = "Use nothing but the sources: no outside knowledge, no guesses."
LENIENT = "Prefer the sources. If you add anything from general knowledge, say clearly that it is not from the sources."

USER = "Sources:\n\n{context}\n\nQuestion: {question}"

_CITATION = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


def system_prompt(strict: bool) -> str:
    return SYSTEM.format(strictness=STRICT if strict else LENIENT, not_found=NOT_FOUND)


def user_prompt(context: str, question: str) -> str:
    return USER.format(context=context, question=question.strip())


def cited_numbers(text: str) -> list[int]:
    """Source numbers in [1], [1, 3], [2-4] and [1][2], in order of first mention."""
    found: list[int] = []
    for match in _CITATION.finditer(text):
        for part in re.split(r"\s*,\s*", match.group(1)):
            bounds = re.split(r"\s*[–-]\s*", part)
            low, high = sorted((int(bounds[0]), int(bounds[-1])))   # [3-1] means [1-3]
            for number in range(low, min(high, low + 50) + 1):
                if number not in found:
                    found.append(number)
    return found


def strip_citations(text: str) -> str:
    return " ".join(_CITATION.sub(" ", text).split())


def cited_text(text: str, n: int) -> str:
    """The sentences of an answer that cite source `n`, citations removed."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return " ".join(_CITATION.sub(" ", s) for s in sentences if n in cited_numbers(s))


def best_page(claim: str, pages: list[tuple[int, str]]) -> int:
    """The page whose text shares the most words with `claim`; the first page on a tie.

    A source often covers several pages (slides especially). The page is still
    chosen by the app from the source's own text, never named by the model.
    """
    words = set(tokenize(claim, True, 5))
    scores = [len(words & set(tokenize(page_text, True, 5))) for _, page_text in pages]
    return pages[scores.index(max(scores))][0]


def read(text: str, sources: list[dict]) -> dict:
    """{text, not_found, citations: [...source facts...], unknown: [numbers with no source]}."""
    stripped = text.strip()
    numbers = cited_numbers(stripped)
    # Models often explain first ("The sources do not say ... NOT_FOUND"): with nothing cited, that is a refusal.
    if not stripped or stripped.startswith(NOT_FOUND) or (NOT_FOUND in stripped and not numbers):
        return {"text": stripped, "not_found": True, "citations": [], "unknown": []}
    by_number = {source["n"]: source for source in sources}
    citations = [{"n": n, "doc_id": by_number[n]["doc_id"], "filename": by_number[n]["filename"],
                  "page": by_number[n]["page"], "raw_start": by_number[n]["raw_start"],
                  "raw_end": by_number[n]["raw_end"]} for n in numbers if n in by_number]
    return {"text": stripped, "not_found": False, "citations": citations,
            "unknown": [n for n in numbers if n not in by_number]}
