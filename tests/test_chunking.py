"""Chunking strategies: coverage, sizes, overlap, boundaries, raw spans."""

import random
import re

import pytest

from ragstudio.core import chunking, text
from ragstudio.core.chunking import Params
from tests.pdfs import handbook

SECTION = ("Wound healing proceeds through four phases. The first is haemostasis, e.g. clotting "
           "within minutes. Dr. Smith described it in 1. edition of the book. Inflammation follows "
           "and lasts for days.\n"
           "Proliferation builds new tissue. Remodelling can take a year or longer.")

DOCUMENT = "\n\n".join([
    "Clinical Handbook",
    "1. Wound healing\n" + SECTION + "\n\n" + SECTION,
    "2. Pain management\n" + SECTION.replace("Wound", "Pain") + "\n\n" + SECTION,
    "Summary\n" + "Short closing words. " * 30,
])


def non_space_positions(content: str) -> set[int]:
    return {i for i, char in enumerate(content) if not char.isspace()}


def covered(chunks) -> set[int]:
    return {i for c in chunks for i in range(c.start, c.end)}


def letters(content: str) -> str:
    return re.sub(r"[\W_]", "", content)


def is_subsequence(needle: str, haystack: str) -> bool:
    remaining = iter(haystack)
    return all(char in remaining for char in needle)


def topic_breaks(content):
    """A stand-in for the embedded topic cuts of `semantic`: after every third sentence."""
    return [end for i, (_, end) in enumerate(chunking.sentences(content)) if i % 3 == 2]


def chunks_of(strategy, content=DOCUMENT, **overrides):
    params = Params(**{"strategy": strategy, "size": 200, "overlap": 0, "min_size": 0, "unit": "chars", **overrides})
    return chunking.chunk(content, params, chars_per_token=4.0,
                          breaks=topic_breaks(content) if strategy == "semantic" else None)[0]


class TestEveryStrategy:
    @pytest.mark.parametrize("strategy", chunking.STRATEGIES)
    def test_every_character_is_in_a_chunk(self, strategy):
        assert non_space_positions(DOCUMENT) <= covered(chunks_of(strategy))

    @pytest.mark.parametrize("strategy", chunking.STRATEGIES)
    def test_no_chunk_is_longer_than_the_size(self, strategy):
        assert max(c.end - c.start for c in chunks_of(strategy)) <= 200

    @pytest.mark.parametrize("strategy", chunking.STRATEGIES)
    def test_chunks_are_in_order_and_trimmed(self, strategy):
        found = chunks_of(strategy, overlap=40)
        assert [c.start for c in found] == sorted(c.start for c in found)
        for c in found:
            body = DOCUMENT[c.start:c.end]
            assert body and body == body.strip()

    @pytest.mark.parametrize("strategy", chunking.STRATEGIES)
    def test_same_input_same_chunks(self, strategy):
        assert chunks_of(strategy, overlap=30) == chunks_of(strategy, overlap=30)

    @pytest.mark.parametrize("strategy", chunking.STRATEGIES)
    def test_overlap_never_exceeds_the_setting(self, strategy):
        found = chunks_of(strategy, overlap=50)
        for before, after in zip(found, found[1:]):
            assert before.end - after.start <= 50


class TestStrategies:
    def test_fixed_windows_overlap_exactly(self):
        content = "x" * 1000
        found = chunks_of("fixed", content, size=300, overlap=100)
        assert [(c.start, c.end) for c in found] == [(0, 300), (200, 500), (400, 700), (600, 900), (800, 1000)]

    def test_recursive_with_overlap_repeats_whole_sentences(self):
        found = chunks_of("recursive", overlap=80)
        repeated = [DOCUMENT[after.start:before.end] for before, after in zip(found, found[1:]) if before.end > after.start]
        assert repeated, "some chunks should overlap"
        for before, after in zip(found, found[1:]):
            if before.end > after.start:
                # The repeat starts where a sentence or a line starts, never mid-sentence.
                assert DOCUMENT[:after.start].rstrip(" ").endswith(("\n", ".", "!", "?")), DOCUMENT[after.start:before.end]

    def test_sentence_chunks_end_at_sentence_ends(self):
        for c in chunks_of("sentence", size=150):
            assert DOCUMENT[c.end - 1] in ".!?" or c.end == len(DOCUMENT) or DOCUMENT[c.end] == "\n"

    def test_abbreviations_initials_and_list_numbers_do_not_end_sentences(self):
        cuts = chunking._sentence_cuts(SECTION, 0, len(SECTION))
        starts = [SECTION[cut:cut + 12] for cut in cuts]
        assert "clotting wit" not in starts          # after "e.g."
        assert "Smith descri" not in starts          # after "Dr."
        assert "edition of t" not in starts          # after "1."
        assert "The first is" in starts
        assert "Inflammation" in starts

    def test_paragraph_chunks_never_span_two_paragraphs(self):
        breaks = [m.start() for m in re.finditer(r"\n\n", DOCUMENT)]
        for c in chunks_of("paragraph", size=1000):
            assert not any(c.start < b < c.end for b in breaks)

    def test_heading_chunks_never_span_two_sections(self):
        found = chunks_of("heading", size=2000)
        headings = [h.start for h in chunking.headings(DOCUMENT)]
        for c in found:
            assert not any(c.start < h < c.end for h in headings)
        assert [c.heading for c in found] == ["Clinical Handbook", "1. Wound healing", "2. Pain management", "Summary"]

    def test_small_chunks_fold_into_a_neighbour(self):
        loose = chunks_of("paragraph", size=1000, min_size=0)
        folded = chunks_of("paragraph", size=1000, min_size=100)
        assert len(folded) < len(loose)
        assert all(c.end - c.start >= 100 for c in folded)


class TestHeadings:
    def test_found_in_extracted_style_text(self):
        assert [h.text for h in chunking.headings(DOCUMENT)] == [
            "Clinical Handbook", "1. Wound healing", "2. Pain management", "Summary"]

    def test_markdown_headings(self):
        content = "# Title\n\nSome text here that is long enough to be a line.\n\n## Part two ##\nMore text."
        assert [h.text for h in chunking.headings(content)] == ["Title", "Part two"]

    def test_wrapped_lines_and_lead_ins_are_not_headings(self):
        content = ("The hypothalamus activates the pituitary gland, which then signals the adrenal\n"
                   "Glands to release cortisol, a stress hormone that matters.\n\n"
                   "Several receptor subtypes have clinical uses:\n"
                   "Alpha receptors raise blood pressure and narrow vessels in most tissues.")
        assert chunking.headings(content) == []


class TestParams:
    def test_tokens_are_converted_with_the_ratio(self):
        assert Params(size=100, overlap=10, min_size=20, unit="tokens").in_chars(3.0) == (300, 30, 60)

    @pytest.mark.parametrize("ratio", [3.0, 3.37, 3.71, 4.13])
    def test_half_size_overlap_survives_a_measured_ratio(self, ratio):
        # 512 * 3.37 rounds to 1725, whose half is 862; 256 * 3.37 rounds to 863.
        size, overlap, min_size = Params(size=512, overlap=256, min_size=256, unit="tokens").in_chars(ratio)
        assert overlap <= size // 2 and min_size <= size // 2 and overlap >= size // 2 - 1

    @pytest.mark.parametrize("overrides, code", [
        ({"strategy": "topical"}, "unknown_strategy"),
        ({"unit": "words"}, "unknown_unit"),
        ({"size": 2, "unit": "chars"}, "size_out_of_range"),
        ({"size": 100, "overlap": 60, "unit": "chars"}, "overlap_out_of_range"),
        ({"size": 100, "overlap": 0, "min_size": 60, "unit": "chars"}, "min_size_out_of_range"),
    ])
    def test_invalid(self, overrides, code):
        with pytest.raises(chunking.ChunkingError) as error:
            Params(**overrides).in_chars(4.0)
        assert error.value.code == code

    def test_prefix(self):
        both = Params(prepend_title=True, prepend_heading=True)
        assert chunking.prefix("Handbook", "Pain", both) == "Handbook\nPain\n\n"
        assert chunking.prefix("Handbook", None, both) == "Handbook\n\n"
        assert chunking.prefix("Handbook", "Pain", Params()) == ""


class TestRawSpans:
    """Chunks cut from cleaned PDF text map back to the raw text they came from."""

    @pytest.mark.parametrize("strategy", chunking.STRATEGIES)
    def test_chunk_text_is_found_in_its_raw_span(self, tmp_path, strategy):
        from ragstudio.core import pdf

        extracted = pdf.extract(handbook(tmp_path / "book.pdf", pages=6))
        raw, spans = text.join_pages([page.text for page in extracted.pages])
        derived = text.clean(raw, spans)
        found = chunking.chunk(derived.text, Params(strategy=strategy, size=120, overlap=30, min_size=0, unit="chars"), 4.0,
                               breaks=topic_breaks(derived.text) if strategy == "semantic" else None)[0]
        assert found
        for c in found:
            raw_start, raw_end = derived.to_raw(c.start, c.end)
            # Cleanup only removes (headers, footers, hyphens, spacing), so the chunk's
            # letters appear in order in its raw span, which may also hold what was removed.
            assert is_subsequence(letters(derived.text[c.start:c.end]), letters(raw[raw_start:raw_end]))
            # And the span is tight: it starts and ends on the chunk's own first and last characters.
            assert raw[raw_start] == derived.text[c.start]
            assert raw[raw_end - 1] == derived.text[c.end - 1]

    def test_random_documents_are_covered(self):
        rng = random.Random(7)
        words = ["alpha", "beta.", "Gamma", "delta,", "e.g.", "Epsilon!", "\n", "\n\n", "zeta"]
        for _ in range(30):
            content = " ".join(rng.choice(words) for _ in range(rng.randint(1, 400))).strip() or "x"
            for strategy in chunking.STRATEGIES:
                found = chunks_of(strategy, content, size=rng.randint(20, 300), overlap=0, min_size=0)
                assert non_space_positions(content) <= covered(found), strategy
