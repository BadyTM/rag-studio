"""Cleanup and the offset map back to raw text."""

import random

import pytest

from ragstudio.core import text


def pages_of(*page_texts: str):
    return text.join_pages(list(page_texts))


def assert_map_is_faithful(raw: str, derived: text.Derived) -> None:
    """Every derived character that is not a replacement maps to the same raw character."""
    assert len(derived.starts) == len(derived.text) + 1
    assert len(derived.ends) == len(derived.text)
    assert derived.starts == sorted(derived.starts)
    assert all(start < end for start, end in zip(derived.starts, derived.ends))
    for index, char in enumerate(derived.text):
        source = raw[derived.starts[index]]
        assert source == char or char in " \n" or source in "\r\f-­\t ", (index, char, source)


class TestJoinPages:
    def test_spans_point_at_each_page(self):
        raw, spans = pages_of("first", "second page", "")
        assert [raw[s:e] for s, e in spans] == ["first", "second page", ""]
        assert raw.count(text.PAGE_BREAK) == 2


class TestClean:
    def test_line_breaks_and_page_breaks(self):
        raw, spans = pages_of("one\r\ntwo", "three")
        derived = text.clean(raw, spans)
        assert derived.text == "one\ntwo\n\nthree"
        assert_map_is_faithful(raw, derived)

    def test_dehyphenation_joins_lowercase_continuations_only(self):
        raw, spans = pages_of("an inter-\r\nnational study by Smith-\r\nJones")
        derived = text.clean(raw, spans)
        assert "international" in derived.text
        assert "Smith-\nJones" in derived.text

    def test_joined_word_maps_back_across_the_break(self):
        raw, spans = pages_of("an inter-\r\nnational study")
        derived = text.clean(raw, spans)
        start = derived.text.index("international")
        raw_start, raw_end = derived.to_raw(start, start + len("international"))
        assert raw[raw_start:raw_end] == "inter-\r\nnational"

    def test_dehyphenation_can_be_switched_off(self):
        raw, spans = pages_of("inter-\r\nnational")
        assert text.clean(raw, spans, dehyphenate=False).text == "inter-\nnational"

    def test_pdfium_hyphen_marker(self):
        raw, spans = pages_of("an inter￾national study")
        assert text.clean(raw, spans).text == "an international study"
        assert text.clean(raw, spans, dehyphenate=False).text == "an inter-\nnational study"
        derived = text.clean(raw, spans)
        start = derived.text.index("international")
        assert raw[slice(*derived.to_raw(start, start + 13))] == "inter￾national"

    def test_symbol_font_is_decoded_in_place(self):
        raw, spans = pages_of(": Q    Q,   ")
        derived = text.clean(raw, spans)
        assert derived.text == "δ: Q × Σ → Q, λ ∈ Γ"
        start = derived.text.index("Σ")
        assert raw[slice(*derived.to_raw(start, start + 1))] == ""
        assert text.symbols("") == "α∑⟩⎭"     # 0xF0 is unused in Symbol

    def test_symbol_table_follows_the_font(self):
        assert len(text.SYMBOL_FONT) == 95 + 94
        assert all(len(char) == 1 for char in text.SYMBOL_FONT.values())
        letters = {code - 0xF000: char for code, char in text.SYMBOL_FONT.items()}
        assert letters[0x41] + letters[0x5A] + letters[0x61] + letters[0x7A] == "ΑΖαζ"
        assert letters[0xA0] + letters[0xC0] + letters[0xE0] + letters[0xF1] == "€ℵ◊⟩"

    def test_whitespace(self):
        raw, spans = pages_of("  a \t  b c\x02 \r\n\r\n\r\n\r\nd  ")
        assert text.clean(raw, spans).text == "a b c\n\nd"

    BODIES = ["Haemostasis comes first.", "Then inflammation.", "Proliferation follows.",
              "Remodelling is last.", "Scars keep changing."]

    def test_repeated_headers_and_page_numbers_are_removed(self):
        pages = [f"ACME Handbook\r\n{body}\r\nPage {n} of 5" for n, body in enumerate(self.BODIES, 1)]
        raw, spans = pages_of(*pages)
        derived = text.clean(raw, spans)
        assert "ACME" not in derived.text
        assert "of 5" not in derived.text
        assert all(body in derived.text for body in self.BODIES)
        assert_map_is_faithful(raw, derived)

    def test_long_lines_are_never_headers(self):
        long_line = "This paragraph opens every page and is far too long to be a running head of any kind."
        raw, spans = pages_of(*(f"{long_line}\r\n{body}" for body in self.BODIES))
        assert text.clean(raw, spans).text.count(long_line) == 5

    def test_headers_kept_when_switched_off_or_too_few_pages(self):
        pages = [f"ACME Handbook\r\n{body}" for body in self.BODIES]
        raw, spans = pages_of(*pages)
        assert "ACME" in text.clean(raw, spans, headers=False).text
        raw, spans = pages_of(*pages[:2])
        assert "ACME" in text.clean(raw, spans).text

    def test_a_line_repeated_mid_page_is_not_a_header(self):
        pages = [f"Top {body}\r\nsecond {body}\r\nsame sentence here\r\nfourth {body}\r\nlast {body}"
                 for body in self.BODIES]
        raw, spans = pages_of(*pages)
        assert text.clean(raw, spans).text.count("same sentence here") == 5

    def test_random_spans_round_trip(self):
        raw, spans = pages_of(*(f"Line {n} with some words.\r\nAnd a second line." for n in range(20)))
        derived = text.clean(raw, spans, headers=False)
        rng = random.Random(7)
        for _ in range(200):
            start = rng.randrange(len(derived.text))
            end = rng.randrange(start, len(derived.text) + 1)
            raw_start, raw_end = derived.to_raw(start, end)
            assert 0 <= raw_start <= raw_end <= len(raw)
            # A page break becomes "\n\n": a span starting or ending between those
            # two characters maps to the whole break, so allow that much slack.
            squeezed = raw[raw_start:raw_end].replace("\r\n", "\n").replace(text.PAGE_BREAK, "\n\n")
            assert derived.text[start:end] in squeezed
            assert len(squeezed) - (end - start) <= 2

    def test_a_span_ending_on_a_line_break_takes_the_whole_break(self):
        raw, spans = pages_of("first\r\nsecond")
        derived = text.clean(raw, spans)
        assert raw[slice(*derived.to_raw(0, 6))] == "first\r\n"

    def test_to_raw_clamps(self):
        derived = text.raw_view("abc")
        assert derived.to_raw(-5, 99) == (0, 3)
        assert derived.to_raw(2, 1) == (2, 2)


class TestLanguage:
    @pytest.mark.parametrize("sample, expected", [
        ("Hojení rány probíhá ve čtyřech fázích a je to proces, který se skládá z několika kroků. " * 5, "cs"),
        ("Wound healing proceeds through four phases and it is a process that is made of steps. " * 5, "en"),
        ("short", None),
        ("Die Wundheilung verläuft in vier Phasen und ist ein Prozess aus mehreren Schritten. " * 5, None),
    ])
    def test_detect(self, sample, expected):
        assert text.detect_language(sample) == expected

    def test_english_a_and_contractions_do_not_count_as_czech(self):
        # Few of the listed English words, many "a"s and "it's": once both counted as Czech.
        sample = "It's a cat, a hat, a mat; it's a bat to see a rat do a dance at a ball. " * 5
        assert text.detect_language(sample) != "cs"
        assert text._STOPWORDS["cs"].isdisjoint({"a"})

    def test_czech_without_a_still_detected(self):
        sample = "Pacient byl vyšetřen a podle výsledků je léčba možná, ale jen když se stav nezhorší. " * 5
        assert text.detect_language(sample) == "cs"


class TestDecode:
    def test_utf8_with_bom(self):
        assert text.decode("﻿čeština".encode("utf-8")) == "čeština"

    def test_windows_1250(self):
        assert text.decode("Příliš žluťoučký kůň".encode("cp1250")) == "Příliš žluťoučký kůň"
