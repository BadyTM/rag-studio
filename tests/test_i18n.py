"""The two UI dictionaries stay in step."""

import json
import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "ragstudio" / "web"
I18N = WEB / "i18n"

# Intl.PluralRules categories each language needs.
PLURAL_CATEGORIES = {"en": {"one", "other"}, "cs": {"one", "few", "many", "other"}}
PARAM = re.compile(r"\{(\w+)\}")


def load(code: str) -> dict:
    return json.loads((I18N / f"{code}.json").read_text(encoding="utf-8"))


def params(value) -> set[str]:
    texts = value.values() if isinstance(value, dict) else [value]
    return {name for text in texts for name in PARAM.findall(text)}


class TestI18nKeys:
    def test_files_are_utf8_without_bom(self):
        for code in PLURAL_CATEGORIES:
            assert not (I18N / f"{code}.json").read_bytes().startswith(b"\xef\xbb\xbf")

    @pytest.mark.parametrize("code", sorted(PLURAL_CATEGORIES))
    def test_values_are_strings_or_plural_objects(self, code):
        for key, value in load(code).items():
            if isinstance(value, dict):
                assert all(isinstance(text, str) for text in value.values()), key
            else:
                assert isinstance(value, str), key

    @pytest.mark.parametrize("code", sorted(PLURAL_CATEGORIES))
    def test_keys_are_sorted(self, code):
        keys = list(load(code))
        assert keys == sorted(keys)

    def test_same_keys_in_both_languages(self):
        en, cs = load("en"), load("cs")
        assert set(en) - set(cs) == set(), "missing in cs.json"
        assert set(cs) - set(en) == set(), "missing in en.json"

    def test_same_params_in_both_languages(self):
        en, cs = load("en"), load("cs")
        different = [key for key in en if key in cs and params(en[key]) != params(cs[key])]
        assert different == []

    def test_plural_in_both_or_neither(self):
        en, cs = load("en"), load("cs")
        different = [key for key in en if key in cs and isinstance(en[key], dict) != isinstance(cs[key], dict)]
        assert different == []

    @pytest.mark.parametrize("code", sorted(PLURAL_CATEGORIES))
    def test_plurals_have_every_category(self, code):
        wrong = {key: sorted(value) for key, value in load(code).items()
                 if isinstance(value, dict) and set(value) != PLURAL_CATEGORIES[code]}
        assert wrong == {}

    def test_plurals_take_n(self):
        en = load("en")
        assert all("n" in params(value) for value in en.values() if isinstance(value, dict))

    def test_every_literal_key_used_in_the_views_exists(self):
        """t('some.key') with a literal key; template keys like t(`nav.${id}`) can't be checked here."""
        en = load("en")
        used = {key for path in (WEB / "js").rglob("*.js")
                for key in re.findall(r"\bt\('([\w.]+)'", path.read_text(encoding="utf-8"))}
        assert used, "the pattern found no keys at all"
        assert sorted(used - set(en)) == []


# Text written straight into a view instead of going through t(). A heuristic:
# it looks for letters between tags, and in user-visible attributes, inside
# html`...` templates once every ${...} expression has been removed.
TEMPLATE = re.compile(r"html`(.*?)`", re.DOTALL)
TEXT_NODE = re.compile(r">([^<>]*)<")
VISIBLE_ATTRIBUTE = re.compile(r'\b(?:title|placeholder|aria-label|alt)="([^"]*)"')
LETTERS = re.compile(r"[^\W\d_]{2,}")
ALLOWED: set[str] = set()


def strip_expressions(template: str) -> str:
    """Removes every ${...}, counting braces so `${t('k', { n: 1 })}` goes whole."""
    out, depth, i = [], 0, 0
    while i < len(template):
        if depth == 0 and template.startswith("${", i):
            depth, i = 1, i + 2
            continue
        char = template[i]
        if depth:
            depth += {"{": 1, "}": -1}.get(char, 0)
        else:
            out.append(char)
        i += 1
    return "".join(out)


def literal_texts(source: str) -> list[str]:
    found = []
    for template in TEMPLATE.findall(source):
        plain = strip_expressions(template)
        found += [text.strip() for text in TEXT_NODE.findall(plain) + VISIBLE_ATTRIBUTE.findall(plain)]
    return [text for text in found if LETTERS.search(text) and text not in ALLOWED]


class TestNoLiteralUiText:
    def test_views_use_t_for_every_word(self):
        offenders = {str(path.relative_to(WEB)): literal_texts(path.read_text(encoding="utf-8"))
                     for path in (WEB / "js").rglob("*.js")}
        assert {path: texts for path, texts in offenders.items() if texts} == {}

    def test_the_check_catches_literal_text(self):
        assert literal_texts('html`<button title="Save">Import PDFs</button>`') == ["Import PDFs", "Save"]
        assert literal_texts("html`<h1>${t('nav.ask')}</h1>`") == []
        assert literal_texts("html`<p>${t('status.jobs', { n: jobs })}</p>`") == []
