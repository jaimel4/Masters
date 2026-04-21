"""Tests for CHW i18n string completeness.

Validates that all four SA languages (en, af, xh, zu) have
identical key sets — no missing translations.
"""

import re
from pathlib import Path

import pytest

# Path to the i18n JS file
I18N_PATH = (
    Path(__file__).parent.parent.parent
    / "src"
    / "stroke_engine"
    / "ui"
    / "static"
    / "js"
    / "chw-i18n.js"
)

EXPECTED_LANGUAGES = {"en", "af", "xh", "zu"}


def _parse_i18n_keys() -> dict[str, set[str]]:
    """Extract translation keys per language from chw-i18n.js.

    Simple parser: finds all `key: "value"` or `key: 'value'` patterns
    within each language block.
    """
    content = I18N_PATH.read_text()

    # Extract the CHW_I18N object content
    result: dict[str, set[str]] = {}

    for lang in EXPECTED_LANGUAGES:
        # Find all key: value pairs after "lang: {"
        start_pattern = rf"\b{lang}\s*:\s*\{{"
        match = re.search(start_pattern, content)
        if not match:
            result[lang] = set()
            continue

        # Find the matching closing brace
        start = match.end()
        depth = 1
        pos = start
        while pos < len(content) and depth > 0:
            if content[pos] == "{":
                depth += 1
            elif content[pos] == "}":
                depth -= 1
            pos += 1

        block = content[start : pos - 1]

        # Extract keys: `key_name: "value"` — only lowercase/underscore keys at line start
        keys = set(re.findall(r"^\s*([a-z][a-z0-9_]*)\s*:", block, re.MULTILINE))
        result[lang] = keys

    return result


class TestI18nCompleteness:
    """All languages must have the same translation keys."""

    @pytest.fixture(scope="class")
    def lang_keys(self):
        return _parse_i18n_keys()

    def test_all_expected_languages_present(self, lang_keys):
        assert set(lang_keys.keys()) == EXPECTED_LANGUAGES

    def test_english_has_keys(self, lang_keys):
        assert len(lang_keys["en"]) > 30, "English should have 30+ translation keys"

    def test_afrikaans_matches_english(self, lang_keys):
        missing = lang_keys["en"] - lang_keys["af"]
        assert not missing, f"Afrikaans missing keys: {missing}"

    def test_isixhosa_matches_english(self, lang_keys):
        missing = lang_keys["en"] - lang_keys["xh"]
        assert not missing, f"isiXhosa missing keys: {missing}"

    def test_isizulu_matches_english(self, lang_keys):
        missing = lang_keys["en"] - lang_keys["zu"]
        assert not missing, f"isiZulu missing keys: {missing}"

    def test_no_extra_keys_in_translations(self, lang_keys):
        """Non-English languages should not have keys absent from English."""
        en_keys = lang_keys["en"]
        for lang in ["af", "xh", "zu"]:
            extra = lang_keys[lang] - en_keys
            assert not extra, f"{lang} has extra keys not in English: {extra}"

    def test_key_count_matches_across_languages(self, lang_keys):
        """All languages should have the same number of keys."""
        counts = {lang: len(keys) for lang, keys in lang_keys.items()}
        assert len(set(counts.values())) == 1, f"Key count mismatch: {counts}"


class TestI18nFileExists:
    """Basic sanity checks."""

    def test_file_exists(self):
        assert I18N_PATH.exists(), f"i18n file not found at {I18N_PATH}"

    def test_file_not_empty(self):
        assert I18N_PATH.stat().st_size > 1000, "i18n file seems too small"
