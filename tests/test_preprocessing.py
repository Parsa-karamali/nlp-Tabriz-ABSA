"""Tests for the online preprocessing pipeline."""

from __future__ import annotations

from sp_absa.preprocessing import (
    normalize_punctuation,
    preprocess_text,
    remove_urls,
    standardize_pronouns,
)


def test_lowercasing_and_whitespace():
    assert preprocess_text("  The   SCREEN   is   Bright.  ") == "the screen is bright."


def test_url_removal():
    text = "Check https://example.com/review?x=1 and www.example.org for details"
    cleaned = remove_urls(text)
    assert "https://" not in cleaned
    assert "www." not in cleaned
    assert "for details" in cleaned


def test_pronoun_standardisation():
    assert standardize_pronouns("It has a beautiful keyboard.") == "the product has a beautiful keyboard."
    # "It's" is expanded to "it is" and the standalone pronoun is then replaced.
    assert standardize_pronouns("It's great.") == "the product is great."
    # "it" inside other words must not be replaced.
    assert standardize_pronouns("The item is little.") == "The item is little."


def test_mixed_case_pronoun_is_handled_after_lowercasing():
    assert preprocess_text("It costs too much.") == "the product costs too much."


def test_punctuation_normalisation():
    text = "It\u2019s great!!!  Really???\u2026"
    result = preprocess_text(text)
    assert "\u2019" not in result
    assert "!!!" not in result
    assert "???" not in result
    assert "!" in result and "?" in result
    assert "the product is great" in result


def test_unicode_dash_and_nbsp():
    assert normalize_punctuation("good\u2014bad\u00a0value") == "good-bad value"


def test_empty_and_none_inputs():
    assert preprocess_text("") == ""
    assert preprocess_text(None) == ""
    assert preprocess_text("   ") == ""
