"""Tests for two-stage VADER sentiment analysis and negation handling."""

from __future__ import annotations

import pytest

from sp_absa.preprocessing import preprocess_text
from sp_absa.sentiment import analyze_sentiment, compound_to_label, is_negated_token


@pytest.mark.parametrize(
    "score, label",
    [
        (0.05, "positive"),
        (0.049, "neutral"),
        (0.0, "neutral"),
        (-0.049, "neutral"),
        (-0.05, "negative"),
        (0.9, "positive"),
        (-0.9, "negative"),
    ],
)
def test_compound_thresholds(score, label):
    assert compound_to_label(score) == label


def test_stage_1_uses_attribute_in_isolation(analyzer):
    result = analyze_sentiment("bright", "the screen is bright.", analyzer=analyzer)
    assert result["sentiment"] == "positive"
    assert result["stage"] == "attribute"
    assert result["score"] == pytest.approx(0.4404, abs=1e-3)
    assert result["stage1_text"] == "bright"


def test_negation_flips_positive_attribute(analyzer):
    result = analyze_sentiment(
        "bright", "the screen is not bright.", negated=True, analyzer=analyzer
    )
    assert result["sentiment"] == "negative"
    assert result["stage"] == "attribute"
    assert result["stage1_text"] == "not bright"
    assert result["score"] < -0.05
    assert result["negated"] is True


def test_double_negative_like_construction_is_positive(analyzer):
    result = analyze_sentiment("bad", "the keyboard isn't bad.", negated=True, analyzer=analyzer)
    assert result["sentiment"] == "positive"
    assert result["score"] > 0.05


def test_stage_2_context_fallback_when_attribute_neutral(analyzer):
    # "dim" is neutral in isolation but the context contains "blurry".
    result = analyze_sentiment(
        "dim", "the screen is dim and blurry.", negated=False, analyzer=analyzer
    )
    assert result["stage"] == "context"
    assert result["attribute_score"] == 0.0
    assert result["sentiment"] == "negative"


def test_stage_2_keeps_neutral_when_context_is_neutral(analyzer):
    result = analyze_sentiment(
        "rectangular", "the screen is rectangular.", negated=False, analyzer=analyzer
    )
    assert result["stage"] == "context"
    assert result["sentiment"] == "neutral"
    assert result["score"] == 0.0


def test_stage_2_only_replaces_when_context_is_stronger(analyzer):
    # "noisy" is already negative (-0.1779), so the stronger clause context
    # must not override the attribute-level decision.
    result = analyze_sentiment(
        "noisy",
        "the keyboard is comfortable but noisy.",
        negated=False,
        analyzer=analyzer,
    )
    assert result["stage"] == "attribute"
    assert result["sentiment"] == "negative"
    assert result["score"] == pytest.approx(-0.1779, abs=1e-3)


def test_neutral_negated_attribute(analyzer):
    result = analyze_sentiment(
        "sharp", "the screen is not sharp.", negated=True, analyzer=analyzer
    )
    assert result["sentiment"] == "neutral"
    assert result["score"] == 0.0


# ---------------------------------------------------------------------------
# Syntactic negation detection
# ---------------------------------------------------------------------------
def _tokens(nlp, sentence: str):
    return nlp(preprocess_text(sentence))


def test_negation_detected_on_copula_scope(nlp):
    doc = _tokens(nlp, "The screen is not bright.")
    bright = [t for t in doc if t.text == "bright"][0]
    negated, cue = is_negated_token(bright)
    assert negated is True
    assert cue == "not"


def test_negation_detected_for_contraction(nlp):
    doc = _tokens(nlp, "The keyboard isn't responsive.")
    responsive = [t for t in doc if t.text == "responsive"][0]
    negated, cue = is_negated_token(responsive)
    assert negated is True
    assert cue is not None


def test_negation_detected_on_amod_noun(nlp):
    doc = _tokens(nlp, "It is not a good keyboard.")
    good = [t for t in doc if t.text == "good"][0]
    negated, _ = is_negated_token(good)
    assert negated is True


def test_negation_is_not_leaked_across_independent_clause(nlp):
    doc = _tokens(nlp, "The screen is not sharp but the keyboard is comfortable.")
    sharp = [t for t in doc if t.text == "sharp"][0]
    comfortable = [t for t in doc if t.text == "comfortable"][0]
    assert is_negated_token(sharp)[0] is True
    assert is_negated_token(comfortable)[0] is False


def test_negation_in_second_conjoined_attribute(nlp):
    doc = _tokens(nlp, "The keyboard is good but not great.")
    good = [t for t in doc if t.text == "good"][0]
    great = [t for t in doc if t.text == "great"][0]
    assert is_negated_token(good)[0] is False
    assert is_negated_token(great)[0] is True


def test_negation_applies_to_both_conjoined_adjectives(nlp):
    doc = _tokens(nlp, "The screen is not bright and not sharp.")
    bright = [t for t in doc if t.text == "bright"][0]
    sharp = [t for t in doc if t.text == "sharp"][0]
    assert is_negated_token(bright)[0] is True
    assert is_negated_token(sharp)[0] is True


def test_no_negation_in_plain_sentence(nlp):
    doc = _tokens(nlp, "The screen is bright and clear.")
    clear = [t for t in doc if t.text == "clear"][0]
    assert is_negated_token(clear) == (False, None)
