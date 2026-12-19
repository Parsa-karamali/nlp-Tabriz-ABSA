"""Unit tests for the six syntactic pattern checkers (paper Table I)."""

from __future__ import annotations

import pytest

from config import (
    PATTERN_CONJOINED,
    PATTERN_NAMES,
    PATTERN_NVA,
    PATTERN_NVA_ADV,
    PATTERN_VAN,
    PATTERN_VERB_OBJECT,
    PATTERN_VERBLESS,
)
from sp_absa.pattern_checkers import (
    PATTERN_CHECKERS,
    all_matching_patterns,
    check_conjoined_attribute,
    check_nva_acomp,
    check_nva_advmod,
    check_van_amod,
    check_verb_dobj_advmod,
    check_verbless_an_na,
    match_pattern,
)
from sp_absa.preprocessing import preprocess_text


def _parse(nlp, sentence: str):
    return nlp(preprocess_text(sentence))


def _token(doc, text: str, occurrence: int = 0):
    """Return the n-th token whose lowercase text equals ``text``."""
    hits = [tok for tok in doc if tok.lower_ == text.lower()]
    assert len(hits) > occurrence, f"Token {text!r} #{occurrence} not found in {doc.text!r}"
    return hits[occurrence]


# ---------------------------------------------------------------------------
# 1. Noun-Verb-Adjective
# ---------------------------------------------------------------------------
def test_nva_matches_copular_adjective(nlp):
    doc = _parse(nlp, "The screen is bright.")
    screen, bright = _token(doc, "screen"), _token(doc, "bright")
    assert check_nva_acomp(screen, bright) is True
    assert match_pattern(screen, bright) == PATTERN_NVA


def test_nva_rejects_wrong_structure(nlp):
    doc = _parse(nlp, "It has a beautiful keyboard.")
    keyboard, beautiful = _token(doc, "keyboard"), _token(doc, "beautiful")
    assert check_nva_acomp(keyboard, beautiful) is False
    assert check_nva_acomp(keyboard, _token(doc, "has")) is False


def test_nva_handles_conjoined_subject(nlp):
    doc = _parse(nlp, "The screen and keyboard are great.")
    keyboard, great = _token(doc, "keyboard"), _token(doc, "great")
    assert check_nva_acomp(keyboard, great) is True


def test_nva_handles_adjectival_root_parse(nlp):
    # spaCy parses "dim" as a ROOT ADJ with a subject and auxpass child.
    doc = _parse(nlp, "The screen is dim and blurry.")
    screen, dim = _token(doc, "screen"), _token(doc, "dim")
    assert screen.dep_ in {"nsubj", "nsubjpass"}
    assert check_nva_acomp(screen, dim) is True


# ---------------------------------------------------------------------------
# 2. Verb-Adjective-Noun
# ---------------------------------------------------------------------------
def test_van_matches_amod_object(nlp):
    doc = _parse(nlp, "It has a beautiful keyboard.")
    keyboard, beautiful = _token(doc, "keyboard"), _token(doc, "beautiful")
    assert check_van_amod(keyboard, beautiful) is True
    assert match_pattern(keyboard, beautiful) == PATTERN_VAN


def test_van_matches_predicative_attr_noun(nlp):
    doc = _parse(nlp, "It is a great laptop.")
    laptop, great = _token(doc, "laptop"), _token(doc, "great")
    assert check_van_amod(laptop, great) is True


def test_van_shared_adjective_with_conjoined_nouns(nlp):
    doc = _parse(nlp, "It has a beautiful screen and keyboard.")
    screen, keyboard = _token(doc, "screen"), _token(doc, "keyboard")
    beautiful = _token(doc, "beautiful")
    assert check_van_amod(screen, beautiful) is True
    assert check_van_amod(keyboard, beautiful) is True


def test_van_does_not_leak_adjective_between_conjoined_nouns(nlp):
    doc = _parse(nlp, "The laptop has a great screen and a poor keyboard.")
    screen, keyboard = _token(doc, "screen"), _token(doc, "keyboard")
    great, poor = _token(doc, "great"), _token(doc, "poor")
    assert check_van_amod(screen, great) is True
    assert check_van_amod(keyboard, poor) is True
    assert check_van_amod(keyboard, great) is False
    assert check_van_amod(screen, poor) is False


# ---------------------------------------------------------------------------
# 3. Noun-Verb-Adverb
# ---------------------------------------------------------------------------
def test_nva_advmod_matches(nlp):
    doc = _parse(nlp, "Software works flawlessly.")
    software, flawlessly = _token(doc, "software"), _token(doc, "flawlessly")
    assert check_nva_advmod(software, flawlessly) is True
    assert match_pattern(software, flawlessly) == PATTERN_NVA_ADV


def test_nva_advmod_requires_lexical_verb_not_copula(nlp):
    # "however" attaches as advmod to the copula "is"; it must not become an
    # opinion attribute of "performance".
    doc = _parse(nlp, "The price is high; however, the performance is excellent.")
    performance, however = _token(doc, "performance"), _token(doc, "however")
    assert check_nva_advmod(performance, however) is False


def test_nva_advmod_excludes_verb_with_direct_object(nlp):
    # "The new update drains the battery life too quickly." is a Verb-Object
    # Relation for "battery life", not an adverb opinion about "update".
    doc = _parse(nlp, "The new update drains the battery life too quickly.")
    update, quickly = _token(doc, "update"), _token(doc, "quickly")
    assert check_nva_advmod(update, quickly) is False


def test_nva_advmod_rejects_negators(nlp):
    doc = _parse(nlp, "The laptop does not work.")
    laptop, not_token = _token(doc, "laptop"), _token(doc, "not")
    assert check_nva_advmod(laptop, not_token) is False


# ---------------------------------------------------------------------------
# 4. Verbless Fragment
# ---------------------------------------------------------------------------
def test_verbless_fragment_matches(nlp):
    doc = _parse(nlp, "Great screen.")
    screen, great = _token(doc, "screen"), _token(doc, "great")
    assert check_verbless_an_na(screen, great) is True
    assert match_pattern(screen, great) == PATTERN_VERBLESS


def test_verbless_fragment_requires_no_verb(nlp):
    doc = _parse(nlp, "The screen is bright.")
    screen, bright = _token(doc, "screen"), _token(doc, "bright")
    # "bright" is acomp in a sentence with a verb; the Verbless rule rejects it.
    assert check_verbless_an_na(screen, bright) is False


# ---------------------------------------------------------------------------
# 5. Conjoined Attributes
# ---------------------------------------------------------------------------
def test_conjoined_attributes_predicative(nlp):
    doc = _parse(nlp, "The screen is bright and clear.")
    screen, clear = _token(doc, "screen"), _token(doc, "clear")
    assert check_conjoined_attribute(screen, clear) is True
    assert match_pattern(screen, clear) == PATTERN_CONJOINED


def test_conjoined_attributes_adjectival_root(nlp):
    doc = _parse(nlp, "The screen is dim and blurry.")
    screen, blurry = _token(doc, "screen"), _token(doc, "blurry")
    assert check_conjoined_attribute(screen, blurry) is True


def test_conjoined_attributes_verbless(nlp):
    doc = _parse(nlp, "A bright and clear screen.")
    screen, clear = _token(doc, "screen"), _token(doc, "clear")
    assert check_conjoined_attribute(screen, clear) is True


def test_conjoined_attributes_requires_conj_dependency(nlp):
    doc = _parse(nlp, "The screen is bright.")
    screen, bright = _token(doc, "screen"), _token(doc, "bright")
    assert check_conjoined_attribute(screen, bright) is False


# ---------------------------------------------------------------------------
# 6. Verb-Object Relation
# ---------------------------------------------------------------------------
def test_verb_object_relation_with_adverb(nlp):
    doc = _parse(nlp, "The new update drains the battery life too quickly.")
    battery_life_root, quickly = _token(doc, "life"), _token(doc, "quickly")
    # The root of the "battery life" aspect span is "life"; "battery" is its
    # compound child.
    assert check_verb_dobj_advmod(battery_life_root, quickly) is True
    assert match_pattern(battery_life_root, quickly) == PATTERN_VERB_OBJECT


def test_verb_object_relation_verb_as_attribute(nlp):
    doc = _parse(nlp, "The update drains the battery.")
    battery, drains = _token(doc, "battery"), _token(doc, "drains")
    assert check_verb_dobj_advmod(battery, drains) is True
    assert match_pattern(battery, drains) == PATTERN_VERB_OBJECT


def test_verb_object_relation_does_not_use_possession_verb(nlp):
    # "has" must not become the attribute of "keyboard"; the adjective
    # "beautiful" is the opinion (VAN rule).
    doc = _parse(nlp, "It has a beautiful keyboard.")
    keyboard, has = _token(doc, "keyboard"), _token(doc, "has")
    assert check_verb_dobj_advmod(keyboard, has) is False


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def test_all_six_patterns_registered():
    registered = [name for name, _ in PATTERN_CHECKERS]
    assert registered == PATTERN_NAMES
    assert len(registered) == 6
    assert set(registered) == {
        PATTERN_NVA,
        PATTERN_VAN,
        PATTERN_NVA_ADV,
        PATTERN_VERBLESS,
        PATTERN_CONJOINED,
        PATTERN_VERB_OBJECT,
    }


@pytest.mark.parametrize(
    "sentence, aspect_text, attr_text, expected_pattern",
    [
        ("The screen is bright.", "screen", "bright", PATTERN_NVA),
        ("It has a beautiful keyboard.", "keyboard", "beautiful", PATTERN_VAN),
        ("Software works flawlessly.", "software", "flawlessly", PATTERN_NVA_ADV),
        ("Great screen.", "screen", "great", PATTERN_VERBLESS),
        ("The screen is bright and clear.", "screen", "clear", PATTERN_CONJOINED),
        ("The update drains the battery.", "battery", "drains", PATTERN_VERB_OBJECT),
    ],
)
def test_match_pattern_table_examples(nlp, sentence, aspect_text, attr_text, expected_pattern):
    doc = _parse(nlp, sentence)
    aspect = _token(doc, aspect_text)
    attr = _token(doc, attr_text)
    assert match_pattern(aspect, attr) == expected_pattern
    assert expected_pattern in all_matching_patterns(aspect, attr)
