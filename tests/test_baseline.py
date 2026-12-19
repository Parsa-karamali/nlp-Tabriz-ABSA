"""Tests for the Dep-Rule baseline used in the controlled comparison."""

from __future__ import annotations

from sp_absa.baseline import DepRuleBaseline, expand_aspect_phrase


def test_baseline_extracts_nsubj_acomp(baseline):
    triplets = baseline.extract("The screen is bright.")
    assert [(t["aspect"], t["attribute"], t["sentiment"]) for t in triplets] == [
        ("screen", "bright", "positive")
    ]


def test_baseline_extracts_amod(nlp):
    doc = nlp("It has a beautiful keyboard.")
    keyboard = [t for t in doc if t.text == "keyboard"][0]
    assert expand_aspect_phrase(keyboard) == "keyboard"


def test_baseline_handles_compound_aspect_without_lexicon(baseline):
    # The baseline expands left compound nouns, which is why it has decent
    # recall on compound aspects despite having no lexicon.
    triplets = baseline.extract("The battery life is excellent.")
    assert [(t["aspect"], t["sentiment"]) for t in triplets] == [("battery life", "positive")]


def test_baseline_misses_adverb_opinion(baseline):
    # No advmod rule: "flawlessly" is not extracted.
    assert baseline.extract("Software works flawlessly.") == []


def test_baseline_misses_conjoined_attribute(baseline):
    triplets = baseline.extract("The screen is bright and clear.")
    attrs = [t["attribute"] for t in triplets]
    assert "bright" in attrs
    assert "clear" not in attrs


def test_baseline_misses_verb_object_relation(baseline):
    assert baseline.extract("The update kills the battery.") == []


def test_baseline_extracts_verbless_fragment_through_amod(baseline):
    triplets = baseline.extract("Great screen.")
    assert [(t["aspect"], t["attribute"], t["sentiment"]) for t in triplets] == [
        ("screen", "great", "positive")
    ]


def test_baseline_replaces_pronoun_subject_with_generic_product(baseline):
    # "It is bright." becomes "the product is bright."; the baseline has no
    # lexicon, so it emits the generic placeholder "product" as the aspect
    # rather than resolving it to a domain aspect.
    triplets = baseline.extract("It is bright.")
    assert [(t["aspect"], t["attribute"], t["sentiment"]) for t in triplets] == [
        ("product", "bright", "positive")
    ]


def test_baseline_handles_empty_input(baseline):
    assert baseline.extract("") == []
    assert baseline.extract(None) == []
