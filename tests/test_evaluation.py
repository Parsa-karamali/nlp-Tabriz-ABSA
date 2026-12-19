"""Tests for triplet evaluation, including the corrected attribute condition.

The official notebook compared a predicted attribute using

    pred_attr in true_attr or true_attr in true_attr

The second disjunct is always true, so any predicted attribute matched every
gold attribute. This module verifies the corrected condition

    pred_attr in true_attr or true_attr in pred_attr
"""

from __future__ import annotations

import pytest

from sp_absa.evaluation import (
    evaluate_model,
    evaluate_with_partial_matching,
    metrics_from_counts,
    normalize_triplet,
    triplets_match,
)


# ---------------------------------------------------------------------------
# Corrected matching rule
# ---------------------------------------------------------------------------
def test_exact_match():
    assert triplets_match(("screen", "bright", "positive"), ("screen", "bright", "positive")) is True


def test_partial_attribute_match_both_directions():
    # Predicted attribute is a substring of the gold attribute.
    assert triplets_match(("screen", "clear", "positive"), ("screen", "very clear", "positive")) is True
    # Gold attribute is a substring of the predicted attribute.
    assert triplets_match(("screen", "extremely bright", "positive"), ("screen", "bright", "positive")) is True


def test_unrelated_attribute_does_not_match():
    # This is the regression test for the official notebook bug:
    # pred_attr ("wrong") is not in true_attr ("awful"), and true_attr is not in
    # pred_attr. The buggy condition evaluated `true_attr in true_attr` (True)
    # and would have accepted this pair.
    assert triplets_match(("screen", "wrong", "positive"), ("screen", "awful", "positive")) is False


def test_partial_aspect_match_both_directions():
    assert triplets_match(("battery", "drains", "neutral"), ("battery life", "drains", "neutral")) is True
    assert triplets_match(("battery life", "drains", "neutral"), ("battery", "drains", "neutral")) is True
    assert triplets_match(("battery", "drains", "neutral"), ("screen", "drains", "neutral")) is False


def test_sentiment_requires_exact_match():
    assert triplets_match(("screen", "bright", "positive"), ("screen", "bright", "positive")) is True
    assert triplets_match(("screen", "bright", "neutral"), ("screen", "bright", "positive")) is False
    assert triplets_match(("screen", "bright", "positive"), ("screen", "bright", "negative")) is False


def test_empty_fields_never_match():
    assert triplets_match(("", "bright", "positive"), ("screen", "bright", "positive")) is False
    assert triplets_match(("screen", "", "positive"), ("screen", "bright", "positive")) is False
    assert triplets_match(("screen", "bright", "positive"), ("", "", "")) is False


def test_normalize_triplet_tuple():
    assert normalize_triplet(("  Screen ", "  BRIGHT ", " Positive ")) == (
        "screen",
        "bright",
        "positive",
    )
    assert triplets_match(
        {"aspect": "Screen", "attribute": "BRIGHT", "sentiment": "Positive"},
        ("screen", "bright", "positive"),
    ) is True


# ---------------------------------------------------------------------------
# Counting and one-to-one matching
# ---------------------------------------------------------------------------
def test_partial_matching_counts():
    predictions = [
        ("screen", "bright", "positive"),
        ("screen", "dim", "positive"),  # wrong sentiment -> FP
    ]
    gold = [
        ("screen", "very bright", "positive"),  # matched by prediction 1
        ("screen", "dim", "negative"),  # not matched (sentiment mismatch) -> FN
        ("keyboard", "comfortable", "positive"),  # -> FN
    ]
    result = evaluate_with_partial_matching(predictions, gold)
    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 2
    assert result["precision"] == 0.5
    assert result["recall"] == 1 / 3
    assert result["f1"] > 0


def test_one_prediction_cannot_match_two_gold_triplets():
    # A lenient substring predictor should still be matched one-to-one.
    predictions = [("screen", "bright", "positive")]
    gold = [
        ("screen", "bright", "positive"),
        ("screen", "very bright screen", "positive"),
    ]
    result = evaluate_with_partial_matching(predictions, gold)
    assert result["tp"] == 1
    assert result["fp"] == 0
    assert result["fn"] == 1


def test_two_predictions_cannot_consume_one_gold_twice():
    predictions = [
        ("screen", "bright", "positive"),
        ("screen", "very bright", "positive"),
    ]
    gold = [("screen", "bright", "positive")]
    result = evaluate_with_partial_matching(predictions, gold)
    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 0


def test_zero_division_safe():
    result = evaluate_with_partial_matching([], [])
    assert result["tp"] == result["fp"] == result["fn"] == 0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    metrics = metrics_from_counts(0, 0, 0)
    assert metrics == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


# ---------------------------------------------------------------------------
# Dataset-level aggregation
# ---------------------------------------------------------------------------
def _dataset():
    return [
        {
            "id": "s1",
            "sentence": "The screen is bright.",
            "ground_truths": [("screen", "bright", "positive")],
        },
        {
            "id": "s2",
            "sentence": "The screen is dim and blurry.",
            "ground_truths": [
                ("screen", "dim", "negative"),
                ("screen", "blurry", "negative"),
            ],
        },
    ]


def test_evaluate_model_aggregates_micro_counts():
    def model(sentence):
        if sentence.startswith("The screen is bright"):
            return [{"aspect": "screen", "attribute": "bright", "sentiment": "positive"}]
        # missing "blurry" -> recall loss; "noisy" is wrong -> FP
        return [
            {"aspect": "screen", "attribute": "dim", "sentiment": "negative"},
            {"aspect": "screen", "attribute": "noisy", "sentiment": "negative"},
        ]

    report = evaluate_model(model, _dataset(), "toy-model")
    assert report["tp"] == 2
    assert report["fp"] == 1
    assert report["fn"] == 1
    assert report["precision"] == pytest.approx(2 / 3)
    assert report["recall"] == pytest.approx(2 / 3)
    assert report["f1"] == pytest.approx(2 / 3)
    assert report["num_sentences"] == 2
    assert report["gold_triplets"] == 3


def test_evaluate_model_deduplicates_repeated_predictions():
    def model(_sentence):
        # Same triplet repeated across every sentence must not inflate TP.
        return [
            ("screen", "bright", "positive"),
            ("screen", "bright", "positive"),
        ]

    report = evaluate_model(model, _dataset(), "duplicate-model")
    # Sentence 1: one deduplicated TP. Sentence 2: the repeated triplet is a
    # single FP (not two), and both of its gold triplets are FN.
    assert report["tp"] == 1
    assert report["fp"] == 1
    assert report["fn"] == 2
    assert report["predicted_triplets"] == 2


def test_per_sentence_output_optional():
    report = evaluate_model(lambda _s: [], _dataset(), "empty", return_per_sentence=True)
    assert len(report["per_sentence"]) == 2
    assert "per_sentence" not in evaluate_model(lambda _s: [], _dataset(), "empty")
