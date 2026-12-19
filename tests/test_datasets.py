"""Tests for dataset parsing and annotation compatibility checks."""

from __future__ import annotations

import pytest

from config import SEMEVAL_TEST_GOLD_XML, SEMEVAL_TRAIN_XML, TEST_TRIPLETS_PATH, TRAIN_TRIPLETS_PATH
from sp_absa.datasets import (
    evaluate_dataset_integrity,
    inspect_semeval_compatibility,
    load_aste_test,
    load_aste_train,
    load_lexicon_corpus,
    parse_aste_triplets,
    parse_aste_triplets_with_diagnostics,
    parse_semeval_xml,
)


def test_aste_train_split_counts():
    records, diagnostics = parse_aste_triplets_with_diagnostics(TRAIN_TRIPLETS_PATH)
    assert diagnostics["sentences"] == 906
    assert diagnostics["triplets"] == 1460
    assert diagnostics["skipped_lines"] == 0
    assert diagnostics["skipped_annotations"] == 0
    assert len(records) == 906


def test_aste_test_split_counts():
    records, diagnostics = parse_aste_triplets_with_diagnostics(TEST_TRIPLETS_PATH)
    assert diagnostics["sentences"] == 328
    assert diagnostics["triplets"] == 543
    assert len(records) == 328


def test_parsed_records_reconstruct_aspect_and_opinion_spans():
    records = load_aste_train()
    record = records[0]
    assert record["sentence"]
    assert record["ground_truths"]
    for (aspect, attribute, sentiment), annotation in zip(
        record["ground_truths"], record["annotations"]
    ):
        tokens = record["tokens"]
        assert " ".join(tokens[i] for i in annotation["aspect_indices"]).lower() == aspect
        assert " ".join(tokens[i] for i in annotation["opinion_indices"]).lower() == attribute
        assert sentiment in {"positive", "negative", "neutral"}


def test_load_lexicon_corpus_all_splits():
    sentences = load_lexicon_corpus("all")
    assert len(sentences) == 906 + 219 + 328
    assert len(load_lexicon_corpus("train")) == 906


def test_invalid_split_raises():
    with pytest.raises(ValueError):
        load_lexicon_corpus("validation")


def test_semeval_xml_lacks_attribute_layer():
    parsed = parse_semeval_xml(SEMEVAL_TRAIN_XML)
    assert parsed["sentence_count"] == 3045
    assert parsed["aspect_term_count"] == 2358
    compatibility = inspect_semeval_compatibility(SEMEVAL_TRAIN_XML)
    assert compatibility["available"] is True
    assert compatibility["attribute_annotation_present"] is False
    assert compatibility["can_convert_to_triplets"] is False


def test_semeval_test_gold_xml_is_inspected():
    parsed = parse_semeval_xml(SEMEVAL_TEST_GOLD_XML)
    assert parsed["sentence_count"] > 0
    assert parsed["aspect_term_count"] > 0
    compatibility = inspect_semeval_compatibility(SEMEVAL_TEST_GOLD_XML)
    assert compatibility["available"] is True
    assert compatibility["can_convert_to_triplets"] is False
    assert compatibility["reason"]


def test_missing_xml_reports_unavailable(tmp_path):
    result = inspect_semeval_compatibility(tmp_path / "missing.xml")
    assert result["available"] is False
    assert result["can_convert_to_triplets"] is False


def test_evaluate_dataset_integrity_flags_duplicate_sentences():
    data = [
        {"id": "a", "sentence": "The screen is bright.", "ground_truths": [("screen", "bright", "positive")]},
        {"id": "b", "sentence": "The screen is bright.", "ground_truths": [("screen", "bright", "positive")]},
    ]
    report = evaluate_dataset_integrity(data)
    assert report["duplicate_sentences"] == 1


def test_malformed_line_is_skipped(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text(
        "The screen is bright####[([1], [3], 'POS')]\n\nnot a triplet line\n",
        encoding="utf-8",
    )
    records, diagnostics = parse_aste_triplets_with_diagnostics(path)
    assert len(records) == 1
    assert diagnostics["triplets"] == 1
    assert diagnostics["skipped_lines"] == 1


def test_parse_simple_manual_record(tmp_path):
    path = tmp_path / "one.txt"
    path.write_text("The screen is bright####[([1], [3], 'POS')]\n", encoding="utf-8")
    records = parse_aste_triplets(path)
    assert records[0]["ground_truths"] == [("screen", "bright", "positive")]
