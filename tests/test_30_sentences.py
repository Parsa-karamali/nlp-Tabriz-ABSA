"""Curated 63-sentence behavioural test-suite for the SP-ABSA engine.

Every case in ``data/test_sentences.json`` has a unique ID, a sentence and a
list of expected triplets (aspect, attribute, sentiment, pattern, negated).
Actual engine outputs are recorded alongside the expectations and written to
``outputs/test_report.json``.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from config import (
    PATTERN_NAMES,
    SPACY_MODEL,
    TEST_CASES_PATH,
    TEST_REPORT_PATH,
    VADER_NEGATIVE_THRESHOLD,
    VADER_POSITIVE_THRESHOLD,
)

TRACKED_FIELDS = ("aspect", "attribute", "sentiment", "pattern", "negated")

PATTERN_COVERAGE_REQUIREMENTS = set(PATTERN_NAMES)


def load_test_cases() -> List[Dict[str, Any]]:
    return json.loads(Path(TEST_CASES_PATH).read_text(encoding="utf-8"))


def _expected_key(item: Dict[str, Any]) -> tuple:
    return (
        str(item.get("aspect", "")),
        str(item.get("attribute", "")),
        str(item.get("sentiment", "")),
        str(item.get("pattern", "")),
        bool(item.get("negated", False)),
    )


def _actual_to_record(triplet: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "aspect": triplet.get("aspect"),
        "aspect_surface": triplet.get("aspect_surface"),
        "attribute": triplet.get("attribute"),
        "sentiment": triplet.get("sentiment"),
        "pattern": triplet.get("pattern"),
        "pattern_function": triplet.get("pattern_function"),
        "negated": bool(triplet.get("negated", False)),
        "negation_cue": triplet.get("negation_cue"),
        "score": triplet.get("score"),
        "attribute_score": triplet.get("attribute_score"),
        "context_score": triplet.get("context_score"),
        "sentiment_stage": triplet.get("sentiment_stage"),
        "dependency_explanation": triplet.get("dependency_explanation"),
    }


def _actual_key(record: Dict[str, Any]) -> tuple:
    return _expected_key(record)


def _multiset_difference(
    left: List[Dict[str, Any]], right: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Items of ``left`` (by tracked key) not covered by ``right`` as a multiset."""
    remaining = Counter(_expected_key(item) for item in right)
    missing: List[Dict[str, Any]] = []
    for item in left:
        key = _expected_key(item)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            missing.append({field: item.get(field) for field in TRACKED_FIELDS})
    return missing


def compare_case(case: Dict[str, Any], actual_triplets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare expected and actual triplets (order-insensitive multiset match)."""
    expected = list(case.get("expected", []))
    actual_records = [_actual_to_record(t) for t in actual_triplets]
    expected_keys = Counter(_expected_key(item) for item in expected)
    actual_keys = Counter(_actual_key(item) for item in actual_records)
    passed = expected_keys == actual_keys
    return {
        "passed": bool(passed),
        "missing": _multiset_difference(expected, actual_records),
        "extra": _multiset_difference(actual_records, expected),
    }


def build_sentence_test_report(extractor: Any) -> Dict[str, Any]:
    """Run every curated sentence through ``extractor`` and build the report."""
    cases = load_test_cases()
    results: List[Dict[str, Any]] = []
    for case in cases:
        actual = extractor.extract(case["sentence"])
        comparison = compare_case(case, actual)
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "sentence": case["sentence"],
                "expected": [
                    {field: item.get(field) for field in TRACKED_FIELDS}
                    for item in case.get("expected", [])
                ],
                "actual": [_actual_to_record(t) for t in actual],
                "passed": comparison["passed"],
                "missing": comparison["missing"],
                "extra": comparison["extra"],
            }
        )

    passed_count = sum(1 for r in results if r["passed"])
    expected_flat = [item for case in cases for item in case.get("expected", [])]
    actual_flat = [t for r in results for t in r["actual"]]

    exp_patterns = Counter(item.get("pattern") for item in expected_flat)
    act_patterns = Counter(t.get("pattern") for t in actual_flat)
    exp_sentiments = Counter(item.get("sentiment") for item in expected_flat)
    act_sentiments = Counter(t.get("sentiment") for t in actual_flat)

    multi_aspect_cases = sum(
        1 for case in cases if len({e["aspect"] for e in case.get("expected", [])}) > 1
    )
    multi_attribute_cases = sum(
        1
        for case in cases
        if any(
            count > 1
            for count in Counter(e["aspect"] for e in case.get("expected", [])).values()
        )
    )
    compound_aspect_cases = sum(
        1 for case in cases if any(" " in e["aspect"] for e in case.get("expected", []))
    )
    negation_cases = sum(
        1 for case in cases if any(e.get("negated") for e in case.get("expected", []))
    )
    neutral_cases = sum(
        1 for case in cases if any(e.get("sentiment") == "neutral" for e in case.get("expected", []))
    )
    empty_cases = sum(1 for case in cases if not case.get("expected"))
    adverb_cases = sum(
        1
        for case in cases
        if any(e.get("pattern") == "Noun-Verb-Adverb" for e in case.get("expected", []))
    )
    verb_object_cases = sum(
        1
        for case in cases
        if any(e.get("pattern") == "Verb-Object Relation" for e in case.get("expected", []))
    )
    multi_sentence_cases = sum(
        1 for case in cases if len([s for s in case["sentence"].split(".") if s.strip()]) > 1
    )

    lexicon_meta = getattr(extractor, "lexicon_data", {}).get("metadata", {})
    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": (
            "Curated sentence-level behavioural verification of the SP-ABSA engine "
            "(63 sentences; exact comparison of aspect, attribute, sentiment, pattern and negation flag)."
        ),
        "fixture_path": str(Path(TEST_CASES_PATH).name),
        "engine": {
            "spacy_model": SPACY_MODEL,
            "sentiment_analyzer": "NLTK VADER (two-stage: attribute isolation -> sentence context fallback)",
            "vader_positive_threshold": VADER_POSITIVE_THRESHOLD,
            "vader_negative_threshold": VADER_NEGATIVE_THRESHOLD,
            "lexicon_canonical_aspects": lexicon_meta.get("canonical_aspects"),
            "lexicon_terms": lexicon_meta.get("lexicon_terms"),
            "similarity_threshold": lexicon_meta.get("similarity_threshold"),
        },
        "summary": {
            "total_cases": len(cases),
            "passed": passed_count,
            "failed": len(cases) - passed_count,
            "pass_rate": round(passed_count / len(cases), 4) if cases else 0.0,
            "all_passed": passed_count == len(cases),
            "unique_ids": len({case["id"] for case in cases}) == len(cases),
            "unique_sentences": len({case["sentence"] for case in cases}) == len(cases),
            "expected_triplets": len(expected_flat),
            "actual_triplets": len(actual_flat),
        },
        "pattern_counts_expected": dict(sorted(exp_patterns.items())),
        "pattern_counts_actual": dict(sorted(act_patterns.items())),
        "sentiment_counts_expected": dict(sorted(exp_sentiments.items())),
        "sentiment_counts_actual": dict(sorted(act_sentiments.items())),
        "coverage": {
            "all_six_patterns_covered": PATTERN_COVERAGE_REQUIREMENTS.issubset(set(exp_patterns)),
            "patterns_expected": sorted(exp_patterns.keys()),
            "patterns_missing": sorted(PATTERN_COVERAGE_REQUIREMENTS - set(exp_patterns)),
            "negation_cases": negation_cases,
            "multi_aspect_cases": multi_aspect_cases,
            "multi_attribute_cases": multi_attribute_cases,
            "compound_aspect_cases": compound_aspect_cases,
            "noun_verb_adverb_cases": adverb_cases,
            "verb_object_cases": verb_object_cases,
            "neutral_cases": neutral_cases,
            "empty_impossible_cases": empty_cases,
            "multi_sentence_cases": multi_sentence_cases,
            "cases_with_negated_expected": negation_cases,
        },
        "cases": results,
    }
    return report


def save_sentence_test_report(report: Dict[str, Any], path: Path | str = TEST_REPORT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def sentence_report(extractor) -> Dict[str, Any]:
    report = build_sentence_test_report(extractor)
    save_sentence_test_report(report)
    return report


def test_fixture_has_at_least_30_unique_cases():
    cases = load_test_cases()
    assert len(cases) >= 30
    assert len({case["id"] for case in cases}) == len(cases)
    assert len({case["sentence"] for case in cases}) == len(cases)
    for case in cases:
        assert {"id", "category", "sentence", "expected"}.issubset(case.keys())
        for expected in case["expected"]:
            assert {"aspect", "attribute", "sentiment", "pattern"}.issubset(expected.keys())


def test_all_curated_sentences_pass(sentence_report):
    failures = [
        {
            "id": r["id"],
            "sentence": r["sentence"],
            "missing": r["missing"],
            "extra": r["extra"],
        }
        for r in sentence_report["cases"]
        if not r["passed"]
    ]
    assert not failures, f"{len(failures)} sentence case(s) failed: {failures[:5]}"
    assert sentence_report["summary"]["failed"] == 0
    assert sentence_report["summary"]["all_passed"] is True


def test_sentence_report_saved_with_actual_outputs(sentence_report):
    assert Path(TEST_REPORT_PATH).exists()
    saved = json.loads(Path(TEST_REPORT_PATH).read_text(encoding="utf-8"))
    assert saved["summary"]["total_cases"] == sentence_report["summary"]["total_cases"]
    assert saved["summary"]["passed"] == sentence_report["summary"]["passed"]
    assert len(saved["cases"]) == saved["summary"]["total_cases"]
    for case in saved["cases"]:
        assert "expected" in case and "actual" in case and "passed" in case
        for actual in case["actual"]:
            assert {"aspect", "attribute", "sentiment", "pattern", "score", "sentiment_stage"}.issubset(
                actual.keys()
            )
        if not case["expected"]:
            assert case["actual"] == []


def test_coverage_requirements_met(sentence_report):
    coverage = sentence_report["coverage"]
    assert coverage["all_six_patterns_covered"] is True
    assert coverage["patterns_missing"] == []
    assert coverage["negation_cases"] >= 5
    assert coverage["multi_aspect_cases"] >= 5
    assert coverage["multi_attribute_cases"] >= 5
    assert coverage["compound_aspect_cases"] >= 2
    assert coverage["noun_verb_adverb_cases"] >= 3
    assert coverage["verb_object_cases"] >= 3
    assert coverage["neutral_cases"] >= 3
    assert coverage["empty_impossible_cases"] >= 3


def test_report_expected_and_actual_patterns_match(sentence_report):
    assert sentence_report["pattern_counts_expected"] == sentence_report["pattern_counts_actual"]
    assert sentence_report["sentiment_counts_expected"] == sentence_report["sentiment_counts_actual"]
    assert set(sentence_report["pattern_counts_actual"].keys()) == set(PATTERN_NAMES)


def test_every_pattern_appears_with_nontrivial_count(sentence_report):
    for pattern in PATTERN_NAMES:
        assert sentence_report["pattern_counts_expected"].get(pattern, 0) > 0, pattern
