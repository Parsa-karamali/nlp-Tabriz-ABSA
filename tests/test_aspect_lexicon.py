"""Tests for the offline aspect-lexicon generation (Algorithm 1)."""

from __future__ import annotations

from collections import Counter

import numpy as np

from config import MIN_ASPECT_LENGTH, SIMILARITY_THRESHOLD
from sp_absa.aspect_lexicon import (
    are_similar_candidates,
    build_aspect_lexicon,
    extract_raw_aspect_candidates,
    filter_candidate_aspects,
    get_lexicon_mapping,
    load_aspect_lexicon,
    save_aspect_lexicon,
)


def test_paper_threshold_and_length_configuration():
    assert SIMILARITY_THRESHOLD == 0.8
    assert MIN_ASPECT_LENGTH == 3


# ---------------------------------------------------------------------------
# Step 1: noun chunks
# ---------------------------------------------------------------------------
def test_raw_candidates_keep_only_nominal_chunk_tokens(nlp):
    # "beautiful" (ADJ) and "the" (DET) are dropped; only NOUN/PROPN remain.
    counts = extract_raw_aspect_candidates(
        ["The beautiful screen has a gorgeous display.", "It has a great keyboard."],
        nlp=nlp,
    )
    assert counts["screen"] == 1
    assert counts["display"] == 1
    assert counts["keyboard"] == 1
    assert "beautiful screen" not in counts
    assert "the screen" not in counts


def test_raw_candidates_extract_compound_noun_phrase(nlp):
    counts = extract_raw_aspect_candidates(
        ["The battery life is excellent.", "The battery life drains quickly."], nlp=nlp
    )
    assert counts["battery life"] == 2


# ---------------------------------------------------------------------------
# Step 2: filtering
# ---------------------------------------------------------------------------
def test_filter_removes_stopwords_generic_short_and_nonletter_terms(nlp):
    raw = Counter(
        {
            "screen": 5,
            "the": 4,  # stop word
            "product": 3,  # generic term
            "tv": 2,  # too short
            "123": 2,  # no letters
            "battery life": 1,
        }
    )
    filtered, audit = filter_candidate_aspects(raw, nlp=nlp)
    assert "screen" in filtered
    assert "battery life" in filtered
    assert "the" not in filtered
    assert "product" not in filtered
    assert "tv" not in filtered
    assert "123" not in filtered
    assert audit["raw_unique"] == 6
    assert audit["kept_unique"] == 2
    assert audit["removed_unique"] == 4
    assert audit["removed_by_reason"]["stop_word"]["unique"] == 1
    assert audit["removed_by_reason"]["generic_term"]["unique"] == 1
    assert audit["removed_by_reason"]["too_short"]["unique"] == 1
    assert audit["removed_by_reason"]["no_letters"]["unique"] == 1


def test_filter_is_case_and_whitespace_normalised(nlp):
    raw = Counter({"  Screen  ": 2, "BATTERY   LIFE": 1})
    filtered, _ = filter_candidate_aspects(raw, nlp=nlp)
    assert filtered["screen"] == 2
    assert filtered["battery life"] == 1


# ---------------------------------------------------------------------------
# Step 3: hybrid similarity
# ---------------------------------------------------------------------------
def _unit(vec):
    arr = np.asarray(vec, dtype=np.float64)
    return arr / np.linalg.norm(arr)


def test_cosine_similarity_threshold_is_strictly_greater_than_point_eight():
    seed = _unit([1.0, 0.0])
    exactly_point_eight = _unit([0.8, 0.6])  # cosine == 0.8
    above_point_eight = _unit([0.81, np.sqrt(1 - 0.81**2)])  # cosine == 0.81

    # Constructed vectors isolate the threshold comparison from model quality.
    assert are_similar_candidates(
        "alpha", "beta", seed, exactly_point_eight, threshold=0.8
    ) is False
    assert are_similar_candidates(
        "alpha", "beta", seed, above_point_eight, threshold=0.8
    ) is True


def test_morphological_condition_requires_multiword_and_substring():
    # "battery" is a substring of the multi-word phrase "battery life".
    assert are_similar_candidates("battery life", "battery", None, None) is True
    assert are_similar_candidates("battery", "battery life", None, None) is True
    # Single-word vs single-word substring: no multi-word phrase -> False.
    assert are_similar_candidates("screen", "screens", None, None) is False
    # Substring without morphological overlap -> False.
    assert are_similar_candidates("battery life", "screen", None, None) is False


def test_semantic_condition_uses_spacy_similarity_for_real_phrases(nlp):
    # Identical phrases have cosine 1.0 (> 0.8) in spaCy.
    vec = _unit(nlp("laptop").vector)
    assert are_similar_candidates("laptop", "laptop", vec, vec) is True


# ---------------------------------------------------------------------------
# Step 4: clustering and canonical selection
# ---------------------------------------------------------------------------
def test_build_aspect_lexicon_invariants_on_small_corpus(nlp):
    corpus = [
        "The screen is bright and clear.",
        "The screen is not bright.",
        "The display is gorgeous.",
        "The battery life is excellent.",
        "The battery is not good.",
        "The keyboard is comfortable and responsive.",
        "The keyboard is terrible.",
        "Great screen.",
        "The touchpad is responsive.",
    ]
    data = build_aspect_lexicon(corpus, nlp=nlp)
    assert data["metadata"]["corpus_sentences"] == len(corpus)
    assert data["lexicon"]
    # Screen or display should be clustered together, canonical = most frequent.
    clusters_by_canonical = {c["canonical"]: c for c in data["clusters"]}
    assert "screen" in clusters_by_canonical
    screen_cluster = clusters_by_canonical["screen"]
    assert screen_cluster["frequency"] >= 3
    members = {m["term"] for m in screen_cluster["members"]}
    assert "screen" in members
    # battery and battery life must cluster via the substring condition.
    battery_canonical = next(
        (canon for canon, cluster in clusters_by_canonical.items()
         if any(m["term"] == "battery" for m in cluster["members"])),
        None,
    )
    assert battery_canonical is not None
    battery_members = {
        m["term"] for m in clusters_by_canonical[battery_canonical]["members"]
    }
    assert "battery" in battery_members
    assert "battery life" in battery_members
    # Battery life is listed once as canonical or member, never duplicated.
    all_members = [
        m["term"] for cluster in data["clusters"] for m in cluster["members"]
    ]
    assert len(all_members) == len(set(all_members))
    for cluster in data["clusters"]:
        canonical_member = next(
            m for m in cluster["members"] if m["term"] == cluster["canonical"]
        )
        assert canonical_member["is_canonical"] is True
        assert cluster["frequency"] == max(m["frequency"] for m in cluster["members"])


def test_build_aspect_lexicon_respects_most_frequent_canonical(nlp):
    corpus = ["The gen laptop is fine."] + ["The laptop is fine."] * 6
    data = build_aspect_lexicon(corpus, nlp=nlp)
    # "laptop" is more frequent than "gen laptop" in the filtered counts.
    laptop_cluster = next(
        c for c in data["clusters"] if any(m["term"] == "laptop" for m in c["members"])
    )
    assert laptop_cluster["canonical"] == "laptop"


def test_empty_corpus_returns_empty_lexicon():
    data = build_aspect_lexicon([])
    assert data["lexicon"] == {}
    assert data["clusters"] == []
    assert data["metadata"]["corpus_sentences"] == 0


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def test_save_and_load_roundtrip(tmp_path, nlp):
    data = build_aspect_lexicon(
        ["The screen is bright.", "The screen is clear.", "Great screen."], nlp=nlp
    )
    path = tmp_path / "lexicon.json"
    save_aspect_lexicon(data, path)
    loaded = load_aspect_lexicon(path)
    assert loaded["lexicon"] == data["lexicon"]
    assert loaded["clusters"] == data["clusters"]
    assert loaded["metadata"]["spacy_model"] == data["metadata"]["spacy_model"]


def test_load_legacy_plain_mapping(tmp_path):
    import json

    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"screen": ["screen", "screens"]}), encoding="utf-8")
    loaded = load_aspect_lexicon(path)
    assert loaded["lexicon"] == {"screen": ["screen", "screens"]}
    mapping = get_lexicon_mapping(loaded)
    assert mapping == {"screen": ["screen", "screens"]}


def test_saved_project_lexicon_has_paper_threshold(lexicon_data):
    meta = lexicon_data["metadata"]
    assert meta["similarity_threshold"] == 0.8
    assert meta["canonical_aspects"] > 0
    assert meta["lexicon_terms"] >= meta["canonical_aspects"]
    # Every canonical aspect appears among its cluster members.
    for cluster in lexicon_data["clusters"]:
        assert any(m["term"] == cluster["canonical"] for m in cluster["members"])
