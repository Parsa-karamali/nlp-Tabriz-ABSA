"""Stage 1 of SP-ABSA: offline, unsupervised aspect lexicon generation.

Implements the four steps from the paper (Section IV-A and Algorithm 1):

1. Noun-chunk extraction, retaining only NOUN/PROPN tokens.
2. Candidate filtering (stop words, generic terms, length < 3).
3. Single-pass hybrid clustering using spaCy word-vector cosine similarity
   (> 0.8) OR the morphological substring condition (at least one phrase is
   multi-word).
4. Lexicon finalisation, mapping every cluster member to the most frequent
   (canonical) phrase.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    ASPECT_POS_TAGS,
    GENERIC_ASPECT_TERMS,
    LEXICON_PATH,
    MIN_ASPECT_LENGTH,
    SIMILARITY_THRESHOLD,
    SPACY_MODEL,
)
from .dependency_parser import get_nlp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: noun-chunk extraction
# ---------------------------------------------------------------------------
def extract_raw_aspect_candidates(
    sentences: Sequence[str],
    nlp: Any = None,
    *,
    batch_size: int = 64,
) -> Counter:
    """Extract core noun-chunk phrases from a corpus and count frequencies.

    For every spaCy noun chunk only tokens tagged NOUN or PROPN are kept and
    concatenated, e.g. ``"the beautiful screen" -> "screen"``.
    """
    nlp = nlp or get_nlp()
    raw_counts: Counter = Counter()
    texts = [str(s) for s in sentences if s is not None and str(s).strip()]
    for doc in nlp.pipe(texts, batch_size=batch_size):
        for chunk in doc.noun_chunks:
            core_tokens = [tok for tok in chunk if tok.pos_ in ASPECT_POS_TAGS]
            if not core_tokens:
                continue
            phrase = " ".join(tok.text.lower().strip() for tok in core_tokens)
            phrase = " ".join(phrase.split())
            if phrase:
                raw_counts[phrase] += 1
    return raw_counts


# ---------------------------------------------------------------------------
# Step 2: candidate filtering
# ---------------------------------------------------------------------------
def filter_candidate_aspects(
    raw_counts: Counter,
    nlp: Any = None,
    *,
    stop_words: Optional[Iterable[str]] = None,
    generic_terms: Optional[Iterable[str]] = None,
    min_length: int = MIN_ASPECT_LENGTH,
) -> Tuple[Counter, Dict[str, Any]]:
    """Filter raw candidates and return ``(filtered_counts, audit_report)``.

    A candidate is removed when it is a standard stop word, a generic domain
    term, has fewer than three characters, or lacks at least one letter.
    """
    nlp = nlp or get_nlp()
    stop = {w.lower() for w in (stop_words if stop_words is not None else nlp.Defaults.stop_words)}
    generic = {w.lower() for w in (generic_terms if generic_terms is not None else GENERIC_ASPECT_TERMS)}

    filtered: Counter = Counter()
    removed: Counter = Counter()
    removal_reasons: Dict[str, List[str]] = defaultdict(list)

    for phrase, count in raw_counts.items():
        normalized = " ".join(str(phrase).lower().split())
        if not normalized:
            continue
        if normalized in stop:
            removed[normalized] += count
            removal_reasons["stop_word"].append(normalized)
            continue
        if normalized in generic:
            removed[normalized] += count
            removal_reasons["generic_term"].append(normalized)
            continue
        if len(normalized) < min_length:
            removed[normalized] += count
            removal_reasons["too_short"].append(normalized)
            continue
        if not any(ch.isalpha() for ch in normalized):
            removed[normalized] += count
            removal_reasons["no_letters"].append(normalized)
            continue
        filtered[normalized] += count

    audit = {
        "raw_unique": len(raw_counts),
        "raw_mentions": int(sum(raw_counts.values())),
        "kept_unique": len(filtered),
        "kept_mentions": int(sum(filtered.values())),
        "removed_unique": len(removed),
        "removed_mentions": int(sum(removed.values())),
        "removed_by_reason": {
            reason: {
                "unique": len(set(terms)),
                "mentions": int(sum(raw_counts.get(t, 0) for t in set(terms))),
                "examples": sorted(set(terms))[:10],
            }
            for reason, terms in removal_reasons.items()
        },
    }
    return filtered, audit


# ---------------------------------------------------------------------------
# Step 3 & 4: clustering and lexicon finalisation
# ---------------------------------------------------------------------------
def _unit_vector(doc: Any) -> Optional[np.ndarray]:
    """Return the L2-normalised document vector, or None when unavailable."""
    vector = np.asarray(doc.vector, dtype=np.float64)
    if vector.size == 0:
        return None
    norm = float(np.linalg.norm(vector))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    return vector / norm


def cosine_similarity(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> float:
    """Cosine similarity of two pre-normalised vectors (0.0 if unavailable)."""
    if vec_a is None or vec_b is None:
        return 0.0
    return float(np.dot(vec_a, vec_b))


def are_similar_candidates(
    seed: str,
    other: str,
    seed_vec: Optional[np.ndarray],
    other_vec: Optional[np.ndarray],
    threshold: float = SIMILARITY_THRESHOLD,
) -> bool:
    """Hybrid similarity condition of Algorithm 1 (lines 17-21).

    Semantic condition: both phrases have vectors and cosine > threshold.
    Morphological condition: at least one phrase is multi-word AND one phrase
    is a substring of the other.
    """
    semantic = (
        seed_vec is not None
        and other_vec is not None
        and cosine_similarity(seed_vec, other_vec) > threshold
    )
    is_multiword = (" " in seed) or (" " in other)
    morphological = is_multiword and (seed in other or other in seed)
    return bool(semantic or morphological)


def build_aspect_lexicon(
    sentences: Sequence[str],
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    nlp: Any = None,
    *,
    include_diagnostics: bool = True,
) -> Dict[str, Any]:
    """Build the SP-ABSA aspect lexicon from raw corpus sentences.

    Returns a JSON-serialisable dictionary with ``metadata``, ``lexicon``
    (canonical -> list of cluster terms) and ``clusters`` (members with
    frequencies). The paper's threshold is 0.8 and is used as a strict ````
    greater-than```` comparison.
    """
    nlp = nlp or get_nlp()
    sentences = [str(s) for s in sentences if s is not None and str(s).strip()]
    if not sentences:
        return {
            "metadata": {
                "similarity_threshold": similarity_threshold,
                "corpus_sentences": 0,
                "spacy_model": SPACY_MODEL,
                "note": "Empty corpus: no lexicon was generated.",
            },
            "lexicon": {},
            "clusters": [],
        }

    raw_counts = extract_raw_aspect_candidates(sentences, nlp=nlp)
    filtered_counts, filter_audit = filter_candidate_aspects(raw_counts, nlp=nlp)
    if not filtered_counts:
        return {
            "metadata": {
                "similarity_threshold": similarity_threshold,
                "corpus_sentences": len(sentences),
                "spacy_model": SPACY_MODEL,
            },
            "lexicon": {},
            "clusters": [],
            "filtering": filter_audit,
        }

    # Frequency-descending order; alphabetical tie-break for determinism.
    ordered_terms = sorted(filtered_counts.keys(), key=lambda t: (-filtered_counts[t], t))

    # Pre-compute vectors for every unique candidate.
    term_vectors: Dict[str, Optional[np.ndarray]] = {}
    for term in ordered_terms:
        term_vectors[term] = _unit_vector(nlp(term))

    # Algorithm 1: single-pass clustering.
    processed: set[str] = set()
    raw_clusters: List[Tuple[str, List[str]]] = []
    for i, seed in enumerate(ordered_terms):
        if seed in processed:
            continue
        cluster = [seed]
        for j in range(i + 1, len(ordered_terms)):
            other = ordered_terms[j]
            if other in processed:
                continue
            if are_similar_candidates(
                seed,
                other,
                term_vectors.get(seed),
                term_vectors.get(other),
                threshold=similarity_threshold,
            ):
                cluster.append(other)
        processed.update(cluster)
        raw_clusters.append((seed, cluster))

    # Lexicon finalisation.
    lexicon: Dict[str, List[str]] = {}
    clusters: List[Dict[str, Any]] = []
    for seed, members in raw_clusters:
        canonical = max(members, key=lambda t: (filtered_counts[t], -ordered_terms.index(t)))
        # The seed is always the highest-ranked term, but max() above protects
        # the invariant if the ordering logic changes.
        members_sorted = sorted(members, key=lambda t: (-filtered_counts[t], t))
        lexicon[canonical] = sorted(members)
        clusters.append(
            {
                "canonical": canonical,
                "frequency": int(filtered_counts[canonical]),
                "total_frequency": int(sum(filtered_counts[m] for m in members)),
                "size": len(members),
                "members": [
                    {
                        "term": member,
                        "frequency": int(filtered_counts[member]),
                        "is_canonical": member == canonical,
                    }
                    for member in members_sorted
                ],
            }
        )

    clusters.sort(key=lambda c: (-c["frequency"], c["canonical"]))

    metadata: Dict[str, Any] = {
        "algorithm": "SP-ABSA Algorithm 1 (single-pass hybrid clustering)",
        "spacy_model": SPACY_MODEL,
        "similarity_threshold": float(similarity_threshold),
        "semantic_condition": "cosine similarity of spaCy word vectors > threshold",
        "morphological_condition": "at least one phrase is multi-word and one phrase is a substring of the other",
        "canonical_selection": "most frequent member in each cluster (alphabetical tie-break)",
        "min_aspect_length": MIN_ASPECT_LENGTH,
        "corpus_sentences": len(sentences),
        "canonical_aspects": len(lexicon),
        "lexicon_terms": int(sum(len(v) for v in lexicon.values())),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if include_diagnostics:
        metadata["filtering"] = filter_audit
        metadata["raw_unique_candidates"] = filter_audit["raw_unique"]
        metadata["filtered_unique_candidates"] = filter_audit["kept_unique"]

    return {"metadata": metadata, "lexicon": lexicon, "clusters": clusters}


def save_aspect_lexicon(lexicon_data: Dict[str, Any], path: Path | str = LEXICON_PATH) -> Path:
    """Save the lexicon artefact as UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lexicon_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_aspect_lexicon(path: Path | str = LEXICON_PATH) -> Dict[str, Any]:
    """Load a saved aspect lexicon JSON, accepting legacy plain mappings."""
    path = Path(path)
    if not path.exists():
        return {"metadata": {}, "lexicon": {}, "clusters": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "lexicon" in data:
        data.setdefault("metadata", {})
        data.setdefault("clusters", [])
        return data
    # Legacy format: {canonical: [members]}.
    if isinstance(data, dict):
        return {
            "metadata": {"format": "legacy"},
            "lexicon": data,
            "clusters": [
                {
                    "canonical": key,
                    "frequency": None,
                    "members": [{"term": m, "frequency": None, "is_canonical": m == key} for m in value],
                }
                for key, value in data.items()
            ],
        }
    raise ValueError(f"Unsupported aspect lexicon format in {path}")


def get_lexicon_mapping(lexicon_data: Dict[str, Any]) -> Dict[str, List[str]]:
    """Return the canonical -> members mapping from a lexicon artifact."""
    mapping = lexicon_data.get("lexicon", {}) if isinstance(lexicon_data, dict) else {}
    clean: Dict[str, List[str]] = {}
    for canonical, members in mapping.items():
        if isinstance(members, str):
            members = [members]
        clean[str(canonical)] = sorted({str(m) for m in members} | {str(canonical)})
    return clean


def build_lexicon_from_dataset(
    sentences: Sequence[str],
    *,
    save_path: Optional[Path | str] = LEXICON_PATH,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    nlp: Any = None,
) -> Dict[str, Any]:
    """Convenience wrapper: build, optionally save, and return the lexicon."""
    data = build_aspect_lexicon(
        sentences,
        similarity_threshold=similarity_threshold,
        nlp=nlp,
    )
    if save_path is not None:
        save_aspect_lexicon(data, save_path)
    return data
