"""Dataset loaders and annotation-format inspection for SP-ABSA.

Two annotation families are handled:

* **ASTE-Data-V2 (EMNLP 2020)** ``*_triplets.txt`` files in the format
  ``sentence####[([aspect indices], [opinion indices], 'POS'), ...]``.
  These provide aspect, opinion/attribute and sentiment for every triplet and
  are the data used by the paper's official notebook (train_triplets.txt).
* **SemEval-2014 Task 4 XML** laptop annotations. These contain aspect terms
  and aspect-term polarities, but no opinion/attribute spans. The inspection
  helper documents why they cannot be converted into triplets without
  inventing attribute labels.
"""

from __future__ import annotations

import ast
import json
import logging
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from config import (
    ASTE_14LAP_DIR,
    DEV_TRIPLETS_PATH,
    LEXICON_PATH,
    TEST_TRIPLETS_PATH,
    TRAIN_TRIPLETS_PATH,
)

logger = logging.getLogger(__name__)

SENTIMENT_MAP = {
    "POS": "positive",
    "POSITIVE": "positive",
    "NEG": "negative",
    "NEGATIVE": "negative",
    "NEU": "neutral",
    "NEUTRAL": "neutral",
}

# Populated by ``parse_aste_triplets`` so the companion ``_with_diagnostics``
# function can report skipped lines / annotations without parsing twice.
_LAST_DIAGNOSTICS: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# ASTE triplet files (xuuuluuu/SemEval-Triplet-data, ASTE-Data-V2-EMNLP2020)
# ---------------------------------------------------------------------------
def parse_aste_triplets(
    filepath: Path | str,
    *,
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Parse an ASTE-Data-V2 triplet file into structured records.

    Each returned record contains the original whitespace-tokenised sentence,
    its gold triplets as ``(aspect, attribute, sentiment)`` tuples and the
    detailed annotations with token indices. The parser never invents an
    annotation: malformed lines or out-of-range indices are skipped (or raise
    in ``strict`` mode) and counted in the parse diagnostics.
    """
    path = Path(filepath)
    records: List[Dict[str, Any]] = []
    diagnostics: Dict[str, Any] = {
        "file": str(path),
        "lines_read": 0,
        "labeled_lines": 0,
        "skipped_lines": 0,
        "skipped_annotations": 0,
        "total_triplets": 0,
    }
    if not path.exists():
        raise FileNotFoundError(
            f"Triplet dataset not found: {path}. See data/raw/README.md for the "
            "source and placement instructions."
        )

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            diagnostics["lines_read"] += 1
            if "####" not in line:
                diagnostics["skipped_lines"] += 1
                if strict:
                    raise ValueError(f"Line {line_no}: missing '####' separator")
                continue

            text_part, label_part = line.rsplit("####", 1)
            tokens = text_part.split()
            try:
                labels = ast.literal_eval(label_part.strip())
            except (ValueError, SyntaxError) as exc:
                diagnostics["skipped_lines"] += 1
                if strict:
                    raise ValueError(f"Line {line_no}: invalid label literal: {exc}") from exc
                logger.warning("Skipping unparsable labels on line %s: %s", line_no, exc)
                continue

            if not isinstance(labels, (list, tuple)):
                diagnostics["skipped_lines"] += 1
                if strict:
                    raise ValueError(f"Line {line_no}: labels are not a list")
                continue

            annotations: List[Dict[str, Any]] = []
            ground_truths: List[Tuple[str, str, str]] = []
            for label_tuple in labels:
                if not isinstance(label_tuple, (list, tuple)) or len(label_tuple) != 3:
                    diagnostics["skipped_annotations"] += 1
                    if strict:
                        raise ValueError(f"Line {line_no}: annotation is not a triplet: {label_tuple!r}")
                    continue
                aspect_indices, opinion_indices, raw_sentiment = label_tuple
                if isinstance(aspect_indices, int):
                    aspect_indices = [aspect_indices]
                if isinstance(opinion_indices, int):
                    opinion_indices = [opinion_indices]
                try:
                    aspect_idx = sorted(int(i) for i in aspect_indices)
                    opinion_idx = sorted(int(i) for i in opinion_indices)
                except (TypeError, ValueError):
                    diagnostics["skipped_annotations"] += 1
                    if strict:
                        raise ValueError(f"Line {line_no}: non-integer token index in {label_tuple!r}")
                    continue
                if not aspect_idx or not opinion_idx:
                    diagnostics["skipped_annotations"] += 1
                    continue
                if any(i < 0 or i >= len(tokens) for i in aspect_idx + opinion_idx):
                    diagnostics["skipped_annotations"] += 1
                    if strict:
                        raise ValueError(f"Line {line_no}: token index out of range in {label_tuple!r}")
                    logger.warning("Skipping out-of-range indices on line %s: %s", line_no, label_tuple)
                    continue

                sentiment = SENTIMENT_MAP.get(str(raw_sentiment).strip().upper())
                if sentiment is None:
                    diagnostics["skipped_annotations"] += 1
                    if strict:
                        raise ValueError(f"Line {line_no}: unknown sentiment {raw_sentiment!r}")
                    continue

                aspect_text = " ".join(tokens[i] for i in aspect_idx).lower().strip()
                opinion_text = " ".join(tokens[i] for i in opinion_idx).lower().strip()
                if not aspect_text or not opinion_text:
                    diagnostics["skipped_annotations"] += 1
                    continue

                annotations.append(
                    {
                        "aspect": aspect_text,
                        "attribute": opinion_text,
                        "sentiment": sentiment,
                        "aspect_indices": aspect_idx,
                        "opinion_indices": opinion_idx,
                        "raw_sentiment": raw_sentiment,
                    }
                )
                ground_truths.append((aspect_text, opinion_text, sentiment))

            if annotations:
                records.append(
                    {
                        "id": f"{path.stem}-{line_no}",
                        "line_no": line_no,
                        "sentence": text_part.strip(),
                        "tokens": tokens,
                        "ground_truths": ground_truths,
                        "annotations": annotations,
                    }
                )
                diagnostics["labeled_lines"] += 1
                diagnostics["total_triplets"] += len(ground_truths)
            else:
                diagnostics["skipped_lines"] += 1

    logger.info(
        "Parsed %s sentences / %s triplets from %s (skipped %s lines, %s annotations)",
        len(records),
        diagnostics["total_triplets"],
        path.name,
        diagnostics["skipped_lines"],
        diagnostics["skipped_annotations"],
    )
    _LAST_DIAGNOSTICS.clear()
    _LAST_DIAGNOSTICS.update(diagnostics)
    return records


def parse_aste_triplets_with_diagnostics(
    filepath: Path | str,
    *,
    strict: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse ASTE data and also return parser diagnostics."""
    path = Path(filepath)
    records = parse_aste_triplets(path, strict=strict)
    raw = dict(_LAST_DIAGNOSTICS)
    diagnostics = {
        "file": raw.get("file", str(path)),
        "file_name": path.name,
        "lines_read": raw.get("lines_read", 0),
        "skipped_lines": raw.get("skipped_lines", 0),
        "skipped_annotations": raw.get("skipped_annotations", 0),
        "sentences": len(records),
        "triplets": int(raw.get("total_triplets", sum(len(r["ground_truths"]) for r in records))),
        "sentences_with_multiple_triplets": int(
            sum(1 for r in records if len(r["ground_truths"]) > 1)
        ),
        "sentiment_counts": dict(
            Counter(s for r in records for (_, _, s) in r["ground_truths"])
        ),
    }
    return records, diagnostics


def load_aste_train(filepath: Path | str = TRAIN_TRIPLETS_PATH) -> List[Dict[str, Any]]:
    """Load the SemEval-2014 laptop *train* triplet split (ASTE-Data-V2)."""
    return parse_aste_triplets(filepath)


def load_aste_dev(filepath: Path | str = DEV_TRIPLETS_PATH) -> List[Dict[str, Any]]:
    """Load the SemEval-2014 laptop *dev* triplet split (ASTE-Data-V2)."""
    return parse_aste_triplets(filepath)


def load_aste_test(filepath: Path | str = TEST_TRIPLETS_PATH) -> List[Dict[str, Any]]:
    """Load the SemEval-2014 laptop *test* triplet split (ASTE-Data-V2)."""
    return parse_aste_triplets(filepath)


def load_lexicon_corpus(
    split: str = "all",
    *,
    data_dir: Path | str = ASTE_14LAP_DIR,
) -> List[str]:
    """Return raw sentences used to build the offline aspect lexicon.

    ``split`` is one of ``"train"``, ``"dev"``, ``"test"`` or ``"all"``.
    """
    data_dir = Path(data_dir)
    mapping = {
        "train": ["train_triplets.txt"],
        "dev": ["dev_triplets.txt"],
        "test": ["test_triplets.txt"],
        "all": ["train_triplets.txt", "dev_triplets.txt", "test_triplets.txt"],
    }
    if split not in mapping:
        raise ValueError(f"split must be one of {sorted(mapping)}, got {split!r}")
    sentences: List[str] = []
    for name in mapping[split]:
        path = data_dir / name
        if not path.exists():
            continue
        for record in parse_aste_triplets(path):
            sentences.append(record["sentence"])
    return sentences


def sentence_texts(records: Sequence[Dict[str, Any]]) -> List[str]:
    """Extract the sentence strings from parsed dataset records."""
    return [record["sentence"] for record in records]


def save_processed_split(records: Sequence[Dict[str, Any]], path: Path | str) -> Path:
    """Persist parsed records as JSON for reproducible downstream use."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialisable = []
    for record in records:
        item = dict(record)
        item["ground_truths"] = [list(t) for t in record["ground_truths"]]
        serialisable.append(item)
    path.write_text(json.dumps(serialisable, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# SemEval-2014 Task 4 XML (annotation inspection and compatibility)
# ---------------------------------------------------------------------------
def parse_semeval_xml(filepath: Path | str) -> Dict[str, Any]:
    """Parse a SemEval-2014 Task 4 ABSA XML file.

    Returns sentence texts together with aspect terms, their offsets, their
    aspect-term polarities and (when present) aspect categories. No opinion or
    attribute span is present in this annotation standard.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"SemEval XML not found: {path}")
    tree = ET.parse(path)
    root = tree.getroot()
    sentences: List[Dict[str, Any]] = []
    term_polarities: Counter = Counter()
    category_polarities: Counter = Counter()

    for sentence_elem in root.iter("sentence"):
        text_elem = sentence_elem.find("text")
        text = (text_elem.text or "") if text_elem is not None else ""
        aspect_terms: List[Dict[str, Any]] = []
        for term_elem in sentence_elem.iter("aspectTerm"):
            term = term_elem.attrib.get("term", "")
            polarity = term_elem.attrib.get("polarity", "")
            aspect_terms.append(
                {
                    "term": term,
                    "polarity": polarity,
                    "from": _safe_int(term_elem.attrib.get("from")),
                    "to": _safe_int(term_elem.attrib.get("to")),
                }
            )
            term_polarities[polarity] += 1
        aspect_categories: List[Dict[str, Any]] = []
        for cat_elem in sentence_elem.iter("aspectCategory"):
            category = cat_elem.attrib.get("category", "")
            polarity = cat_elem.attrib.get("polarity", "")
            aspect_categories.append({"category": category, "polarity": polarity})
            category_polarities[polarity] += 1
        sentences.append(
            {
                "id": sentence_elem.attrib.get("id", ""),
                "text": text,
                "aspect_terms": aspect_terms,
                "aspect_categories": aspect_categories,
            }
        )

    return {
        "file": str(path),
        "file_name": path.name,
        "sentence_count": len(sentences),
        "aspect_term_count": int(sum(term_polarities.values())),
        "aspect_term_polarities": dict(term_polarities),
        "aspect_category_count": int(sum(category_polarities.values())),
        "aspect_category_polarities": dict(category_polarities),
        "attribute_annotation_present": False,
        "sentences": sentences,
    }


def evaluate_dataset_integrity(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarise parsed records and flag duplicate sentence text.

    ASTE datasets occasionally repeat sentence strings with different
    annotation lines. The counts are reported so evaluation documentation can
    state exactly how many sentences/triplets were evaluated.
    """
    sentences = [r.get("sentence", "") for r in records]
    unique_sentences = set(sentences)
    triplets = [t for r in records for t in r.get("ground_truths", [])]
    sentiment_counts = Counter(str(t[2]) for t in triplets)
    empty_records = sum(1 for r in records if not r.get("ground_truths"))
    return {
        "sentences": len(records),
        "unique_sentences": len(unique_sentences),
        "duplicate_sentences": len(records) - len(unique_sentences),
        "triplets": len(triplets),
        "empty_annotation_records": int(empty_records),
        "sentiment_counts": dict(sentiment_counts),
    }


def _safe_int(value: Optional[str]) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def inspect_semeval_compatibility(xml_path: Path | str) -> Dict[str, Any]:
    """Document whether a SemEval XML file can be converted to triplets.

    The SemEval-2014 Task 4 annotation layers are aspect terms and aspect-term
    polarity (plus aspect categories/polarity for restaurants). There is no
    opinion/attribute span layer, so a (aspect, attribute, sentiment) triplet
    cannot be constructed without fabricating the attribute field. This
    function returns a machine-readable compatibility verdict.
    """
    try:
        parsed = parse_semeval_xml(xml_path)
    except FileNotFoundError as exc:
        return {
            "available": False,
            "file": str(xml_path),
            "error": str(exc),
            "can_convert_to_triplets": False,
        }

    sample = next((s for s in parsed["sentences"] if s["aspect_terms"]), None)
    return {
        "available": True,
        "file": parsed["file"],
        "file_name": parsed["file_name"],
        "sentence_count": parsed["sentence_count"],
        "aspect_term_count": parsed["aspect_term_count"],
        "aspect_term_polarities": parsed["aspect_term_polarities"],
        "aspect_category_count": parsed["aspect_category_count"],
        "annotation_layers": [
            "aspectTerms (term, from, to, polarity)",
            *(["aspectCategories (category, polarity)"] if parsed["aspect_category_count"] else []),
        ],
        "attribute_annotation_present": False,
        "can_convert_to_triplets": False,
        "reason": (
            "SemEval-2014 Task 4 annotates aspect terms, aspect-term polarity and "
            "(for restaurants) aspect categories, but it does not annotate opinion/"
            "attribute spans. Constructing [Aspect, Attribute, Sentiment] triplets "
            "would require fabricating the Attribute field, which this project does "
            "not do. Triplet evaluation therefore uses the ASTE-Data-V2 SemEval-2014 "
            "laptop files, where opinion spans were separately annotated (Fan et al., "
            "2019) and sentiment is aligned to each aspect-opinion pair."
        ),
        "sample_sentence": {
            "id": sample["id"],
            "text": sample["text"],
            "aspect_terms": sample["aspect_terms"],
        }
        if sample
        else None,
    }
