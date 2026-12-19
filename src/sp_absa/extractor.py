"""Stage 2 of SP-ABSA: online lexicon-driven triplet extraction.

Pipeline (paper Section IV-B):
preprocess -> dependency parse -> PhraseMatcher aspect identification ->
six rule-based pattern checkers -> two-stage VADER sentiment analysis.

The extractor is deterministic and interpretable: every output triplet carries
its matched rule, dependency explanation, negation status and sentiment-stage
scores.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from spacy.matcher import PhraseMatcher

from config import (
    ASPECT_POS_TAGS,
    ATTRIBUTE_POS_TAGS,
    LEXICON_PATH,
    SPACY_MODEL,
)
from .aspect_lexicon import get_lexicon_mapping, load_aspect_lexicon
from .dependency_parser import get_nlp
from .pattern_checkers import (
    PATTERN_CHECKER_NAMES,
    explain_pattern_match,
    match_pattern,
)
from .preprocessing import preprocess_text
from .sentiment import analyze_sentiment, get_vader, is_negated_token

logger = logging.getLogger(__name__)


class SPABSAExtractor:
    """Online SP-ABSA triplet extractor built around a pre-computed lexicon."""

    def __init__(
        self,
        aspect_lexicon: Any,
        *,
        nlp: Any = None,
        analyzer: Any = None,
        model_name: str = SPACY_MODEL,
    ) -> None:
        self.nlp = nlp or get_nlp(model_name)
        self.analyzer = analyzer or get_vader()
        self.model_name = model_name
        self.lexicon_data: Dict[str, Any] = (
            aspect_lexicon
            if isinstance(aspect_lexicon, dict) and "lexicon" in aspect_lexicon
            else {"metadata": {}, "lexicon": aspect_lexicon or {}, "clusters": []}
        )
        self.lexicon: Dict[str, List[str]] = get_lexicon_mapping(self.lexicon_data)
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.match_id_to_canonical: Dict[int, str] = {}
        self._build_matcher()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _build_matcher(self) -> None:
        """Register every lexicon member with PhraseMatcher.

        Patterns are grouped under their canonical aspect. PhraseMatcher finds
        all surface terms in one pass and the match ID maps each hit back to
        the canonical aspect.
        """
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.match_id_to_canonical = {}
        for canonical, members in self.lexicon.items():
            terms = sorted({str(m).strip().lower() for m in members if str(m).strip()})
            if canonical.lower() not in terms:
                terms.append(canonical.lower())
            patterns = []
            for term in terms:
                doc = self.nlp.make_doc(term)
                if len(doc) > 0:
                    patterns.append(doc)
            if not patterns:
                continue
            key = f"SP_ABSA_ASPECT::{canonical}"
            self.matcher.add(key, patterns)
            self.match_id_to_canonical[self.nlp.vocab.strings[key]] = canonical

    @classmethod
    def from_json(
        cls,
        path: Path | str = LEXICON_PATH,
        *,
        nlp: Any = None,
        analyzer: Any = None,
    ) -> "SPABSAExtractor":
        """Instantiate the extractor from a saved aspect lexicon JSON."""
        data = load_aspect_lexicon(path)
        if not data.get("lexicon"):
            raise ValueError(
                f"Aspect lexicon at {path} is empty or missing. Build it first with "
                "`python scripts/build_lexicon.py`."
            )
        return cls(data, nlp=nlp, analyzer=analyzer)

    # ------------------------------------------------------------------
    # Aspect matching
    # ------------------------------------------------------------------
    def match_aspects(self, doc: Any) -> List[Dict[str, Any]]:
        """Return non-overlapping lexicon aspect matches for a parsed doc.

        Longer matches win over shorter overlapping ones (e.g. "battery life"
        is preferred over "battery" when both are in the lexicon).
        """
        raw_matches: List[Dict[str, Any]] = []
        for match_id, start, end in self.matcher(doc):
            canonical = self.match_id_to_canonical.get(match_id)
            if canonical is None:
                continue
            span = doc[start:end]
            # The lexicon stores surface forms whose tokens were nominal in the
            # offline corpus. The same spelling can be non-nominal here (e.g.
            # the member "great laptop" is an adjective + noun in "It is a
            # great laptop", and "good" is an ADJ in "The screen is good").
            # A lexicon mention counts only when every content token in the
            # span is nominal in the sentence being analysed; the single-token
            # noun member (e.g. "laptop") still matches on its own.
            nominal_tokens = [
                tok for tok in span if not tok.is_space and not tok.is_punct
            ]
            if not nominal_tokens or any(
                tok.pos_ not in ASPECT_POS_TAGS for tok in nominal_tokens
            ):
                continue
            root = span.root
            raw_matches.append(
                {
                    "canonical": canonical,
                    "span": span,
                    "start": start,
                    "end": end,
                    "surface": span.text.lower(),
                    "root": root,
                }
            )
        # Prefer longer spans, then leftmost, then alphabetical canonical.
        raw_matches.sort(key=lambda m: (-(m["end"] - m["start"]), m["start"], m["canonical"]))
        selected: List[Dict[str, Any]] = []
        for candidate in raw_matches:
            overlaps = any(
                candidate["start"] < existing["end"] and existing["start"] < candidate["end"]
                for existing in selected
            )
            if not overlaps:
                selected.append(candidate)
        selected.sort(key=lambda m: (m["start"], m["end"]))
        return selected

    # ------------------------------------------------------------------
    # Main extraction
    # ------------------------------------------------------------------
    def extract(self, text: Optional[str]) -> List[Dict[str, Any]]:
        """Extract SP-ABSA triplets from a sentence (or short multi-sentence text)."""
        if text is None:
            return []
        original_text = str(text).strip()
        if not original_text or not self.lexicon:
            return []

        processed_text = preprocess_text(original_text)
        if not processed_text:
            return []

        doc = self.nlp(processed_text)
        sentences = list(doc.sents)
        if not sentences:
            return []

        # Preserve original casing for single-sentence inputs; for multi-sentence
        # inputs align original spaCy sentence spans when counts allow.
        original_sentences: Optional[List[str]] = None
        if len(sentences) > 1:
            try:
                original_doc = self.nlp(original_text)
                original_sentences = [s.text.strip() for s in original_doc.sents]
                if len(original_sentences) != len(sentences):
                    original_sentences = None
            except Exception:  # pragma: no cover - defensive alignment fallback
                original_sentences = None

        accepted_aspects = self.match_aspects(doc)
        aspects_by_sentence: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for aspect in accepted_aspects:
            root = aspect["root"]
            sent = root.sent
            aspects_by_sentence.setdefault((sent.start, sent.end), []).append(aspect)

        triplets: List[Dict[str, Any]] = []
        for sent_index, sent in enumerate(sentences):
            sent_aspects = aspects_by_sentence.get((sent.start, sent.end), [])
            if not sent_aspects:
                continue

            aspect_token_indices = {
                idx
                for aspect in sent_aspects
                for idx in range(aspect["start"], aspect["end"])
            }
            candidate_attributes = [
                tok
                for tok in sent
                if tok.i not in aspect_token_indices
                and tok.pos_ in ATTRIBUTE_POS_TAGS
                and not tok.is_punct
                and not tok.is_space
            ]

            if original_sentences is not None:
                sentence_display = original_sentences[sent_index]
            elif len(sentences) == 1:
                sentence_display = original_text
            else:
                sentence_display = sent.text.strip()

            # Track (aspect root index, attribute index) pairs to avoid a pair
            # matching the same pattern twice; final triplet dedup happens below.
            for aspect in sent_aspects:
                aspect_root = aspect["root"]
                for attr in candidate_attributes:
                    if attr.i == aspect_root.i:
                        continue
                    pattern_name = match_pattern(aspect_root, attr)
                    if pattern_name is None:
                        continue

                    negated, neg_cue = is_negated_token(attr)
                    sentiment_info = analyze_sentiment(
                        attr.text,
                        sent.text,
                        negated=negated,
                        analyzer=self.analyzer,
                    )
                    dependency_explanation = explain_pattern_match(pattern_name, aspect_root, attr)
                    negation_note = (
                        f" Explicit negation cue {neg_cue!r} was found in the attribute's "
                        f"syntactic scope and applied before scoring."
                        if negated
                        else " No syntactic negation cue was found in the attribute's scope."
                    )
                    full_explanation = dependency_explanation + negation_note

                    triplets.append(
                        {
                            "aspect": aspect["canonical"],
                            "aspect_surface": aspect["surface"],
                            "attribute": attr.text.lower(),
                            "sentiment": sentiment_info["sentiment"],
                            "score": sentiment_info["score"],
                            "pattern": pattern_name,
                            "pattern_function": PATTERN_CHECKER_NAMES.get(pattern_name, ""),
                            "negated": bool(negated),
                            "negation_cue": neg_cue,
                            "sentence": sentence_display,
                            "processed_sentence": sent.text.strip(),
                            "source_text": original_text,
                            "aspect_start": int(aspect["start"]),
                            "aspect_end": int(aspect["end"]),
                            "attribute_index": int(attr.i),
                            "sentence_start": int(sent.start),
                            "aspect_local_start": int(aspect["start"] - sent.start),
                            "aspect_local_end": int(aspect["end"] - sent.start),
                            "attribute_local_index": int(attr.i - sent.start),
                            "attribute_pos": attr.pos_,
                            "attribute_dep": attr.dep_,
                            "dependency_explanation": dependency_explanation,
                            "explanation": full_explanation,
                            "sentiment_stage": sentiment_info["stage"],
                            "attribute_score": sentiment_info["attribute_score"],
                            "context_score": sentiment_info["context_score"],
                            "stage1_text": sentiment_info["stage1_text"],
                        }
                    )

        return self._deduplicate(triplets)

    @staticmethod
    def _deduplicate(triplets: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate triplets while preserving first-occurrence order."""
        unique: List[Dict[str, Any]] = []
        seen: set[Tuple[str, str, str]] = set()
        for triplet in triplets:
            key = (triplet["aspect"], triplet["attribute"], triplet["sentiment"])
            if key in seen:
                continue
            seen.add(key)
            unique.append(triplet)
        return unique


# ---------------------------------------------------------------------------
# Convenience functional API
# ---------------------------------------------------------------------------
def sp_absa_analysis_with_lexicon(
    text: str,
    aspect_lexicon: Dict[str, Any],
    *,
    nlp: Any = None,
    analyzer: Any = None,
) -> List[Dict[str, Any]]:
    """Functional wrapper around :class:`SPABSAExtractor`."""
    extractor = SPABSAExtractor(aspect_lexicon, nlp=nlp, analyzer=analyzer)
    return extractor.extract(text)


def triplet_to_tuple(triplet: Dict[str, Any]) -> Tuple[str, str, str]:
    """Convert an extracted triplet dictionary to an evaluation tuple."""
    return (triplet["aspect"], triplet["attribute"], triplet["sentiment"])


def extractor_to_tuples(triplets: Iterable[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """Convert an iterable of extracted triplets to evaluation tuples."""
    return [triplet_to_tuple(t) for t in triplets]


__all__ = [
    "SPABSAExtractor",
    "sp_absa_analysis_with_lexicon",
    "triplet_to_tuple",
    "extractor_to_tuples",
]
