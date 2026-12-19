"""Dep-Rule baseline used for the controlled comparison in the paper.

The baseline is a traditional dependency-rule extractor. It does **not** use
a pre-computed aspect lexicon and covers only two high-level structures:

1. Subject -> verb/AUX <- adjectival complement (``nsubj`` + ``acomp``/``attr``)
2. Adjectival modifier -> noun (``amod``)

SP-ABSA differs by using the offline aspect lexicon and all six pattern rules
(including adverbial, verbless, conjoined and verb-object constructions).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from config import SPACY_MODEL
from .dependency_parser import get_nlp
from .preprocessing import preprocess_text
from .sentiment import analyze_sentiment, get_vader, is_negated_token

logger = logging.getLogger(__name__)


def expand_aspect_phrase(token: Any) -> str:
    """Expand a noun token with its left compound children (e.g. battery life)."""
    compounds = [
        child
        for child in token.children
        if child.dep_ in {"compound", "compound:prt"} and child.i < token.i
    ]
    parts = sorted(compounds + [token], key=lambda t: t.i)
    phrase = " ".join(p.text.lower() for p in parts)
    return " ".join(phrase.split())


class DepRuleBaseline:
    """Traditional dependency-rule ABSA baseline."""

    def __init__(
        self,
        *,
        nlp: Any = None,
        analyzer: Any = None,
        model_name: str = SPACY_MODEL,
    ) -> None:
        self.nlp = nlp or get_nlp(model_name)
        self.analyzer = analyzer or get_vader()
        self.model_name = model_name

    def extract(self, text: Optional[str]) -> List[Dict[str, Any]]:
        """Extract baseline triplets from a sentence."""
        if text is None:
            return []
        original_text = str(text).strip()
        if not original_text:
            return []
        processed = preprocess_text(original_text)
        if not processed:
            return []

        doc = self.nlp(processed)
        sentences = list(doc.sents)
        original_sentences: Optional[List[str]] = None
        if len(sentences) > 1:
            try:
                original_doc = self.nlp(original_text)
                original_sentences = [s.text.strip() for s in original_doc.sents]
                if len(original_sentences) != len(sentences):
                    original_sentences = None
            except Exception:  # pragma: no cover
                original_sentences = None

        triplets: List[Dict[str, Any]] = []
        for sent_index, sent in enumerate(sentences):
            if original_sentences is not None:
                sentence_display = original_sentences[sent_index]
            elif len(sentences) == 1:
                sentence_display = original_text
            else:
                sentence_display = sent.text.strip()

            # Pattern 1: subject + copula/verb + adjective complement/attribute.
            for token in sent:
                if token.dep_ not in {"acomp", "attr"} or token.pos_ != "ADJ":
                    continue
                head = token.head
                if head is None or head.pos_ not in {"AUX", "VERB"}:
                    continue
                subjects = [
                    child
                    for child in head.children
                    if child.dep_ in {"nsubj", "nsubjpass"} and child.pos_ in {"NOUN", "PROPN", "PRON"}
                ]
                for subject in subjects:
                    aspect = expand_aspect_phrase(subject)
                    if not aspect or aspect in {"it", "this", "that", "they", "he", "she"}:
                        continue
                    triplets.append(
                        self._build_triplet(
                            aspect=aspect,
                            attr=token,
                            pattern="Dep-Rule: nsubj-acomp",
                            sentence_display=sentence_display,
                            sent=sent,
                            original_text=original_text,
                        )
                    )

            # Pattern 2: adjectival modifier of a noun.
            for token in sent:
                if token.dep_ != "amod" or token.pos_ != "ADJ":
                    continue
                head = token.head
                if head is None or head.pos_ not in {"NOUN", "PROPN"}:
                    continue
                aspect = expand_aspect_phrase(head)
                if not aspect:
                    continue
                triplets.append(
                    self._build_triplet(
                        aspect=aspect,
                        attr=token,
                        pattern="Dep-Rule: amod",
                        sentence_display=sentence_display,
                        sent=sent,
                        original_text=original_text,
                    )
                )

        return self._deduplicate(triplets)

    def _build_triplet(
        self,
        *,
        aspect: str,
        attr: Any,
        pattern: str,
        sentence_display: str,
        sent: Any,
        original_text: str,
    ) -> Dict[str, Any]:
        negated, neg_cue = is_negated_token(attr)
        sentiment_info = analyze_sentiment(
            attr.text, sent.text, negated=negated, analyzer=self.analyzer
        )
        return {
            "aspect": aspect.lower(),
            "aspect_surface": aspect.lower(),
            "attribute": attr.text.lower(),
            "sentiment": sentiment_info["sentiment"],
            "score": sentiment_info["score"],
            "pattern": pattern,
            "pattern_function": "dep_rule_baseline",
            "negated": bool(negated),
            "negation_cue": neg_cue,
            "sentence": sentence_display,
            "processed_sentence": sent.text.strip(),
            "source_text": original_text,
            "attribute_index": int(attr.i),
            "attribute_pos": attr.pos_,
            "attribute_dep": attr.dep_,
            "dependency_explanation": (
                f"Dep-Rule matched {pattern}: attribute {attr.text!r} ({attr.dep_}) "
                f"is linked to {attr.head.text!r} ({attr.head.pos_})."
            ),
            "explanation": (
                f"Dep-Rule matched {pattern}: attribute {attr.text!r} ({attr.dep_}) "
                f"is linked to {attr.head.text!r} ({attr.head.pos_})."
                + (f" Negation cue {neg_cue!r} detected." if negated else "")
            ),
            "sentiment_stage": sentiment_info["stage"],
            "attribute_score": sentiment_info["attribute_score"],
            "context_score": sentiment_info["context_score"],
            "stage1_text": sentiment_info["stage1_text"],
        }

    @staticmethod
    def _deduplicate(triplets: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        unique: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, str, str]] = set()
        for triplet in triplets:
            key = (triplet["aspect"], triplet["attribute"], triplet["sentiment"])
            if key in seen:
                continue
            seen.add(key)
            unique.append(triplet)
        return unique


def dep_rule_baseline_analysis(
    text: str,
    *,
    nlp: Any = None,
    analyzer: Any = None,
) -> List[Dict[str, Any]]:
    """Functional wrapper for the Dep-Rule baseline."""
    return DepRuleBaseline(nlp=nlp, analyzer=analyzer).extract(text)


__all__ = ["DepRuleBaseline", "dep_rule_baseline_analysis", "expand_aspect_phrase"]
