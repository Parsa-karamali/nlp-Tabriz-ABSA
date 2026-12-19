"""NLTK VADER-based, two-stage sentiment analysis for SP-ABSA.

Stage 1 analyses the extracted attribute in isolation (including explicit
syntactic negation). If that score is neutral/ambiguous, Stage 2 analyses the
complete sentence context. Standard VADER compound thresholds (+/- 0.05) are
used for the final polarity label.
"""

from __future__ import annotations

import logging
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from config import (
    NEGATION_WORDS,
    NEGATIVE,
    NEUTRAL,
    NLTK_DATA_DIR,
    POSITIVE,
    VADER_NEGATIVE_THRESHOLD,
    VADER_POSITIVE_THRESHOLD,
)

logger = logging.getLogger(__name__)

# Subject dependency labels used to recognise an independent finite clause.
SUBJECT_DEPS = {"nsubj", "nsubjpass"}


def ensure_vader_resources() -> None:
    """Make the VADER lexicon available to NLTK in a private data directory.

    NLTK 3.10+ refuses to read data from a directory owned by or writable by
    another account. On hosted platforms the repository checkout is mounted
    from another owner, so the bundled ``data/nltk_data`` copy cannot be read
    directly. Copy the lexicon into a private per-user cache directory first
    (or download it there when no bundled copy exists).
    """
    import nltk

    bundled_dir = NLTK_DATA_DIR
    private_dir = Path.home() / ".cache" / "sp_absa" / "nltk_data"
    private_dir.mkdir(parents=True, exist_ok=True)
    target_dir = private_dir / "sentiment"
    target_zip = target_dir / "vader_lexicon.zip"

    def _make_private() -> None:
        # Hosted runtimes may use a permissive umask (e.g. 000); NLTK 3.10+
        # refuses any group/world-writable directory below the data root.
        for path, mode in (
            (private_dir, 0o700),
            (target_dir, 0o700),
        ):
            if path.is_dir():
                try:
                    path.chmod(mode)
                except OSError:  # pragma: no cover - non-POSIX platforms
                    pass
        if target_zip.is_file():
            try:
                target_zip.chmod(0o600)
            except OSError:  # pragma: no cover
                pass

    if not target_zip.is_file():
        bundled_zip = bundled_dir / "sentiment" / "vader_lexicon.zip"
        if bundled_zip.is_file():
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundled_zip, target_zip)
    _make_private()
    if str(private_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(private_dir))
    try:
        nltk.data.find("sentiment/vader_lexicon.zip", paths=[str(private_dir)])
        return
    except LookupError:
        pass
    logger.info("Downloading NLTK VADER lexicon into %s", private_dir)
    ok = nltk.download("vader_lexicon", download_dir=str(private_dir), quiet=True)
    if not ok:
        raise RuntimeError(
            "Could not download the NLTK VADER lexicon. Connect to the "
            "internet once or copy vader_lexicon.zip into data/nltk_data."
        )
    _make_private()


@lru_cache(maxsize=1)
def get_vader() -> Any:
    """Return a cached NLTK VADER ``SentimentIntensityAnalyzer``."""
    ensure_vader_resources()
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def compound_to_label(compound: float) -> str:
    """Map a VADER compound score to a standard polarity label."""
    if compound >= VADER_POSITIVE_THRESHOLD:
        return POSITIVE
    if compound <= VADER_NEGATIVE_THRESHOLD:
        return NEGATIVE
    return NEUTRAL


def is_negated_token(token: Any) -> Tuple[bool, Optional[str]]:
    """Detect syntactic/lexical negation in the scope of an attribute token.

    Checks the token itself, its parent (e.g. the modified noun for ``not a
    great screen``) and its grandparent (e.g. the copula for ``is not good`` or
    a conjoined predicate). A short preceding-token window is used as a
    conservative fallback for negation cues that spaCy attaches outside the
    immediate dependency neighbourhood.

    Returns ``(is_negated, cue_text)``.
    """
    if token is None:
        return False, None
    sent = token.sent
    sent_start = token.sent.start if hasattr(token.sent, "start") else 0

    def cue_in_children(node: Any) -> Optional[str]:
        for child in node.children:
            low = child.lower_
            if child.dep_ == "neg" or low in NEGATION_WORDS or low.endswith("n't"):
                return child.text
        return None

    # 1) Direct children of the attribute (e.g. "not sharp", "never good").
    cue = cue_in_children(token)
    if cue:
        return True, cue

    # 2) Children of its head (e.g. "is not good" where not attaches to is;
    #    "not a great screen" where not attaches to screen).
    head = token.head
    if head is not None and head != token:
        cue = cue_in_children(head)
        if cue:
            return True, cue
        # 3) Grandparent (shared negation on a higher predicate), but only when
        #    the intermediate head is part of the same predicate. If the head
        #    is a finite verb/AUX with its own subject ("... but the keyboard
        #    is comfortable"), it starts an independent clause and must not
        #    inherit negation from the previous clause's predicate.
        grand = head.head
        if grand is not None and grand != head:
            owns_clause = head.pos_ in {"VERB", "AUX"} and (
                any(child.dep_ in SUBJECT_DEPS for child in head.children)
                or head.dep_ in {"ccomp", "advcl", "parataxis", "relcl", "conj"}
            )
            if not owns_clause:
                cue = cue_in_children(grand)
                if cue:
                    return True, cue

    # 4) Conservative linear fallback: a negation cue immediately before the
    #    attribute (optionally one intensifier in between), without crossing
    #    punctuation or a clause boundary.
    local_index = token.i - sent_start
    window = 2
    for offset in range(1, window + 1):
        if local_index - offset < 0:
            break
        prev = sent[local_index - offset]
        if prev.is_punct or prev.lower_ in {",", ";", ":", "but", "however", "although", "though"}:
            break
        if prev.lower_ in NEGATION_WORDS or prev.lower_.endswith("n't") or prev.dep_ == "neg":
            return True, prev.text
        # Allow skipping a single intensifier/adverb such as "very".
        if prev.pos_ not in {"ADV", "INTJ"} and prev.dep_ not in {"advmod", "neg"}:
            break
    return False, None


def analyze_sentiment(
    attribute_text: str,
    full_context: str,
    negated: bool = False,
    *,
    analyzer: Any = None,
) -> Dict[str, Any]:
    """Perform the paper's two-stage VADER sentiment analysis.

    Parameters
    ----------
    attribute_text:
        The extracted opinion attribute in isolation.
    full_context:
        The complete (preprocessed) sentence.
    negated:
        Whether explicit negation was detected in the attribute's scope.

    Returns a dictionary with the final label, final compound score, stage used
    and intermediate scores for full explainability.
    """
    vader = analyzer or get_vader()
    attribute_text = str(attribute_text or "").strip()
    full_context = str(full_context or "").strip()

    stage1_text = f"not {attribute_text}" if negated else attribute_text
    stage1_scores = vader.polarity_scores(stage1_text)
    stage1_score = float(stage1_scores.get("compound", 0.0))
    final_score = stage1_score
    stage_used = "attribute"

    # Stage 2 is invoked when the isolated attribute sentiment is neutral or
    # ambiguous under VADER's standard neutral band (-0.05, 0.05).
    neutral_or_ambiguous = (
        VADER_NEGATIVE_THRESHOLD < stage1_score < VADER_POSITIVE_THRESHOLD
    )
    context_score: Optional[float] = float(vader.polarity_scores(full_context).get("compound", 0.0))
    if neutral_or_ambiguous and full_context:
        stage_used = "context"
        if abs(context_score) > abs(stage1_score):
            final_score = context_score

    label = compound_to_label(final_score)
    return {
        "sentiment": label,
        "score": round(float(final_score), 4),
        "stage": stage_used,
        "attribute_score": round(float(stage1_score), 4),
        "context_score": round(float(context_score), 4) if context_score is not None else 0.0,
        "stage1_text": stage1_text,
        "negated": bool(negated),
        "thresholds": {
            "positive": VADER_POSITIVE_THRESHOLD,
            "negative": VADER_NEGATIVE_THRESHOLD,
        },
    }


def clear_vader_cache() -> None:
    """Clear the cached VADER analyzer."""
    get_vader.cache_clear()
