"""Text preprocessing for the SP-ABSA online pipeline.

Implements the preprocessing steps stated in the paper: lowercasing, URL
removal, pronoun standardisation, punctuation normalisation and whitespace
normalisation.
"""

from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MULTI_PUNCT_RE = re.compile(r"([!?.,;:])\1+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PRONOUN_IT_RE = re.compile(r"\bit\b", flags=re.IGNORECASE)


def normalize_punctuation(text: str) -> str:
    """Normalise unicode punctuation and collapse repeated punctuation."""
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = _MULTI_PUNCT_RE.sub(r"\1", text)
    return text


def remove_urls(text: str) -> str:
    """Remove URLs and web addresses."""
    return _URL_RE.sub(" ", text)


def standardize_pronouns(text: str) -> str:
    """Standardise the pronoun *it* to the domain target ``the product``.

    The paper's example is changing 'it' to 'the product'. Only the standalone
    pronoun is replaced; contractions such as ``it's`` are expanded first so
    that the pronoun is still handled consistently.
    """
    text = re.sub(r"\bit's\b", "it is", text, flags=re.IGNORECASE)
    text = re.sub(r"\bIt's\b", "it is", text)
    return _PRONOUN_IT_RE.sub("the product", text)


def preprocess_text(text: str, *, pronoun_standardization: bool = True) -> str:
    """Return the cleaned text used by the spaCy dependency parser.

    Steps (in order): lowercase, URL removal, punctuation normalisation,
    pronoun standardisation, whitespace normalisation.
    """
    if text is None:
        return ""
    cleaned = str(text).lower().strip()
    if not cleaned:
        return ""
    cleaned = remove_urls(cleaned)
    cleaned = normalize_punctuation(cleaned)
    if pronoun_standardization:
        cleaned = standardize_pronouns(cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned
