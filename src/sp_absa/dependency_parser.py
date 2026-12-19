"""Cached spaCy parsing utilities for SP-ABSA.

The large English pipeline (``en_core_web_lg``) provides both dependency
parsing and the word vectors used by the offline term-clustering stage.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from config import SPACY_MODEL


@lru_cache(maxsize=2)
def get_nlp(model_name: str = SPACY_MODEL) -> Any:
    """Load and cache the spaCy pipeline, with an actionable error message."""
    import spacy

    try:
        return spacy.load(model_name)
    except OSError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            f"spaCy model '{model_name}' is not installed. Run:\n"
            f"    python -m spacy download {model_name}\n"
            f"(using the project's virtual environment)."
        ) from exc


def clear_nlp_cache() -> None:
    """Clear the cached spaCy pipeline (useful in tests)."""
    get_nlp.cache_clear()


def parse_text(text: str, *, model_name: str = SPACY_MODEL) -> Any:
    """Parse text with the cached spaCy pipeline."""
    return get_nlp(model_name)(text)
