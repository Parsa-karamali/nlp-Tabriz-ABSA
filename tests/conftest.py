"""Shared pytest fixtures for the SP-ABSA test-suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from config import LEXICON_PATH  # noqa: E402
from sp_absa import SPABSAExtractor  # noqa: E402
from sp_absa.aspect_lexicon import load_aspect_lexicon  # noqa: E402
from sp_absa.baseline import DepRuleBaseline  # noqa: E402
from sp_absa.dependency_parser import get_nlp  # noqa: E402
from sp_absa.sentiment import get_vader  # noqa: E402


@pytest.fixture(scope="session")
def nlp():
    """Cached spaCy ``en_core_web_lg`` pipeline."""
    return get_nlp()


@pytest.fixture(scope="session")
def analyzer():
    """Cached NLTK VADER analyzer."""
    return get_vader()


@pytest.fixture(scope="session")
def lexicon_data():
    """Aspect lexicon built by ``scripts/build_lexicon.py``."""
    data = load_aspect_lexicon(LEXICON_PATH)
    if not data.get("lexicon"):
        pytest.fail(
            f"Aspect lexicon missing at {LEXICON_PATH}. Run scripts/build_lexicon.py first."
        )
    return data


@pytest.fixture(scope="session")
def extractor(nlp, analyzer, lexicon_data):
    """Shared SP-ABSA online extractor."""
    return SPABSAExtractor(lexicon_data, nlp=nlp, analyzer=analyzer)


@pytest.fixture(scope="session")
def baseline(nlp, analyzer):
    """Shared Dep-Rule baseline."""
    return DepRuleBaseline(nlp=nlp, analyzer=analyzer)
