"""Central configuration for the SP-ABSA research project.

All paths are derived from the location of this file so the complete project
folder can be moved or backed up as one self-contained directory.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
SRC_DIR: Path = PROJECT_ROOT / "src"
APP_DIR: Path = PROJECT_ROOT / "app"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
VISUALIZATIONS_DIR: Path = OUTPUTS_DIR / "visualizations"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# Dataset locations (SemEval-2014 laptop domain, ASTE-Data-V2 EMNLP-2020 release)
ASTE_14LAP_DIR: Path = RAW_DATA_DIR / "SemEval-Triplet-data" / "ASTE-Data-V2-EMNLP2020" / "14lap"
TRAIN_TRIPLETS_PATH: Path = RAW_DATA_DIR / "train_triplets.txt"
DEV_TRIPLETS_PATH: Path = RAW_DATA_DIR / "dev_triplets.txt"
TEST_TRIPLETS_PATH: Path = RAW_DATA_DIR / "test_triplets.txt"
SEMEVAL_2014_DIR: Path = RAW_DATA_DIR / "semeval2014"
SEMEVAL_TRAIN_XML: Path = SEMEVAL_2014_DIR / "Laptop_Train_v2.xml"
SEMEVAL_TEST_GOLD_XML: Path = SEMEVAL_2014_DIR / "Laptops_Test_Gold.xml"

SAMPLE_REVIEWS_PATH: Path = DATA_DIR / "sample_reviews.csv"
LEXICON_PATH: Path = DATA_DIR / "aspect_lexicon.json"
NLTK_DATA_DIR: Path = DATA_DIR / "nltk_data"
PROCESSED_TRAIN_JSON: Path = PROCESSED_DATA_DIR / "aste_14lap_train.json"
PROCESSED_DEV_JSON: Path = PROCESSED_DATA_DIR / "aste_14lap_dev.json"
PROCESSED_TEST_JSON: Path = PROCESSED_DATA_DIR / "aste_14lap_test.json"

TEST_CASES_PATH: Path = DATA_DIR / "test_sentences.json"
TEST_REPORT_PATH: Path = OUTPUTS_DIR / "test_report.json"
EVALUATION_REPORT_PATH: Path = OUTPUTS_DIR / "evaluation_report.json"
LEXICON_SUMMARY_PATH: Path = OUTPUTS_DIR / "lexicon_summary.json"

# ---------------------------------------------------------------------------
# Model / algorithm constants (matching the ICDMW 2025 paper)
# ---------------------------------------------------------------------------
SPACY_MODEL: str = "en_core_web_lg"
SIMILARITY_THRESHOLD: float = 0.8  # cosine similarity must be strictly > 0.8
MIN_ASPECT_LENGTH: int = 3
VADER_POSITIVE_THRESHOLD: float = 0.05
VADER_NEGATIVE_THRESHOLD: float = -0.05

ASPECT_POS_TAGS = {"NOUN", "PROPN"}
ATTRIBUTE_POS_TAGS = {"ADJ", "ADV", "VERB", "NOUN"}

# Terms filtered from candidate aspect lists (paper: generic domain terms).
GENERIC_ASPECT_TERMS = {
    "product",
    "products",
    "thing",
    "things",
    "stuff",
    "item",
    "items",
    "lot",
    "lots",
    "part",
    "parts",
    "bit",
    "bits",
    "way",
    "ways",
    "one",
    "ones",
    "something",
    "anything",
    "everything",
    "nothing",
    "someone",
    "anyone",
    "everyone",
    "people",
    "person",
    "time",
    "times",
    "day",
    "days",
    "year",
    "years",
    "month",
    "months",
    "week",
    "weeks",
    "use",
    "place",
    "point",
    "kind",
    "type",
    "sort",
    "review",
    "reviews",
}

# Six syntactic patterns of SP-ABSA (Table I of the paper).
PATTERN_NVA = "Noun-Verb-Adjective"
PATTERN_VAN = "Verb-Adjective-Noun"
PATTERN_NVA_ADV = "Noun-Verb-Adverb"
PATTERN_VERBLESS = "Verbless Fragment"
PATTERN_CONJOINED = "Conjoined Attributes"
PATTERN_VERB_OBJECT = "Verb-Object Relation"

PATTERN_NAMES = [
    PATTERN_NVA,
    PATTERN_VAN,
    PATTERN_NVA_ADV,
    PATTERN_VERBLESS,
    PATTERN_CONJOINED,
    PATTERN_VERB_OBJECT,
]

# Negation cues (syntactic `neg` dependency plus common lexical cues).
NEGATION_WORDS = {
    "not",
    "n't",
    "no",
    "never",
    "none",
    "nothing",
    "nobody",
    "nowhere",
    "neither",
    "nor",
    "without",
    "hardly",
    "barely",
    "scarcely",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "don't",
    "doesn't",
    "didn't",
    "can't",
    "cannot",
    "couldn't",
    "won't",
    "wouldn't",
    "shouldn't",
    "ain't",
}

# Sentiment labels
POSITIVE = "positive"
NEGATIVE = "negative"
NEUTRAL = "neutral"
SENTIMENT_LABELS = (POSITIVE, NEGATIVE, NEUTRAL)
