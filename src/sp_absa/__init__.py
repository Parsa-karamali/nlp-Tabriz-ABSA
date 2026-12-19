"""SP-ABSA: Syntactic Pattern Aspect-Based Sentiment Analysis.

A transparent, lexicon-driven research implementation of the ICDMW 2025 paper
"Beyond Benchmarks: Interpretable Aspect-Based Sentiment Analysis for
Actionable Insights from Customer Reviews".
"""

from __future__ import annotations

__version__ = "1.0.0"

from .preprocessing import preprocess_text, normalize_punctuation, remove_urls, standardize_pronouns
from .dependency_parser import get_nlp, parse_text, clear_nlp_cache
from .aspect_lexicon import (
    extract_raw_aspect_candidates,
    filter_candidate_aspects,
    are_similar_candidates,
    build_aspect_lexicon,
    build_lexicon_from_dataset,
    save_aspect_lexicon,
    load_aspect_lexicon,
    get_lexicon_mapping,
)
from .pattern_checkers import (
    PATTERN_CHECKERS,
    PATTERN_CHECKER_NAMES,
    PATTERN_DEPENDENCIES,
    PATTERN_EXAMPLES,
    check_nva_acomp,
    check_van_amod,
    check_nva_advmod,
    check_verbless_an_na,
    check_conjoined_attribute,
    check_verb_dobj_advmod,
    match_pattern,
    all_matching_patterns,
    explain_pattern_match,
)
from .sentiment import analyze_sentiment, compound_to_label, is_negated_token, get_vader
from .extractor import SPABSAExtractor, sp_absa_analysis_with_lexicon, triplet_to_tuple
from .baseline import DepRuleBaseline, dep_rule_baseline_analysis
from .evaluation import (
    triplets_match,
    evaluate_with_partial_matching,
    evaluate_model,
    compare_models,
    metrics_from_counts,
)
from .datasets import (
    parse_aste_triplets,
    parse_aste_triplets_with_diagnostics,
    load_aste_train,
    load_aste_dev,
    load_aste_test,
    load_lexicon_corpus,
    parse_semeval_xml,
    inspect_semeval_compatibility,
    evaluate_dataset_integrity,
)

__all__ = [
    "__version__",
    "preprocess_text",
    "normalize_punctuation",
    "remove_urls",
    "standardize_pronouns",
    "get_nlp",
    "parse_text",
    "clear_nlp_cache",
    "extract_raw_aspect_candidates",
    "filter_candidate_aspects",
    "are_similar_candidates",
    "build_aspect_lexicon",
    "build_lexicon_from_dataset",
    "save_aspect_lexicon",
    "load_aspect_lexicon",
    "get_lexicon_mapping",
    "PATTERN_CHECKERS",
    "PATTERN_CHECKER_NAMES",
    "PATTERN_DEPENDENCIES",
    "PATTERN_EXAMPLES",
    "check_nva_acomp",
    "check_van_amod",
    "check_nva_advmod",
    "check_verbless_an_na",
    "check_conjoined_attribute",
    "check_verb_dobj_advmod",
    "match_pattern",
    "all_matching_patterns",
    "explain_pattern_match",
    "analyze_sentiment",
    "compound_to_label",
    "is_negated_token",
    "get_vader",
    "SPABSAExtractor",
    "sp_absa_analysis_with_lexicon",
    "triplet_to_tuple",
    "DepRuleBaseline",
    "dep_rule_baseline_analysis",
    "triplets_match",
    "evaluate_with_partial_matching",
    "evaluate_model",
    "compare_models",
    "metrics_from_counts",
    "parse_aste_triplets",
    "parse_aste_triplets_with_diagnostics",
    "load_aste_train",
    "load_aste_dev",
    "load_aste_test",
    "load_lexicon_corpus",
    "parse_semeval_xml",
    "inspect_semeval_compatibility",
    "evaluate_dataset_integrity",
]
