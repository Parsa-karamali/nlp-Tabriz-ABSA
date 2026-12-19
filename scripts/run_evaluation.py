"""Run the SemEval-2014 laptop-domain evaluation (SP-ABSA vs. Dep-Rule baseline).

Usage:
    .venv\\Scripts\\python.exe scripts\\run_evaluation.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    EVALUATION_REPORT_PATH,
    LEXICON_PATH,
    SEMEVAL_TEST_GOLD_XML,
    SEMEVAL_TRAIN_XML,
    TEST_TRIPLETS_PATH,
    TRAIN_TRIPLETS_PATH,
)
from sp_absa import SPABSAExtractor, DepRuleBaseline, evaluate_model  # noqa: E402
from sp_absa.aspect_lexicon import load_aspect_lexicon  # noqa: E402
from sp_absa.datasets import (  # noqa: E402
    inspect_semeval_compatibility,
    load_aste_test,
    load_aste_train,
    parse_aste_triplets_with_diagnostics,
)
from sp_absa.dependency_parser import get_nlp  # noqa: E402
from sp_absa.sentiment import get_vader  # noqa: E402

PAPER_REFERENCE = {
    "note": (
        "Values reported in Table III of Mansilla et al. (ICDMW 2025) for context only. "
        "They are NOT produced by this run and are not used as experimental results."
    ),
    "SP-ABSA (reported in paper)": {"tp": 323, "fp": 505, "fn": 1133, "precision": 0.390, "recall": 0.222, "f1": 0.283},
    "Dep-Rule Baseline (reported in paper)": {"tp": 212, "fp": 1076, "fn": 1244, "precision": 0.196, "recall": 0.173, "f1": 0.184},
}


def main() -> None:
    started = time.perf_counter()
    nlp = get_nlp()
    analyzer = get_vader()
    lexicon_data = load_aspect_lexicon(LEXICON_PATH)
    if not lexicon_data.get("lexicon"):
        raise SystemExit("Aspect lexicon is missing. Run scripts/build_lexicon.py first.")

    extractor = SPABSAExtractor(lexicon_data, nlp=nlp, analyzer=analyzer)
    baseline = DepRuleBaseline(nlp=nlp, analyzer=analyzer)

    train_records, train_diag = parse_aste_triplets_with_diagnostics(TRAIN_TRIPLETS_PATH)
    test_records, test_diag = parse_aste_triplets_with_diagnostics(TEST_TRIPLETS_PATH)

    print(f"Train sentences: {len(train_records)} | gold triplets: {train_diag['triplets']}")
    print(f"Test sentences:  {len(test_records)} | gold triplets: {test_diag['triplets']}")

    results = {"train": {}, "test": {}}
    for split_name, records in [("train", train_records), ("test", test_records)]:
        for model_name, model_fn in [
            ("SP-ABSA", extractor.extract),
            ("Dep-Rule Baseline", baseline.extract),
        ]:
            print(f"Evaluating {model_name} on {split_name} ...")
            report = evaluate_model(model_fn, records, model_name)
            results[split_name][model_name] = report
            print(
                f"  TP={report['tp']} FP={report['fp']} FN={report['fn']} "
                f"P={report['precision']:.4f} R={report['recall']:.4f} F1={report['f1']:.4f} "
                f"({report['evaluation_seconds']}s)"
            )

    semeval_checks = []
    for xml_path in [SEMEVAL_TRAIN_XML, SEMEVAL_TEST_GOLD_XML]:
        semeval_checks.append(inspect_semeval_compatibility(xml_path))

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_context": "SP-ABSA research project — actual executed evaluation results",
        "evaluation_protocol": {
            "task": "Aspect–Attribute–Sentiment triplet extraction (ASTE formulation)",
            "domain": "SemEval-2014 laptop reviews (ASTE-Data-V2-EMNLP2020 release, 14lap)",
            "dataset_source": "https://github.com/xuuuluuu/SemEval-Triplet-data",
            "aspect_matching": "partial substring matching in either direction",
            "attribute_matching": "partial substring matching in either direction (corrected bug)",
            "sentiment_matching": "exact match",
            "matching": "one-to-one greedy matching per sentence; micro-averaged counts",
            "metrics": ["TP", "FP", "FN", "micro precision", "micro recall", "micro F1"],
            "offline_lexicon_corpus": "all 14lap splits (train + dev + test), raw corpus-level lexicon",
            "offline_lexicon_threshold": lexicon_data.get("metadata", {}).get("similarity_threshold"),
        },
        "dataset": {
            "train": {**train_diag, "path": str(TRAIN_TRIPLETS_PATH.relative_to(ROOT))},
            "test": {**test_diag, "path": str(TEST_TRIPLETS_PATH.relative_to(ROOT))},
            "semeval_2014_xml_compatibility": semeval_checks,
        },
        "lexicon": {
            "canonical_aspects": lexicon_data["metadata"].get("canonical_aspects"),
            "lexicon_terms": lexicon_data["metadata"].get("lexicon_terms"),
            "corpus_sentences": lexicon_data["metadata"].get("corpus_sentences"),
            "path": str(LEXICON_PATH.relative_to(ROOT)),
        },
        "results": results,
        "paper_reported_reference_NOT_THIS_RUN": PAPER_REFERENCE,
        "notes": [
            "The official repository did not contain train_triplets.txt; the dataset was obtained from the ASTE-Data-V2 source it references.",
            "Reported metrics are newly executed results for this implementation and are not copied from the paper.",
            "SemEval-2014 XML annotations lack opinion/attribute spans, so triplet evaluation uses the ASTE triplet release derived from SemEval-2014 laptop data.",
            "Stock NLTK VADER (v3.10.4 lexicon) does not assign polarity to some domain verbs/adverbs (e.g. 'drains', 'quickly'); the paper's illustrative Example 3 is therefore neutral under the specified VADER procedure, whereas a VADER-negative verb such as 'kills' yields negative.",
        ],
    }
    EVALUATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report -> {EVALUATION_REPORT_PATH} ({time.perf_counter() - started:.1f}s total)")


if __name__ == "__main__":
    main()
