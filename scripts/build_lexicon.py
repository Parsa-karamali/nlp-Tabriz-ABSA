"""Build the SP-ABSA offline aspect lexicon and processed dataset artefacts.

Usage (from the project root):
    .venv\\Scripts\\python.exe scripts\\build_lexicon.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    LEXICON_PATH,
    LEXICON_SUMMARY_PATH,
    PROCESSED_DEV_JSON,
    PROCESSED_TEST_JSON,
    PROCESSED_TRAIN_JSON,
    SIMILARITY_THRESHOLD,
)
from sp_absa.aspect_lexicon import build_aspect_lexicon, save_aspect_lexicon  # noqa: E402
from sp_absa.datasets import (  # noqa: E402
    load_aste_dev,
    load_aste_test,
    load_aste_train,
    save_processed_split,
)
from sp_absa.dependency_parser import get_nlp  # noqa: E402


def main() -> None:
    print("Loading spaCy model and the SemEval-2014 laptop-derived ASTE corpus...")
    nlp = get_nlp()
    train = load_aste_train()
    dev = load_aste_dev()
    test = load_aste_test()
    sentences = [r["sentence"] for r in train + dev + test]
    print(
        f"Corpus: {len(sentences)} sentences "
        f"(train={len(train)}, dev={len(dev)}, test={len(test)})"
    )

    print(f"Running Algorithm 1 with cosine threshold > {SIMILARITY_THRESHOLD} ...")
    lexicon_data = build_aspect_lexicon(
        sentences,
        similarity_threshold=SIMILARITY_THRESHOLD,
        nlp=nlp,
    )
    save_aspect_lexicon(lexicon_data, LEXICON_PATH)

    save_processed_split(train, PROCESSED_TRAIN_JSON)
    save_processed_split(dev, PROCESSED_DEV_JSON)
    save_processed_split(test, PROCESSED_TEST_JSON)

    meta = lexicon_data["metadata"]
    clusters = lexicon_data["clusters"]
    summary = {
        "metadata": meta,
        "top_clusters": clusters[:25],
        "largest_clusters": sorted(clusters, key=lambda c: (-c["size"], -c["frequency"], c["canonical"]))[:15],
        "artifacts": {
            "lexicon": str(LEXICON_PATH.relative_to(ROOT)),
            "processed_train": str(PROCESSED_TRAIN_JSON.relative_to(ROOT)),
            "processed_dev": str(PROCESSED_DEV_JSON.relative_to(ROOT)),
            "processed_test": str(PROCESSED_TEST_JSON.relative_to(ROOT)),
        },
    }
    LEXICON_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEXICON_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Lexicon built: {meta.get('canonical_aspects')} canonical aspects, "
        f"{meta.get('lexicon_terms')} surface terms, "
        f"raw unique candidates={meta.get('raw_unique_candidates')}, "
        f"filtered unique candidates={meta.get('filtered_unique_candidates')}."
    )
    print("Top clusters by canonical frequency:")
    for cluster in clusters[:15]:
        members = ", ".join(f"{m['term']} ({m['frequency']})" for m in cluster["members"][:6])
        print(f"  {cluster['canonical']!r:24} freq={cluster['frequency']:<4} members=[{members}]")
    multi = [c for c in clusters if c["size"] > 1]
    print(f"Multi-member clusters: {len(multi)}")
    print(f"Saved lexicon -> {LEXICON_PATH}")
    print(f"Saved summary -> {LEXICON_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
