# Raw data provenance

This folder is read-only input for the SP-ABSA pipeline. Nothing here was
synthesised, edited or relabelled by this project; the files are copies of
public research datasets. The exact contents used by the engine, tests,
lexicon build and evaluation are described below.

## 1. ASTE-Data-V2-EMNLP2020 · `14lap` (used for everything)

```
data/raw/train_triplets.txt     906 sentences · 1,460 triplets
data/raw/dev_triplets.txt       219 sentences ·   346 triplets
data/raw/test_triplets.txt      328 sentences ·   543 triplets
```

- **Source:** `data/raw/SemEval-Triplet-data/ASTE-Data-V2-EMNLP2020/14lap/`
  (the three files in `data/raw/` are byte-identical copies of that folder:
  same SHA-256).
- **What it is:** the laptop-domain SemEval-2014 sentences re-annotated with
  opinion spans for **Aspect Sentiment Triplet Extraction (ASTE)**. The
  `SemEval-Triplet-data` README in this folder credits:
  - Peng et al., *Knowing What, How and Why: A Near Complete Solution for
    Aspect-based Sentiment Analysis* (AAAI 2020) — original ASTE task;
  - the **EMNLP 2020** release (`ASTE-Data-V2-EMNLP2020`), from *Position-Aware
    Tagging for Aspect Sentiment Triplet Extraction* (Xu et al., EMNLP 2020),
    which removed conflicting-sentiment triplets and appended gold triplets
    per sentence;
  - Fan et al. (NAACL 2019) for the opinion annotations that the triplet
    labels are derived from.
- **Line format:** `sentence####[(target_positions, opinion_positions, sentiment), ...]`
  where `sentence` is a whitespace-tokenised review sentence,
  `target_positions` / `opinion_positions` are zero-based token-index lists and
  `sentiment` is `POS`, `NEG` or `NEU`.

Example (`train_triplets.txt`, line 1):

```
I charge it at night and skip taking the cord with me because of the good battery life .####[([16, 17], [15], 'POS')]
```

Three layers of `data/raw` are used downstream:

| Layer | Where | Role |
|---|---|---|
| Raw ASTE triplets | `data/raw/{train,dev,test}_triplets.txt` | gold labels for evaluation; sentence corpus for lexicon generation |
| Parsed splits | `data/processed/aste_14lap_{train,dev,test}.json` | generated from the raw files by `sp_absa.datasets` |
| Aspect lexicon | `data/aspect_lexicon.json` | built from **all 1,453 sentences** (train + dev + test), see `scripts/build_lexicon.py`. The paper's lexicon is not released, so this is a faithful re-implementation of Algorithm 1 and naturally differs from the paper's vocabulary. |

Dataset integrity measured by `evaluate_dataset_integrity()`:

| Split | Sentences | Unique sentences | Duplicate sentences | Triplets | Positive | Negative | Neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 906 | 900 | 6 | 1,460 | 817 | 517 | 126 |
| dev | 219 | 219 | 0 | 346 | 169 | 141 | 36 |
| test | 328 | 328 | 0 | 543 | 364 | 116 | 63 |

Every record has at least one gold triplet (`empty_annotation_records = 0`).

## 2. SemEval-2014 Task 4 XML files (present, not convertible)

```
data/raw/semeval2014/Laptop_Train_v2.xml     3,045 sentences · 2,358 aspect terms
data/raw/semeval2014/Laptops_Test_Gold.xml     800 sentences ·   654 aspect terms
data/raw/semeval2014/Restaurants_Train_v2.xml 3,041 sentences · 3,693 aspect terms · 3,713 aspect categories
```

These are the original SemEval-2014 Task 4 aspect-based sentiment files
(Pontiki et al., 2014). They are kept for provenance and for the
`parse_semeval_xml()` / `inspect_semeval_compatibility()` helpers, but they
**cannot** be converted into `(aspect, opinion attribute, sentiment)` triplets:

- SemEval-2014 annotates the aspect term, its polarity and (for restaurants)
  an aspect category with a polarity. It does **not** annotate the opinion
  word or attribute span.
- SP-ABSA triplets need an explicit opinion attribute. Filling that field from
  the XML would mean fabricating labels, so the project does not do it.
- That is exactly why the evaluation uses `ASTE-Data-V2-EMNLP2020/14lap`,
  where opinion spans were separately annotated (Fan et al., 2019).

`data/raw/semeval2014/` is therefore not read by the SP-ABSA engine, the
lexicon builder or the evaluation script. Only `datasets.py` (its XML parser,
covered by tests) and the notebook's data-audit section touch it.

## 3. Regenerating derived artefacts

Run from the project root with the project virtual environment:

```bash
python scripts/build_lexicon.py     # data/aspect_lexicon.json, outputs/lexicon_summary.json, data/processed/*
python scripts/run_evaluation.py    # outputs/evaluation_report.json
```

`scripts/build_lexicon.py` walks the raw sentences in the three split files and
writes the processed JSON mirrors; it does not download anything. The spaCy
model (`en_core_web_lg`) and NLTK VADER lexicon are installed in `.venv` and
`data/nltk_data/` respectively.

## 4. Licensing / attribution

The raw datasets remain the property of their original authors and follow the
terms of the SemEval-2014 and ASTE release repositories. They are included here
only as research inputs. The dashboard's bundled `data/test_sentences.json`
(63 hand-written sentence checks) and `data/sample_reviews.csv` are the only
review-like texts authored by this project; `sample_reviews.csv` mixes a few
real ASTE test sentences with hand-written ones and is documented in the file
header.
