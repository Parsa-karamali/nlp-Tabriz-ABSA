# SP-ABSA — Interpretable Aspect-Based Sentiment Analysis for Actionable Insights

A complete, reproducible research implementation of:

> R. Mansilla, W. Meng, G. Milligan and S. Smith, **"Beyond Benchmarks: Interpretable Aspect-Based Sentiment Analysis for Actionable Insights from Customer Reviews"**, IEEE ICDMW 2025.

The project implements the two-stage **Syntactic Pattern Aspect-Based Sentiment Analysis (SP-ABSA)** framework on laptop reviews (ASTE 14lap), validates it with a 63-sentence curated suite and 110 pytest tests, and delivers it through a dark-aurora **Streamlit** dashboard with a live public URL.

**Public dashboard:** <https://nlp-tabriz-absa.streamlit.app>

**Designed By : Parsa Karamali , Zahra Ghasemi , Sara Abbassi Raheli**

---

## 1. What is in this repository

| Path | Purpose |
|---|---|
| `src/sp_absa/` | Shared research engine: preprocessing, dependency parser, Algorithm 1 lexicon, six pattern checkers, negation, two-stage VADER, extractor, Dep-Rule baseline, evaluation, visualisations |
| `app/app.py`, `app/components.py`, `app/lightweight_charts.py`, `app/styles.css` | Streamlit dashboard (Dark Aurora Glass theme, custom CSS, SVG/HTML batch charts) |
| `config.py` | Canonical paths, thresholds (`0.8` cosine, `±0.05` VADER), six pattern names, negation cues, generic terms |
| `data/aspect_lexicon.json` | Saved offline lexicon (848 canonical aspects, 1,556 surface terms, 225 multi-member clusters) |
| `data/test_sentences.json` | 63 hand-designed sentence cases (`T001`–`T063`, 80 expected triplets) |
| `data/raw/` | ASTE 14lap raw triplet files + SemEval-2014 XML provenance files; see `data/raw/README.md` |
| `data/processed/` | Processed `aste_14lap_{train,dev,test}.json` splits |
| `data/sample_reviews.csv` | 21-sentence sample batch (26 triplets) |
| `notebooks/SP_ABSA_Complete_Implementation.ipynb` | 27-section research notebook, executed end-to-end with saved outputs |
| `scripts/build_lexicon.py` | Rebuild the aspect lexicon from scratch (~17.5 s) |
| `scripts/run_evaluation.py` | Regenerate `outputs/evaluation_report.json` |
| `scripts/ui_smoke_test.py` | 43-check Playwright browser end-to-end test (Text Analysis + Batch Analysis) |
| `tests/` | 110 pytest tests |
| `outputs/` | Executed reports, figures and UI smoke screenshots |
| `deploy/worker/` | Legacy Cloudflare Worker reverse-proxy (laptop + Serveo tunnel); primary hosting is Streamlit Community Cloud (§7) |
| `requirements.txt`, `run_app.bat` | Pinned Python dependencies and Windows one-click launcher |

`official_repo/` contains the paper-replica reference repository used only as a specification reference. The official repository did not include `train_triplets.txt`, so the data was obtained from the ASTE-Data-V2 source it references.

---

## 2. Dashboard: what the user sees

The navigation pane is intentionally minimal and contains **only**:

1. **Text Analysis** — paste or load an example review sentence, run the live engine, inspect extracted triplets with rule/pattern/negation/dependency explanations, and download CSV/JSON.
2. **Batch Analysis** — run the 14-sentence built-in template, upload a CSV/TXT file, inspect summary metrics, live SVG pattern/sentiment charts, aspect/attribute frequency charts, per-sentence tables, and download CSV/JSON. The sparkline-style charts are dependency-free SVG/HTML (no client-side Plotly runtime needed in the browser).

The sidebar shows the **SP-ABSA / INTERPRETABLE ABSA** brand, the bold credit line **“Designed By : Parsa Karamali , Zahra Ghasemi , Sara Abbassi Raheli”**, and the two navigation entries. The old Workspace statistics block, sample/reset buttons and the “No mock data…” footer have been removed. Every number on screen comes from real artefacts or live engine output — no mock data.

### Palette — Dark Aurora Glass

| Token | Colour |
|---|---|
| Background | `#0B1220` |
| Card | `#142338` |
| Primary teal | `#2DD4BF` |
| Cyan | `#67E8F9` |
| Blue | `#60A5FA` |
| Positive | `#34D399` |
| Negative | `#FB7185` |
| Neutral | `#FBBF24` |
| Text | `#E5EDF5` |
| Muted | `#94A3B8` |

---

## 3. Quick start

**Prerequisites:** Python 3.11 (tested with 3.11.0 on Windows 11) and, for the browser smoke test, Google Chrome or Chromium.

```powershell
# From the project root (C:\Users\PARSA\Desktop\ABSA)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Launch the dashboard

Exact launch command (run from the project root, with the virtual environment active):

```bat
streamlit run app/app.py
```

Equivalent commands without activating the environment:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m streamlit run app\app.py
# or double-click run_app.bat
```

Then open <http://localhost:8501>. The prepared artefacts (`data/aspect_lexicon.json`, processed splits, reports) are already in the folder, so no model training or data download is required for a normal run.

> On Windows the venv may resolve through `C:\Users\PARSA\AppData\Local\Programs\Python\Python311\python.exe`; `.venv\Scripts\python.exe` is the supported entry point.

---

## 4. Reproducing the research

Run all commands from the project root with `.\.venv\Scripts\python.exe -X utf8`.

```powershell
# Stage 1: rebuild the offline aspect lexicon from the ASTE 14lap corpus
.\.venv\Scripts\python.exe -X utf8 scripts\build_lexicon.py

# Evaluation: SP-ABSA vs Dep-Rule baseline on train/test (writes outputs/evaluation_report.json)
.\.venv\Scripts\python.exe -X utf8 scripts\run_evaluation.py

# Automated tests: 110 pytest tests (also re-saves outputs/test_report.json)
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q

# Execute the complete 27-section notebook in place with saved outputs
.\.venv\Scripts\python.exe -X utf8 -m nbconvert --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3 `
  notebooks\SP_ABSA_Complete_Implementation.ipynb

# Browser E2E against local Streamlit (auto-starts a temporary server if needed)
.\.venv\Scripts\python.exe -X utf8 scripts\ui_smoke_test.py

# Browser E2E against the public Streamlit Community Cloud app (always-on)
.\.venv\Scripts\python.exe -X utf8 scripts\ui_smoke_test.py `
  --url "https://nlp-tabriz-absa.streamlit.app/~/+/" `
  --report outputs\ui_smoke_report_streamlit_cloud.json
```

### Research engine summary

- **Stage 1 — offline lexicon (Algorithm 1):** spaCy `en_core_web_lg` noun chunks → keep `NOUN`/`PROPN` cores → filter stop words, generic domain terms and terms shorter than 3 characters → frequency-ordered single-pass clustering with cosine similarity **> 0.8** or multi-word morphological substring → canonical aspect = most frequent member.
- **Stage 2 — online extraction:** preprocessing (lowercase, URL removal, pronoun normalisation, punctuation/whitespace cleanup) → dependency parse → spaCy `PhraseMatcher` aspect lookup → six pattern checkers → local syntactic negation detection → two-stage VADER (attribute in isolation with negation, context fallback if neutral/ambiguous) → span evidence → deduplicate by `(aspect, attribute, sentiment)`.
- **Six syntactic patterns:** `Noun-Verb-Adjective`, `Verb-Adjective-Noun`, `Noun-Verb-Adverb`, `Verbless Fragment`, `Conjoined Attributes`, `Verb-Object Relation`.
- **Evaluation protocol (fixed):** a predicted triplet matches a gold triplet when `(pred_attr in true_attr or true_attr in pred_attr)` for attribute, partial substring either direction for aspect, **exact sentiment**, one-to-one greedy matching per sentence, micro-averaged precision/recall/F1. The reference notebook's always-true bug `(pred_attr in true_attr or true_attr in true_attr)` is explicitly regression-tested.

---

## 5. Measured results (not paper-reported)

All values below come from `outputs/evaluation_report.json` and from live execution in the notebook. Paper-reported reference values are listed separately and are never mixed into measured claims.

### ASTE 14lap test split (328 sentences, 541 gold triplets in this release)

| Model | TP | FP | FN | Precision | Recall | F1 | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| SP-ABSA | 116 | 217 | 425 | 0.3483 | 0.2144 | **0.2654** | measured (this project) |
| Dep-Rule baseline | 122 | 260 | 419 | 0.3194 | 0.2255 | 0.2644 | measured (this project) |
| SP-ABSA | 323 | 505 | 1133 | 0.390 | 0.222 | 0.283 | paper-reported reference only (Table III) |
| Dep-Rule baseline | 212 | 1076 | 1244 | 0.196 | 0.173 | 0.184 | paper-reported reference only (Table III) |

### ASTE 14lap train split (906 sentences, 1,460 gold triplets)

| Model | TP | FP | FN | Precision | Recall | F1 | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| SP-ABSA | 296 | 767 | 1160 | 0.2785 | 0.2033 | 0.2350 | measured (this project) |
| Dep-Rule baseline | 286 | 870 | 1170 | 0.2474 | 0.1964 | 0.2190 | measured (this project) |

**Honest reading:** on this independent reimplementation and corrected protocol, SP-ABSA is more precise and only marginally ahead on test F1 (`+0.0011`), while the Dep-Rule baseline has slightly higher recall. The paper's reported `+0.099` F1 margin is **not reproduced** here and should not be claimed as a measured result of this project. The notebook (§27) discusses possible reasons (implementation and protocol differences) and limitations.

### Lexicon and dataset facts

- Corpus: 1,453 ASTE 14lap sentences (train 906 / dev 219 / test 328).
- Lexicon: 1,624 raw unique candidates (4,156 mentions) → kept **1,556 terms** (848 canonical aspects, 225 multi-member clusters). Removed 68 unique terms / 400 mentions (`generic_term`: 31/261, `too_short`: 20/82, `stop_word`: 17/57). A fresh rebuild reproduces `data/aspect_lexicon.json` exactly.
- SemEval-2014 laptop XML files (train 3,045 sentences / 2,358 aspect terms; test gold 800 sentences / 654 aspect terms) are included as provenance only: they lack opinion/attribute spans and cannot be converted into triplets. See `data/raw/README.md`.

---

## 6. Validation evidence

| Check | Result | Evidence |
|---|---|---|
| Curated sentence fixture | **63/63 cases pass**, 80 expected = 80 actual triplets; all six patterns (NVA 42, VAN 13, Verbless 8, Conjoined 7, NVA-Adv 5, Verb-Object 5) and sentiment counts (pos 42 / neg 28 / neu 10) match exactly | `outputs/test_report.json` |
| Pytest suite | **110 passed** | `outputs/test_report.json`; run command above |
| Notebook | **27 sections, 31 code cells executed top-to-bottom with saved outputs and figures** | `notebooks/SP_ABSA_Complete_Implementation.ipynb` |
| Local UI E2E | **43/43 checks passed**, 0 console errors | `outputs/ui_smoke_report.json` |
| Public UI E2E | **43/43 checks passed**, 0 console errors | `outputs/ui_smoke_report_public.json`; screenshots in `outputs/screenshots/` |

Notebook sections cover: 1 Introduction · 2 Paper summary · 3 Architecture · 4 Environment · 5 Dependencies · 6 Model init · 7 Dataset loading · 8 Preprocessing · 9 Noun chunks · 10 Filtering · 11 Clustering · 12 Lexicon generation · 13 PhraseMatcher · 14 Dependency parsing · 15 Six pattern checkers · 16 Negation · 17 VADER · 18 Main extraction · 19 Dep-Rule baseline · 20 Metrics · 21 Test sentences · 22 Automated tests · 23 Test results · 24 Priority Matrix · 25 Insight Graphs · 26 Dependency visualisations · 27 Conclusions.

---

## 7. Public deployment (always-on, free)

**URL:** <https://nlp-tabriz-absa.streamlit.app>

The dashboard is hosted on **Streamlit Community Cloud** (free) from the GitHub repository <https://github.com/Parsa-karamali/nlp-Tabriz-ABSA>. It runs on Streamlit's servers, so the public URL no longer depends on the project laptop being powered on or connected.

### Architecture

```
Visitor browser
   │  HTTPS + WebSocket
   ▼
nlp-tabriz-absa.streamlit.app   (Streamlit Community Cloud — free tier)
   │  GitHub-backed deploy: Parsa-karamali/nlp-Tabriz-ABSA, branch main, app/app.py
   ▼
Python 3.11 runtime: Streamlit 1.68.0 + pinned requirements.txt
   │  spaCy en_core_web_lg, NLTK VADER (private per-user cache), lexicon & reports from repo
```

- `requirements.txt` and `runtime.txt` (`python-3.11`) at the repository root drive the Cloud build; the main module path is `app/app.py`.
- `data/nltk_data/sentiment/vader_lexicon.zip` is bundled in the repo. `src/sp_absa/sentiment.py` copies it into a private per-user cache directory (`~/.cache/sp_absa/nltk_data`) because NLTK 3.10+ refuses data directories owned by another account (or with group/world write bits) on hosted mounts.
- Every push to `main` on GitHub redeploys the app automatically.

### Availability and notes

- Free Community Cloud apps sleep after 12 hours without traffic. Opening the URL shows a wake prompt (“Yes, get this app back up!”); one click wakes the app in a few seconds, and any visitor can wake it.
- Resource limits (approximate): 690 MB–2.7 GB RAM and up to 2 CPU cores — enough for `en_core_web_lg`, which loads on first analysis.
- Verified with the browser E2E suite against the public app: **43/43 checks passed, 0 console errors** (`outputs/ui_smoke_report_streamlit_cloud.json`). Streamlit Cloud wraps the app in an outer shell, so the raw app frame at <https://nlp-tabriz-absa.streamlit.app/~/+/> is what the automated smoke test targets.
- The earlier Cloudflare Worker + Serveo tunnel setup under `deploy/` worked only while the laptop, Streamlit process and tunnel were all running; it is retained for reference as a legacy fallback and is no longer the primary deployment. `deploy/serveo_key` is a local private SSH key and must not be published.

---

## 8. Remaining limitations

1. **Not the authors' code:** this is a modular reimplementation with spaCy 3.8 and NLTK VADER. It contains no neural ABSA model, no `transformers` dependency, and no access to the paper's unreleased lexicon/model.
2. **Modest extraction quality:** test precision 0.3483 / recall 0.2144 / F1 0.2654. Deterministic rules plus a fixed lexicon miss many paraphrases and implicit opinions and produce false positives.
3. **Lexicon noise:** morphological substring clustering can merge loose spelling/phrase variants; candidate filtering is heuristic.
4. **VADER domain mismatch and context bleed:** stock VADER treats some domain verbs/adverbs (e.g. `drains`, `quickly`) as neutral; context fallback can import sentiment from another clause. Negation handling covers syntactic cues, not all pragmatic constructions.
5. **Permissive partial matching:** substring aspect/attribute matching and duplicate collapsing are fixed by the project protocol and are not directly comparable to leaderboard numbers from other scripts.
6. **Domain/data scope:** English laptop reviews only (ASTE 14lap). SemEval-2014 XML files lack attribute annotations and are provenance only. Results do not automatically transfer to other domains or languages.
7. **Analytics are descriptive:** the Aspect Priority Matrix and Insight Graphs summarise live test-split extractions (333 triplets across 157 aspects) and are triage aids, not causal evidence.
8. **Public hosting dependency:** free Streamlit Community Cloud; no custom domain and no payment. Apps sleep after 12 hours without traffic and need one click on the wake prompt; see §7.
9. **Headless vs. real browser:** automated public E2E runs headless Chrome with `--disable-quic`; occasional HTTP/2 asset errors were observed on this network without that flag.

---

## 9. Credits

**Designed By : Parsa Karamali , Zahra Ghasemi , Sara Abbassi Raheli**

Paper: R. Mansilla, W. Meng, G. Milligan and S. Smith, “Beyond Benchmarks: Interpretable Aspect-Based Sentiment Analysis for Actionable Insights from Customer Reviews,” IEEE ICDMW 2025. This repository is an independent academic reimplementation for reproducibility and educational use.
