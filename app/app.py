"""SP-ABSA interactive dashboard (Streamlit, Dark Aurora Glass theme).

Run from the project root with::

    streamlit run app/app.py

Every number on screen comes from real artefacts or from the SP-ABSA engine
running on user-supplied text in the current session:

* offline aspect lexicon  -> data/aspect_lexicon.json
* evaluations             -> outputs/evaluation_report.json
* behavioural test suite  -> outputs/test_report.json
* live extractions        -> sample corpus, Text Analysis, Batch Analysis
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _candidate in (str(ROOT), str(ROOT / "src")):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

import components as ui  # noqa: E402
import lightweight_charts as lw  # noqa: E402
from config import (  # noqa: E402
    ASSETS_DIR,
    EVALUATION_REPORT_PATH,
    LEXICON_PATH,
    PATTERN_NAMES,
    TEST_REPORT_PATH,
)
from sp_absa import SPABSAExtractor  # noqa: E402
from sp_absa.aspect_lexicon import load_aspect_lexicon  # noqa: E402
from sp_absa.dependency_parser import get_nlp  # noqa: E402
from sp_absa.preprocessing import preprocess_text  # noqa: E402
from sp_absa.sentiment import get_vader  # noqa: E402
from sp_absa.visualizations import (  # noqa: E402
    aspect_summary,
    plotly_aspect_volume,
    plotly_attribute_frequency,
    plotly_insight_graph,
    plotly_priority_matrix,
    plotly_sentiment_donut,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SOURCE_SAMPLE = "Sample corpus"
SOURCE_TEXT = "Text Analysis"
SOURCE_BATCH_PREFIX = "Batch upload"

SAMPLE_LIMIT = 60

# Paper-reported reference figures (ICDMW 2025). Displayed only in clearly
# labelled reference rows; never mixed with the measured values.
PAPER_REFERENCE: Dict[str, Dict[str, float]] = {
    "SP-ABSA": {"precision": 0.390, "recall": 0.222, "f1": 0.283},
    "Dep-Rule Baseline": {"precision": 0.196, "recall": 0.173, "f1": 0.184},
}

EXAMPLE_REVIEWS: List[Tuple[str, str]] = [
    ("Negation", "The keyboard is not comfortable and the trackpad isn't responsive."),
    ("Verb-object", "The new update drains the battery life too quickly."),
    ("Conjunction", "The screen is dim and blurry, but the display is gorgeous."),
    ("Two aspects", "The laptop has a great screen and a poor keyboard."),
    ("Fragment", "Great screen, terrible battery life."),
    ("Adverb opinion", "Software works flawlessly."),
]

QUADRANT_ORDER = ["Urgent Action", "Praise & Promote", "Monitor", "Leverage"]
QUADRANT_TONES = {
    "Urgent Action": "#FB7185",
    "Praise & Promote": "#34D399",
    "Monitor": "#FBBF24",
    "Leverage": "#60A5FA",
}

SENTIMENT_ORDER = ["positive", "negative", "neutral"]


# ---------------------------------------------------------------------------
# Cached resources & state
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_engine() -> Tuple[SPABSAExtractor, Dict[str, Any]]:
    """Load the lexicon, spaCy model, VADER and build the shared extractor."""
    lexicon_data = load_aspect_lexicon(LEXICON_PATH)
    if not lexicon_data.get("lexicon"):
        raise FileNotFoundError(
            f"Aspect lexicon not found or empty at {LEXICON_PATH}. "
            "Run: python scripts/build_lexicon.py"
        )
    extractor = SPABSAExtractor(lexicon_data, nlp=get_nlp(), analyzer=get_vader())
    return extractor, lexicon_data


def load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # pragma: no cover - corrupt artefact guard
        return None


def init_state() -> None:
    defaults: Dict[str, Any] = {
        "booted": False,
        "seeded": False,
        "sample_result": None,
        "single_runs": [],
        "last_single_sentence": None,
        "batch_result": None,
        "single_text": "",
        "nav": ui.NAV_SECTIONS[0],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def seed_sample(extractor: Any, notify: bool = True) -> None:
    """Run the engine over real ASTE test sentences as a workspace warm-up."""
    if notify:
        with st.spinner("Running SP-ABSA on 60 real ASTE test reviews..."):
            result = ui.seed_sample_triplets(extractor, limit=SAMPLE_LIMIT, source=SOURCE_SAMPLE)
        st.session_state.sample_result = result
        st.session_state.seeded = True
        return
    result = ui.seed_sample_triplets(extractor, limit=SAMPLE_LIMIT, source=SOURCE_SAMPLE)
    st.session_state.sample_result = result
    st.session_state.seeded = True


def workspace_snapshot() -> Tuple[List[Dict[str, Any]], List[str]]:
    """Return (triplets, unique sentences) for the current session workspace."""
    triplets: List[Dict[str, Any]] = []
    sentences: List[str] = []
    sample = st.session_state.get("sample_result")
    if sample:
        triplets.extend(sample.get("triplets", []))
        sentences.extend(sample.get("sentences", []))
    for run in st.session_state.get("single_runs", []):
        triplets.extend(run.get("triplets", []))
        sentences.append(run.get("sentence", ""))
    batch = st.session_state.get("batch_result")
    if batch:
        triplets.extend(batch.get("triplets", []))
        sentences.extend(batch.get("sentences", []))
    unique_sentences = list(dict.fromkeys(s for s in sentences if s))
    return triplets, unique_sentences


def _goto(section: str) -> None:
    st.session_state.nav = section


def _set_example(sentence: str) -> None:
    st.session_state.single_text = sentence


def cluster_map(lexicon_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {c.get("canonical", ""): c for c in lexicon_data.get("clusters", [])}


def strip_sentence(triplet: Dict[str, Any]) -> str:
    sentence = str(triplet.get("sentence") or triplet.get("source_text") or "")
    return sentence if len(sentence) <= 84 else sentence[:81] + "..."


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        ui.render_sidebar_brand()
        st.markdown('<div class="sa-side-label">Navigate</div>', unsafe_allow_html=True)
        nav = st.radio(
            "Section",
            ui.NAV_SECTIONS,
            key="nav",
            label_visibility="collapsed",
        )
    return nav


# ---------------------------------------------------------------------------
# 1 · Overview
# ---------------------------------------------------------------------------
def _performance_figure(rows: Sequence[Dict[str, Any]]) -> go.Figure:
    metrics = [
        ("Precision", "precision", "#2DD4BF"),
        ("Recall", "recall", "#60A5FA"),
        ("F1", "f1", "#A78BFA"),
    ]
    labels = [row["label"] for row in rows]
    fig = go.Figure()
    for title, key, color in metrics:
        fig.add_trace(
            go.Bar(
                y=labels,
                x=[row[key] for row in rows],
                name=title,
                orientation="h",
                marker=dict(color=color, line=dict(width=0)),
                text=[f"{row[key]:.3f}" for row in rows],
                textposition="outside",
                textfont=dict(color="#E5EDF5", size=11),
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>" + title + ": %{x:.3f}<extra></extra>",
            )
        )
    fig.update_layout(
        height=430,
        barmode="group",
        bargap=0.30,
        bargroupgap=0.08,
        margin=dict(l=10, r=44, t=30, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E5EDF5", size=12),
        legend=dict(orientation="h", y=1.10, x=0.0, xanchor="left", font=dict(size=11)),
        xaxis=dict(
            range=[0, 0.50],
            showgrid=True,
            gridcolor="rgba(148,163,184,0.12)",
            zeroline=False,
            tickfont=dict(color="#94A3B8"),
            title=None,
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(color="#E5EDF5", size=11.5), title=None),
    )
    return fig


def page_overview(lexicon_data: Dict[str, Any], ws_triplets: List[Dict[str, Any]], ws_sentences: List[str]) -> None:
    meta = lexicon_data.get("metadata", {})
    filtering = meta.get("filtering", {})
    test_report = load_json_file(TEST_REPORT_PATH)
    eval_report = load_json_file(EVALUATION_REPORT_PATH)
    results = (eval_report or {}).get("results", {})
    dataset_stats = (eval_report or {}).get("dataset", {})

    sp_test = results.get("test", {}).get("SP-ABSA", {})
    base_test = results.get("test", {}).get("Dep-Rule Baseline", {})
    sp_train = results.get("train", {}).get("SP-ABSA", {})
    base_train = results.get("train", {}).get("Dep-Rule Baseline", {})
    suite_summary = (test_report or {}).get("summary", {})

    ui.render_hero(
        "ICDMW 2025 · Beyond Benchmarks",
        "SP-ABSA: interpretable aspect-based sentiment analysis",
        "A complete, reproducible implementation of Syntactic-Pattern Aspect-Based Sentiment "
        "Analysis. Offline aspect-lexicon generation meets an online dependency-pattern extractor "
        "that turns raw customer reviews into actionable (aspect, opinion attribute, sentiment) triplets.",
        pills=[
            ("SemEval-2014 Laptops · ASTE 14lap", True),
            ("spaCy en_core_web_lg", False),
            ("NLTK VADER", False),
            ("6 syntactic patterns", False),
            ("848 canonical aspects", False),
        ],
    )

    suite_value = (
        f"{suite_summary.get('passed', 0)} / {suite_summary.get('total_cases', 0)}"
        if suite_summary
        else "n/a"
    )
    test_f1_value = f"{sp_test['f1']:.4f}" if sp_test else "n/a"
    base_f1_value = f"{base_test['f1']:.4f}" if base_test else "n/a"
    ui.render_metrics(
        [
            {
                "label": "Canonical aspects",
                "value": ui.fmt_int(meta.get("canonical_aspects")),
                "tone": "teal",
                "caption": f"{ui.fmt_int(meta.get('lexicon_terms'))} surface terms · {ui.fmt_int(meta.get('corpus_sentences'))} review sentences",
            },
            {
                "label": "Curated suite",
                "value": suite_value,
                "tone": "teal",
                "caption": "hand-labelled sentence checks passing · test_report.json" if suite_summary else "run pytest to generate outputs/test_report.json",
            },
            {
                "label": "Workspace triplets",
                "value": ui.fmt_int(len(ws_triplets)),
                "tone": "blue",
                "caption": f"{ui.fmt_int(len(ws_sentences))} sentences · {ui.fmt_int(len({t.get('aspect') for t in ws_triplets}))} aspects in view",
            },
            {
                "label": "Test F1 · SP-ABSA",
                "value": test_f1_value,
                "tone": "blue",
                "caption": "measured on 328 test sentences (micro-averaged)" if sp_test else "evaluation report not generated yet",
            },
            {
                "label": "Test F1 · Dep-Rule",
                "value": base_f1_value,
                "tone": "violet",
                "caption": "controlled baseline on the identical matching protocol" if base_test else "",
            },
            {
                "label": "Paper-reported F1",
                "value": f"{PAPER_REFERENCE['SP-ABSA']['f1']:.3f}",
                "tone": "neutral",
                "caption": "ICDMW 2025 reference value — not reproduced by this protocol",
            },
        ]
    )

    # --- methodology & diagram -------------------------------------------
    ui.render_section(
        "How it works",
        "Two stages, one shared engine",
        "The offline stage learns the aspect vocabulary once; the online stage uses dependency "
        "relations to decide which opinion words describe which aspect.",
    )
    col_offline, col_diagram = st.columns([1.05, 1.0], gap="large")
    with col_offline:
        st.markdown(
            f'<div class="panel-title"><span class="pattern-tag alt-blue">Offline</span>'
            "Aspect-lexicon generation · Algorithm 1</div>",
            unsafe_allow_html=True,
        )
        ui.render_pipeline(
            [
                (
                    "Candidate mining",
                    f"Extract noun chunks from {ui.fmt_int(meta.get('corpus_sentences'))} laptop-review sentences (train + dev + test) and keep their NOUN/PROPN tokens.",
                    True,
                ),
                (
                    "Noise filtering",
                    f"Drop stop words, generic domain terms, tokens shorter than 3 characters and non-letter tokens → {ui.fmt_int(filtering.get('kept_unique'))} surface terms kept.",
                    True,
                ),
                (
                    "Hybrid single-pass clustering",
                    "Two phrases join a cluster when spaCy cosine similarity > 0.8 OR one is a multi-word phrase containing the other.",
                    True,
                ),
                (
                    "Canonical aspect selection",
                    f"The most frequent member becomes the canonical aspect → {ui.fmt_int(meta.get('canonical_aspects'))} canonical aspects.",
                    True,
                ),
            ]
        )
        st.markdown(
            f'<div class="panel-title" style="margin-top:16px"><span class="pattern-tag">Online</span>'
            "Triplet extraction</div>",
            unsafe_allow_html=True,
        )
        ui.render_pipeline(
            [
                (
                    "Preprocessing",
                    "Lowercase, strip URLs, standardise the pronoun it → the product, normalise whitespace and punctuation.",
                    False,
                ),
                (
                    "Aspect matching",
                    "spaCy PhraseMatcher scans the sentence against the lexicon surface terms and maps matched spans to canonical aspects.",
                    False,
                ),
                (
                    "Dependency pattern mining",
                    "Six syntactic pattern rules over nsubj, acomp, amod, advmod, conj and dobj relations produce triplets.",
                    False,
                ),
                (
                    "Two-stage VADER + deduplication",
                    "Isolated-attribute VADER with negation handling, sentence-context fallback when neutral, then dedup on (aspect, attribute, sentiment).",
                    False,
                ),
            ]
        )
    with col_diagram:
        diagram = ASSETS_DIR / "framework_diagram.png"
        if diagram.exists():
            st.image(str(diagram), width="stretch")
        ui.render_callout(
            f"<b>Filtering audit.</b> {ui.fmt_int(filtering.get('raw_unique'))} raw unique candidates → "
            f"{ui.fmt_int(filtering.get('kept_unique'))} kept after removing "
            f"{ui.fmt_int(filtering.get('removed_unique'))} terms "
            f"(generic: {filtering.get('removed_by_reason', {}).get('generic_term', {}).get('unique', 0)}, "
            f"stop words: {filtering.get('removed_by_reason', {}).get('stop_word', {}).get('unique', 0)}, "
            f"short: {filtering.get('removed_by_reason', {}).get('too_short', {}).get('unique', 0)}).",
            tone="blue",
        )
        ui.render_callout(
            "<b>Honest note.</b> This is a faithful re-implementation, not a copy of the paper's "
            "private outputs. Under our published matching protocol the Dep-Rule baseline slightly "
            "edges SP-ABSA on the test split; both remain far below the paper-reported 0.283 F1. "
            "Details and limitations are documented in the README and notebook.",
            tone="amber",
        )

    # --- six patterns ------------------------------------------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    ui.render_section(
        "Rule catalogue",
        "The six syntactic patterns",
        "Each pattern is a dedicated dependency checker with its own explanation string; "
        "the same checkers power the notebook, the tests and this dashboard.",
    )
    ui.render_pattern_reference()

    # --- measured vs paper-reported ---------------------------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    ui.render_section(
        "Evaluation",
        "Measured performance vs. paper-reported reference",
        "Reproducing the paper's evaluation: partial substring matching on both aspect and attribute, "
        "exact sentiment matching, one-to-one greedy matching per sentence and micro-averaged counts.",
    )
    rows: List[Dict[str, Any]] = []
    chart_rows: List[Dict[str, Any]] = []
    if sp_test:
        chart_rows.append(
            {
                "label": "SP-ABSA · test (measured)",
                "precision": sp_test["precision"],
                "recall": sp_test["recall"],
                "f1": sp_test["f1"],
            }
        )
    if base_test:
        chart_rows.append(
            {
                "label": "Dep-Rule · test (measured)",
                "precision": base_test["precision"],
                "recall": base_test["recall"],
                "f1": base_test["f1"],
            }
        )
    if sp_train:
        chart_rows.append(
            {
                "label": "SP-ABSA · train (measured)",
                "precision": sp_train["precision"],
                "recall": sp_train["recall"],
                "f1": sp_train["f1"],
            }
        )
    if base_train:
        chart_rows.append(
            {
                "label": "Dep-Rule · train (measured)",
                "precision": base_train["precision"],
                "recall": base_train["recall"],
                "f1": base_train["f1"],
            }
        )
    chart_rows.append(
        {
            "label": "SP-ABSA · paper-reported (reference)",
            **PAPER_REFERENCE["SP-ABSA"],
        }
    )
    chart_rows.append(
        {
            "label": "Dep-Rule · paper-reported (reference)",
            **PAPER_REFERENCE["Dep-Rule Baseline"],
        }
    )
    col_chart, col_notes = st.columns([1.35, 1.0], gap="large")
    with col_chart:
        st.plotly_chart(_performance_figure(chart_rows), width="stretch", config=ui.PLOTLY_CONFIG)
    with col_notes:
        for split_name, split_label in (("test", "Test split"), ("train", "Train split")):
            for model_name in ("SP-ABSA", "Dep-Rule Baseline"):
                res = results.get(split_name, {}).get(model_name)
                if not res:
                    continue
                rows.append(
                    {
                        "Split": split_label,
                        "Model": model_name,
                        "Precision": round(res["precision"], 4),
                        "Recall": round(res["recall"], 4),
                        "F1": round(res["f1"], 4),
                        "TP": res["tp"],
                        "FP": res["fp"],
                        "FN": res["fn"],
                    }
                )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        test_info = dataset_stats.get("test", {})
        train_info = dataset_stats.get("train", {})
        st.caption(
            f"Corpus: ASTE-Data-V2 14lap · train {train_info.get('sentences', '—')} sentences / "
            f"{train_info.get('triplets', '—')} triplets · test {test_info.get('sentences', '—')} sentences / "
            f"{test_info.get('triplets', '—')} triplets. Matching is one-to-one, so substring matches "
            "cannot inflate recall. The paper's protocol and lexicon are not identical to ours, so the "
            "reference bars are context only."
        )
        if test_report:
            st.caption(
                f"Curated behavioural suite: {suite_summary.get('passed')} / {suite_summary.get('total_cases')} "
                f"sentence cases pass ({ui.fmt_int(suite_summary.get('expected_triplets'))} expected triplets) — "
                "see outputs/test_report.json."
            )


# ---------------------------------------------------------------------------
# 2 · Text Analysis
# ---------------------------------------------------------------------------
def _triplet_download_payload(run: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sentence": run["sentence"],
        "processed_sentence": preprocess_text(run["sentence"]),
        "triplet_count": len(run["triplets"]),
        "triplets": run["triplets"],
    }


def page_text_analysis(extractor: Any, lexicon_data: Dict[str, Any]) -> None:
    ui.render_hero(
        "Online extractor",
        "Text Analysis",
        "Paste a single review sentence. SP-ABSA preprocesses it, matches known aspects with "
        "spaCy PhraseMatcher, applies the six dependency rules and scores each opinion attribute "
        "with two-stage VADER.",
        pills=[("Live engine", True), ("PhraseMatcher lexicon", False), ("Two-stage VADER", False)],
        compact=True,
    )
    ui.render_section(
        "Try the engine",
        "Enter a review sentence",
        "Click an example chip to load it into the box, then press Analyze. Extracted triplets "
        "appear below with their dependency explanations and CSV/JSON downloads.",
    )
    st.text_area(
        "Review sentence",
        key="single_text",
        height=110,
        placeholder="e.g. The screen is bright, but the battery life drains too quickly.",
        label_visibility="collapsed",
    )
    st.caption("Example chips:")
    chips = st.columns(len(EXAMPLE_REVIEWS))
    for col, (label, sentence) in zip(chips, EXAMPLE_REVIEWS):
        col.button(
            label,
            key=f"example_chip_{label}",
            on_click=_set_example,
            args=(sentence,),
            width="stretch",
            help=sentence,
        )

    col_run, col_clear, _spacer = st.columns([1, 1, 2.4])
    analyze_clicked = col_run.button("Analyze", type="primary", key="analyze_single", width="stretch")
    clear_clicked = col_clear.button("Clear text", key="clear_single_text", width="stretch")
    if clear_clicked:
        st.session_state.single_text = ""
        st.rerun()

    if analyze_clicked:
        text = (st.session_state.get("single_text") or "").strip()
        if not text:
            st.warning("Enter a review sentence or load an example first.")
        else:
            started = time.perf_counter()
            try:
                triplets = extractor.extract(text)
            except Exception as exc:  # pragma: no cover - defensive UI guard
                st.error(f"The engine could not analyse this sentence: {exc}")
                triplets = None
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            if triplets is not None:
                run = {
                    "sentence": text,
                    "triplets": ui.tag_triplets(triplets, SOURCE_TEXT),
                    "elapsed_ms": elapsed_ms,
                    "analyzed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                runs = [r for r in st.session_state.single_runs if r["sentence"] != text]
                runs.append(run)
                st.session_state.single_runs = runs
                st.session_state.last_single_sentence = text
                if len(runs) > 25:
                    st.session_state.single_runs = runs[-25:]
                st.rerun()

    runs: List[Dict[str, Any]] = st.session_state.get("single_runs", [])
    run: Optional[Dict[str, Any]] = None
    if runs:
        last_sentence = st.session_state.get("last_single_sentence")
        run = next((r for r in reversed(runs) if r["sentence"] == last_sentence), runs[-1])

    if run is None:
        ui.render_empty_state(
            "⌁",
            "No sentence analysed yet",
            "Type or paste a review sentence above and press Analyze. The extracted triplets, "
            "their dependency explanations and downloadable JSON/CSV appear here.",
        )
        return

    triplets = run["triplets"]
    aspects = {t.get("aspect") for t in triplets}
    if triplets:
        counts = {s: sum(1 for t in triplets if t.get("sentiment") == s) for s in SENTIMENT_ORDER}
        dominant = max(SENTIMENT_ORDER, key=lambda s: counts[s])
    else:
        counts = {s: 0 for s in SENTIMENT_ORDER}
        dominant = "neutral"
    context_fallbacks = sum(1 for t in triplets if t.get("sentiment_stage") == "context")

    st.markdown("<hr>", unsafe_allow_html=True)
    ui.render_section("Result", "Extracted triplets", f"Analysed in {run.get('elapsed_ms', 0):.1f} ms on the live engine.")
    ui.render_metrics(
        [
            {
                "label": "Triplets",
                "value": str(len(triplets)),
                "tone": "teal" if triplets else "neutral",
                "caption": "unique (aspect, attribute, sentiment) rows",
            },
            {
                "label": "Aspects",
                "value": str(len(aspects)),
                "tone": "blue",
                "caption": "canonical aspects resolved by the lexicon",
            },
            {
                "label": "Dominant sentiment",
                "value": dominant.capitalize(),
                "tone": dominant if triplets else "neutral",
                "caption": f"{counts['positive']} positive · {counts['negative']} negative · {counts['neutral']} neutral",
            },
            {
                "label": "Context fallbacks",
                "value": str(context_fallbacks),
                "tone": "violet",
                "caption": "neutral attribute scores re-checked in sentence context",
            },
        ]
    )
    ui.render_quote("Processed sentence (after normalisation)", preprocess_text(run["sentence"]))
    ui.render_quote("Original input", run["sentence"])

    if triplets:
        ui.render_triplet_cards(triplets, max_cards=24, show_explanation=True)
        with st.expander("Triplet table & downloads", expanded=False):
            frame = ui.triplets_to_df(triplets)
            st.dataframe(
                frame[
                    [
                        "aspect",
                        "aspect_surface",
                        "attribute",
                        "sentiment",
                        "score",
                        "pattern",
                        "negated",
                        "negation_cue",
                        "sentiment_stage",
                    ]
                ],
                hide_index=True,
                width="stretch",
            )
            col_csv, col_json, _ = st.columns([1, 1, 2])
            col_csv.download_button(
                "Download CSV",
                data=ui.csv_bytes(frame),
                file_name="sp_absa_text_triplets.csv",
                mime="text/csv",
                key="dl_text_csv",
                width="stretch",
            )
            col_json.download_button(
                "Download JSON",
                data=ui.json_bytes(_triplet_download_payload(run)),
                file_name="sp_absa_text_triplets.json",
                mime="application/json",
                key="dl_text_json",
                width="stretch",
            )
    else:
        ui.render_callout(
            "<b>No triplet matched this sentence.</b> Either the aspect phrase is not in the "
            "offline lexicon, or none of the six syntactic patterns applies (for example a bare "
            "noun phrase with no opinion word). Try one of the example chips to see coverage.",
            tone="amber",
        )

    if len(runs) > 1:
        with st.expander(f"Recent analyses in this session ({len(runs)})", expanded=False):
            recent = pd.DataFrame(
                [
                    {
                        "sentence": r["sentence"],
                        "triplets": len(r["triplets"]),
                        "elapsed_ms": r.get("elapsed_ms", 0.0),
                        "analyzed_at_utc": r.get("analyzed_at_utc", ""),
                    }
                    for r in reversed(runs)
                ]
            )
            st.dataframe(recent, hide_index=True, width="stretch")
            if st.button("Remove all Text Analysis runs from the workspace", key="clear_single_runs"):
                st.session_state.single_runs = []
                st.session_state.last_single_sentence = None
                st.rerun()
    _ = lexicon_data  # kept for signature symmetry with other pages


# ---------------------------------------------------------------------------
# 3 · Explainability
# ---------------------------------------------------------------------------
def _highlight_tokens_html(extractor: Any, triplet: Dict[str, Any]) -> str:
    processed = triplet.get("processed_sentence") or preprocess_text(
        triplet.get("source_text") or triplet.get("sentence") or ""
    )
    if not processed:
        return ""
    doc = extractor.nlp(processed)
    a0 = triplet.get("aspect_local_start")
    a1 = triplet.get("aspect_local_end")
    ai = triplet.get("attribute_local_index")
    cue = (triplet.get("negation_cue") or "").lower()
    chunks: List[str] = []
    for token in doc:
        classes = ["hl-token"]
        title = f"{token.pos_} · {token.dep_} → {token.head.text}"
        if a0 is not None and a1 is not None and int(a0) <= token.i < int(a1):
            classes.append("hl-aspect")
        elif ai is not None and token.i == int(ai):
            classes.append("hl-attribute")
        elif cue and token.lower_ == cue and token.dep_ in {"neg", "advmod"}:
            classes.append("hl-negation")
        if token.is_space:
            chunks.append(" ")
            continue
        text = ui.esc(token.text)
        if token.is_punct and not token.whitespace_:
            chunks.append(f'<span class="hl-punct" title="{ui.esc(title)}">{text}</span>')
        else:
            chunks.append(
                f'<span class="{" ".join(classes)}" title="{ui.esc(title)}">{text}</span>{token.whitespace_}'
            )
    return "".join(chunks)


def _explain_trace(extractor: Any, triplet: Dict[str, Any], lexicon_data: Dict[str, Any]) -> List[Tuple[str, str]]:
    clusters = cluster_map(lexicon_data)
    aspect = triplet.get("aspect", "")
    surface = triplet.get("aspect_surface") or aspect
    cluster = clusters.get(aspect)
    pattern = triplet.get("pattern", "")
    pattern_function = triplet.get("pattern_function") or ui.PATTERN_FUNCTION.get(pattern, "")
    stage = triplet.get("sentiment_stage", "")
    stage_label = "sentence-context fallback" if stage == "context" else "attribute isolation"
    score = float(triplet.get("score", 0.0) or 0.0)
    attribute_score = float(triplet.get("attribute_score", 0.0) or 0.0)
    context_score = float(triplet.get("context_score", 0.0) or 0.0)
    cue = triplet.get("negation_cue")

    if cluster:
        cluster_detail = (
            f'PhraseMatcher matched surface “<b>{ui.esc(surface)}</b>” → canonical '
            f'“<b>{ui.esc(aspect)}</b>”. Its lexicon cluster has {cluster.get("size", 0)} surface '
            f'terms; the canonical form occurs {ui.fmt_int(cluster.get("frequency"))} times '
            f'(cluster total {ui.fmt_int(cluster.get("total_frequency"))}).'
        )
    else:
        cluster_detail = (
            f'PhraseMatcher matched surface “<b>{ui.esc(surface)}</b>” → canonical '
            f'“<b>{ui.esc(aspect)}</b>”.'
        )

    if triplet.get("negated"):
        negation_detail = (
            f"Syntactic negation detected — cue <b>“{ui.esc(cue or 'syntax')}”</b> in the "
            "attribute's dependency scope. VADER scored the negated span "
            f"<span class=\"mono\">{ui.esc(triplet.get('stage1_text') or '')}</span> instead of the bare attribute."
        )
    else:
        negation_detail = (
            "No negation cue in the attribute's dependency scope. "
            f"Stage-1 VADER span: <span class=\"mono\">{ui.esc(triplet.get('stage1_text') or triplet.get('attribute', ''))}</span>."
        )

    if stage == "context":
        sentiment_detail = (
            f"Attribute-isolation score was <b>{ui.fmt_score(attribute_score)}</b>, inside the neutral band "
            f"(−0.05, +0.05), so VADER re-scored the full sentence (<b>{ui.fmt_score(context_score)}</b>). "
            f"The final score <b>{ui.fmt_score(score)}</b> is {ui.esc(triplet.get('sentiment', 'neutral'))}."
        )
    else:
        sentiment_detail = (
            f"Attribute-isolation score <b>{ui.fmt_score(attribute_score)}</b> fell outside the neutral band "
            f"(−0.05, +0.05), so it was decisive and no context fallback was needed. "
            f"Full-sentence context score for reference: {ui.fmt_score(context_score)}. "
            f"Final score <b>{ui.fmt_score(score)}</b> → {ui.esc(triplet.get('sentiment', 'neutral'))}."
        )

    return [
        ("Input", ui.esc(triplet.get("source_text") or triplet.get("sentence") or "")),
        (
            "Preprocessing",
            "Lowercase → strip URLs → replace standalone “it” with “the product” → collapse whitespace → "
            "normalise punctuation. Result:<br>"
            f'<span class="mono">{ui.esc(triplet.get("processed_sentence") or preprocess_text(triplet.get("sentence") or ""))}</span>',
        ),
        ("Aspect lookup", cluster_detail),
        (
            "Dependency rule",
            f"<b>{ui.esc(pattern)}</b> · <span class=\"mono\">{ui.esc(pattern_function)}()</span><br>"
            f"{ui.esc(triplet.get('dependency_explanation') or '')}",
        ),
        ("Negation", negation_detail),
        ("VADER sentiment", sentiment_detail + f"<br>Decisive stage: <b>{ui.esc(stage_label)}</b>."),
        (
            "Deduplication",
            f"Final triplet key: (<b>{ui.esc(aspect)}</b>, <b>{ui.esc(triplet.get('attribute', ''))}</b>, "
            f"<b>{ui.esc(triplet.get('sentiment', ''))}</b>). Repeated matches for this key are merged, "
            "keeping the first pattern that fired.",
        ),
    ]


def page_explainability(extractor: Any, lexicon_data: Dict[str, Any], ws_triplets: List[Dict[str, Any]]) -> None:
    ui.render_hero(
        "Glass-box reasoning",
        "Explainability",
        "Inspect any triplet from the current workspace: how the aspect was resolved from the "
        "lexicon, which dependency relation fired, how negation was scoped and which VADER "
        "stage decided the sentiment.",
        pills=[("PhraseMatcher trace", True), ("Dependency tree", False), ("VADER stage audit", False)],
        compact=True,
    )
    if not ws_triplets:
        ui.render_empty_state(
            "◎",
            "Nothing to explain yet",
            "Analyse a sentence in Text Analysis, upload a batch, or load the sample corpus to "
            "populate the workspace with triplets.",
        )
        st.button("Open Text Analysis", on_click=_goto, args=("Text Analysis",), key="goto_text_explain")
        return

    ui.render_section(
        "Triplet inspector",
        "Choose a triplet",
        f"{ui.fmt_int(len(ws_triplets))} triplets in the current workspace. "
        "Every explanation below is generated from the live parse of the selected triplet.",
    )

    def _label(index: int) -> str:
        t = ws_triplets[index]
        return (
            f"{index + 1:03d} · {t.get('aspect')} → {t.get('attribute')} "
            f"({t.get('sentiment')}) · {strip_sentence(t)}"
        )

    selected_index = st.selectbox(
        "Triplet to inspect",
        options=list(range(len(ws_triplets))),
        format_func=_label,
        key="explain_choice",
    )
    triplet = ws_triplets[int(selected_index)]

    sentiment = str(triplet.get("sentiment", "neutral"))
    stage = triplet.get("sentiment_stage", "")
    pattern = triplet.get("pattern", "")
    surface = triplet.get("aspect_surface") or triplet.get("aspect", "")
    caption_surface = (
        f'surface: “{ui.esc(surface)}”' if str(surface).lower() != str(triplet.get("aspect", "")).lower() else "exact canonical match"
    )
    ui.render_readout(
        [
            {
                "label": "Aspect",
                "value": str(triplet.get("aspect", "")),
                "caption": f'surface: “{surface}”' if str(surface).lower() != str(triplet.get("aspect", "")).lower() else "canonical aspect",
                "accent": "teal",
            },
            {
                "label": "Attribute",
                "value": str(triplet.get("attribute", "")),
                "caption": f"{triplet.get('attribute_pos', '')} · dep: {triplet.get('attribute_dep', '')}".strip(" ·"),
                "accent": "blue",
            },
            {
                "label": "Sentiment",
                "value_html": ui.sentiment_badge(sentiment),
                "caption": f"score {ui.fmt_score(triplet.get('score', 0.0))} · {'context' if stage == 'context' else 'attribute'} stage",
                "accent": "green" if sentiment == "positive" else ("red" if sentiment == "negative" else "amber"),
            },
            {
                "label": "Pattern",
                "value_html": ui.pattern_tag(pattern),
                "caption": f"{triplet.get('pattern_function') or ui.PATTERN_FUNCTION.get(pattern, '')}()",
                "accent": "teal",
            },
            {
                "label": "Negation",
                "value": "Yes" if triplet.get("negated") else "No",
                "caption": f'cue “{triplet.get("negation_cue")}”' if triplet.get("negated") else "no cue in scope",
                "accent": "amber" if triplet.get("negated") else "",
            },
        ]
    )

    col_sentence, col_trace = st.columns([1.0, 1.05], gap="large")
    with col_sentence:
        st.markdown('<div class="panel-title">Token roles in the processed sentence</div>', unsafe_allow_html=True)
        highlighted = _highlight_tokens_html(extractor, triplet)
        st.markdown(f'<div class="hl-sentence">{highlighted}</div>', unsafe_allow_html=True)
        ui.render_legend(
            [
                ("Aspect span", "#2DD4BF"),
                ("Attribute token", "#60A5FA"),
                ("Negation cue", "#F0ABFC"),
            ]
        )
        st.caption("Hover a token to see its POS tag, dependency label and head word.")
        st.markdown(
            '<div class="panel-title" style="margin-top:16px">Why this triplet exists</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="glass-panel" style="margin-bottom:0">{ui.esc(triplet.get("explanation") or "")}</div>',
            unsafe_allow_html=True,
        )
        same_sentence = [
            t for t in ws_triplets
            if t.get("sentence") == triplet.get("sentence") and t.get("source") == triplet.get("source")
        ]
        st.caption(
            f'{len(same_sentence)} triplet(s) were extracted from this sentence. '
            "Pick another in Explainability to compare rules."
        )
    with col_trace:
        ui.render_trace(_explain_trace(extractor, triplet, lexicon_data))

    with st.expander("Dependency parse of the processed sentence", expanded=False):
        trace_frame, processed = ui.build_dependency_trace(extractor, triplet)
        if processed:
            st.caption(f"spaCy en_core_web_lg parse of: “{processed}”")
        st.dataframe(trace_frame, hide_index=True, width="stretch", height=310)

    with st.expander("Pattern dictionary", expanded=False):
        ui.render_pattern_reference()


# ---------------------------------------------------------------------------
# 4 · Batch Analysis
# ---------------------------------------------------------------------------
def _execute_batch(extractor: Any, sentences: List[str], source: str, file_info: Dict[str, Any]) -> None:
    progress = st.progress(0.0, text="Running SP-ABSA over the batch...")

    def _callback(done: int, total: int) -> None:
        progress.progress(
            float(done) / float(max(total, 1)),
            text=f"Running SP-ABSA over the batch... {done}/{total}",
        )

    result = ui.run_batch(extractor, sentences, source=source, progress_callback=_callback)
    result["source"] = source
    result["file_info"] = file_info
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    progress.empty()
    st.session_state.batch_result = result


def page_batch(extractor: Any) -> None:
    ui.render_hero(
        "Bulk extraction",
        "Batch Analysis",
        "Upload a CSV with a sentence/text column or a TXT file with one review sentence per line. "
        "SP-ABSA runs the exact same engine as Text Analysis, then summarises patterns, sentiment "
        "and aspect volume with CSV/JSON downloads.",
        pills=[("CSV / TXT upload", True), ("CSV & JSON downloads", False), (f"Up to {ui.MAX_BATCH_SENTENCES} sentences", False)],
        compact=True,
    )
    ui.render_section(
        "Input",
        "Upload reviews or use the template",
        "CSV: a column named sentence, text, review, comment or content is used (a single-column "
        "CSV also works). TXT: one non-empty line per sentence.",
    )

    col_upload, col_template = st.columns([1.3, 1.0], gap="large")
    with col_upload:
        uploaded = st.file_uploader(
            "Upload a CSV or TXT file",
            type=["csv", "txt"],
            key="batch_uploader",
            help=f"Maximum {ui.MAX_BATCH_SENTENCES} sentences are processed per run.",
        )
        run_upload_clicked = st.button(
            "Run batch analysis",
            type="primary",
            key="run_upload_batch",
            disabled=uploaded is None,
            width="stretch",
        )
    with col_template:
        st.caption("Template · 14 curated sentences from the behavioural test suite")
        st.download_button(
            "Download template CSV",
            data=ui.example_batch_csv(),
            file_name="sp_absa_batch_template.csv",
            mime="text/csv",
            key="dl_batch_template",
            width="stretch",
        )
        run_template_clicked = st.button(
            "Run 14-sentence template",
            key="run_template_batch",
            width="stretch",
        )
        if st.session_state.get("batch_result") and st.button(
            "Clear batch results", key="clear_batch", width="stretch"
        ):
            st.session_state.batch_result = None
            st.rerun()

    if run_template_clicked:
        template_bytes = ui.example_batch_csv()
        sentences, info = ui.load_batch_file(template_bytes, "template.csv")
        _execute_batch(extractor, sentences, "Batch upload: template.csv", info)
        st.rerun()

    if run_upload_clicked and uploaded is not None:
        try:
            sentences, info = ui.load_batch_file(uploaded.getvalue(), uploaded.name)
        except ValueError as exc:
            st.error(f"Could not read “{uploaded.name}”: {exc}")
        else:
            if len(sentences) > ui.MAX_BATCH_SENTENCES:
                st.warning(
                    f"“{uploaded.name}” contains {len(sentences)} sentences; only the first "
                    f"{ui.MAX_BATCH_SENTENCES} are processed."
                )
                sentences = sentences[: ui.MAX_BATCH_SENTENCES]
            _execute_batch(extractor, sentences, f"Batch upload: {uploaded.name}", info)
            st.rerun()

    batch = st.session_state.get("batch_result")
    if not batch:
        ui.render_empty_state(
            "⇪",
            "No batch results yet",
            "Upload a CSV or TXT file and press Run batch analysis, or run the 14-sentence template "
            "to see pattern coverage, sentiment mix and downloadable results.",
        )
        return

    triplets: List[Dict[str, Any]] = batch.get("triplets", [])
    sentences: List[str] = batch.get("sentences", [])
    per_sentence: List[Dict[str, Any]] = batch.get("per_sentence", [])
    with_triplets = sum(1 for row in per_sentence if row.get("triplet_count", 0) > 0)
    coverage = (100.0 * with_triplets / len(sentences)) if sentences else 0.0
    info = batch.get("file_info", {})

    st.markdown("<hr>", unsafe_allow_html=True)
    ui.render_section("Results", "Batch summary", f"Source: {batch.get('source', 'batch')}")
    ui.render_metrics(
        [
            {
                "label": "Sentences processed",
                "value": ui.fmt_int(len(sentences)),
                "tone": "blue",
                "caption": f"{info.get('format', 'file')} · {info.get('rows_used', len(sentences))} usable rows",
            },
            {
                "label": "Triplets extracted",
                "value": ui.fmt_int(len(triplets)),
                "tone": "teal",
                "caption": f"{len(triplets) / len(sentences):.2f} triplets per sentence" if sentences else "",
            },
            {
                "label": "Sentence coverage",
                "value": f"{coverage:.0f}%",
                "tone": "violet",
                "caption": f"{with_triplets} of {len(sentences)} sentences produced at least one triplet",
            },
            {
                "label": "Elapsed",
                "value": f"{float(batch.get('elapsed_seconds', 0.0)):.2f}s",
                "tone": "neutral",
                "caption": f"mean {1000.0 * float(batch.get('elapsed_seconds', 0.0)) / max(len(sentences), 1):.1f} ms per sentence",
            },
        ]
    )
    if not triplets:
        ui.render_callout(
            "<b>No triplets were extracted from this batch.</b> Check that the sentences are in "
            "English, mention product aspects covered by the lexicon and contain an opinion word.",
            tone="amber",
        )

    if info.get("format") == "CSV":
        ui.render_callout(
            f"<b>File read.</b> Used column “{ui.esc(info.get('column'))}” from {ui.fmt_int(info.get('rows_read'))} CSV rows; "
            f"{ui.fmt_int(info.get('rows_used'))} non-empty sentences were passed to the engine.",
            tone="blue",
        )

    if triplets:
        frame = ui.triplets_to_df(triplets)
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            st.markdown(lw.pattern_bar_html(frame), unsafe_allow_html=True)
        with col_right:
            st.markdown(lw.sentiment_donut_html(frame), unsafe_allow_html=True)

        with st.expander("Top aspects and attributes in this batch", expanded=False):
            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                st.markdown(
                    lw.frequency_bar_html(
                        frame,
                        "aspect",
                        "Top aspects",
                        "Most frequent canonical aspects in this batch",
                        "aspect-volume",
                        top_n=10,
                    ),
                    unsafe_allow_html=True,
                )
            with col_b:
                st.markdown(
                    lw.frequency_bar_html(
                        frame,
                        "attribute",
                        "Top attributes",
                        "Most frequent opinion attributes in this batch",
                        "attribute-frequency",
                        top_n=10,
                    ),
                    unsafe_allow_html=True,
                )

        ui.render_section("Downloads & table", "Results for this batch", f"{ui.fmt_int(len(triplets))} triplets from {batch.get('source', 'batch')}")
        downloads = ui.triplets_to_df(triplets)
        batch_payload = {
            "generated_at_utc": batch.get("completed_at_utc"),
            "source": batch.get("source"),
            "file_info": info,
            "sentences_processed": len(sentences),
            "triplet_count": len(triplets),
            "elapsed_seconds": batch.get("elapsed_seconds"),
            "per_sentence": per_sentence,
            "triplets": triplets,
        }
        per_sentence_df = pd.DataFrame(per_sentence)
        col_csv, col_json, col_per = st.columns(3)
        col_csv.download_button(
            "Download triplets CSV",
            data=ui.csv_bytes(downloads),
            file_name="sp_absa_batch_triplets.csv",
            mime="text/csv",
            key="dl_batch_csv",
            width="stretch",
        )
        col_json.download_button(
            "Download results JSON",
            data=ui.json_bytes(batch_payload),
            file_name="sp_absa_batch_results.json",
            mime="application/json",
            key="dl_batch_json",
            width="stretch",
        )
        col_per.download_button(
            "Download per-sentence CSV",
            data=ui.csv_bytes(per_sentence_df),
            file_name="sp_absa_batch_per_sentence.csv",
            mime="text/csv",
            key="dl_batch_per_csv",
            width="stretch",
        )

        ui.render_triplet_cards(triplets, max_cards=12, show_explanation=False)
        if len(triplets) > 12:
            st.caption(f"Showing the first 12 of {len(triplets)} triplets as cards. The full set is in the table and downloads.")
        with st.expander("Full triplet table", expanded=False):
            st.dataframe(
                downloads[
                    [
                        "sentence",
                        "aspect",
                        "aspect_surface",
                        "attribute",
                        "sentiment",
                        "score",
                        "pattern",
                        "negated",
                        "sentiment_stage",
                    ]
                ],
                hide_index=True,
                width="stretch",
                height=360,
            )
    with st.expander("Per-sentence triplet counts", expanded=False):
        st.dataframe(pd.DataFrame(per_sentence), hide_index=True, width="stretch", height=300)


# ---------------------------------------------------------------------------
# 5 · Analytics & Priority Matrix
# ---------------------------------------------------------------------------
def page_analytics(ws_triplets: List[Dict[str, Any]], ws_sentences: List[str]) -> None:
    ui.render_hero(
        "Actionable insights",
        "Analytics & Priority Matrix",
        "Turn the current workspace into product intelligence: aspect mention volume, average "
        "sentiment, opinion attributes and a transparent priority matrix that separates urgent "
        "fixes from strengths worth promoting.",
        pills=[("Live workspace analytics", True), ("Priority quadrants", False), ("CSV export", False)],
        compact=True,
    )
    if not ws_triplets:
        ui.render_empty_state(
            "▦",
            "The workspace is empty",
            "Load the sample corpus, analyse a sentence in Text Analysis or upload a batch file. "
            "Every chart on this page is recomputed from the triplets currently in the workspace.",
        )
        st.button("Open Overview to load the sample corpus", on_click=_goto, args=("Overview",), key="goto_overview_empty")
        return

    df = ui.triplets_to_df(ws_triplets)
    total = len(df)
    counts = {s: int((df["sentiment"] == s).sum()) for s in SENTIMENT_ORDER}
    aspect_count = int(df["aspect"].nunique())
    attribute_count = int(df["attribute"].nunique())
    summaries = aspect_summary(df)
    inferred_count = int((df["sentiment_stage"] == "context").sum())

    ui.render_metrics(
        [
            {"label": "Triplets in workspace", "value": ui.fmt_int(total), "tone": "teal", "caption": f"{ui.fmt_int(len(ws_sentences))} unique sentences"},
            {"label": "Aspects", "value": ui.fmt_int(aspect_count), "tone": "blue", "caption": f"{ui.fmt_int(attribute_count)} distinct opinion attributes"},
            {"label": "Positive", "value": f"{100.0 * counts['positive'] / total:.1f}%", "tone": "positive", "caption": f"{ui.fmt_int(counts['positive'])} triplets with positive sentiment"},
            {"label": "Negative", "value": f"{100.0 * counts['negative'] / total:.1f}%", "tone": "negative", "caption": f"{ui.fmt_int(counts['negative'])} triplets with negative sentiment"},
            {"label": "Neutral", "value": f"{100.0 * counts['neutral'] / total:.1f}%", "tone": "neutral", "caption": f"{ui.fmt_int(counts['neutral'])} triplets; {ui.fmt_int(inferred_count)} decided by sentence context"},
        ]
    )

    ui.render_section("Distributions", "Sentiment mix, volume and opinion vocabulary", "Hover any chart for exact counts.")
    col_donut, col_volume = st.columns([0.85, 1.3], gap="large")
    with col_donut:
        st.plotly_chart(plotly_sentiment_donut(df, height=360), width="stretch", config=ui.PLOTLY_CONFIG)
    with col_volume:
        st.plotly_chart(plotly_aspect_volume(df, top_n=10, height=360), width="stretch", config=ui.PLOTLY_CONFIG)

    with st.expander("Most frequent opinion attributes", expanded=False):
        st.plotly_chart(plotly_attribute_frequency(df, top_n=12, height=390), width="stretch", config=ui.PLOTLY_CONFIG)

    st.markdown("<hr>", unsafe_allow_html=True)
    ui.render_section(
        "Decision support",
        "Aspect Priority Matrix",
        "Each bubble is an aspect: x = average VADER score from −1 to +1, y = number of mentions, "
        "bubble size and colour reinforce the same two dimensions. The median mention count in the "
        "current workspace defines the high/low volume boundary. Aspects with identical coordinates "
        "are dodged slightly so every bubble and label stays readable.",
    )
    ui.render_legend(
        [
            ("Urgent Action · high volume, negative avg", QUADRANT_TONES["Urgent Action"]),
            ("Praise & Promote · high volume, positive avg", QUADRANT_TONES["Praise & Promote"]),
            ("Monitor · lower volume, negative avg", QUADRANT_TONES["Monitor"]),
            ("Leverage · lower volume, positive avg", QUADRANT_TONES["Leverage"]),
        ]
    )
    top_aspects_options = [5, 10, 15, 20, 30, int(summaries.shape[0])]
    top_options = sorted({min(x, int(summaries.shape[0])) for x in top_aspects_options if x > 0})
    default_top = min(15, int(summaries.shape[0]))
    if len(top_options) >= 2:
        top_n = st.select_slider(
            "Maximum aspects plotted (largest mention volume first)",
            options=top_options,
            value=default_top if default_top in top_options else top_options[-1],
            key="priority_top_n",
        )
    else:
        top_n = top_options[0]
        st.caption(f"Only {top_n} aspect is present, so the matrix plots all of them.")
    st.plotly_chart(
        plotly_priority_matrix(df, top_n=int(top_n), height=600),
        width="stretch",
        config=ui.PLOTLY_CONFIG,
    )

    table = ui.priority_table(df)
    median_volume = float(summaries["volume"].median())
    ui.render_callout(
        f"<b>Scoring rule.</b> Attention score = mentions × (1 − avg sentiment) / 2; higher means more "
        f"volume combined with more negative sentiment. High-volume means mentions ≥ median "
        f"({median_volume:.1f}) in this workspace. Quadrant boundary on sentiment is 0.",
        tone="blue",
    )
    ui.render_section(
        "Priority table",
        "Recommended actions per aspect",
        "Filter by quadrant to focus a product review. The downloadable CSV contains every aspect in the workspace.",
    )
    selected_quadrants = st.multiselect(
        "Filter by quadrant",
        options=QUADRANT_ORDER,
        default=[],
        placeholder="All quadrants",
        key="priority_quadrant_filter",
    )
    shown = table if not selected_quadrants else table[table["quadrant"].isin(selected_quadrants)]
    st.dataframe(
        shown[
            [
                "aspect",
                "mentions",
                "avg_sentiment",
                "positive",
                "negative",
                "neutral",
                "dominant_sentiment",
                "attention_score",
                "quadrant",
                "recommended_action",
                "action_detail",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "aspect": st.column_config.TextColumn("Aspect", width="medium"),
            "mentions": st.column_config.NumberColumn("Mentions", format="%d"),
            "avg_sentiment": st.column_config.NumberColumn("Avg sentiment", format="%+.3f"),
            "positive": st.column_config.NumberColumn("Pos", format="%d"),
            "negative": st.column_config.NumberColumn("Neg", format="%d"),
            "neutral": st.column_config.NumberColumn("Neu", format="%d"),
            "dominant_sentiment": st.column_config.TextColumn("Dominant"),
            "attention_score": st.column_config.NumberColumn("Attention", format="%.2f"),
            "quadrant": st.column_config.TextColumn("Quadrant", width="medium"),
            "recommended_action": st.column_config.TextColumn("Action"),
            "action_detail": st.column_config.TextColumn("What to do", width="large"),
        },
    )
    if shown.empty:
        st.caption("No aspects match the selected quadrant filter.")
    st.download_button(
        "Download priority table CSV",
        data=ui.csv_bytes(table),
        file_name="sp_absa_priority_matrix.csv",
        mime="text/csv",
        key="dl_priority_csv",
    )


# ---------------------------------------------------------------------------
# 6 · Insight Graph
# ---------------------------------------------------------------------------
def page_insight_graph(ws_triplets: List[Dict[str, Any]]) -> None:
    ui.render_hero(
        "Relationship explorer",
        "Insight Graph",
        "A NetworkX aspect–attribute graph rendered with Plotly: aspects connect to the opinion "
        "attributes customers use to describe them. Hover nodes for mention volume and average "
        "sentiment, drag to rearrange, and focus on a single aspect when something looks interesting.",
        pills=[("NetworkX + Plotly", True), ("Aspect → attribute edges", False), ("Hover for detail", False)],
        compact=True,
    )
    if not ws_triplets:
        ui.render_empty_state(
            "⬡",
            "No relationship data yet",
            "The insight graph is built from triplets in the workspace. Load the sample corpus, "
            "analyse a sentence or run a batch, then come back.",
        )
        return

    df = ui.triplets_to_df(ws_triplets)
    aspect_volume = df["aspect"].value_counts()
    aspect_options = ["All aspects"] + list(aspect_volume.index)

    ui.render_section(
        "Graph controls",
        "Focus the relationship view",
        "Only the strongest attributes per aspect are drawn (ranked by frequency, then average sentiment) "
        "so the graph stays readable.",
    )
    col_aspect, col_top, col_attrs = st.columns([1.3, 1.0, 1.0])
    with col_aspect:
        selected = st.selectbox(
            "Focus aspect",
            options=aspect_options,
            index=0,
            key="insight_aspect",
            help="Choose one aspect to isolate its attribute neighbourhood.",
        )
    with col_top:
        if selected == "All aspects":
            top_aspects = st.slider(
                "Top aspects shown",
                min_value=2,
                max_value=min(15, max(2, int(df["aspect"].nunique()))),
                value=min(8, max(2, int(df["aspect"].nunique()))),
                key="insight_top_aspects",
            )
        else:
            top_aspects = 8
            st.caption("Top aspects slider applies when Focus aspect = All aspects.")
    with col_attrs:
        max_attrs = st.slider(
            "Attributes per aspect",
            min_value=3,
            max_value=14,
            value=8,
            key="insight_max_attrs",
        )

    focus = None if selected == "All aspects" else selected
    fig = plotly_insight_graph(
        df,
        selected_aspect=focus,
        top_aspects=int(top_aspects),
        min_frequency=1,
        max_attributes_per_aspect=int(max_attrs),
        height=640,
    )
    st.plotly_chart(fig, width="stretch", config=ui.PLOTLY_CONFIG)

    st.caption(
        "Left column: aspects (teal diamonds). Right column: opinion attributes, coloured by average "
        "sentiment (green positive, amber neutral, rose negative). Node size encodes mention frequency; "
        "edge width reflects how often the pair co-occurs and edge colour reflects average sentiment. "
        "Every attribute label is shown; hover any node for exact counts."
    )
    ui.render_section(
        "Read-out",
        "Aspect neighbourhoods in the current workspace",
        "The table below repeats the drawn edges with exact counts so the view is accessible without hovering.",
    )
    grouped = (
        df.groupby(["aspect", "attribute"], as_index=False)
        .agg(frequency=("sentiment", "count"), avg_score=("score", "mean"))
    )
    if focus:
        grouped = grouped[grouped["aspect"] == focus]
    else:
        grouped = grouped[grouped["aspect"].isin(aspect_volume.head(int(top_aspects)).index)]
    grouped = grouped.rename(columns={"frequency": "mentions", "avg_score": "avg_sentiment"})
    grouped["avg_sentiment"] = grouped["avg_sentiment"].round(4)
    st.dataframe(
        grouped.sort_values(["mentions", "avg_sentiment"], ascending=[False, False]),
        hide_index=True,
        width="stretch",
        height=320,
    )


# ---------------------------------------------------------------------------
# 7 · Lexicon Explorer
# ---------------------------------------------------------------------------
def page_lexicon_explorer(lexicon_data: Dict[str, Any]) -> None:
    meta = lexicon_data.get("metadata", {})
    filtering = meta.get("filtering", {})
    clusters: List[Dict[str, Any]] = lexicon_data.get("clusters", [])
    ui.render_hero(
        "Offline artefact",
        "Lexicon Explorer",
        "Browse the aspect lexicon generated by Algorithm 1 from 1,453 laptop-review sentences: "
        "canonical aspects, their surface-term clusters and the filtering audit behind them.",
        pills=[
            (f"{ui.fmt_int(meta.get('canonical_aspects'))} canonical aspects", True),
            (f"{ui.fmt_int(meta.get('lexicon_terms'))} surface terms", False),
            (f"cosine > {meta.get('similarity_threshold')}", False),
        ],
        compact=True,
    )
    multi_member = sum(1 for c in clusters if c.get("size", 0) > 1)
    ui.render_metrics(
        [
            {"label": "Canonical aspects", "value": ui.fmt_int(meta.get("canonical_aspects")), "tone": "teal", "caption": "most frequent term in each cluster"},
            {"label": "Surface terms", "value": ui.fmt_int(meta.get("lexicon_terms")), "tone": "blue", "caption": "PhraseMatcher patterns"},
            {"label": "Clusters with >1 member", "value": ui.fmt_int(multi_member), "tone": "violet", "caption": "merged by similarity or substring rule"},
            {"label": "Corpus sentences", "value": ui.fmt_int(meta.get("corpus_sentences")), "tone": "neutral", "caption": "ASTE-Data-V2 14lap train + dev + test"},
            {"label": "Removed candidates", "value": ui.fmt_int(filtering.get("removed_unique")), "tone": "negative", "caption": f"of {ui.fmt_int(filtering.get('raw_unique'))} raw unique candidates"},
        ]
    )
    st.caption(
        f"Threshold: cosine similarity strictly > {meta.get('similarity_threshold')} OR a multi-word phrase "
        "contains the other phrase. Canonical term = most frequent member (alphabetical tie-break)."
    )

    ui.render_section(
        "Search",
        "Find a canonical aspect or surface term",
        "Type part of a word to see every cluster it appears in, for example “battery” or “screen”.",
    )
    col_query, col_toggle, col_sort = st.columns([1.5, 1.0, 1.0])
    with col_query:
        query = st.text_input("Search canonical aspects and surface terms", key="lex_query", placeholder="e.g. battery").strip().lower()
    with col_toggle:
        multi_only = st.toggle("Multi-member clusters only", value=False, key="lex_multi_only")
    with col_sort:
        sort_by = st.selectbox("Sort clusters by", ["Canonical frequency", "Cluster size", "Canonical (A–Z)"], key="lex_sort")

    filtered: List[Dict[str, Any]] = []
    for cluster in clusters:
        canonical = str(cluster.get("canonical", ""))
        members = cluster.get("members", [])
        if multi_only and cluster.get("size", 0) <= 1:
            continue
        if query:
            haystack = " ".join([canonical] + [str(m.get("term", "")) for m in members]).lower()
            if query not in haystack:
                continue
        filtered.append(cluster)

    if sort_by == "Cluster size":
        filtered.sort(key=lambda c: (-int(c.get("size", 0)), -int(c.get("total_frequency", 0)), c.get("canonical", "")))
    elif sort_by == "Canonical (A–Z)":
        filtered.sort(key=lambda c: str(c.get("canonical", "")))
    else:
        filtered.sort(key=lambda c: (-int(c.get("frequency", 0)), str(c.get("canonical", ""))))

    if not filtered:
        ui.render_empty_state(
            "⌕",
            "No cluster matches this search",
            f'Nothing in the lexicon matched “{query}”. Try a shorter fragment such as “bat” or clear the search.',
        )
        return

    ui.render_section(
        "Clusters",
        f"{ui.fmt_int(len(filtered))} cluster(s) in view",
        "Each card lists the canonical aspect, its frequency and every mapped surface term. "
        "The export buttons below include exactly the clusters currently in view.",
    )

    # Compact table of clusters in view.
    cluster_rows = pd.DataFrame(
        [
            {
                "canonical": c.get("canonical"),
                "size": int(c.get("size", len(c.get("members", [])))),
                "canonical_frequency": int(c.get("frequency", 0)),
                "total_frequency": int(c.get("total_frequency", 0)),
                "members": ", ".join(str(m.get("term", "")) for m in c.get("members", [])),
            }
            for c in filtered
        ]
    )
    col_dl_csv, col_dl_json, _ = st.columns([1, 1, 2.5])
    col_dl_csv.download_button(
        "Download clusters CSV",
        data=ui.csv_bytes(cluster_rows),
        file_name="sp_absa_lexicon_clusters.csv",
        mime="text/csv",
        key="dl_lex_clusters_csv",
    )
    col_dl_json.download_button(
        "Download cluster JSON",
        data=ui.json_bytes({"count": len(filtered), "clusters": filtered}),
        file_name="sp_absa_lexicon_clusters.json",
        mime="application/json",
        key="dl_lex_clusters_json",
    )

    with st.expander("Cluster table (current view)", expanded=False):
        st.dataframe(cluster_rows, hide_index=True, width="stretch", height=330)

    # Member-level rows for the filtered clusters.
    member_rows: List[Dict[str, Any]] = []
    for cluster in filtered:
        for member in cluster.get("members", []):
            member_rows.append(
                {
                    "canonical": cluster.get("canonical"),
                    "member": member.get("term"),
                    "member_frequency": member.get("frequency"),
                    "is_canonical": bool(member.get("is_canonical", False)),
                    "cluster_size": cluster.get("size"),
                }
            )
    with st.expander("Surface-term table (current view)", expanded=False):
        st.dataframe(pd.DataFrame(member_rows), hide_index=True, width="stretch", height=330)
        st.download_button(
            "Download surface-term CSV",
            data=ui.csv_bytes(pd.DataFrame(member_rows)),
            file_name="sp_absa_lexicon_terms.csv",
            mime="text/csv",
            key="dl_lex_terms_csv",
        )

    # Cluster cards for the first rows in view.
    st.markdown('<div class="panel-title" style="margin-top:14px">Top clusters in view</div>', unsafe_allow_html=True)
    shown = filtered[:24]
    for cluster in shown:
        canonical = cluster.get("canonical", "")
        members = cluster.get("members", [])
        chips = []
        for member in members:
            term = str(member.get("term", ""))
            freq = member.get("frequency", 0)
            cls = "pattern-tag alt-mint" if member.get("is_canonical") else "pill"
            chips.append(f'<span class="{cls}">{ui.esc(term)} · {ui.fmt_int(freq)}</span>')
        st.markdown(
            '<div class="glass-panel" style="margin-bottom:10px">'
            f'<div class="panel-title">{ui.esc(canonical)}'
            f'<span class="fn-name" style="font-weight:500">size {int(cluster.get("size", len(members)))} · '
            f'canonical freq {ui.fmt_int(cluster.get("frequency"))} · total {ui.fmt_int(cluster.get("total_frequency"))}</span></div>'
            f'<div class="sa-chip-row" style="margin-bottom:0">{"".join(chips)}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    if len(filtered) > len(shown):
        st.caption(
            f"Showing the first {len(shown)} of {len(filtered)} clusters in view. Narrow the search or use the downloads for the full set."
        )

    with st.expander("Filtering audit (Algorithm 1, Step 2)", expanded=False):
        reasons = filtering.get("removed_by_reason", {})
        audit_rows = [
            {"reason": "raw unique candidates", "unique_terms": filtering.get("raw_unique"), "mentions": filtering.get("raw_mentions")},
            {"reason": "kept in lexicon", "unique_terms": filtering.get("kept_unique"), "mentions": filtering.get("kept_mentions")},
        ]
        for reason, values in reasons.items():
            audit_rows.append(
                {
                    "reason": f"removed: {reason}",
                    "unique_terms": values.get("unique"),
                    "mentions": values.get("mentions"),
                }
            )
        st.dataframe(pd.DataFrame(audit_rows), hide_index=True, width="stretch")
        for reason, values in reasons.items():
            examples = ", ".join(str(e) for e in values.get("examples", []))
            if examples:
                st.caption(f"{reason} examples: {examples}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="SP-ABSA · Interpretable Aspect-Based Sentiment Analysis",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ui.inject_styles()
    init_state()

    try:
        with st.spinner("Loading spaCy en_core_web_lg + VADER..."):
            extractor, lexicon_data = load_engine()
    except Exception as exc:
        st.error(
            "SP-ABSA could not start. Make sure the project virtual environment is active and "
            f"the artefacts exist ({LEXICON_PATH.name}). Error: {exc}"
        )
        st.stop()
        return

    nav = render_sidebar()

    if nav == "Text Analysis":
        page_text_analysis(extractor, lexicon_data)
    elif nav == "Batch Analysis":
        page_batch(extractor)
    else:  # pragma: no cover
        ui.render_empty_state("?", "Unknown section", "Pick a section from the sidebar.")


if __name__ == "__main__":
    main()
