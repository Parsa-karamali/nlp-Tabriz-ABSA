"""Reusable UI components, data helpers and HTML renderers for the SP-ABSA dashboard.

All displayed statistics are computed from real artefacts:
* the offline aspect lexicon (``data/aspect_lexicon.json``),
* triplets produced by the SP-ABSA engine in the current session,
* the executed evaluation report (``outputs/evaluation_report.json``).
"""

from __future__ import annotations

import html
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _candidate in (str(ROOT), str(ROOT / "src")):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from config import (  # noqa: E402
    EVALUATION_REPORT_PATH,
    PATTERN_CONJOINED,
    PATTERN_NAMES,
    PATTERN_NVA,
    PATTERN_NVA_ADV,
    PATTERN_VAN,
    PATTERN_VERB_OBJECT,
    PATTERN_VERBLESS,
    TEST_CASES_PATH,
)
from sp_absa.datasets import load_aste_test  # noqa: E402
from sp_absa.preprocessing import preprocess_text  # noqa: E402
from sp_absa.visualizations import COLORS, SENTIMENT_COLORS, aspect_summary  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NAV_SECTIONS: List[str] = [
    "Text Analysis",
    "Batch Analysis",
]

SAMPLE_SENTENCES: List[str] = [
    "The keyboard is not comfortable and the trackpad isn\u2019t responsive.",
    "This is a fantastic gaming laptop; the screen is incredibly bright and clear.",
    "The new update drains the battery life too quickly.",
    "It has a beautiful keyboard.",
    "Great screen.",
    "Software works flawlessly.",
    "The update kills the battery.",
    "The screen is bright, but the keyboard is terrible.",
    "The battery life is excellent and the display is gorgeous.",
    "The fan is noisy but the laptop performs well.",
]

SENTIMENT_LABELS = ("positive", "negative", "neutral")

PATTERN_REFERENCE: List[Dict[str, str]] = [
    {
        "name": PATTERN_NVA,
        "function": "check_nva_acomp",
        "style": "",
        "structure": "aspect \u2190nsubj\u2014 verb/AUX \u2014acomp\u2192 attribute",
        "example": "The screen is bright.",
        "description": (
            "The aspect is the nominal subject of a verb or copula, and the "
            "attribute is its adjectival complement (acomp)."
        ),
    },
    {
        "name": PATTERN_VAN,
        "function": "check_van_amod",
        "style": "alt-blue",
        "structure": "attribute \u2014amod\u2192 noun in attr / dobj / pobj position",
        "example": "It has a beautiful keyboard.",
        "description": (
            "An adjective modifies a noun phrase in an object or predicative "
            "nominal position. Conjoined nouns share or own their modifiers."
        ),
    },
    {
        "name": PATTERN_NVA_ADV,
        "function": "check_nva_advmod",
        "style": "alt-violet",
        "structure": "aspect \u2190nsubj\u2014 lexical verb \u2014advmod\u2190 attribute",
        "example": "Software works flawlessly.",
        "description": (
            "The aspect is the subject of a lexical verb and the attribute is "
            "an adverbial modifier describing how that verb is performed."
        ),
    },
    {
        "name": PATTERN_VERBLESS,
        "function": "check_verbless_an_na",
        "style": "alt-amber",
        "structure": "attribute \u2014amod\u2192 aspect noun (no VERB/AUX in sentence)",
        "example": "Great screen.",
        "description": (
            "Verbless review fragments where an adjective directly modifies "
            "the aspect noun and no verb or auxiliary is present."
        ),
    },
    {
        "name": PATTERN_CONJOINED,
        "function": "check_conjoined_attribute",
        "style": "alt-mint",
        "structure": "attribute \u2014conj\u2192 first predicate / modifying adjective",
        "example": "The screen is bright and clear.",
        "description": (
            "A coordinated adjective inherits the predicative or attributive "
            "relation of the first adjective with the same aspect."
        ),
    },
    {
        "name": PATTERN_VERB_OBJECT,
        "function": "check_verb_dobj_advmod",
        "style": "",
        "structure": "verb \u2014dobj\u2192 aspect; adverb \u2014advmod\u2192 verb (or verb as attribute)",
        "example": "The new update drains the battery life too quickly.",
        "description": (
            "The aspect is the direct object of a verb. An adverbial modifier "
            "of that verb is the preferred attribute; otherwise the verb "
            "itself becomes the attribute."
        ),
    },
]

PATTERN_STYLE = {item["name"]: item["style"] for item in PATTERN_REFERENCE}
PATTERN_FUNCTION = {item["name"]: item["function"] for item in PATTERN_REFERENCE}

MAX_BATCH_SENTENCES = 300


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def esc(value: Any) -> str:
    """HTML-escape any value for safe inclusion in custom components."""
    return html.escape(str(value if value is not None else ""))


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "0"


def fmt_score(value: Any) -> str:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return "+0.000"
    return f"{score:+.3f}"


def fmt_pct(numerator: Any, denominator: Any) -> str:
    try:
        n, d = float(numerator), float(denominator)
    except (TypeError, ValueError):
        return "0%"
    if d <= 0:
        return "0%"
    pct = 100.0 * n / d
    if pct == 0 or pct >= 10:
        return f"{pct:.0f}%"
    return f"{pct:.1f}%"


def csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8-sig")


def json_bytes(obj: Any) -> bytes:
    """Serialise a JSON-compatible object to UTF-8 bytes."""

    def _default(value: Any) -> Any:
        if hasattr(value, "item"):
            return value.item()
        return str(value)

    return json.dumps(obj, ensure_ascii=False, indent=2, default=_default).encode("utf-8")


# ---------------------------------------------------------------------------
# Batch input parsing and execution (pure helpers, unit-testable)
# ---------------------------------------------------------------------------
def load_batch_file(file_bytes: bytes, filename: str) -> Tuple[List[str], Dict[str, Any]]:
    """Parse an uploaded CSV or TXT file into a list of sentences.

    CSV rules
    ---------
    * If a column named ``sentence``, ``text``, ``review``, ``comment`` or
      ``content`` exists (case-insensitive), it is used.
    * Otherwise a single-column CSV is accepted.
    * Anything else raises ``ValueError`` with the found column names.

    TXT rules
    ---------
    * One non-empty line per sentence (UTF-8 / UTF-8-BOM).
    """
    name = str(filename or "upload")
    suffix = Path(name).suffix.lower()
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if suffix == ".csv":
        try:
            frame = pd.read_csv(io.BytesIO(file_bytes))
        except Exception as exc:  # pragma: no cover - malformed csv guard
            raise ValueError(f"Could not read CSV file: {exc}") from exc
        if frame.empty:
            raise ValueError("The CSV file contains no data rows.")
        candidate_names = ["sentence", "text", "review", "comment", "content"]
        lower_to_original = {str(c).strip().lower(): c for c in frame.columns}
        column = next(
            (lower_to_original[c] for c in candidate_names if c in lower_to_original),
            None,
        )
        if column is None:
            if len(frame.columns) == 1:
                column = frame.columns[0]
            else:
                found = ", ".join(str(c) for c in frame.columns)
                raise ValueError(
                    "CSV must contain a 'sentence' or 'text' column. "
                    f"Found columns: {found}."
                )
        values = frame[column].tolist()
        sentences = [
            str(value).strip()
            for value in values
            if value is not None and not (isinstance(value, float) and pd.isna(value)) and str(value).strip()
        ]
        if not sentences:
            raise ValueError(f"Column '{column}' contains no non-empty sentences.")
        return sentences, {
            "format": "CSV",
            "column": str(column),
            "columns": [str(c) for c in frame.columns],
            "rows_read": int(len(frame)),
            "rows_used": len(sentences),
        }

    if suffix == ".txt":
        text = file_bytes.decode("utf-8-sig", errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("The TXT file contains no non-empty lines.")
        return lines, {
            "format": "TXT",
            "column": None,
            "columns": [],
            "rows_read": len(lines),
            "rows_used": len(lines),
        }

    raise ValueError("Unsupported file type. Upload a .csv or .txt file.")


def tag_triplets(triplets: Iterable[Dict[str, Any]], source: str) -> List[Dict[str, Any]]:
    """Return copies of triplets annotated with their workspace source label."""
    tagged: List[Dict[str, Any]] = []
    for triplet in triplets:
        item = dict(triplet)
        item["source"] = source
        tagged.append(item)
    return tagged


DF_COLUMNS: List[str] = [
    "sentence",
    "aspect",
    "aspect_surface",
    "attribute",
    "sentiment",
    "score",
    "pattern",
    "pattern_function",
    "negated",
    "negation_cue",
    "sentiment_stage",
    "attribute_score",
    "context_score",
    "source",
    "explanation",
]


def triplets_to_df(triplets: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of engine triplet dicts to a tidy DataFrame."""
    rows: List[Dict[str, Any]] = []
    for t in triplets:
        rows.append(
            {
                "sentence": t.get("sentence", t.get("source_text", "")),
                "aspect": t.get("aspect", ""),
                "aspect_surface": t.get("aspect_surface", t.get("aspect", "")),
                "attribute": t.get("attribute", ""),
                "sentiment": t.get("sentiment", "neutral"),
                "score": float(t.get("score", 0.0) or 0.0),
                "pattern": t.get("pattern", ""),
                "pattern_function": t.get("pattern_function", ""),
                "negated": bool(t.get("negated", False)),
                "negation_cue": t.get("negation_cue"),
                "sentiment_stage": t.get("sentiment_stage", ""),
                "attribute_score": float(t.get("attribute_score", 0.0) or 0.0),
                "context_score": float(t.get("context_score", 0.0) or 0.0),
                "source": t.get("source", "Single sentence"),
                "explanation": t.get("explanation", ""),
            }
        )
    frame = pd.DataFrame(rows, columns=DF_COLUMNS)
    if not frame.empty:
        frame["score"] = frame["score"].astype(float)
        frame["attribute_score"] = frame["attribute_score"].astype(float)
        frame["context_score"] = frame["context_score"].astype(float)
        frame["negated"] = frame["negated"].astype(bool)
    return frame


def run_batch(
    extractor: Any,
    sentences: Sequence[str],
    source: str = "Batch",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Run the SP-ABSA engine over a list of sentences.

    Returns the flat ``triplets`` list, per-sentence counts and elapsed time.
    """
    started = time.perf_counter()
    all_triplets: List[Dict[str, Any]] = []
    per_sentence: List[Dict[str, Any]] = []
    total = len(sentences)
    for index, sentence in enumerate(sentences, start=1):
        found = tag_triplets(extractor.extract(sentence), source)
        per_sentence.append(
            {
                "index": index,
                "sentence": sentence,
                "triplet_count": len(found),
            }
        )
        all_triplets.extend(found)
        if progress_callback is not None:
            progress_callback(index, total)
    return {
        "triplets": all_triplets,
        "per_sentence": per_sentence,
        "sentences": list(sentences),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def seed_sample_triplets(
    extractor: Any,
    limit: int = 60,
    source: str = "Sample corpus",
) -> Dict[str, Any]:
    """Run the engine over real SemEval-2014 laptop test sentences.

    Uses the first ``limit`` sentences of the ASTE-Data-V2 14lap test split.
    No synthetic or hardcoded outputs are involved.
    """
    records = load_aste_test()[:limit]
    sentences = [record["sentence"] for record in records]
    result = run_batch(extractor, sentences, source=source)
    result["corpus"] = f"ASTE-Data-V2 14lap test split (first {len(sentences)} sentences)"
    return result


def example_batch_csv() -> bytes:
    """CSV template with real sentences from the curated sentence suite."""
    try:
        cases = json.loads(Path(TEST_CASES_PATH).read_text(encoding="utf-8"))
        sentences = [case["sentence"] for case in cases if case.get("sentence")][:14]
    except Exception:  # pragma: no cover - fallback to built-in samples
        sentences = list(SAMPLE_SENTENCES)
    return csv_bytes(pd.DataFrame({"sentence": sentences}))


# ---------------------------------------------------------------------------
# Priority matrix helpers
# ---------------------------------------------------------------------------
QUADRANT_ACTIONS: Dict[str, Tuple[str, str]] = {
    "Urgent Action": (
        "Fix first",
        "High mention volume with negative average sentiment. Prioritise root-cause fixes and close the loop with customers.",
    ),
    "Praise & Promote": (
        "Amplify",
        "High mention volume with positive average sentiment. Feature these strengths in messaging and protect them in regressions.",
    ),
    "Monitor": (
        "Watch",
        "Lower mention volume but negative sentiment. Track for escalation and investigate recurring complaints.",
    ),
    "Leverage": (
        "Differentiate",
        "Lower mention volume but positive sentiment. Reinforce in product storytelling and use as a differentiator.",
    ),
}


def quadrant_for(avg_score: float, volume: float, volume_threshold: float) -> Tuple[str, str]:
    """Return the (quadrant, tone) for an aspect."""
    high_volume = float(volume) >= float(volume_threshold)
    if float(avg_score) >= 0.0:
        quadrant = "Praise & Promote" if high_volume else "Leverage"
        tone = "positive"
    else:
        quadrant = "Urgent Action" if high_volume else "Monitor"
        tone = "negative"
    return quadrant, tone


def priority_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the actionable aspect priority table from session triplets.

    Columns include mention volume, average sentiment score and a transparent
    ``attention_score = mentions * (1 - avg_score) / 2`` (higher means more
    volume combined with more negative sentiment). Quadrants use the median
    mention volume across aspects in the current view.
    """
    summary = aspect_summary(df)
    columns = [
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
    if summary is None or summary.empty:
        return pd.DataFrame(columns=columns)
    threshold = float(summary["volume"].median())
    rows: List[Dict[str, Any]] = []
    for _, row in summary.iterrows():
        volume = int(row["volume"])
        avg_score = float(row["avg_score"])
        positives, negatives, neutrals = int(row["positive"]), int(row["negative"]), int(row["neutral"])
        sentiment_counts = {"positive": positives, "negative": negatives, "neutral": neutrals}
        dominant = max(sentiment_counts, key=lambda k: (sentiment_counts[k], k == "positive"))
        quadrant, _tone = quadrant_for(avg_score, volume, threshold)
        action_label, action_detail = QUADRANT_ACTIONS[quadrant]
        attention = volume * (1.0 - avg_score) / 2.0
        rows.append(
            {
                "aspect": row["aspect"],
                "mentions": volume,
                "avg_sentiment": round(avg_score, 4),
                "positive": positives,
                "negative": negatives,
                "neutral": neutrals,
                "dominant_sentiment": dominant,
                "attention_score": round(attention, 3),
                "quadrant": quadrant,
                "recommended_action": action_label,
                "action_detail": action_detail,
            }
        )
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values(
        ["attention_score", "mentions", "aspect"], ascending=[False, False, True]
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Lexicon helpers
# ---------------------------------------------------------------------------
def lexicon_member_rows(lexicon_data: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the lexicon clusters into one row per surface term."""
    rows: List[Dict[str, Any]] = []
    for cluster in lexicon_data.get("clusters", []):
        canonical = cluster.get("canonical", "")
        canonical_frequency = cluster.get("frequency")
        cluster_size = cluster.get("size", len(cluster.get("members", [])))
        for member in cluster.get("members", []):
            rows.append(
                {
                    "canonical": canonical,
                    "member": member.get("term", ""),
                    "member_frequency": member.get("frequency"),
                    "is_canonical": bool(member.get("is_canonical", False)),
                    "canonical_frequency": canonical_frequency,
                    "cluster_size": cluster_size,
                }
            )
    frame = pd.DataFrame(
        rows,
        columns=[
            "canonical",
            "member",
            "member_frequency",
            "is_canonical",
            "canonical_frequency",
            "cluster_size",
        ],
    )
    if not frame.empty:
        frame = frame.sort_values(
            ["canonical_frequency", "canonical", "member_frequency", "member"],
            ascending=[False, True, False, True],
        ).reset_index(drop=True)
    return frame


def load_evaluation_snapshot() -> Optional[Dict[str, Any]]:
    """Load the executed evaluation report, if available."""
    if not Path(EVALUATION_REPORT_PATH).exists():
        return None
    try:
        return json.loads(Path(EVALUATION_REPORT_PATH).read_text(encoding="utf-8"))
    except Exception:  # pragma: no cover - corrupt artefact guard
        return None


# ---------------------------------------------------------------------------
# Plotly helpers local to the dashboard
# ---------------------------------------------------------------------------
PLOTLY_CONFIG: Dict[str, Any] = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "responsive": True,
}


def pattern_bar_figure(df: pd.DataFrame, height: int = 330) -> go.Figure:
    """Horizontal bar chart of pattern coverage for the current workspace."""
    counts = (
        df["pattern"].value_counts().reindex(PATTERN_NAMES).fillna(0).astype(int)
        if df is not None and not df.empty
        else pd.Series({name: 0 for name in PATTERN_NAMES})
    )
    order = counts.sort_values(ascending=True)
    palette = {
        PATTERN_NVA: "#2DD4BF",
        PATTERN_VAN: "#60A5FA",
        PATTERN_NVA_ADV: "#A78BFA",
        PATTERN_VERBLESS: "#FBBF24",
        PATTERN_CONJOINED: "#34D399",
        PATTERN_VERB_OBJECT: "#67E8F9",
    }
    colors = [palette.get(name, "#2DD4BF") for name in order.index]
    max_value = max(int(order.max()), 1)
    fig = go.Figure(
        go.Bar(
            x=order.values,
            y=order.index,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[str(int(v)) for v in order.values],
            textposition="outside",
            textfont=dict(color="#E5EDF5", size=11),
            hovertemplate="<b>%{y}</b><br>Triplets: %{x}<extra></extra>",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=42, t=10, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E5EDF5", size=12),
        showlegend=False,
        xaxis=dict(
            range=[0, max_value * 1.22 + 0.5],
            showgrid=True,
            gridcolor="rgba(148,163,184,0.12)",
            zeroline=False,
            tickfont=dict(color="#94A3B8"),
            title=None,
        ),
        yaxis=dict(
            tickfont=dict(color="#E5EDF5", size=11.5),
            title=None,
            automargin=True,
        ),
    )
    return fig


def pattern_distribution_figure(df: pd.DataFrame, height: int = 340) -> go.Figure:
    """Donut of syntactic pattern share (for batch summaries)."""
    counts = (
        df["pattern"].value_counts().reindex(PATTERN_NAMES).fillna(0).astype(int)
        if df is not None and not df.empty
        else pd.Series({name: 0 for name in PATTERN_NAMES})
    )
    palette = {
        PATTERN_NVA: "#2DD4BF",
        PATTERN_VAN: "#60A5FA",
        PATTERN_NVA_ADV: "#A78BFA",
        PATTERN_VERBLESS: "#FBBF24",
        PATTERN_CONJOINED: "#34D399",
        PATTERN_VERB_OBJECT: "#67E8F9",
    }
    fig = go.Figure(
        go.Pie(
            labels=list(counts.index),
            values=list(counts.values),
            hole=0.68,
            sort=False,
            direction="clockwise",
            marker=dict(
                colors=[palette[name] for name in counts.index],
                line=dict(color="#0B1220", width=2),
            ),
            textinfo="none",
            hovertemplate="<b>%{label}</b><br>Triplets: %{value} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E5EDF5", size=11),
        showlegend=True,
        legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02, font=dict(size=10.5)),
        annotations=[
            dict(text=f"<b>{int(counts.sum())}</b>", x=0.5, y=0.54, font=dict(size=24, color="#F8FAFC"), showarrow=False),
            dict(text="triplets", x=0.5, y=0.43, font=dict(size=10, color="#94A3B8"), showarrow=False),
        ],
    )
    return fig


# ---------------------------------------------------------------------------
# Dependency trace for explainability
# ---------------------------------------------------------------------------
def build_dependency_trace(extractor: Any, triplet: Dict[str, Any]) -> Tuple[pd.DataFrame, str]:
    """Re-parse the processed sentence of a triplet and label each token's role."""
    processed = triplet.get("processed_sentence") or preprocess_text(
        triplet.get("source_text") or triplet.get("sentence") or ""
    )
    if not processed:
        return pd.DataFrame(columns=["#", "Token", "Lemma", "POS", "Dep", "Head", "Role"]), ""
    doc = extractor.nlp(processed)
    a0 = triplet.get("aspect_local_start")
    a1 = triplet.get("aspect_local_end")
    ai = triplet.get("attribute_local_index")
    cue = (triplet.get("negation_cue") or "").lower()
    rows: List[Dict[str, Any]] = []
    for token in doc:
        role = "Context"
        if a0 is not None and a1 is not None and int(a0) <= token.i < int(a1):
            role = "Aspect"
        elif ai is not None and token.i == int(ai):
            role = "Attribute"
        elif cue and token.lower_ == cue and token.dep_ in {"neg", "advmod"}:
            role = "Negation cue"
        elif token.is_punct or token.is_space:
            role = "Punctuation"
        rows.append(
            {
                "#": int(token.i),
                "Token": token.text,
                "Lemma": token.lemma_,
                "POS": token.pos_,
                "Dep": token.dep_,
                "Head": f"{token.head.text} ({token.head.pos_})",
                "Role": role,
            }
        )
    return pd.DataFrame(rows), processed


# ---------------------------------------------------------------------------
# HTML renderers
# ---------------------------------------------------------------------------
def inject_styles() -> None:
    """Inject the Dark Aurora Glass stylesheet."""
    css_path = APP_DIR / "styles.css"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_hero(
    kicker: str,
    title: str,
    subtitle: str,
    pills: Optional[Sequence[Any]] = None,
    compact: bool = False,
) -> None:
    pills_html = ""
    if pills:
        parts = []
        for pill in pills:
            if isinstance(pill, (tuple, list)):
                text, accent = pill[0], bool(pill[1]) if len(pill) > 1 else False
            else:
                text, accent = str(pill), False
            parts.append(f'<span class="pill{" pill-accent" if accent else ""}">{esc(text)}</span>')
        pills_html = f'<div class="hero-pills">{"".join(parts)}</div>'
    st.markdown(
        f'<div class="hero{" hero-compact" if compact else ""}">'
        f'<div class="hero-kicker">{esc(kicker)}</div>'
        f'<div class="hero-title">{esc(title)}</div>'
        f'<p class="hero-sub">{esc(subtitle)}</p>'
        f"{pills_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_section(eyebrow: str, title: str, subtitle: Optional[str] = None) -> None:
    sub = f'<p class="sa-section-sub">{esc(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="sa-section"><div class="sa-eyebrow">{esc(eyebrow)}</div>'
        f'<div class="sa-section-title">{esc(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def render_metrics(items: Sequence[Dict[str, Any]]) -> None:
    cards = []
    for item in items:
        tone = str(item.get("tone", "") or "")
        tone_class = f" tone-{esc(tone)}" if tone else ""
        caption = (
            f'<div class="metric-caption">{esc(item["caption"])}</div>'
            if item.get("caption")
            else ""
        )
        cards.append(
            f'<div class="metric-card{tone_class}">'
            f'<div class="metric-label">{esc(item.get("label", ""))}</div>'
            f'<div class="metric-value">{esc(item.get("value", ""))}</div>'
            f"{caption}</div>"
        )
    cols_class = f" cols-{len(cards)}" if len(cards) in (4, 6) else ""
    st.markdown(
        f'<div class="metric-grid{cols_class}">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def sentiment_badge(sentiment: str) -> str:
    label = str(sentiment or "neutral").lower()
    css = label if label in SENTIMENT_COLORS else "neutral"
    return f'<span class="badge badge-{css}"><span class="dot"></span>{esc(label.capitalize())}</span>'


def pattern_tag(pattern: str) -> str:
    style = PATTERN_STYLE.get(pattern, "")
    return f'<span class="pattern-tag {esc(style)}">{esc(pattern)}</span>'


def render_empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="empty-state"><div class="empty-icon">{esc(icon)}</div>'
        f"<h3>{esc(title)}</h3><p>{esc(text)}</p></div>",
        unsafe_allow_html=True,
    )


def render_callout(text_html: str, tone: str = "teal") -> None:
    """Render a callout. ``text_html`` is trusted HTML built by the app."""
    tone_class = f" {esc(tone)}" if tone and tone != "teal" else ""
    st.markdown(f'<div class="callout{tone_class}">{text_html}</div>', unsafe_allow_html=True)


def render_panel_title(title: str, subtitle: Optional[str] = None) -> None:
    sub = f'<div class="panel-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="panel-title">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def render_quote(label: str, text: str) -> None:
    st.markdown(
        f'<div class="quote-box"><span class="qlabel">{esc(label)}</span>{esc(text)}</div>',
        unsafe_allow_html=True,
    )


def render_pipeline(steps: Sequence[Tuple[str, str, bool]]) -> None:
    blocks = []
    for index, (title, description, offline) in enumerate(steps, start=1):
        cls = " offline" if offline else ""
        blocks.append(
            f'<div class="pipeline-step{cls}"><div class="step-num">{index:02d}</div>'
            f"<div><b>{esc(title)}</b><span>{esc(description)}</span></div></div>"
        )
    st.markdown(f'<div class="pipeline">{"".join(blocks)}</div>', unsafe_allow_html=True)


def render_readout(cells: Sequence[Dict[str, Any]]) -> None:
    parts = []
    for cell in cells:
        accent = f' accent-{esc(cell["accent"])}' if cell.get("accent") else ""
        caption = f'<div class="c">{esc(cell["caption"])}</div>' if cell.get("caption") else ""
        raw_value = cell.get("value_html")
        value = raw_value if raw_value is not None else esc(cell.get("value", ""))
        parts.append(
            f'<div class="readout-cell{accent}"><div class="k">{esc(cell.get("label", ""))}</div>'
            f'<div class="v">{value}</div>{caption}</div>'
        )
    st.markdown(f'<div class="triplet-readout">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_trace(rows: Sequence[Tuple[str, str]]) -> None:
    """Render explainability trace rows; values are trusted HTML."""
    parts = []
    for label, detail_html in rows:
        parts.append(
            f'<div class="trace-line"><div class="t">{esc(label)}</div>'
            f'<div class="d">{detail_html}</div></div>'
        )
    st.markdown(f'<div class="glass-panel">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_triplet_cards(
    triplets: Sequence[Dict[str, Any]],
    max_cards: int = 20,
    show_explanation: bool = True,
) -> None:
    if not triplets:
        return
    cards: List[str] = []
    for t in list(triplets)[:max_cards]:
        sentiment = str(t.get("sentiment", "neutral"))
        tone = sentiment if sentiment in SENTIMENT_COLORS else "neutral"
        pattern = str(t.get("pattern", ""))
        surface = t.get("aspect_surface") or t.get("aspect") or ""
        aspect = t.get("aspect") or ""
        alias = (
            f'<div class="triplet-alias">surface: &ldquo;{esc(surface)}&rdquo;</div>'
            if str(surface).lower() != str(aspect).lower()
            else ""
        )
        neg_html = (
            f'<span class="badge badge-negated">negated by &ldquo;{esc(t.get("negation_cue") or "syntax")}&rdquo;</span>'
            if t.get("negated")
            else ""
        )
        stage = str(t.get("sentiment_stage") or "")
        stage_html = (
            '<span class="fn-name">VADER stage: '
            + ("sentence context" if stage == "context" else "attribute isolation")
            + "</span>"
            if stage
            else ""
        )
        source = str(t.get("source") or "")
        source_html = f'<span class="fn-name">source: {esc(source)}</span>' if source else ""
        explanation = (
            f'<p class="triplet-expl">{esc(t.get("explanation", ""))}</p>'
            if show_explanation and t.get("explanation")
            else ""
        )
        cards.append(
            f'<div class="triplet-card tone-{esc(tone)}">'
            f'<div class="triplet-main">'
            f'<div class="triplet-field"><span class="triplet-label">Aspect</span>'
            f'<span class="triplet-value">{esc(aspect)}</span>{alias}</div>'
            f'<div class="triplet-arrow">&#10230;</div>'
            f'<div class="triplet-field"><span class="triplet-label">Attribute</span>'
            f'<span class="triplet-value attribute">{esc(t.get("attribute", ""))}</span></div>'
            f'<div class="triplet-side">{sentiment_badge(sentiment)}'
            f'<span class="triplet-score">{fmt_score(t.get("score", 0.0))}</span></div>'
            f"</div>"
            f'<div class="triplet-foot">{pattern_tag(pattern)}'
            f'<span class="fn-name">{esc(t.get("pattern_function") or PATTERN_FUNCTION.get(pattern, ""))}()</span>'
            f"{neg_html}{stage_html}{source_html}</div>"
            f"{explanation}</div>"
        )
    st.markdown(f'<div class="triplet-list">{"".join(cards)}</div>', unsafe_allow_html=True)
    if len(triplets) > max_cards:
        st.caption(
            f"Showing {max_cards} of {len(triplets)} triplets. Use the table or downloads for the full set."
        )


def render_pattern_reference() -> None:
    cards = []
    for item in PATTERN_REFERENCE:
        cards.append(
            f'<div class="pattern-card">'
            f'<div class="pc-head"><span class="pc-name">{esc(item["name"])}</span>'
            f'{pattern_tag(item["name"])}</div>'
            f'<div class="pc-example">&ldquo;{esc(item["example"])}&rdquo;</div>'
            f'<div class="pc-desc"><span class="mono">{esc(item["function"])}()</span><br>'
            f'{esc(item["structure"])}<br>{esc(item["description"])}</div></div>'
        )
    st.markdown(f'<div class="pattern-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_legend(items: Sequence[Tuple[str, str]]) -> None:
    parts = [
        f'<span class="legend-item"><span class="legend-dot" style="background:{esc(color)};box-shadow:0 0 8px {esc(color)}"></span>{esc(label)}</span>'
        for label, color in items
    ]
    st.markdown(f'<div class="legend-row">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    st.markdown(
        '<div class="sa-brand"><div class="sa-brand-mark">SA</div>'
        '<div><div class="sa-brand-title">SP-ABSA</div>'
        '<div class="sa-brand-sub">Interpretable ABSA</div></div></div>'
        '<div class="sa-brand-credit">Designed By : Parsa Karamali , Zahra Ghasemi , Sara Abbassi Raheli</div>',
        unsafe_allow_html=True,
    )
