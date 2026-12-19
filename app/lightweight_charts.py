"""Lightweight dependency-free SVG/HTML charts for the SP-ABSA dashboard.

The Batch Analysis page renders its summary charts with these helpers instead
of a heavy client-side charting runtime. Every value comes from the live
triplets dataframe; the visual language follows the Dark Aurora Glass theme.
"""

from __future__ import annotations

import html
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd

from config import (
    PATTERN_CONJOINED,
    PATTERN_NAMES,
    PATTERN_NVA,
    PATTERN_NVA_ADV,
    PATTERN_VAN,
    PATTERN_VERB_OBJECT,
    PATTERN_VERBLESS,
)

PATTERN_COLORS: Dict[str, str] = {
    PATTERN_NVA: "#2DD4BF",
    PATTERN_VAN: "#60A5FA",
    PATTERN_NVA_ADV: "#A78BFA",
    PATTERN_VERBLESS: "#FBBF24",
    PATTERN_CONJOINED: "#34D399",
    PATTERN_VERB_OBJECT: "#67E8F9",
}

SENTIMENT_COLORS: List[Tuple[str, str, str]] = [
    ("positive", "Positive", "#34D399"),
    ("negative", "Negative", "#FB7185"),
    ("neutral", "Neutral", "#FBBF24"),
]

BAR_PALETTE: List[str] = ["#2DD4BF", "#60A5FA", "#67E8F9", "#A78BFA", "#34D399", "#FBBF24"]


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _card(chart: str, title: str, subtitle: str, body: str, aside: str = "") -> str:
    aside_html = f'<div class="sa-chart-total">{aside}</div>' if aside else ""
    return (
        f'<div class="sa-chart" data-chart="{_esc(chart)}">'
        f'<div class="sa-chart-head"><div><div class="sa-chart-title">{_esc(title)}</div>'
        f'<div class="sa-chart-sub">{_esc(subtitle)}</div></div>{aside_html}</div>'
        f"{body}</div>"
    )


def _bars(rows: Sequence[Tuple[str, int, str]], total: int) -> str:
    if not rows:
        return '<div class="sa-chart-empty">No triplets to chart yet.</div>'
    max_value = max(value for _, value, _ in rows) or 1
    out: List[str] = ['<div class="sa-bars">']
    for label, value, color in rows:
        width = 100.0 * value / max_value
        pct = (100.0 * value / total) if total else 0.0
        out.append(
            f'<div class="sa-bar-row" title="{_esc(label)}: {value} ({pct:.1f}%)">'
            f'<span class="sa-bar-label">{_esc(label)}</span>'
            f'<div class="sa-bar-track"><div class="sa-bar-fill" '
            f'style="width:{width:.2f}%;background:{color};"></div></div>'
            f'<span class="sa-bar-value">{value}</span></div>'
        )
    out.append("</div>")
    return "".join(out)


def pattern_bar_html(df: pd.DataFrame) -> str:
    """Horizontal bars of syntactic pattern coverage."""
    if df is None or df.empty:
        counts = pd.Series({name: 0 for name in PATTERN_NAMES})
    else:
        counts = df["pattern"].value_counts().reindex(PATTERN_NAMES).fillna(0).astype(int)
    total = int(counts.sum())
    rows = [
        (name, int(counts[name]), PATTERN_COLORS.get(name, "#2DD4BF"))
        for name in sorted(PATTERN_NAMES, key=lambda n: (-int(counts[n]), n))
        if int(counts[name]) > 0
    ]
    body = _bars(rows, total)
    return _card(
        "pattern-bars",
        "Pattern coverage",
        "How often each of the six dependency patterns fired",
        body,
        aside=f"{total} triplet{'s' if total != 1 else ''}",
    )


def sentiment_donut_html(df: pd.DataFrame) -> str:
    """SVG donut + legend of sentiment distribution."""
    if df is None or df.empty:
        counts: Dict[str, int] = {"positive": 0, "negative": 0, "neutral": 0}
    else:
        series = df["sentiment"].astype(str).str.lower().value_counts()
        counts = {key: int(series.get(key, 0)) for key, _, _ in SENTIMENT_COLORS}
    total = sum(counts.values())
    subtitle = "Share of positive, negative and neutral triplets"
    if total == 0:
        return _card("sentiment-donut", "Sentiment mix", subtitle, '<div class="sa-chart-empty">No triplets to chart yet.</div>')

    radius = 54.0
    circumference = 2.0 * 3.141592653589793 * radius
    offset = 0.0
    segments: List[str] = [
        f'<circle cx="70" cy="70" r="{radius:g}" fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="16"/>'
    ]
    legend: List[str] = ['<div class="sa-donut-legend">']
    for key, label, color in SENTIMENT_COLORS:
        value = counts[key]
        if value <= 0:
            continue
        length = circumference * value / total
        gap = circumference - length
        segments.append(
            f'<circle cx="70" cy="70" r="{radius:g}" fill="none" stroke="{color}" stroke-width="16" '
            f'stroke-dasharray="{length:.3f} {gap:.3f}" stroke-dashoffset="{-offset:.3f}" '
            f'transform="rotate(-90 70 70)" data-sentiment="{key}" data-count="{value}"/>'
        )
        offset += length
    for key, label, color in SENTIMENT_COLORS:
        value = counts[key]
        pct = 100.0 * value / total
        legend.append(
            f'<div class="sa-legend-row"><span class="sa-legend-dot" style="background:{color};"></span>'
            f'<span class="sa-legend-label">{_esc(label)}</span>'
            f'<span class="sa-legend-value">{value} <em>{pct:.0f}%</em></span></div>'
        )
    legend.append("</div>")
    svg = (
        '<div class="sa-donut-wrap"><svg class="sa-donut" viewBox="0 0 140 140" role="img" '
        'aria-label="Sentiment distribution">'
        + "".join(segments)
        + '<text x="70" y="66" text-anchor="middle" class="sa-donut-num">'
        + str(total)
        + '</text><text x="70" y="84" text-anchor="middle" class="sa-donut-cap">triplets</text></svg>'
        + "".join(legend)
        + "</div>"
    )
    return _card("sentiment-donut", "Sentiment mix", subtitle, svg, aside=f"{total} triplet{'s' if total != 1 else ''}")


def frequency_bar_html(
    df: pd.DataFrame,
    column: str,
    title: str,
    subtitle: str,
    chart: str,
    top_n: int = 10,
) -> str:
    """Horizontal bars of the most frequent values of ``column``."""
    if df is None or df.empty or column not in df.columns:
        return _card(chart, title, subtitle, '<div class="sa-chart-empty">No triplets to chart yet.</div>')
    counts = df[column].dropna().astype(str).value_counts().head(top_n)
    total = int(len(df))
    rows = [
        (str(label), int(value), BAR_PALETTE[idx % len(BAR_PALETTE)])
        for idx, (label, value) in enumerate(counts.items())
    ]
    return _card(chart, title, subtitle, _bars(rows, total), aside=f"top {len(rows)}")
