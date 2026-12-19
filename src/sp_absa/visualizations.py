"""Visual analytics for SP-ABSA: static (Matplotlib/NetworkX) and interactive (Plotly).

Palette: Dark Aurora Glass (background #0B1220, cards #142338, accents
#2DD4BF / #67E8F9 / #60A5FA, positive #34D399, negative #FB7185, neutral
#FBBF24).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap, Normalize

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
COLORS: Dict[str, str] = {
    "background": "#0B1220",
    "background_secondary": "#101C2E",
    "card": "#142338",
    "card_light": "#1B2D47",
    "primary": "#2DD4BF",
    "secondary": "#67E8F9",
    "blue": "#60A5FA",
    "positive": "#34D399",
    "negative": "#FB7185",
    "neutral": "#FBBF24",
    "text": "#E5EDF5",
    "muted": "#94A3B8",
    "border": "#24344D",
    "grid": "rgba(148,163,184,0.14)",
}

SENTIMENT_COLORS = {
    "positive": COLORS["positive"],
    "negative": COLORS["negative"],
    "neutral": COLORS["neutral"],
}

# Rose -> Amber -> Mint diverging colormap for sentiment scores.
SENTIMENT_CMAP = LinearSegmentedColormap.from_list(
    "spabsa_sentiment", [COLORS["negative"], COLORS["neutral"], COLORS["positive"]]
)

DARK_RC = {
    "figure.facecolor": COLORS["background"],
    "savefig.facecolor": COLORS["background"],
    "axes.facecolor": COLORS["background_secondary"],
    "axes.edgecolor": COLORS["border"],
    "axes.labelcolor": COLORS["text"],
    "axes.titlecolor": COLORS["text"],
    "xtick.color": COLORS["muted"],
    "ytick.color": COLORS["muted"],
    "text.color": COLORS["text"],
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "grid.color": COLORS["border"],
    "grid.alpha": 0.55,
    "legend.facecolor": COLORS["card"],
    "legend.edgecolor": COLORS["border"],
    "figure.dpi": 120,
}


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------
def triplets_to_dataframe(triplets: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Convert extracted triplet dictionaries into a tidy DataFrame."""
    rows = []
    for t in triplets:
        rows.append(
            {
                "aspect": t.get("aspect"),
                "aspect_surface": t.get("aspect_surface", t.get("aspect")),
                "attribute": t.get("attribute"),
                "sentiment": t.get("sentiment"),
                "score": float(t.get("score", 0.0)),
                "pattern": t.get("pattern"),
                "negated": bool(t.get("negated", False)),
                "sentence": t.get("sentence", ""),
                "rule_function": t.get("pattern_function", ""),
                "explanation": t.get("explanation", ""),
            }
        )
    return pd.DataFrame(rows)


def aspect_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate triplets by canonical aspect: volume and average score."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["aspect", "volume", "avg_score", "positive", "negative", "neutral"])
    grouped = df.groupby("aspect", as_index=False).agg(
        volume=("sentiment", "count"),
        avg_score=("score", "mean"),
        positive=("sentiment", lambda s: int((s == "positive").sum())),
        negative=("sentiment", lambda s: int((s == "negative").sum())),
        neutral=("sentiment", lambda s: int((s == "neutral").sum())),
    )
    return grouped.sort_values(["volume", "avg_score"], ascending=[False, False]).reset_index(drop=True)


def attribute_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate triplets by attribute."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["attribute", "frequency", "avg_score"])
    grouped = df.groupby("attribute", as_index=False).agg(
        frequency=("sentiment", "count"),
        avg_score=("score", "mean"),
    )
    return grouped.sort_values(["frequency", "avg_score"], ascending=[False, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Matplotlib: Aspect Priority Matrix
# ---------------------------------------------------------------------------
_TOP = "top center"
_BOTTOM = "bottom center"
_LABEL_ALTERNATIVES = [
    "top center",
    "bottom center",
    "top right",
    "bottom right",
    "top left",
    "bottom left",
    "middle right",
    "middle left",
]


def _label_box(x: float, y: float, position: str, text: str, char_width: float) -> Tuple[float, float, float, float]:
    """Approximate data-space bounding box of a Plotly marker label."""
    width = len(text) * char_width
    pad = 0.016
    if position in ("top center", "bottom center"):
        half = width / 2.0 + pad
        if position == "top center":
            return x - half, x + half, y + 0.16, y + 0.52
        return x - half, x + half, y - 0.52, y - 0.16
    if position == "middle right":
        return x + 0.03, x + 0.03 + width + pad, y - 0.17, y + 0.17
    if position == "middle left":
        return x - 0.03 - width - pad, x - 0.03, y - 0.17, y + 0.17
    if position == "top right":
        return x + 0.03, x + 0.03 + width + pad, y + 0.14, y + 0.50
    if position == "bottom right":
        return x + 0.03, x + 0.03 + width + pad, y - 0.50, y - 0.14
    if position == "top left":
        return x - 0.03 - width - pad, x - 0.03, y + 0.14, y + 0.50
    return x - 0.03 - width - pad, x - 0.03, y - 0.50, y - 0.14


def _stagger_labels(
    x: np.ndarray,
    y: np.ndarray,
    labels: Sequence[str],
    initial: Sequence[str],
    *,
    char_width: float = 0.0132,
) -> List[str]:
    """Greedy label placement: keep the proposed position unless it collides."""
    positions = list(initial)
    placed: List[Tuple[float, float, float, float]] = []
    order = sorted(range(len(x)), key=lambda i: (-float(y[i]), float(x[i])))
    for i in order:
        text = str(labels[i])
        candidates = [positions[i]] + [p for p in _LABEL_ALTERNATIVES if p != positions[i]]
        chosen = positions[i]
        chosen_box = _label_box(float(x[i]), float(y[i]), chosen, text, char_width)
        for candidate in candidates:
            box = _label_box(float(x[i]), float(y[i]), candidate, text, char_width)
            if not any(box[0] < b[1] and box[1] > b[0] and box[2] < b[3] and box[3] > b[2] for b in placed):
                chosen = candidate
                chosen_box = box
                break
        positions[i] = chosen
        placed.append(chosen_box)
    return positions


def _dodge_coincident(
    xs: Iterable[float],
    ys: Iterable[float],
    *,
    rx: float,
    ry: float,
    labels: Optional[Sequence[str]] = None,
    cluster_gap: float = 0.045,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Separate bubbles that sit on (nearly) the same priority-matrix spot.

    Aspects with the same average sentiment and mention count land on exactly
    the same coordinates. Nearby bubbles on the same mention row (within
    ``cluster_gap`` in sentiment units) are spread radially around their shared
    centre; clusters on the neutral line are stacked vertically only so no
    bubble appears to cross the sentiment boundary. When ``labels`` is given, a
    second greedy pass picks outward ``textposition`` values so labels do not
    pile up on each other.
    """
    x = np.asarray(list(xs), dtype=float).copy()
    y = np.asarray(list(ys), dtype=float).copy()
    n = len(x)
    positions = [_TOP] * n

    rows: Dict[int, List[int]] = {}
    for i, yi in enumerate(y):
        rows.setdefault(int(round(float(yi))), []).append(i)

    clusters: List[List[int]] = []
    for _row, idxs in rows.items():
        idxs = sorted(idxs, key=lambda i: float(x[i]))
        current = [idxs[0]]
        for i in idxs[1:]:
            if float(x[i]) - float(x[current[-1]]) <= cluster_gap:
                current.append(i)
            else:
                clusters.append(current)
                current = [i]
        clusters.append(current)

    for members in clusters:
        k = len(members)
        if k < 2:
            continue
        center_x = float(np.mean([x[i] for i in members]))
        base_y = float(y[members[0]])
        ordered = sorted(members, key=lambda i: float(x[i]))
        if abs(center_x) <= rx * 1.01:
            # Keep every point in its own quadrant; spread duplicates vertically.
            for j, i in enumerate(ordered):
                y[i] = base_y + (j - (k - 1) / 2.0) * ry * 1.7
                if j == 0:
                    positions[i] = _BOTTOM
                elif j == k - 1:
                    positions[i] = _TOP
                else:
                    positions[i] = "middle right" if j % 2 else "middle left"
        else:
            for j, i in enumerate(ordered):
                angle = -math.pi / 2.0 + 2.0 * math.pi * j / k
                c, s = math.cos(angle), math.sin(angle)
                x[i] = center_x + rx * c
                y[i] = base_y + ry * s
                if c > 0.35:
                    positions[i] = "top right" if s > 0.35 else ("bottom right" if s < -0.35 else "middle right")
                elif c < -0.35:
                    positions[i] = "top left" if s > 0.35 else ("bottom left" if s < -0.35 else "middle left")
                else:
                    positions[i] = _TOP if s > 0 else _BOTTOM

    if labels is not None:
        positions = _stagger_labels(x, y, labels, positions)
    return x, y, positions


def plot_priority_matrix(
    df: pd.DataFrame,
    output_path: Optional[Path | str] = None,
    *,
    top_x: Optional[int] = None,
    label_threshold: int = 2,
    figsize: Tuple[float, float] = (13.5, 8.5),
) -> plt.Figure:
    """Static Aspect Priority Matrix: mention volume vs. average sentiment.

    Quadrants: top-right "Praise & Promote", top-left "Urgent Action",
    bottom-right "Leverage", bottom-left "Monitor".
    """
    summary = aspect_summary(df)
    if top_x and top_x > 0:
        summary = summary.nlargest(top_x, "volume")
    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=figsize)
        if summary.empty:
            ax.text(0.5, 0.5, "No triplets available for the priority matrix", ha="center", va="center", color=COLORS["muted"])
            ax.set_axis_off()
            _save(fig, output_path)
            return fig

        x_raw = summary["avg_score"].to_numpy(dtype=float)
        y_raw = summary["volume"].to_numpy(dtype=float)
        x, y, _pos = _dodge_coincident(x_raw, y_raw, rx=0.065, ry=0.26)
        dodged = {str(aspect): (float(x[i]), float(y[i])) for i, aspect in enumerate(summary["aspect"])}
        sizes = 160 + np.sqrt(y_raw) * 190
        norm = Normalize(vmin=-1.0, vmax=1.0)
        scatter = ax.scatter(
            x,
            y,
            s=sizes,
            c=x_raw,
            cmap=SENTIMENT_CMAP,
            norm=norm,
            alpha=0.92,
            edgecolors=COLORS["background"],
            linewidths=1.6,
            zorder=10,
        )

        # Quadrant shading and labels.
        xmin, xmax = -max(0.6, max(abs(x.min()), abs(x.max()), 0.3) + 0.12), max(0.6, max(abs(x.min()), abs(x.max()), 0.3) + 0.12)
        ymin, ymax = 0, max(5.0, y.max() * 1.22)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.axvline(0, color=COLORS["muted"], lw=1.1, ls="--", alpha=0.6, zorder=1)
        ax.axhline(ymin + (ymax - ymin) * 0.45, color=COLORS["muted"], lw=1.0, ls="--", alpha=0.45, zorder=1)
        y_mid = ymin + (ymax - ymin) * 0.45

        quadrants = [
            (xmax, ymax, "PRAISE & PROMOTE", COLORS["positive"], "right", "top"),
            (xmin, ymax, "URGENT ACTION", COLORS["negative"], "left", "top"),
            (xmax, ymin, "LEVERAGE", COLORS["blue"], "right", "bottom"),
            (xmin, ymin, "MONITOR", COLORS["neutral"], "left", "bottom"),
        ]
        for qx, qy, label, color, ha, va in quadrants:
            ax.text(
                qx - (0.04 * (xmax - xmin) if ha == "right" else -0.04 * (xmax - xmin)),
                qy - (0.035 * (ymax - ymin) if va == "top" else -0.035 * (ymax - ymin)),
                label,
                ha=ha,
                va=va,
                fontsize=11,
                fontweight="bold",
                color=color,
                alpha=0.86,
                zorder=2,
            )

        # Right-half shade very lightly to signal positive territory.
        ax.axvspan(0, xmax, color=COLORS["positive"], alpha=0.035, zorder=0)
        ax.axvspan(xmin, 0, color=COLORS["negative"], alpha=0.035, zorder=0)

        labelled: List[Tuple[float, float]] = []
        for _, row in summary.sort_values("volume", ascending=False).iterrows():
            if row["volume"] < label_threshold:
                continue
            px, py = dodged[str(row["aspect"])]
            # Simple collision-aware label offsets.
            dx, dy, ha = 0.035, 0.02 * (ymax - ymin) + math.sqrt(py) * 0.035, "left"
            if px > 0.25:
                dx, ha = -0.035, "right"
            if any(abs(px + dx - lx) < 0.08 and abs(py + dy - ly) < 0.025 * (ymax - ymin) for lx, ly in labelled):
                dy *= -1.5
            label_y = py + dy if py + dy < ymax * 0.97 else py - abs(dy) * 1.4
            ax.annotate(
                str(row["aspect"]),
                xy=(px, py),
                xytext=(px + dx, label_y),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=9.5,
                fontweight="semibold",
                color=COLORS["text"],
                zorder=12,
            )
            labelled.append((px + dx, label_y))

        ax.set_xlabel("Average VADER sentiment score  (negative  ←  →  positive)")
        ax.set_ylabel("Mention volume (number of extracted triplets)")
        title_suffix = f"Top {top_x} aspects" if top_x else "All aspects"
        ax.set_title(f"Aspect Priority Matrix — {title_suffix}", pad=16, loc="left")
        ax.grid(True, alpha=0.16, linestyle=":", zorder=0)
        for spine in ax.spines.values():
            spine.set_color(COLORS["border"])
        cbar = fig.colorbar(scatter, ax=ax, pad=0.018, fraction=0.032)
        cbar.set_label("Average sentiment score", color=COLORS["text"])
        cbar.ax.tick_params(colors=COLORS["muted"])
        cbar.outline.set_edgecolor(COLORS["border"])
        fig.text(
            0.01,
            0.012,
            "SP-ABSA  ·  higher volume + lower sentiment = higher priority  ·  bubble size ∝ mentions",
            color=COLORS["muted"],
            fontsize=8.5,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        _save(fig, output_path)
        return fig


# ---------------------------------------------------------------------------
# Matplotlib/NetworkX: Aspect-Attribute Insight Graphs
# ---------------------------------------------------------------------------
def plot_aspect_attribute_insight_graphs(
    df: pd.DataFrame,
    output_path: Optional[Path | str] = None,
    *,
    top_x: int = 4,
) -> plt.Figure:
    """Static grid of aspect-attribute insight graphs for the top aspects."""
    figsize = (14, 9)
    with plt.rc_context(DARK_RC):
        if df is None or df.empty:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.text(0.5, 0.5, "No triplets available for insight graphs", ha="center", va="center", color=COLORS["muted"])
            ax.set_axis_off()
            _save(fig, output_path)
            return fig

        grouped = (
            df.groupby(["aspect", "attribute"], as_index=False)
            .agg(frequency=("sentiment", "count"), avg_score=("score", "mean"))
        )
        aspect_volume = df["aspect"].value_counts()
        aspects = list(aspect_volume.nlargest(min(top_x, len(aspect_volume))).index)
        ncols = min(2, len(aspects))
        nrows = math.ceil(len(aspects) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        axes_list = np.atleast_1d(axes).flatten()
        norm = Normalize(vmin=-1.0, vmax=1.0)

        for idx, aspect in enumerate(aspects):
            ax = axes_list[idx]
            aspect_data = grouped[grouped["aspect"] == aspect].sort_values("frequency", ascending=False)
            max_attrs = 9
            display_data = aspect_data.head(max_attrs)
            graph = nx.Graph()
            root_id = f"aspect::{aspect}"
            graph.add_node(root_id, label=aspect.upper(), kind="aspect", size=3300)
            for _, row in display_data.iterrows():
                attr_id = f"attr::{row['attribute']}"
                graph.add_node(
                    attr_id,
                    label=f"{row['attribute']}\n({row['avg_score']:+.2f})",
                    kind="attribute",
                    size=650 + float(row["frequency"]) * 380,
                    score=float(row["avg_score"]),
                )
                graph.add_edge(root_id, attr_id, weight=float(row["frequency"]))

            pos = nx.spring_layout(graph, seed=42, k=1.05 / math.sqrt(max(len(graph.nodes), 2)), iterations=120)
            aspect_nodes = [n for n, d in graph.nodes(data=True) if d["kind"] == "aspect"]
            attr_nodes = [n for n, d in graph.nodes(data=True) if d["kind"] == "attribute"]

            nx.draw_networkx_edges(
                graph,
                pos,
                ax=ax,
                edge_color=COLORS["muted"],
                width=[0.7 + min(3.2, 0.55 * graph[u][v]["weight"]) for u, v in graph.edges()],
                alpha=0.42,
            )
            nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=aspect_nodes,
                ax=ax,
                node_size=[graph.nodes[n]["size"] for n in aspect_nodes],
                node_color=COLORS["primary"],
                edgecolors=COLORS["background"],
                linewidths=2.2,
            )
            node_colors = [SENTIMENT_CMAP(norm(graph.nodes[n].get("score", 0.0))) for n in attr_nodes]
            nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=attr_nodes,
                ax=ax,
                node_size=[graph.nodes[n]["size"] for n in attr_nodes],
                node_color=node_colors,
                edgecolors=COLORS["background"],
                linewidths=1.5,
                alpha=0.95,
            )
            labels = {n: graph.nodes[n]["label"] for n in graph.nodes}
            nx.draw_networkx_labels(
                graph,
                pos,
                labels=labels,
                ax=ax,
                font_size=8.6,
                font_color=COLORS["text"],
                font_weight="bold",
            )
            ax.set_title(f"{aspect}", loc="left", fontsize=13, color=COLORS["text"], pad=8)
            if len(aspect_data) > max_attrs:
                ax.text(
                    0.99,
                    0.01,
                    f"+{len(aspect_data) - max_attrs} more attributes",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    color=COLORS["muted"],
                )
            ax.set_axis_off()
            ax.margins(0.16)

        for idx in range(len(aspects), len(axes_list)):
            axes_list[idx].set_axis_off()

        fig.suptitle(
            "Aspect–Attribute Insight Graphs",
            fontsize=19,
            fontweight="bold",
            color=COLORS["text"],
            x=0.012,
            ha="left",
            y=0.985,
        )
        fig.text(
            0.012,
            0.945,
            "Each edge is a transparently extracted rule match. Node colour = average VADER sentiment score; node size = frequency.",
            fontsize=9.5,
            color=COLORS["muted"],
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        _save(fig, output_path)
        return fig


# Backwards-compatible alias mirroring the official notebook function name.
visualize_aspect_attributes = plot_aspect_attribute_insight_graphs
visualize_priority_matrix = plot_priority_matrix


# ---------------------------------------------------------------------------
# Matplotlib: pattern coverage / diagnostics
# ---------------------------------------------------------------------------
def plot_pattern_distribution(
    df: pd.DataFrame,
    output_path: Optional[Path | str] = None,
    *,
    title: str = "Syntactic pattern coverage",
) -> plt.Figure:
    """Horizontal bar chart of extracted triplets per syntactic pattern."""
    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        if df is None or df.empty or "pattern" not in df.columns:
            ax.text(0.5, 0.5, "No pattern data available", ha="center", va="center", color=COLORS["muted"])
            ax.set_axis_off()
            _save(fig, output_path)
            return fig
        counts = df["pattern"].value_counts().sort_values(ascending=True)
        bar_colors = [COLORS["primary"], COLORS["secondary"], COLORS["blue"], "#A78BFA", COLORS["neutral"], COLORS["positive"]]
        bars = ax.barh(counts.index, counts.values, color=[bar_colors[i % len(bar_colors)] for i in range(len(counts))], height=0.58)
        for bar, value in zip(bars, counts.values):
            ax.text(bar.get_width() + max(counts.values) * 0.015, bar.get_y() + bar.get_height() / 2, str(int(value)), va="center", fontsize=10, fontweight="bold", color=COLORS["text"])
        ax.set_xlabel("Number of extracted triplets")
        ax.set_title(title, loc="left")
        ax.set_xlim(0, max(counts.values) * 1.15 + 1)
        ax.grid(axis="x", alpha=0.18, linestyle=":")
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["border"])
        ax.tick_params(axis="y", length=0)
        fig.tight_layout()
        _save(fig, output_path)
        return fig


def plot_sentiment_distribution(
    df: pd.DataFrame,
    output_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Donut chart of sentiment distribution in dark aurora style."""
    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(6.6, 5.2))
        if df is None or df.empty:
            ax.text(0.5, 0.5, "No sentiment data", ha="center", va="center", color=COLORS["muted"])
            ax.set_axis_off()
            _save(fig, output_path)
            return fig
        counts = df["sentiment"].value_counts()
        labels = ["positive", "negative", "neutral"]
        values = [int(counts.get(label, 0)) for label in labels]
        colors = [SENTIMENT_COLORS[label] for label in labels]
        wedges, _ = ax.pie(
            values,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.36, edgecolor=COLORS["background"], linewidth=3),
        )
        ax.text(0, 0.08, str(sum(values)), ha="center", va="center", fontsize=24, fontweight="bold", color=COLORS["text"])
        ax.text(0, -0.16, "triplets", ha="center", va="center", fontsize=10, color=COLORS["muted"])
        legend_labels = [f"{lab.capitalize()}  ·  {val}  ({val / max(sum(values), 1):.0%})" for lab, val in zip(labels, values)]
        ax.legend(wedges, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=8.7)
        ax.set_title("Sentiment distribution", loc="left", pad=14)
        fig.tight_layout()
        _save(fig, output_path)
        return fig


# ---------------------------------------------------------------------------
# Plotly helpers
# ---------------------------------------------------------------------------
def _base_plotly_layout(height: int = 380) -> Dict[str, Any]:
    return {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": COLORS["text"], "size": 12},
        "hoverlabel": {
            "bgcolor": COLORS["card"],
            "bordercolor": COLORS["border"],
            "font": {"color": COLORS["text"], "family": "Inter, Segoe UI, sans-serif"},
        },
    }


def plotly_sentiment_donut(df: pd.DataFrame, height: int = 330) -> go.Figure:
    """Interactive donut chart of sentiment distribution."""
    labels = ["positive", "negative", "neutral"]
    counts = df["sentiment"].value_counts() if df is not None and not df.empty else pd.Series(dtype=int)
    values = [int(counts.get(label, 0)) for label in labels]
    colors = [SENTIMENT_COLORS[label] for label in labels]
    total = sum(values)
    fig = go.Figure(
        go.Pie(
            labels=[lab.capitalize() for lab in labels],
            values=values,
            hole=0.72,
            sort=False,
            direction="clockwise",
            marker=dict(colors=colors, line=dict(color=COLORS["background"], width=3)),
            textinfo="none",
            hovertemplate="<b>%{label}</b><br>Triplets: %{value}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_plotly_layout(height),
        showlegend=True,
        annotations=[
            dict(text=f"<b>{total}</b>", x=0.5, y=0.52, font=dict(size=30, color=COLORS["text"]), showarrow=False),
            dict(text="triplets", x=0.5, y=0.39, font=dict(size=11, color=COLORS["muted"]), showarrow=False),
        ],
        title=dict(text="Sentiment mix", x=0.02, xanchor="left", font=dict(size=15, color=COLORS["text"])),
        margin=dict(l=10, r=10, t=62, b=8),
        legend=dict(orientation="h", y=-0.04, x=0.5, xanchor="center", font=dict(size=11)),
    )
    return fig


def plotly_aspect_volume(df: pd.DataFrame, top_n: int = 10, height: int = 390) -> go.Figure:
    """Horizontal stacked bars: top aspects by mention volume and sentiment mix."""
    summary = aspect_summary(df).head(top_n).iloc[::-1]
    fig = go.Figure()
    if summary.empty:
        fig.add_annotation(text="No aspect data yet", showarrow=False, font=dict(color=COLORS["muted"], size=14))
        fig.update_layout(**_base_plotly_layout(height))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig
    for sentiment in ["positive", "negative", "neutral"]:
        fig.add_trace(
            go.Bar(
                y=summary["aspect"],
                x=summary[sentiment],
                name=sentiment.capitalize(),
                orientation="h",
                marker=dict(color=SENTIMENT_COLORS[sentiment], line=dict(width=0)),
                hovertemplate="<b>%{y}</b><br>" + sentiment.capitalize() + ": %{x}<extra></extra>",
            )
        )
    fig.update_layout(
        **_base_plotly_layout(height),
        barmode="stack",
        bargap=0.36,
        title=dict(text="Most mentioned aspects", x=0.02, xanchor="left", font=dict(size=15, color=COLORS["text"])),
        xaxis=dict(title=None, showgrid=True, gridcolor=COLORS["grid"], zeroline=False, tickfont=dict(color=COLORS["muted"])),
        yaxis=dict(title=None, tickfont=dict(color=COLORS["text"], size=12), automargin=True),
        legend=dict(orientation="h", y=1.12, x=1, xanchor="right", font=dict(size=11)),
        margin=dict(l=10, r=16, t=58, b=26),
    )
    return fig


def plotly_attribute_frequency(df: pd.DataFrame, top_n: int = 12, height: int = 390) -> go.Figure:
    """Horizontal stacked bars: most frequent opinion attributes."""
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No attribute data yet", showarrow=False, font=dict(color=COLORS["muted"], size=14))
        fig.update_layout(**_base_plotly_layout(height))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig
    grouped = (
        df.groupby(["attribute", "sentiment"]).size().unstack(fill_value=0).reset_index()
    )
    for sentiment in ["positive", "negative", "neutral"]:
        if sentiment not in grouped.columns:
            grouped[sentiment] = 0
    grouped["total"] = grouped[["positive", "negative", "neutral"]].sum(axis=1)
    grouped = grouped.sort_values("total", ascending=False).head(top_n).iloc[::-1]
    fig = go.Figure()
    for sentiment in ["positive", "negative", "neutral"]:
        fig.add_trace(
            go.Bar(
                y=grouped["attribute"],
                x=grouped[sentiment],
                name=sentiment.capitalize(),
                orientation="h",
                marker=dict(color=SENTIMENT_COLORS[sentiment], line=dict(width=0)),
                hovertemplate="<b>%{y}</b><br>" + sentiment.capitalize() + ": %{x}<extra></extra>",
                showlegend=False,
            )
        )
    fig.update_layout(
        **_base_plotly_layout(height),
        barmode="stack",
        bargap=0.36,
        title=dict(text="Most frequent attributes", x=0.02, xanchor="left", font=dict(size=15, color=COLORS["text"])),
        xaxis=dict(title=None, showgrid=True, gridcolor=COLORS["grid"], zeroline=False, tickfont=dict(color=COLORS["muted"])),
        yaxis=dict(title=None, tickfont=dict(color=COLORS["text"], size=12), automargin=True),
        margin=dict(l=10, r=16, t=48, b=26),
    )
    return fig


def plotly_priority_matrix(
    df: pd.DataFrame,
    *,
    top_n: int = 30,
    height: int = 560,
) -> go.Figure:
    """Interactive Aspect Priority Matrix with quadrant guidance."""
    summary = aspect_summary(df).head(top_n)
    fig = go.Figure()
    if summary.empty:
        fig.add_annotation(text="No aspect data yet", showarrow=False, font=dict(color=COLORS["muted"], size=14))
        fig.update_layout(**_base_plotly_layout(height))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig

    x_raw = summary["avg_score"].astype(float)
    y_raw = summary["volume"].astype(float)
    x, y, text_positions = _dodge_coincident(
        x_raw, y_raw, rx=0.085, ry=0.34, labels=[str(a) for a in summary["aspect"]]
    )
    max_abs = max(0.6, float(np.abs(x).max()) + 0.12)
    ymax = max(5.0, float(y.max()) * 1.22)
    marker_sizes = 22 + np.sqrt(y_raw) * 9
    customdata = np.stack(
        [
            summary["aspect"],
            summary["volume"],
            summary["avg_score"],
            summary["positive"],
            summary["negative"],
            summary["neutral"],
        ],
        axis=-1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers+text",
            text=summary["aspect"],
            textposition=text_positions,
            textfont=dict(size=10.5, color=COLORS["text"], family="Inter, Segoe UI, sans-serif"),
            marker=dict(
                size=marker_sizes,
                color=x_raw,
                colorscale=[[0.0, COLORS["negative"]], [0.5, COLORS["neutral"]], [1.0, COLORS["positive"]]],
                cmin=-1.0,
                cmax=1.0,
                line=dict(color="rgba(11,18,32,0.9)", width=1.6),
                opacity=0.94,
                colorbar=dict(
                    title=dict(text="Avg score", font=dict(size=11, color=COLORS["muted"])),
                    thickness=10,
                    len=0.65,
                    tickfont=dict(color=COLORS["muted"], size=10),
                    outlinewidth=0,
                ),
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Mentions: %{customdata[1]}<br>"
                "Avg sentiment: %{customdata[2]:+.3f}<br>"
                "Positive: %{customdata[3]} · Negative: %{customdata[4]} · Neutral: %{customdata[5]}"
                "<extra></extra>"
            ),
            cliponaxis=False,
        )
    )

    fig.update_layout(
        **_base_plotly_layout(height),
        showlegend=False,
        title=dict(
            text="Aspect Priority Matrix · mentions vs. average sentiment",
            x=0.02,
            xanchor="left",
            font=dict(size=16, color=COLORS["text"]),
        ),
        xaxis=dict(
            title="Average VADER sentiment score  (negative ← → positive)",
            range=[-max_abs, max_abs],
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickfont=dict(color=COLORS["muted"]),
            title_font=dict(size=12, color=COLORS["muted"]),
        ),
        yaxis=dict(
            title="Mention volume",
            range=[0, ymax],
            gridcolor=COLORS["grid"],
            zeroline=False,
            tickfont=dict(color=COLORS["muted"]),
            title_font=dict(size=12, color=COLORS["muted"]),
        ),
        shapes=[
            dict(type="rect", xref="x", yref="y", x0=0, x1=max_abs, y0=0, y1=ymax, fillcolor="rgba(52,211,153,0.045)", line=dict(width=0), layer="below"),
            dict(type="rect", xref="x", yref="y", x0=-max_abs, x1=0, y0=0, y1=ymax, fillcolor="rgba(251,113,133,0.045)", line=dict(width=0), layer="below"),
            dict(type="line", xref="x", yref="y", x0=0, x1=0, y0=0, y1=ymax, line=dict(color=COLORS["muted"], width=1, dash="dot")),
        ],
        annotations=[
            dict(x=max_abs * 0.98, y=ymax * 0.97, text="PRAISE & PROMOTE", showarrow=False, xanchor="right", font=dict(size=11, color=COLORS["positive"], family="Inter, Segoe UI, sans-serif")),
            dict(x=-max_abs * 0.98, y=ymax * 0.97, text="URGENT ACTION", showarrow=False, xanchor="left", font=dict(size=11, color=COLORS["negative"], family="Inter, Segoe UI, sans-serif")),
            dict(x=max_abs * 0.98, y=ymax * 0.035, text="LEVERAGE", showarrow=False, xanchor="right", font=dict(size=11, color=COLORS["blue"], family="Inter, Segoe UI, sans-serif")),
            dict(x=-max_abs * 0.98, y=ymax * 0.035, text="MONITOR", showarrow=False, xanchor="left", font=dict(size=11, color=COLORS["neutral"], family="Inter, Segoe UI, sans-serif")),
        ],
        margin=dict(l=56, r=30, t=58, b=52),
    )
    return fig


def plotly_insight_graph(
    df: pd.DataFrame,
    *,
    selected_aspect: Optional[str] = None,
    top_aspects: int = 8,
    min_frequency: int = 1,
    max_attributes_per_aspect: int = 10,
    height: int = 620,
) -> go.Figure:
    """Interactive aspect-attribute relationship graph using NetworkX + Plotly."""
    fig = go.Figure()
    if df is None or df.empty:
        fig.add_annotation(text="No relationship data yet", showarrow=False, font=dict(color=COLORS["muted"], size=14))
        fig.update_layout(**_base_plotly_layout(height))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig

    grouped = (
        df.groupby(["aspect", "attribute"], as_index=False)
        .agg(frequency=("sentiment", "count"), avg_score=("score", "mean"))
    )
    grouped = grouped[grouped["frequency"] >= min_frequency]
    if selected_aspect and selected_aspect != "All aspects":
        aspects = [selected_aspect]
    else:
        aspects = list(df["aspect"].value_counts().head(top_aspects).index)
    grouped = grouped[grouped["aspect"].isin(aspects)]

    # Keep the strongest attributes per aspect so the graph stays legible.
    trimmed = []
    for aspect in aspects:
        part = grouped[grouped["aspect"] == aspect].sort_values(["frequency", "avg_score"], ascending=[False, False]).head(max_attributes_per_aspect)
        trimmed.append(part)
    edges = pd.concat(trimmed, ignore_index=True) if trimmed else grouped.iloc[0:0]
    if edges.empty:
        fig.add_annotation(text="No edges satisfy the current filters", showarrow=False, font=dict(color=COLORS["muted"], size=14))
        fig.update_layout(**_base_plotly_layout(height))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig

    graph = nx.Graph()
    for _, row in edges.iterrows():
        a_node = f"aspect::{row['aspect']}"
        t_node = f"attribute::{row['attribute']}"
        graph.add_node(a_node, kind="aspect", label=str(row["aspect"]), frequency=0, score=0.0)
        graph.add_node(t_node, kind="attribute", label=str(row["attribute"]), frequency=0.0, score=float(row["avg_score"]))
        graph.add_edge(a_node, t_node, weight=float(row["frequency"]), avg_score=float(row["avg_score"]))

    # Aggregate node statistics.
    for node in graph.nodes:
        if graph.nodes[node]["kind"] == "aspect":
            part = edges[edges["aspect"] == graph.nodes[node]["label"]]
            graph.nodes[node]["frequency"] = float(part["frequency"].sum())
            graph.nodes[node]["score"] = float((part["avg_score"] * part["frequency"]).sum() / max(part["frequency"].sum(), 1))
        else:
            part = edges[edges["attribute"] == graph.nodes[node]["label"]]
            graph.nodes[node]["frequency"] = float(part["frequency"].sum())
            graph.nodes[node]["score"] = float((part["avg_score"] * part["frequency"]).sum() / max(part["frequency"].sum(), 1))

    # Layered bipartite-style layout: aspects on the left, opinion attributes
    # on the right. Attributes are ordered by the first (largest-volume) aspect
    # they belong to so every aspect keeps a visually contiguous neighbourhood.
    aspect_attrs: Dict[str, List[Tuple[str, float]]] = {}
    for aspect in aspects:
        part = edges[edges["aspect"] == aspect].sort_values(
            ["frequency", "avg_score"], ascending=[False, False]
        )
        aspect_attrs[aspect] = [
            (str(row["attribute"]), float(row["frequency"])) for _, row in part.iterrows()
        ]
    ordered_attrs: List[str] = []
    for aspect in aspects:
        for attr, _freq in aspect_attrs.get(aspect, []):
            if attr not in ordered_attrs:
                ordered_attrs.append(attr)
    n_attrs = len(ordered_attrs)
    m_aspects = len(aspects)

    attr_x, aspect_x = 0.95, 0.0
    if n_attrs > 1:
        attr_ys = [0.955 - i * (0.91 / (n_attrs - 1)) for i in range(n_attrs)]
    else:
        attr_ys = [0.5]
    if m_aspects > 1:
        aspect_ys = [0.93 - i * (0.86 / (m_aspects - 1)) for i in range(m_aspects)]
    else:
        aspect_ys = [0.5]
    pos: Dict[str, Tuple[float, float]] = {}
    for aspect, y in zip(aspects, aspect_ys):
        pos[f"aspect::{aspect}"] = (aspect_x, y)
    for attr, y in zip(ordered_attrs, attr_ys):
        pos[f"attribute::{attr}"] = (attr_x, y)

    def edge_color(avg_score: float) -> str:
        if avg_score >= 0.05:
            return "rgba(52,211,153,0.42)"
        if avg_score <= -0.05:
            return "rgba(251,113,133,0.46)"
        return "rgba(251,191,36,0.42)"

    max_weight = max((d["weight"] for _, _, d in graph.edges(data=True)), default=1.0)
    for u, v, data in graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        width = 1.1 + 4.6 * (data["weight"] / max_weight)
        aspect_label = graph.nodes[u]["label"] if graph.nodes[u]["kind"] == "aspect" else graph.nodes[v]["label"]
        attribute_label = graph.nodes[u]["label"] if graph.nodes[u]["kind"] == "attribute" else graph.nodes[v]["label"]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color=edge_color(data["avg_score"]), width=width),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    aspect_nodes = [n for n in graph.nodes if graph.nodes[n]["kind"] == "aspect"]
    attr_nodes = [n for n in graph.nodes if graph.nodes[n]["kind"] == "attribute"]

    # Aspect hubs (teal diamonds, labels above the marker).
    aspect_custom = [
        (
            "aspect",
            graph.nodes[n]["label"],
            graph.nodes[n]["frequency"],
            graph.nodes[n]["score"],
        )
        for n in aspect_nodes
    ]
    fig.add_trace(
        go.Scatter(
            x=[pos[n][0] for n in aspect_nodes],
            y=[pos[n][1] for n in aspect_nodes],
            mode="markers+text",
            text=[graph.nodes[n]["label"] for n in aspect_nodes],
            textposition="top center",
            textfont=dict(size=13, color="#F1F5F9", family="Inter, Segoe UI, sans-serif"),
            marker=dict(
                size=[26 + math.sqrt(max(graph.nodes[n]["frequency"], 1.0)) * 7.0 for n in aspect_nodes],
                color=COLORS["primary"],
                symbol="diamond",
                line=dict(color=COLORS["background"], width=2.4),
                opacity=0.98,
            ),
            customdata=np.array(aspect_custom, dtype=object),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "Type: aspect<br>"
                "Mentions: %{customdata[2]:.0f}<br>"
                "Avg sentiment: %{customdata[3]:+.3f}"
                "<extra></extra>"
            ),
            cliponaxis=False,
            showlegend=False,
        )
    )

    # Opinion attributes (coloured circles, labels to the right).
    attr_custom = [
        (
            "attribute",
            graph.nodes[n]["label"],
            graph.nodes[n]["frequency"],
            graph.nodes[n]["score"],
        )
        for n in attr_nodes
    ]
    fig.add_trace(
        go.Scatter(
            x=[pos[n][0] for n in attr_nodes],
            y=[pos[n][1] for n in attr_nodes],
            mode="markers+text",
            text=[graph.nodes[n]["label"] for n in attr_nodes],
            textposition="middle right",
            textfont=dict(size=10.5, color="#C7D5E4", family="Inter, Segoe UI, sans-serif"),
            marker=dict(
                size=[14 + math.sqrt(max(graph.nodes[n]["frequency"], 1.0)) * 4.6 for n in attr_nodes],
                color=[SENTIMENT_COLORS[_sentiment_bucket(graph.nodes[n]["score"])] for n in attr_nodes],
                line=dict(color=COLORS["background"], width=1.6),
                opacity=0.97,
            ),
            customdata=np.array(attr_custom, dtype=object),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "Type: opinion attribute<br>"
                "Mentions: %{customdata[2]:.0f}<br>"
                "Avg sentiment: %{customdata[3]:+.3f}"
                "<extra></extra>"
            ),
            cliponaxis=False,
            showlegend=False,
        )
    )

    # Custom legend entries.
    for label, color, symbol in [
        ("Aspect", COLORS["primary"], "diamond"),
        ("Positive attribute", COLORS["positive"], "circle"),
        ("Negative attribute", COLORS["negative"], "circle"),
        ("Neutral attribute", COLORS["neutral"], "circle"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color, symbol=symbol, line=dict(color=COLORS["background"], width=1)),
                name=label,
                hoverinfo="skip",
                showlegend=True,
            )
        )

    # Grow the canvas with the number of attribute rows so labels stay legible.
    effective_height = max(int(height), int(23 * max(n_attrs, m_aspects, 1) + 136))
    fig.update_layout(
        **_base_plotly_layout(effective_height),
        title=dict(
            text=(
                f"Aspect–attribute insight graph · {selected_aspect}"
                if selected_aspect and selected_aspect != "All aspects"
                else f"Aspect–attribute insight graph · top {len(aspects)} aspects"
            ),
            x=0.02,
            xanchor="left",
            font=dict(size=16, color=COLORS["text"]),
        ),
        xaxis=dict(visible=False, range=[-0.14, 1.42], fixedrange=True),
        yaxis=dict(visible=False, range=[-0.04, 1.04], fixedrange=True),
        legend=dict(orientation="h", y=1.075, x=1, xanchor="right", font=dict(size=11)),
        margin=dict(l=12, r=12, t=84, b=14),
        hovermode="closest",
        dragmode="pan",
    )
    return fig


def _sentiment_bucket(score: float) -> str:
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def _save(fig: plt.Figure, output_path: Optional[Path | str]) -> None:
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")


__all__ = [
    "COLORS",
    "SENTIMENT_COLORS",
    "SENTIMENT_CMAP",
    "triplets_to_dataframe",
    "aspect_summary",
    "attribute_summary",
    "plot_priority_matrix",
    "visualize_priority_matrix",
    "plot_aspect_attribute_insight_graphs",
    "visualize_aspect_attributes",
    "plot_pattern_distribution",
    "plot_sentiment_distribution",
    "plotly_sentiment_donut",
    "plotly_aspect_volume",
    "plotly_attribute_frequency",
    "plotly_priority_matrix",
    "plotly_insight_graph",
]
