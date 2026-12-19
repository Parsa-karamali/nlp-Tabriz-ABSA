"""Triplet evaluation with partial aspect/attribute matching.

This module fixes the bug in the official notebook, where the attribute
comparison

    (pred_attr in true_attr or true_attr in true_attr)

is always true because ``true_attr in true_attr``. The corrected condition
checks the prediction against the gold attribute in both directions:

    (pred_attr in true_attr or true_attr in pred_attr)

Sentiment must match exactly. Matching is one-to-one: each gold triplet can
be consumed by at most one prediction.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from config import SENTIMENT_LABELS

logger = logging.getLogger(__name__)

TripletTuple = Tuple[str, str, str]


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------
def normalize_triplet(item: Any) -> TripletTuple:
    """Normalise a triplet supplied as a tuple/list or a prediction dict."""
    if isinstance(item, dict):
        aspect = item.get("aspect", "")
        attribute = item.get("attribute", "")
        sentiment = item.get("sentiment", "")
    elif isinstance(item, (tuple, list)) and len(item) == 3:
        aspect, attribute, sentiment = item
    else:
        raise ValueError(f"Cannot interpret triplet: {item!r}")
    return (
        str(aspect).strip().lower(),
        str(attribute).strip().lower(),
        str(sentiment).strip().lower(),
    )


def normalize_triplets(items: Iterable[Any]) -> List[TripletTuple]:
    """Normalise an iterable of triplets, preserving order."""
    return [normalize_triplet(item) for item in items]


# ---------------------------------------------------------------------------
# Core matching function
# ---------------------------------------------------------------------------
def triplets_match(predicted: Any, truth: Any) -> bool:
    """Return True when a predicted triplet matches a gold triplet.

    Partial matching is allowed for aspect and attribute (either term may be
    a substring of the other); sentiment must match exactly. Empty fields
    never match.
    """
    pred_aspect, pred_attr, pred_sent = normalize_triplet(predicted)
    true_aspect, true_attr, true_sent = normalize_triplet(truth)

    if not pred_aspect or not true_aspect or not pred_attr or not true_attr:
        return False
    aspect_match = (pred_aspect in true_aspect) or (true_aspect in pred_aspect)
    attribute_match = (pred_attr in true_attr) or (true_attr in pred_attr)
    sentiment_match = pred_sent == true_sent
    return bool(aspect_match and attribute_match and sentiment_match)


def evaluate_with_partial_matching(
    predicted_triplets: Iterable[Any],
    true_triplets: Iterable[Any],
) -> Dict[str, Any]:
    """Compute TP/FP/FN with corrected partial matching and one-to-one greed.

    Parameters
    ----------
    predicted_triplets:
        Predicted triplets (tuples or dicts with aspect/attribute/sentiment).
    true_triplets:
        Gold triplets (tuples or dicts).

    Returns
    -------
    dict with ``tp``, ``fp``, ``fn``, ``precision``, ``recall``, ``f1`` and
    support fields. Micro counts can be summed across sentences/batches and
    passed to :func:`metrics_from_counts`.
    """
    pred_list = normalize_triplets(predicted_triplets)
    true_list = normalize_triplets(true_triplets)
    matched_true = [False] * len(true_list)
    tp = 0
    fp = 0

    for pred in pred_list:
        found = False
        for j, truth in enumerate(true_list):
            if matched_true[j]:
                continue
            if triplets_match(pred, truth):
                matched_true[j] = True
                found = True
                break
        if found:
            tp += 1
        else:
            fp += 1

    fn = matched_true.count(False)
    metrics = metrics_from_counts(tp, fp, fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "f1_score": metrics["f1"],
        "predicted_count": len(pred_list),
        "true_count": len(true_list),
    }


def metrics_from_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Compute micro precision, recall and F1 from aggregated counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ---------------------------------------------------------------------------
# Dataset-level evaluation
# ---------------------------------------------------------------------------
def evaluate_model(
    model_fn: Callable[[str], Sequence[Any]],
    evaluation_data: Sequence[Dict[str, Any]],
    model_name: str,
    *,
    return_per_sentence: bool = False,
) -> Dict[str, Any]:
    """Evaluate a model callable over parsed ASTE dataset records.

    ``model_fn(sentence)`` must return an iterable of triplet dictionaries or
    ``(aspect, attribute, sentiment)`` tuples.
    """
    total_tp = total_fp = total_fn = 0
    total_predicted = total_gold = 0
    sentences_with_predictions = 0
    sentences_with_tp = 0
    per_sentence: List[Dict[str, Any]] = []
    started = time.perf_counter()

    for record in evaluation_data:
        sentence = record["sentence"]
        gold_raw = record.get("ground_truths", [])
        gold_set = set(normalize_triplets(gold_raw))

        raw_predictions = model_fn(sentence) or []
        # Predictions are deduplicated before evaluation; duplicate outputs of
        # the same triplet are not rewarded as extra true positives.
        pred_set = set(normalize_triplets(raw_predictions))

        result = evaluate_with_partial_matching(pred_set, gold_set)
        total_tp += result["tp"]
        total_fp += result["fp"]
        total_fn += result["fn"]
        total_predicted += len(pred_set)
        total_gold += len(gold_set)
        if pred_set:
            sentences_with_predictions += 1
        if result["tp"] > 0:
            sentences_with_tp += 1
        if return_per_sentence:
            per_sentence.append(
                {
                    "id": record.get("id"),
                    "sentence": sentence,
                    "tp": result["tp"],
                    "fp": result["fp"],
                    "fn": result["fn"],
                    "predicted": sorted(list(pred_set)),
                    "gold": sorted(list(gold_set)),
                }
            )

    metrics = metrics_from_counts(total_tp, total_fp, total_fn)
    elapsed = time.perf_counter() - started
    report: Dict[str, Any] = {
        "model_name": model_name,
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "f1_score": metrics["f1"],
        "micro_precision": metrics["precision"],
        "micro_recall": metrics["recall"],
        "micro_f1": metrics["f1"],
        "num_sentences": len(evaluation_data),
        "gold_triplets": int(total_gold),
        "predicted_triplets": int(total_predicted),
        "sentences_with_predictions": int(sentences_with_predictions),
        "sentences_with_tp": int(sentences_with_tp),
        "evaluation_seconds": round(elapsed, 3),
        "matching_criterion": (
            "partial substring matching for aspect and attribute; exact match for sentiment; one-to-one"
        ),
    }
    if return_per_sentence:
        report["per_sentence"] = per_sentence
    return report


def compare_models(
    models: Dict[str, Callable[[str], Sequence[Any]]],
    evaluation_data: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Evaluate several models on the same dataset and return a mapping."""
    return {
        name: evaluate_model(model_fn, evaluation_data, name)
        for name, model_fn in models.items()
    }


def compare_predictions_to_report(
    results: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Flatten model results into rows for tabular display."""
    rows = []
    for name, result in results.items():
        rows.append(
            {
                "Model": name,
                "TP": result["tp"],
                "FP": result["fp"],
                "FN": result["fn"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1": result["f1"],
            }
        )
    return rows


__all__ = [
    "TripletTuple",
    "normalize_triplet",
    "normalize_triplets",
    "triplets_match",
    "evaluate_with_partial_matching",
    "metrics_from_counts",
    "evaluate_model",
    "compare_models",
    "compare_predictions_to_report",
]
