#!/usr/bin/env python3
"""Compute simulation average precision (AP) on the full event domain.

This is a simulation-only metric. The truth domain consists of all directed
non-self ``(sender cell, receiver cell, LR)`` events. Unscored events retain
their truth labels and share one score below every observed score. A supplied
``matched_ids.parquet`` additionally reports AP on the frozen 1:1 matched
positive/negative subset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if ".tsv" in path.suffixes else ",")


def load_truth(path: Path) -> tuple[np.ndarray, int, int, int]:
    with np.load(path, allow_pickle=False) as data:
        positive = data["positive_event_ids"].astype(np.int64)
        n_cells, n_lr = data["sender"].shape
    total = n_cells * (n_cells - 1) * n_lr
    if len(np.unique(positive)) != len(positive):
        raise ValueError("Truth-positive event IDs are duplicated")
    validate_event_ids(positive, n_cells, n_lr)
    return positive, n_cells, n_lr, total


def validate_event_ids(ids: np.ndarray, n_cells: int, n_lr: int) -> None:
    ids = np.asarray(ids, dtype=np.int64)
    src = ids // (n_cells * n_lr)
    dst = ids // n_lr % n_cells
    lr = ids % n_lr
    if not ((src >= 0) & (src < n_cells) & (dst >= 0) & (dst < n_cells)
            & (src != dst) & (lr >= 0) & (lr < n_lr)).all():
        raise ValueError("Event IDs fall outside the directed non-self truth domain")


def full_domain_ap(
    scored_labels: np.ndarray,
    scored_values: np.ndarray,
    total_events: int,
    total_positives: int,
    floor: float,
) -> float:
    """Pool unscored positive and negative events at one common lowest score."""
    y = np.asarray(scored_labels, dtype=bool)
    scores = np.asarray(scored_values, dtype=float)
    missing_positive = total_positives - int(y.sum())
    missing_negative = total_events - len(y) - missing_positive
    if min(missing_positive, missing_negative) < 0:
        raise ValueError("Scored events are inconsistent with the full truth domain")
    if len(scores) and (not np.isfinite(scores).all() or np.any(scores <= floor)):
        raise ValueError("The missing-score floor must be finite and below all observed scores")
    labels = np.r_[y, True, False]
    values = np.r_[scores, floor, floor]
    weights = np.r_[np.ones(len(y)), missing_positive, missing_negative]
    return float(average_precision_score(labels, values, sample_weight=weights))


def evaluate_simulation_ap(
    score_table: pd.DataFrame,
    truth_path: Path,
    *,
    matched_path: Path | None = None,
    event_column: str = "event_id",
    score_column: str = "score",
    floor: float | None = None,
) -> dict[str, int | float | None]:
    if event_column not in score_table or score_column not in score_table:
        raise ValueError(f"Expected columns {event_column!r} and {score_column!r}")
    ids = pd.to_numeric(score_table[event_column], errors="raise").to_numpy(dtype=np.int64)
    scores = pd.to_numeric(score_table[score_column], errors="raise").to_numpy(dtype=float)
    if len(np.unique(ids)) != len(ids) or not np.isfinite(scores).all():
        raise ValueError("Scored event IDs must be unique and scores must be finite")

    positive, n_cells, n_lr, total = load_truth(truth_path)
    validate_event_ids(ids, n_cells, n_lr)
    if floor is None:
        floor = float(np.nextafter(scores.min(), -np.inf)) if len(scores) else 0.0
    labels = np.isin(ids, positive)
    result: dict[str, int | float | None] = {
        "evaluation_space": "all directed non-self cell-cell-LR events",
        "n_cells": n_cells,
        "n_lr": n_lr,
        "n_events": total,
        "n_positive": len(positive),
        "n_scored": len(ids),
        "scored_positive_recall": float(labels.sum() / len(positive)),
        "missing_score_fill": floor,
        "full_domain_ap": full_domain_ap(labels, scores, total, len(positive), floor),
    }

    if matched_path is not None:
        matched = read_table(matched_path)
        required = ["positive_event_id", "negative_event_id"]
        if any(column not in matched for column in required):
            raise ValueError(f"Matched-negative table must contain {required}")
        pos = matched.positive_event_id.to_numpy(dtype=np.int64)
        neg = matched.negative_event_id.to_numpy(dtype=np.int64)
        if (len(pos) != len(neg) or not np.isin(pos, positive).all() or np.isin(neg, positive).any()):
            raise ValueError("Matched-positive and matched-negative IDs are inconsistent with truth")
        validate_event_ids(np.r_[pos, neg], n_cells, n_lr)
        score_map = pd.Series(scores, index=ids)
        matched_ids = np.union1d(pos, neg)
        matched_labels = np.isin(matched_ids, positive)
        matched_scores = score_map.reindex(matched_ids).fillna(floor).to_numpy()
        result.update(
            matched_rows=len(pos),
            matched_positive_units=int(matched_labels.sum()),
            matched_negative_units=int((~matched_labels).sum()),
            matched_scored_coverage=float(np.isin(matched_ids, ids).mean()),
            matched_ap=float(average_precision_score(matched_labels, matched_scores)),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Harmonized event scores")
    parser.add_argument("--truth", type=Path, required=True, help="Frozen truth_factors.npz")
    parser.add_argument("--matched", type=Path, help="Optional frozen matched_ids.parquet")
    parser.add_argument("--event-column", default="event_id")
    parser.add_argument("--score-column", default="score")
    parser.add_argument("--floor", type=float, help="Explicit score below every observed score")
    parser.add_argument("--out", type=Path, help="Optional JSON output")
    args = parser.parse_args()
    result = evaluate_simulation_ap(
        read_table(args.scores), args.truth, matched_path=args.matched,
        event_column=args.event_column, score_column=args.score_column, floor=args.floor,
    )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
