#!/usr/bin/env python3
"""Compute simulation balanced accuracy (BA) at single-cell event resolution.

This is a simulation-only metric. Event-level calls are evaluated directly.
For cluster/group-level methods, every positive directed group-pair--LR program
is expanded algebraically to all matching non-self cell pairs, reproducing the
final benchmark without materializing the full event table. The optional
matched-negative table evaluates the same calls on the frozen 1:1 subset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .simulation_AP import load_truth, read_table, validate_event_ids
except ImportError:
    from simulation_AP import load_truth, read_table, validate_event_ids


def as_bool(values: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values):
        return values.to_numpy(dtype=bool)
    text = values.astype(str).str.strip().str.lower()
    if not text.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Prediction flags must be boolean or 0/1")
    return text.isin(["true", "1"]).to_numpy()


def confusion(tp: int, selected: int, positives: int, total: int) -> dict[str, int | float | None]:
    tp, selected, positives, total = map(int, (tp, selected, positives, total))
    fp = selected - tp
    fn = positives - tp
    tn = total - selected - positives + tp
    if min(tp, fp, fn, tn) < 0:
        raise ValueError("Invalid event-level confusion counts")
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "BA": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": tp / (tp + fp) if tp + fp else None,
        "predicted_positive_events": selected,
        "evaluation_events": total,
    }


def selected_event_ids(frame: pd.DataFrame, event_column: str, call_column: str) -> np.ndarray:
    if event_column not in frame:
        raise ValueError(f"Missing event column {event_column!r}")
    selected = frame if call_column not in frame else frame.loc[as_bool(frame[call_column])]
    ids = pd.to_numeric(selected[event_column], errors="raise").to_numpy(dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Selected event IDs are duplicated")
    return ids


def group_context(cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    group_column = "cell_type" if "cell_type" in cells else "observed_group"
    if "cell_index" not in cells or group_column not in cells:
        raise ValueError("Cell mapping requires cell_index and cell_type/observed_group")
    ordered = cells.sort_values("cell_index")
    if not np.array_equal(ordered.cell_index.to_numpy(), np.arange(len(ordered))):
        raise ValueError("cell_index must be contiguous and zero based")
    names = sorted(ordered[group_column].astype(str).unique())
    lookup = {name: index for index, name in enumerate(names)}
    codes = ordered[group_column].astype(str).map(lookup).to_numpy(dtype=np.int64)
    return codes, np.bincount(codes, minlength=len(names)), lookup


def selected_group_programs(
    frame: pd.DataFrame, lookup: dict[str, int], call_column: str,
) -> set[tuple[int, int, int]]:
    aliases = {
        "sender_group": ["sender_group", "sender_celltype"],
        "receiver_group": ["receiver_group", "receiver_celltype"],
    }
    columns = {}
    for target, choices in aliases.items():
        columns[target] = next((column for column in choices if column in frame), None)
    if None in columns.values() or "lr_id" not in frame:
        raise ValueError("Group calls require sender/receiver group names and lr_id")
    selected = frame if call_column not in frame else frame.loc[as_bool(frame[call_column])]
    src = selected[columns["sender_group"]].astype(str).map(lookup)
    dst = selected[columns["receiver_group"]].astype(str).map(lookup)
    lr = pd.to_numeric(selected.lr_id, errors="raise").astype(int)
    if src.isna().any() or dst.isna().any():
        raise ValueError("A predicted group is absent from the cell mapping")
    return set(zip(src.astype(int), dst.astype(int), lr, strict=True))


def group_predictions_for_ids(
    ids: np.ndarray, programs: set[tuple[int, int, int]], codes: np.ndarray, n_lr: int,
) -> np.ndarray:
    n_cells = len(codes)
    src = ids // (n_cells * n_lr)
    dst = ids // n_lr % n_cells
    lr = ids % n_lr
    return np.fromiter(
        ((int(codes[s]), int(codes[d]), int(pair)) in programs for s, d, pair in zip(src, dst, lr, strict=True)),
        dtype=bool, count=len(ids),
    )


def evaluate_simulation_ba(
    predictions: pd.DataFrame,
    truth_path: Path,
    *,
    prediction_unit: str,
    cells: pd.DataFrame | None = None,
    matched_path: Path | None = None,
    event_column: str = "event_id",
    call_column: str = "predicted_positive",
) -> dict[str, object]:
    positive, n_cells, n_lr, total = load_truth(truth_path)
    if prediction_unit == "event":
        selected = selected_event_ids(predictions, event_column, call_column)
        validate_event_ids(selected, n_cells, n_lr)
        tp = int(np.isin(selected, positive).sum())
        overall = confusion(tp, len(selected), len(positive), total)

        def predict(ids: np.ndarray) -> np.ndarray:
            return np.isin(ids, selected)
    elif prediction_unit == "group":
        if cells is None or len(cells) != n_cells:
            raise ValueError("Group-level BA requires the full cell mapping")
        codes, sizes, lookup = group_context(cells)
        programs = selected_group_programs(predictions, lookup, call_column)
        if any(lr < 0 or lr >= n_lr for _, _, lr in programs):
            raise ValueError("A predicted group program has an unknown LR ID")
        selected_count = sum(
            int(sizes[src] * sizes[dst] - (sizes[src] if src == dst else 0))
            for src, dst, _ in programs
        )
        tp = int(group_predictions_for_ids(positive, programs, codes, n_lr).sum())
        overall = confusion(tp, selected_count, len(positive), total)

        def predict(ids: np.ndarray) -> np.ndarray:
            return group_predictions_for_ids(ids, programs, codes, n_lr)
    else:
        raise ValueError("prediction_unit must be 'event' or 'group'")

    result: dict[str, object] = {
        "evaluation_space": "all directed non-self cell-cell-LR events",
        "prediction_unit": prediction_unit,
        "n_cells": n_cells,
        "n_lr": n_lr,
        "overall": overall,
    }
    if matched_path is not None:
        matched = read_table(matched_path)
        pos = matched.positive_event_id.to_numpy(dtype=np.int64)
        neg = matched.negative_event_id.to_numpy(dtype=np.int64)
        if (len(pos) != len(neg) or not np.isin(pos, positive).all() or np.isin(neg, positive).any()):
            raise ValueError("Matched-negative IDs are inconsistent with truth")
        matched_ids = np.union1d(pos, neg)
        validate_event_ids(matched_ids, n_cells, n_lr)
        matched_labels = np.isin(matched_ids, positive)
        matched_calls = predict(matched_ids)
        result["matched"] = confusion(
            int((matched_labels & matched_calls).sum()), int(matched_calls.sum()),
            int(matched_labels.sum()), len(matched_ids),
        )
        result["matched"].update(
            matched_rows=len(pos),
            matched_positive_units=int(matched_labels.sum()),
            matched_negative_units=int((~matched_labels).sum()),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--prediction-unit", choices=["event", "group"], required=True)
    parser.add_argument("--cells", type=Path, help="Required for group-level predictions")
    parser.add_argument("--matched", type=Path)
    parser.add_argument("--event-column", default="event_id")
    parser.add_argument("--call-column", default="predicted_positive")
    parser.add_argument("--out", type=Path, help="Optional JSON output")
    args = parser.parse_args()
    result = evaluate_simulation_ba(
        read_table(args.predictions), args.truth, prediction_unit=args.prediction_unit,
        cells=read_table(args.cells) if args.cells else None, matched_path=args.matched,
        event_column=args.event_column, call_column=args.call_column,
    )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
