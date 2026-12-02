#!/usr/bin/env python3
"""Compute real-data proxy-label AUPRC on the frozen type-pair--LR space.

Input score tables must already be harmonized to one row per directed
``(src_cell_type, dst_cell_type, ligand, receptor)`` unit. Units absent from
the score table are tied immediately below the lowest observed score, exactly
as in the final real-data benchmark.

Example
-------
python AUPRC.py --labels proxy_labels.csv --scores cellchat.tsv --out result.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


KEY = ["src_cell_type", "dst_cell_type", "ligand", "receptor"]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if ".tsv" in path.suffixes else ",")


def normalize_key(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns={"ligand_gene": "ligand", "receptor_gene": "receptor"}).copy()
    missing = [column for column in KEY if column not in frame]
    if missing:
        raise ValueError(f"Missing evaluation-key columns: {missing}")
    if frame[KEY].isna().any().any():
        raise ValueError("Evaluation keys cannot be missing")
    for column in KEY:
        frame[column] = frame[column].astype(str).str.strip()
    for column in KEY[2:]:
        frame[column] = frame[column].str.upper()
    if frame[KEY].eq("").any().any():
        raise ValueError("Evaluation keys cannot be empty")
    return frame


def lowest_rank(scores: pd.Series) -> pd.Series:
    """Place all unscored units in one tie below every observed score."""
    floor = np.nextafter(float(scores.min()), -np.inf) if scores.notna().any() else 0.0
    return scores.fillna(floor)


def evaluate_proxy_auprc(
    labels: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    label_column: str = "support_label",
    score_column: str = "score",
) -> dict[str, int | float]:
    labels = normalize_key(labels)
    scores = normalize_key(scores)
    if label_column not in labels or score_column not in scores:
        raise ValueError(f"Expected label column {label_column!r} and score column {score_column!r}")
    if labels.duplicated(KEY).any() or scores.duplicated(KEY).any():
        raise ValueError("Labels and harmonized scores must each contain unique evaluation keys")

    y = pd.to_numeric(labels[label_column], errors="raise").astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("The proxy-label space must contain both binary classes")
    values = pd.to_numeric(scores[score_column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Harmonized observed scores must be finite and non-missing")

    label_index = pd.MultiIndex.from_frame(labels[KEY])
    score_series = pd.Series(values.to_numpy(), index=pd.MultiIndex.from_frame(scores[KEY]))
    aligned = score_series.reindex(label_index)
    present = aligned.notna()
    return {
        "n_units": len(y),
        "n_proxy_positive": int(y.sum()),
        "n_scored": int(present.sum()),
        "n_proxy_positive_scored": int(y[present.to_numpy()].sum()),
        "coverage": float(present.mean()),
        "prevalence": float(y.mean()),
        "proxy_ap": float(average_precision_score(y, lowest_rank(aligned))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Frozen proxy-label CSV/TSV")
    parser.add_argument("--scores", type=Path, required=True, help="Harmonized score CSV/TSV")
    parser.add_argument("--label-column", default="support_label")
    parser.add_argument("--score-column", default="score")
    parser.add_argument("--out", type=Path, help="Optional JSON output; otherwise print to stdout")
    args = parser.parse_args()
    result = evaluate_proxy_auprc(
        read_table(args.labels), read_table(args.scores),
        label_column=args.label_column, score_column=args.score_column,
    )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
