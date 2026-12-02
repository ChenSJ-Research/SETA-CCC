#!/usr/bin/env python3
"""Compute the final pairwise similarity index (SI).

The input is a long CSV/TSV containing ``method``, the four directed program
keys, and ``score``. Program duplicates retain their strongest score, although
SI itself depends only on program membership. The output is a symmetric TSV
matrix.
"""

from __future__ import annotations

import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import re

import numpy as np
import pandas as pd


KEY = ["src_cell_type", "dst_cell_type", "ligand", "receptor"]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if ".tsv" in path.suffixes else ",")


def canonical_gene(value: object) -> str:
    if pd.isna(value):
        return ""
    genes = {part.strip().upper() for part in re.split(r"[,+]", str(value).strip("() ")) if part.strip()}
    return ",".join(sorted(genes))


def normalize_programs(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns={"ligand_gene": "ligand", "receptor_gene": "receptor"}).copy()
    missing = [column for column in [*KEY, "score"] if column not in frame]
    if missing:
        raise ValueError(f"Missing program columns: {missing}")
    frame = frame.dropna(subset=KEY)
    for column in KEY[:2]:
        frame[column] = frame[column].astype(str).str.strip()
    for column in KEY[2:]:
        frame[column] = frame[column].map(canonical_gene)
    frame = frame.loc[frame[KEY].ne("").all(axis=1)].copy()
    frame["score"] = pd.to_numeric(frame.score, errors="coerce").replace([np.inf, -np.inf], np.nan)
    frame = frame.groupby(KEY, as_index=False, sort=False).score.max()
    frame["event_key"] = (
        frame.src_cell_type + "->" + frame.dst_cell_type + "||" +
        frame.ligand + " - " + frame.receptor
    )
    return frame


def build_rank_map(frame: pd.DataFrame) -> tuple[set[str], dict[str, int] | None, int]:
    """Reproduce the rank convention used by the original SI/RSI scripts."""
    event_set = set(frame["event_key"].astype(str))
    scored = frame.dropna(subset=["score"]).copy()
    if len(scored) == 0:
        return event_set, None, len(event_set)
    scored = scored.sort_values(["score", "event_key"], ascending=[False, True]).copy()
    scored["rank"] = np.arange(1, len(scored) + 1)
    return event_set, dict(zip(scored.event_key, scored["rank"])), len(event_set)


def calc_si(set_a: set[str], set_b: set[str]) -> float:
    if len(set_a) == 0 or len(set_b) == 0:
        return float("nan")
    return len(set_a & set_b) / min(len(set_a), len(set_b))


def method_objects(frame: pd.DataFrame, method_column: str = "method") -> dict[str, tuple[set[str], dict[str, int] | None, int]]:
    if method_column not in frame:
        raise ValueError(f"Missing method column {method_column!r}")
    objects = {}
    for method, group in frame.groupby(method_column, sort=True):
        objects[str(method)] = build_rank_map(normalize_programs(group))
    if not objects:
        raise ValueError("No methods were found")
    return objects


def si_matrix(frame: pd.DataFrame, method_column: str = "method") -> pd.DataFrame:
    objects = method_objects(frame, method_column)
    result = pd.DataFrame(index=objects, columns=objects, dtype=float)
    for a, b in combinations_with_replacement(objects, 2):
        value = calc_si(objects[a][0], objects[b][0])
        result.loc[a, b] = result.loc[b, a] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="Long harmonized table; repeatable")
    parser.add_argument("--method-column", default="method")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.concat([read_table(path) for path in args.input], ignore_index=True)
    result = si_matrix(frame, args.method_column)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.rename_axis("method").reset_index().to_csv(args.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
