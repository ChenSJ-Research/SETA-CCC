#!/usr/bin/env python3
"""Compute the final pairwise rank similarity index (RSI).

Ranks are descending by score with ``event_key`` as the deterministic tie
breaker. Rank normalization uses the full selected-program set size, including
programs whose score is missing. Common programs lacking a rank in either
method are omitted from the mean, matching the original evaluation code.
"""

from __future__ import annotations

import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .SI import method_objects, read_table
except ImportError:
    from SI import method_objects, read_table


def calc_rsi(
    set_a: set[str], rank_a: dict[str, int] | None, n_a: int,
    set_b: set[str], rank_b: dict[str, int] | None, n_b: int,
) -> float:
    if rank_a is None or rank_b is None:
        return float("nan")
    common = sorted(set_a & set_b)
    if len(common) == 0:
        return float("nan")
    differences = [abs(rank_a[key] / n_a - rank_b[key] / n_b)
                   for key in common if key in rank_a and key in rank_b]
    if len(differences) == 0:
        return float("nan")
    return 1.0 - sum(differences) / len(differences)


def rsi_matrix(frame: pd.DataFrame, method_column: str = "method") -> pd.DataFrame:
    objects = method_objects(frame, method_column)
    result = pd.DataFrame(index=objects, columns=objects, dtype=float)
    for a, b in combinations_with_replacement(objects, 2):
        value = calc_rsi(*objects[a], *objects[b])
        result.loc[a, b] = result.loc[b, a] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="Long harmonized table; repeatable")
    parser.add_argument("--method-column", default="method")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.concat([read_table(path) for path in args.input], ignore_index=True)
    result = rsi_matrix(frame, args.method_column)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.rename_axis("method").reset_index().to_csv(args.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
