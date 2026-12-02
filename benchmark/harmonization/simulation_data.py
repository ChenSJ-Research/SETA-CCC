#!/usr/bin/env python3
"""Harmonize final simulation baseline exports without running the methods.

``ap`` mode is available only for the four methods compared by simulation AP:
CellNEST, COMMOT, and scCChain here, plus SETA-CCC scores handled directly by
the metric script. ``ba`` mode preserves the native binary rules for all seven
baselines. Cluster-level methods remain group-pair--LR programs; the simulation
BA script expands them to the single-cell event domain. Event-level methods are
written as ``event_id, src, dst, lr_id, score, predicted_positive``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METHOD_NAMES = {
    "cellchat_v2": "CellChat v2",
    "cellphonedb_v5": "CellPhoneDB v5",
    "commot": "COMMOT",
    "cellnest": "CellNEST",
    "giotto": "Giotto",
    "cytosignal": "CytoSignal",
    "scchain": "scCChain",
}
EVENT_KEY = ["event_id", "src", "dst", "lr_id"]
GROUP_KEY = ["sender_group", "receiver_group", "lr_id"]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if ".tsv" in path.suffixes else ",")


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def as_bool(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    text = values.astype(str).str.strip().str.lower()
    if not text.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Native call flags must be boolean or 0/1")
    return text.isin(["true", "1"])


def load_cells(path: Path | None) -> pd.DataFrame:
    if path is None:
        raise ValueError("This method requires --cells")
    cells = read_table(path).copy()
    require_columns(cells, ["cell_index", "cell_id"])
    group = "cell_type" if "cell_type" in cells else "observed_group"
    require_columns(cells, [group])
    cells = cells.sort_values("cell_index").reset_index(drop=True)
    if not np.array_equal(cells.cell_index.to_numpy(), np.arange(len(cells))) or cells.cell_id.duplicated().any():
        raise ValueError("Cell mapping must be unique, contiguous, and zero based")
    cells["group"] = cells[group].astype(str)
    return cells


def load_lr(path: Path | None) -> pd.DataFrame:
    if path is None:
        raise ValueError("This method requires --lr-map")
    lr = read_table(path).copy()
    require_columns(lr, ["lr_id", "ligand", "receptor"])
    lr.lr_id = pd.to_numeric(lr.lr_id, errors="raise").astype(np.int64)
    if lr.lr_id.duplicated().any() or not np.array_equal(np.sort(lr.lr_id), np.arange(len(lr))):
        raise ValueError("LR IDs must be unique, contiguous, and zero based")
    return lr


def event_ids(frame: pd.DataFrame, n_cells: int, n_lr: int) -> pd.DataFrame:
    frame = frame.copy()
    for column in ["src", "dst", "lr_id"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(np.int64)
    if not ((frame.src >= 0) & (frame.src < n_cells) & (frame.dst >= 0) & (frame.dst < n_cells)
            & frame.src.ne(frame.dst) & (frame.lr_id >= 0) & (frame.lr_id < n_lr)).all():
        raise ValueError("Mapped events fall outside the non-self event domain")
    expected = (frame.src * n_cells + frame.dst) * n_lr + frame.lr_id
    if "event_id" in frame:
        actual = pd.to_numeric(frame.event_id, errors="raise").astype(np.int64)
        if not np.array_equal(actual, expected):
            raise ValueError("event_id does not encode (src, dst, lr_id)")
    frame["event_id"] = expected
    if frame.duplicated(EVENT_KEY).any():
        raise ValueError("Mapped event keys are duplicated")
    return frame


def candidate_table(path: Path | None, lr: pd.DataFrame) -> pd.DataFrame:
    if path is None:
        raise ValueError("CellNEST harmonization requires --candidates")
    candidates = read_table(path).copy()
    require_columns(candidates, EVENT_KEY)
    if not {"ligand", "receptor"} <= set(candidates):
        candidates = candidates.merge(lr[["lr_id", "ligand", "receptor"]], on="lr_id", validate="many_to_one")
    if candidates.event_id.duplicated().any() or candidates.duplicated(["src", "dst", "ligand", "receptor"]).any():
        raise ValueError("Candidate event keys are duplicated")
    return candidates


def harmonize_group_method(method: str, frame: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, dict[str, object]]:
    if mode != "ba":
        raise ValueError(f"{METHOD_NAMES[method]} was not included in the formal simulation AP comparison")
    rename = {"sender_celltype": "sender_group", "receiver_celltype": "receiver_group"}
    work = frame.rename(columns=rename).copy()
    require_columns(work, [*GROUP_KEY, "score"])
    work.score = pd.to_numeric(work.score, errors="coerce")
    if work.duplicated(GROUP_KEY).any() or work.score.isna().any() or not np.isfinite(work.score).all():
        raise ValueError("Native group predictions must be unique with finite scores")

    if method == "cellchat_v2":
        require_columns(work, ["pvalue"])
        calls = work.score.gt(0) & pd.to_numeric(work.pvalue, errors="coerce").lt(0.05)
        rule = "positive communication probability and nominal p < 0.05"
    elif method == "cellphonedb_v5":
        significant = next((column for column in ["significant_mean", "significant_means"] if column in work), None)
        if significant is not None:
            values = pd.to_numeric(work[significant], errors="coerce")
            calls = values.notna() & values.gt(0)
        elif "pred_binary" in work:
            calls = as_bool(work.pred_binary)
        else:
            raise ValueError("CellPhoneDB requires significant_mean(s) or the archived pred_binary export")
        rule = "non-missing positive significant mean"
    elif method == "giotto":
        require_columns(work, ["pvalue", "log2fc", "lig_nr", "rec_nr"])
        calls = (
            work.score.gt(0)
            & pd.to_numeric(work.pvalue, errors="coerce").le(0.5)
            & pd.to_numeric(work.log2fc, errors="coerce").abs().gt(0.1)
            & pd.to_numeric(work.lig_nr, errors="coerce").gt(2)
            & pd.to_numeric(work.rec_nr, errors="coerce").gt(2)
        )
        rule = "PI > 0, p.adj <= 0.5, abs(log2fc) > 0.1, ligand/receptor cell counts > 2"
    else:
        raise ValueError(method)
    if "pred_binary" in work and not np.array_equal(as_bool(work.pred_binary).to_numpy(), calls.to_numpy()):
        raise ValueError("Recomputed binary calls differ from the archived native export")
    output = work[[*GROUP_KEY, "score"]].copy()
    output["predicted_positive"] = calls.to_numpy(dtype=bool)
    output.insert(0, "method", METHOD_NAMES[method])
    return output, {
        "prediction_unit": "directed observed-group pair x LR",
        "native_rows": len(work), "positive_programs": int(calls.sum()),
        "selection": rule, "score_direction": "higher",
    }


def harmonize_cellnest(
    frame: pd.DataFrame, mode: str, candidates_path: Path | None, cells_path: Path | None, lr_path: Path | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    lr = load_lr(lr_path)
    candidates = candidate_table(candidates_path, lr)
    work = frame.copy()
    score_column = "score" if "score" in work else "attention_score"
    if "event_id" in work:
        require_columns(work, ["event_id", score_column])
        mapped = candidates.merge(work[["event_id", score_column]], on="event_id", how="inner", validate="one_to_one")
    else:
        rename = {"from_id": "src", "to_id": "dst", "from_cell": "src", "to_cell": "dst"}
        work = work.rename(columns=rename)
        require_columns(work, ["src", "dst", "ligand", "receptor", score_column])
        if not pd.api.types.is_numeric_dtype(work.src) or not pd.api.types.is_numeric_dtype(work.dst):
            cells = load_cells(cells_path)
            lookup = cells.set_index(cells.cell_id.astype(str)).cell_index
            work.src = work.src.astype(str).map(lookup)
            work.dst = work.dst.astype(str).map(lookup)
        mapped = candidates.merge(
            work[["src", "dst", "ligand", "receptor", score_column]],
            on=["src", "dst", "ligand", "receptor"], how="inner", validate="one_to_one",
        )
    mapped = mapped.rename(columns={score_column: "score"})
    mapped.score = pd.to_numeric(mapped.score, errors="coerce")
    if mapped.score.isna().any() or not np.isfinite(mapped.score).all():
        raise ValueError("CellNEST scores must be finite")
    if mode == "ap" and len(mapped) != len(candidates):
        raise ValueError("CellNEST AP requires the complete five-seed rank-product candidate score table")
    mapped["predicted_positive"] = mode == "ba"
    output = mapped[EVENT_KEY + ["score", "predicted_positive"]].copy()
    output.insert(0, "method", METHOD_NAMES["cellnest"])
    return output, {
        "prediction_unit": "candidate cell-cell-LR event", "native_rows": len(frame),
        "output_events": len(output), "score_direction": "higher",
        "selection": ("all five-seed layer-wise rank-product scores" if mode == "ap" else
                      "input is the union of per-layer top 20% events from the five-seed rank-product ensemble"),
    }


def harmonize_commot(
    frame: pd.DataFrame, mode: str, cells_path: Path | None, lr_path: Path | None,
    program_calls_path: Path | None, graph_id: str | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    cells = load_cells(cells_path)
    lr = load_lr(lr_path)
    work = frame.rename(columns={"commot_score": "score"}).copy()
    require_columns(work, [*EVENT_KEY, "score"])
    work = event_ids(work, len(cells), len(lr))
    work.score = pd.to_numeric(work.score, errors="coerce")
    if work.score.isna().any() or not np.isfinite(work.score).all() or not work.score.gt(0).all():
        raise ValueError("COMMOT native transport rows must have finite positive mass")
    if mode == "ap":
        selected = work
        rule = "all positive native transport scores; structural zeros remain unscored"
    else:
        if program_calls_path is None:
            raise ValueError("Final COMMOT BA harmonization requires --program-calls")
        programs = read_table(program_calls_path).rename(columns={
            "sender_celltype": "sender_group", "receiver_celltype": "receiver_group",
        })
        if "graph_id" in programs:
            if graph_id is None:
                raise ValueError("A multi-condition COMMOT program table requires --graph-id")
            programs = programs.loc[programs.graph_id.astype(str).eq(graph_id)].copy()
            if programs.empty:
                raise ValueError(f"No COMMOT program calls found for graph {graph_id}")
        require_columns(programs, [*GROUP_KEY])
        if "positive_call" in programs:
            programs = programs.loc[as_bool(programs.positive_call)]
        elif "p_value" in programs:
            programs = programs.loc[pd.to_numeric(programs.p_value, errors="coerce").lt(0.05)]
        else:
            raise ValueError("COMMOT program calls require positive_call or p_value")
        groups = cells.group.to_numpy()
        work["sender_group"] = groups[work.src]
        work["receiver_group"] = groups[work.dst]
        selected = work.merge(programs[GROUP_KEY].drop_duplicates(), on=GROUP_KEY, how="inner", validate="many_to_one")
        rule = "positive native transport and sender-group--receiver-group--LR nominal p < 0.05"
    selected["predicted_positive"] = mode == "ba"
    output = selected[EVENT_KEY + ["score", "predicted_positive"]].copy()
    output.insert(0, "method", METHOD_NAMES["commot"])
    return output, {
        "prediction_unit": "non-self cell-cell-LR transport entry", "native_rows": len(work),
        "output_events": len(output), "selection": rule, "score_direction": "higher",
    }


def map_native_cells(values: pd.Series, cells: pd.DataFrame) -> pd.Series:
    lookup = pd.Series(cells.cell_index.to_numpy(), index=cells.cell_id.astype(str))
    mapped = values.astype(str).map(lookup)
    if mapped.isna().any():
        raise ValueError("A native cell identifier is absent from the cell mapping")
    return mapped.astype(np.int64)


def map_native_lr(values: pd.Series, lr: pd.DataFrame) -> pd.Series:
    if "native_lr_id" not in lr:
        lr = lr.assign(native_lr_id=lr.lr_id.astype(str))
    lookup = pd.Series(lr.lr_id.to_numpy(), index=lr.native_lr_id.astype(str))
    mapped = values.astype(str).map(lookup)
    if mapped.isna().any():
        raise ValueError("A native LR identifier is absent from the LR mapping")
    return mapped.astype(np.int64)


def harmonize_scchain(
    frame: pd.DataFrame, mode: str, cells_path: Path | None, lr_path: Path | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    cells, lr = load_cells(cells_path), load_lr(lr_path)
    terminal = ["terminal_sender", "receiver", "native_lr_id"]
    if mode == "ap":
        require_columns(frame, [*terminal, "chain_wise_errors"])
        selected = frame.groupby(terminal, as_index=False).agg(
            minimum_adjusted_mse=("chain_wise_errors", "min"),
            n_supporting_chains=("chain_wise_errors", "size"),
        )
        rule = "minimum baseline-adjusted error per terminal event over all sampled chains"
    else:
        selected = frame.copy()
        require_columns(selected, [*terminal, "minimum_adjusted_mse"])
        rule = "terminal events from the native lowest-20% chain set"
    selected["src"] = map_native_cells(selected.terminal_sender, cells)
    selected["dst"] = map_native_cells(selected.receiver, cells)
    selected["lr_id"] = map_native_lr(selected.native_lr_id, lr)
    selected["score"] = -pd.to_numeric(selected.minimum_adjusted_mse, errors="coerce")
    selected = selected.loc[selected.src.ne(selected.dst)].copy()
    selected = event_ids(selected, len(cells), len(lr))
    if selected.score.isna().any() or not np.isfinite(selected.score).all():
        raise ValueError("scCChain adjusted errors must be finite")
    selected["predicted_positive"] = mode == "ba"
    output = selected[EVENT_KEY + ["score", "predicted_positive"]].copy()
    output.insert(0, "method", METHOD_NAMES["scchain"])
    return output, {
        "prediction_unit": "terminal chain cell-cell-LR event", "native_rows": len(frame),
        "output_events": len(output), "selection": rule,
        "score_source": "negative baseline-adjusted MSE", "score_direction": "higher after negation",
    }


def harmonize_cytosignal(
    receiver: pd.DataFrame, neighborhood_path: Path | None, cells_path: Path | None, lr_path: Path | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if neighborhood_path is None:
        raise ValueError("CytoSignal harmonization requires --neighborhood")
    cells, lr = load_cells(cells_path), load_lr(lr_path)
    graph = read_table(neighborhood_path)
    require_columns(receiver, ["dst_cell", "native_lr_id", "receiver_lr_score", "receiver_significant_hq"])
    require_columns(graph, ["src_cell", "dst_cell", "imputation_weight"])
    if graph[["src_cell", "dst_cell"]].duplicated().any() or not pd.to_numeric(graph.imputation_weight).gt(0).all():
        raise ValueError("Invalid CytoSignal ligand neighborhood")
    if receiver[["dst_cell", "native_lr_id"]].duplicated().any():
        raise ValueError("CytoSignal receiver-cell--LR rows are duplicated")
    hq = receiver.loc[as_bool(receiver.receiver_significant_hq)].copy()
    selected = graph.merge(hq, on="dst_cell", validate="many_to_many")
    selected["src"] = map_native_cells(selected.src_cell, cells)
    selected["dst"] = map_native_cells(selected.dst_cell, cells)
    selected["lr_id"] = map_native_lr(selected.native_lr_id, lr)
    selected["score"] = pd.to_numeric(selected.receiver_lr_score, errors="coerce")
    selected = selected.loc[selected.src.ne(selected.dst)].copy()
    selected = event_ids(selected, len(cells), len(lr))
    if selected.score.isna().any() or not np.isfinite(selected.score).all():
        raise ValueError("CytoSignal receiver scores must be finite")
    selected["predicted_positive"] = True
    output = selected[EVENT_KEY + ["score", "predicted_positive"]].copy()
    output.insert(0, "method", METHOD_NAMES["cytosignal"])
    return output, {
        "prediction_unit": "HQ receiver-cell--LR broadcast to native ligand-neighborhood senders",
        "native_receiver_lr_rows": len(receiver), "hq_receiver_lr_rows": len(hq),
        "output_events": len(output), "selection": "native high-quality receiver-cell--LR calls",
        "score_source": "receiver_lr_score", "score_direction": "higher",
    }


def harmonize(
    method: str,
    mode: str,
    frame: pd.DataFrame,
    *,
    candidates_path: Path | None = None,
    cells_path: Path | None = None,
    lr_path: Path | None = None,
    program_calls_path: Path | None = None,
    neighborhood_path: Path | None = None,
    graph_id: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if method in {"cellchat_v2", "cellphonedb_v5", "giotto"}:
        output, report = harmonize_group_method(method, frame, mode)
    elif method == "cellnest":
        output, report = harmonize_cellnest(frame, mode, candidates_path, cells_path, lr_path)
    elif method == "commot":
        output, report = harmonize_commot(frame, mode, cells_path, lr_path, program_calls_path, graph_id)
    elif method == "scchain":
        output, report = harmonize_scchain(frame, mode, cells_path, lr_path)
    elif method == "cytosignal":
        if mode != "ba":
            raise ValueError("CytoSignal was not included in the formal simulation AP comparison")
        output, report = harmonize_cytosignal(frame, neighborhood_path, cells_path, lr_path)
    else:
        raise ValueError(method)
    report.update(method=METHOD_NAMES[method], metric="simulation AP" if mode == "ap" else "simulation BA")
    return output, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHOD_NAMES, required=True)
    parser.add_argument("--mode", choices=["ap", "ba"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="Archived native/exported output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, help="Frozen candidate event table")
    parser.add_argument("--cells", type=Path, help="cell_index/cell_id/group mapping")
    parser.add_argument("--lr-map", type=Path, help="LR ID and native-LR mapping")
    parser.add_argument("--program-calls", type=Path, help="COMMOT cluster permutation calls")
    parser.add_argument("--neighborhood", type=Path, help="CytoSignal ligand neighborhood")
    parser.add_argument("--graph-id", help="Condition ID for a combined simulation program-call table")
    parser.add_argument("--report", type=Path, help="Optional JSON mapping report")
    args = parser.parse_args()
    output, report = harmonize(
        args.method, args.mode, read_table(args.input), candidates_path=args.candidates,
        cells_path=args.cells, lr_path=args.lr_map, program_calls_path=args.program_calls,
        neighborhood_path=args.neighborhood, graph_id=args.graph_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, sep="\t" if ".tsv" in args.output.suffixes else ",", index=False)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
