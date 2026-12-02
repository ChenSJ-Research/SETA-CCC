#!/usr/bin/env python3
"""Harmonize native real-data baseline outputs for AUPRC or SI/RSI.

The final seqFISH+ benchmark used two deliberately different output views:

* ``auprc`` uses every archived score row, keeps monomeric L--R pairs only,
  maps cell endpoints to cell types when needed, and averages duplicate events
  at directed type-pair--LR resolution.
* ``si-rsi`` applies each method's native positive-selection rule first and
  retains the strongest score for duplicate directed programs. Giotto is
  ranked by ``-log10(p.adj)`` and scCChain error is negated so that every
  harmonized score has the same higher-is-stronger direction.

CytoSignal and scCChain inputs are the audited native export tables described
in the benchmark source manifest. This script does not run any baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


KEY = ["src_cell_type", "dst_cell_type", "ligand", "receptor"]
METHOD_NAMES = {
    "cellchat_v2": "CellChat v2",
    "cellphonedb_v5": "CellPhoneDB v5",
    "commot": "COMMOT",
    "cellnest": "CellNEST",
    "giotto": "Giotto",
    "cytosignal": "CytoSignal",
    "scchain": "scCChain",
}
DEFAULT_SCORES = {
    "cellchat_v2": "prob",
    "cellphonedb_v5": "cpdb_score",
    "commot": "score",
    "cellnest": "attention_score",
    "giotto": "PI",
    "cytosignal": "score",
}


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    separator = "\t" if ".tsv" in path.suffixes else None
    frame = pd.read_csv(path, sep=separator, engine="python" if separator is None else "c")
    frame.columns = [str(column).strip().lstrip("\ufeff") for column in frame.columns]
    return frame


def normalize_text(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def canonical_gene(value: object) -> str:
    if pd.isna(value):
        return ""
    genes = {part.strip().upper() for part in re.split(r"[,+]", str(value).strip("() ")) if part.strip()}
    return ",".join(sorted(genes))


def is_single_gene_symbol(value: object) -> bool:
    text = normalize_text(value)
    return bool(text) and not any(token in text for token in ["|", ";", "/", ",", " ", "+", "_"])


def build_casefold_map(symbols: list[str]) -> dict[str, str]:
    buckets: dict[str, set[str]] = {}
    for symbol in symbols:
        text = normalize_text(symbol)
        if text:
            buckets.setdefault(text.upper(), set()).add(text)
    return {key: next(iter(values)) for key, values in buckets.items() if len(values) == 1}


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Missing native-output columns: {missing}")


def load_cell_types(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    metadata = read_table(path)
    require_columns(metadata, ["cell_id", "cell_type"])
    ids = metadata.cell_id.astype(str).str.strip()
    if ids.duplicated().any():
        raise ValueError("Cell metadata contains duplicate cell_id values")
    return dict(zip(ids, metadata.cell_type.astype(str).str.strip(), strict=True))


def load_symbol_map(genes_path: Path | None, proxy_path: Path | None) -> dict[str, str]:
    if genes_path is None or proxy_path is None:
        raise ValueError("AUPRC harmonization requires both --genes and --proxy-labels")
    genes = pd.read_csv(genes_path, sep="\t", header=None, dtype=str)[0].tolist()
    proxy = read_table(proxy_path)
    ligand = "ligand_gene" if "ligand_gene" in proxy else "ligand"
    receptor = "receptor_gene" if "receptor_gene" in proxy else "receptor"
    require_columns(proxy, [ligand, receptor])
    return build_casefold_map([*genes, *proxy[ligand].astype(str), *proxy[receptor].astype(str)])


def choose_cpdb_columns(frame: pd.DataFrame, score_override: str | None) -> tuple[str, str, str, str, str]:
    endpoint_candidates = [
        ("source_cell_type", "target_cell_type"), ("source", "target"),
        ("sender_celltype", "receiver_celltype"), ("lig_cell_type", "rec_cell_type"),
        ("src_cell_type", "dst_cell_type"),
    ]
    src_dst = next((pair for pair in endpoint_candidates if set(pair) <= set(frame)), None)
    ligand = next((column for column in ["ligand", "ligandmouse", "ligand_gene"] if column in frame), None)
    receptor = next((column for column in ["receptor", "receptormouse", "receptor_gene"] if column in frame), None)
    scores = [
        "cpdb_score", "significant_mean", "significant_means", "interaction_score",
        "mean", "means", "score", "prob", "weight", "value",
    ]
    score = score_override or next((column for column in scores if column in frame), None)
    if src_dst is None or ligand is None or receptor is None or score is None:
        raise ValueError("CellPhoneDB columns cannot be mapped to directed type-pair--LR scores")
    return src_dst[0], src_dst[1], ligand, receptor, score


def historical_columns(
    method: str, frame: pd.DataFrame, score_override: str | None, cell_types: dict[str, str],
) -> tuple[pd.DataFrame, str]:
    score_column = score_override or DEFAULT_SCORES[method]
    if method == "cellchat_v2":
        require_columns(frame, ["source", "target", "ligand", "receptor", score_column])
        src, dst, ligand, receptor = frame.source, frame.target, frame.ligand, frame.receptor
    elif method == "commot":
        require_columns(frame, ["sender_celltype", "receiver_celltype", "ligand", "receptor", score_column])
        src, dst = frame.sender_celltype, frame.receiver_celltype
        ligand, receptor = frame.ligand, frame.receptor
    elif method == "cellnest":
        require_columns(frame, ["from_cell", "to_cell", "ligand", "receptor", score_column])
        if not cell_types:
            raise ValueError("CellNEST harmonization requires --metadata")
        src = frame.from_cell.map(lambda value: cell_types.get(normalize_text(value), ""))
        dst = frame.to_cell.map(lambda value: cell_types.get(normalize_text(value), ""))
        ligand, receptor = frame.ligand, frame.receptor
    elif method == "giotto":
        require_columns(frame, ["lig_cell_type", "rec_cell_type", "ligand", "receptor", score_column])
        src, dst = frame.lig_cell_type, frame.rec_cell_type
        ligand, receptor = frame.ligand, frame.receptor
    elif method == "cellphonedb_v5":
        src_col, dst_col, ligand_col, receptor_col, score_column = choose_cpdb_columns(frame, score_override)
        src, dst = frame[src_col], frame[dst_col]
        ligand, receptor = frame[ligand_col], frame[receptor_col]
    else:
        raise ValueError(f"Unsupported historical method: {method}")
    mapped = pd.DataFrame({
        "src_cell_type": src.map(normalize_text),
        "dst_cell_type": dst.map(normalize_text),
        "ligand_raw": ligand.map(normalize_text),
        "receptor_raw": receptor.map(normalize_text),
        "score": pd.to_numeric(frame[score_column], errors="coerce"),
    })
    return mapped, score_column


def harmonize_historical_auprc(
    method: str,
    frame: pd.DataFrame,
    symbol_map: dict[str, str],
    cell_types: dict[str, str],
    score_override: str | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    mapped, score_column = historical_columns(method, frame, score_override, cell_types)
    missing_score = int(mapped.score.isna().sum())
    if np.isinf(mapped.score.dropna()).any():
        raise ValueError("Native scores contain infinity")
    mapped = mapped.dropna(subset=["score"])
    valid_endpoints = mapped.src_cell_type.ne("") & mapped.dst_cell_type.ne("")
    missing_endpoints = int((~valid_endpoints).sum())
    mapped = mapped.loc[valid_endpoints].copy()
    monomer = mapped.ligand_raw.map(is_single_gene_symbol) & mapped.receptor_raw.map(is_single_gene_symbol)
    complex_rows = int((~monomer).sum())
    mapped = mapped.loc[monomer].copy()
    mapped["ligand"] = mapped.ligand_raw.map(lambda value: symbol_map.get(value.upper(), value))
    mapped["receptor"] = mapped.receptor_raw.map(lambda value: symbol_map.get(value.upper(), value))
    mapped = mapped.loc[mapped[[*KEY]].notna().all(axis=1)]
    output = mapped.groupby(KEY, as_index=False, sort=True).score.mean()
    return output, {
        "native_rows": len(frame), "missing_score_rows": missing_score,
        "unmapped_endpoint_rows": missing_endpoints, "complex_rows_excluded": complex_rows,
        "mapped_rows": len(mapped), "output_programs": len(output),
        "score_source": score_column, "score_direction": "higher",
        "selection": "all archived rows; monomeric LR mapping; mean over duplicate/cell events",
    }


def harmonize_historical_similarity(
    method: str,
    frame: pd.DataFrame,
    cell_types: dict[str, str],
    score_override: str | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    selection = "archived score export"
    chosen = frame.copy()
    if method == "cellchat_v2":
        require_columns(chosen, ["pval"])
        chosen = chosen.loc[pd.to_numeric(chosen.pval, errors="coerce").le(0.05)].copy()
        selection = "pval <= 0.05"
    elif method == "cellphonedb_v5":
        require_columns(chosen, ["pvalue"])
        chosen = chosen.loc[pd.to_numeric(chosen.pvalue, errors="coerce").le(0.05)].copy()
        selection = "pvalue <= 0.05"
    elif method == "giotto":
        require_columns(chosen, ["p.adj"])
        chosen = chosen.loc[pd.to_numeric(chosen["p.adj"], errors="coerce").le(0.05)].copy()
        selection = "p.adj <= 0.05"

    mapped, score_column = historical_columns(method, chosen, score_override, cell_types)
    if method == "cellchat_v2" and "interaction_name_2" in chosen:
        split = chosen.interaction_name_2.astype("string").str.split(r"\s+-\s+", n=1, expand=True)
        mapped["ligand_raw"] = split[0].where(split[1].notna(), mapped.ligand_raw)
        mapped["receptor_raw"] = split[1].fillna(mapped.receptor_raw)
    if method == "giotto":
        mapped["score"] = -np.log10(
            pd.to_numeric(chosen["p.adj"], errors="coerce").astype(float).clip(lower=1e-300)
        )
        score_column = "-log10(p.adj)"
    mapped["ligand"] = mapped.ligand_raw.map(canonical_gene)
    mapped["receptor"] = mapped.receptor_raw.map(canonical_gene)
    mapped = mapped.loc[mapped[KEY].ne("").all(axis=1)].copy()
    mapped["score"] = pd.to_numeric(mapped.score, errors="coerce").replace([np.inf, -np.inf], np.nan)
    output = mapped.groupby(KEY, as_index=False, sort=True).score.max()
    return output, {
        "native_rows": len(frame), "selected_native_rows": len(chosen),
        "output_programs": len(output), "missing_output_scores": int(output.score.isna().sum()),
        "score_source": score_column, "score_direction": "higher",
        "selection": selection, "duplicate_reducer": "maximum score",
    }


def normalize_native_programs(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns={"ligand_gene": "ligand", "receptor_gene": "receptor"}).copy()
    require_columns(frame, [*KEY, "score"])
    for column in KEY[:2]:
        frame[column] = frame[column].map(normalize_text)
    for column in KEY[2:]:
        frame[column] = frame[column].map(canonical_gene)
    frame["score"] = pd.to_numeric(frame.score, errors="coerce")
    if frame[KEY].eq("").any().any() or frame.score.isna().any() or not np.isfinite(frame.score).all():
        raise ValueError("Native mapped programs contain missing keys or invalid scores")
    return frame


def harmonize_cytosignal(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    checked = normalize_native_programs(frame)
    if not checked.score.between(0, 1).all():
        raise ValueError("CytoSignal supported-edge fractions must lie between zero and one")
    validation = {"native_hq_validation": "columns unavailable"}
    required = ["n_significant_support_edges", "n_possible_edges", "is_native_hq_supported", "significance_scope"]
    if set(required) <= set(checked):
        flags = checked.is_native_hq_supported.astype(str).str.lower().eq("true")
        expected = checked.n_significant_support_edges / checked.n_possible_edges
        if not flags.all() or not checked.significance_scope.eq("receiver_position_LR").all():
            raise ValueError("CytoSignal rows are not native HQ receiver-position--LR calls")
        np.testing.assert_allclose(checked.score, expected, rtol=0, atol=1e-12)
        validation = {"native_hq_validation": "passed"}
    output = checked.groupby(KEY, as_index=False, sort=True).score.mean()
    return output, {
        "native_rows": len(frame), "output_programs": len(output),
        "selection": "native result.hq with spatialFDR 0.05 and default quality filters",
        "score_source": "supported ligand-neighborhood edge fraction",
        "score_direction": "higher", "duplicate_reducer": "mean", **validation,
    }


def bool_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values
    text = values.astype(str).str.strip().str.lower()
    if not text.isin(["true", "false", "1", "0"]).all():
        raise ValueError("retained_by_author_case must be boolean")
    return text.isin(["true", "1"])


def harmonize_scchain(
    archived_types: pd.DataFrame, decisions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    chain_columns = {
        "penultimate_sender_cell_ids": "src_index",
        "receiver_cell_ids": "dst_index",
        "penultimate_sender_cell_types": "src_cell_type",
        "receiver_cell_types": "dst_cell_type",
        "communication_labels": "native_lr_name",
    }
    require_columns(decisions, [*chain_columns, "chain_wise_errors", "retained_by_author_case", "chain_index"])
    work = decisions.rename(columns=chain_columns).copy()
    work.chain_wise_errors = pd.to_numeric(work.chain_wise_errors, errors="coerce")
    if work.chain_wise_errors.isna().any() or not np.isfinite(work.chain_wise_errors).all() or work.chain_wise_errors.lt(0).any():
        raise ValueError("scCChain baseline-adjusted errors must be finite and nonnegative")
    work["retained_by_author_case"] = bool_series(work.retained_by_author_case)
    n_keep = (len(work) + 4) // 5
    ranked = work.sort_values(["chain_wise_errors", "chain_index"])
    if int(work.retained_by_author_case.sum()) != n_keep or not ranked.retained_by_author_case.iloc[:n_keep].all():
        raise ValueError("Archived scCChain selection differs from the lowest ceil(20%) chains")

    types = archived_types.rename(columns={"ligand_gene": "ligand", "receptor_gene": "receptor"}).copy()
    require_columns(types, ["native_lr_name", "ligand", "receptor"])
    lr_map = types[["native_lr_name", "ligand", "receptor"]].drop_duplicates()
    selected = work.loc[work.retained_by_author_case].merge(lr_map, on="native_lr_name", how="inner", validate="many_to_one")
    if len(selected) != n_keep:
        raise ValueError("The archived LR map does not cover every retained chain")
    selected["ligand"] = selected.ligand.map(canonical_gene)
    selected["receptor"] = selected.receptor.map(canonical_gene)
    for column in KEY[:2]:
        selected[column] = selected[column].map(normalize_text)
    type_key = [*KEY, "native_lr_name"]
    edge_key = ["src_index", "dst_index", *type_key]
    edges = selected.groupby(edge_key).agg(
        mean_error=("chain_wise_errors", "mean"),
        n_retained_chains=("chain_wise_errors", "size"),
    )
    type_rows = edges.groupby(type_key).agg(
        mean_error=("mean_error", "mean"),
        n_retained_chains=("n_retained_chains", "sum"),
        n_supporting_edges=("mean_error", "size"),
    )
    if {"n_retained_chains", "n_supporting_edges"} <= set(types):
        expected = normalize_native_programs(types.assign(score=0)).set_index(type_key, verify_integrity=True)
        pd.testing.assert_frame_equal(
            type_rows[["n_retained_chains", "n_supporting_edges"]].sort_index(),
            expected[["n_retained_chains", "n_supporting_edges"]].sort_index(),
            check_dtype=False,
        )
    output = (-type_rows.groupby(KEY).mean_error.mean()).rename("score").reset_index()
    return output, {
        "native_chains": len(work), "retained_chains": n_keep, "output_programs": len(output),
        "selection": "lowest ceil(20%) pooled chains by baseline-adjusted error",
        "aggregation": "mean error per terminal edge, then mean over distinct edges per directed type-pair LR",
        "score_source": "negative baseline-adjusted MSE", "score_direction": "higher after negation",
    }


def harmonize(
    method: str,
    purpose: str,
    frame: pd.DataFrame,
    *,
    metadata_path: Path | None = None,
    genes_path: Path | None = None,
    proxy_path: Path | None = None,
    chain_decisions_path: Path | None = None,
    score_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if method == "cytosignal":
        output, report = harmonize_cytosignal(frame)
    elif method == "scchain":
        if chain_decisions_path is None:
            raise ValueError("scCChain harmonization requires --chain-decisions")
        output, report = harmonize_scchain(frame, read_table(chain_decisions_path))
    else:
        cell_types = load_cell_types(metadata_path)
        if purpose == "auprc":
            output, report = harmonize_historical_auprc(
                method, frame, load_symbol_map(genes_path, proxy_path), cell_types, score_column,
            )
        else:
            output, report = harmonize_historical_similarity(method, frame, cell_types, score_column)
    output.insert(0, "method", METHOD_NAMES[method])
    report.update(method=METHOD_NAMES[method], purpose=purpose, output_columns=["method", *KEY, "score"])
    return output[["method", *KEY, "score"]], report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHOD_NAMES, required=True)
    parser.add_argument("--purpose", choices=["auprc", "si-rsi"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="Archived native/exported output")
    parser.add_argument("--output", type=Path, required=True, help="Harmonized CSV/TSV")
    parser.add_argument("--metadata", type=Path, help="cell_id-to-cell_type mapping; required for CellNEST")
    parser.add_argument("--genes", type=Path, help="Gene list used to reproduce AUPRC symbol mapping")
    parser.add_argument("--proxy-labels", type=Path, help="Frozen proxy-label table used for AUPRC symbol mapping")
    parser.add_argument("--chain-decisions", type=Path, help="all_chain_author_case_decisions.tsv for scCChain")
    parser.add_argument("--score-column", help="Override the formal score column only when replaying an archived schema")
    parser.add_argument("--report", type=Path, help="Optional JSON mapping report")
    args = parser.parse_args()
    output, report = harmonize(
        args.method, args.purpose, read_table(args.input), metadata_path=args.metadata,
        genes_path=args.genes, proxy_path=args.proxy_labels,
        chain_decisions_path=args.chain_decisions, score_column=args.score_column,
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
