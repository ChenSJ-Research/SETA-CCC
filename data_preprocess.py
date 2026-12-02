#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SETA-CCC seqFISH preprocessing.

This release supports h5ad and Visium inputs. The ESA branch applies quantile
normalization to all genes, while node features use log1p -> HVG -> PCA.

Only preprocessing products required by the final SETA-CCC model are emitted.

Contact ligand-receptor pairs are identified from the LR database Annotation
column and controlled by ``juxtacrine_distance`` and ``block_juxtacrine``.
Self-loops are controlled exclusively by ``allow_self_loop``; blocking
juxtacrine pairs also removes their self-loops.
"""

import os
import json
import argparse
import math
from typing import Optional, List, Tuple, Dict
from collections import defaultdict

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree
import anndata as ad

import random
import torch
from utils.spatial import gaussian_distance_weight, sigma_from_threshold_epsilon
from utils.resource_usage import ResourceRecorder

# Quantile normalization used by the ESA branch.
try:
    import qnorm
except ImportError as e:
    raise ImportError(
        "qnorm is required by the ESA preprocessing branch. Install it with: pip install qnorm"
    ) from e


# Basic utilities.

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def relative_artifact_path(path: Optional[str], metadata_dir: str) -> Optional[str]:
    """Store generated artifact paths relative to the preprocess config."""
    if path is None or str(path).strip() == "":
        return path
    return os.path.relpath(os.path.abspath(path), start=os.path.abspath(metadata_dir))


def seed_everything(seed: int = 42, deterministic_cuda: bool = False, disable_tf32: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if disable_tf32:
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:
            pass

    if deterministic_cuda:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def scanpy_fix_random(seed: int = 42):
    try:
        sc.settings.seed = seed
    except Exception:
        pass


def canonical_name(s: str) -> str:
    s = str(s).lower()
    return "".join([c for c in s if c.isalnum()])


def _nonzero_per_gene(X) -> np.ndarray:
    if sparse.issparse(X):
        return np.asarray((X != 0).sum(axis=0)).ravel().astype(np.int64)
    arr = np.asarray(X)
    return np.sum(arr != 0, axis=0).astype(np.int64)


def normalize_data_type(dt: str) -> str:
    dt0 = str(dt).strip().lower()
    mapping = {
        "h5ad": "h5ad",
        "visium": "visium_spot",
        "visium_spot": "visium_spot",
    }
    if dt0 in mapping:
        return mapping[dt0]
    dt1 = canonical_name(dt0)
    if dt1 in mapping:
        return mapping[dt1]
    return dt0


# Quality control and count/coordinate loading.


def _is_mostly_integer_nonneg(X, sample_n: int = 200000, tol: float = 1e-6) -> bool:
    if sparse.issparse(X):
        data = X.data
    else:
        data = np.asarray(X).ravel()
    if data.size == 0:
        return False
    if data.size > sample_n:
        idx = np.random.choice(data.size, size=sample_n, replace=False)
        data = data[idx]
    data = data[np.isfinite(data)]
    if data.size == 0:
        return False
    if np.min(data) < -tol:
        return False
    frac = np.abs(data - np.round(data))
    return float(np.mean(frac < tol)) > 0.99


def _pick_counts_matrix_from_h5ad(adata: sc.AnnData, prefer_layer: str = "counts") -> Tuple[str, object, pd.Index]:
    candidates = []

    if prefer_layer and prefer_layer in adata.layers:
        candidates.append((f"layers['{prefer_layer}']", adata.layers[prefer_layer], adata.var_names))

    for k in list(adata.layers.keys()):
        if prefer_layer and k == prefer_layer:
            continue
        candidates.append((f"layers['{k}']", adata.layers[k], adata.var_names))

    if adata.raw is not None and adata.raw.X is not None:
        candidates.append(("raw.X", adata.raw.X, adata.raw.var_names))

    candidates.append(("X", adata.X, adata.var_names))

    best = None
    best_counts_like = None

    for name, X, var_names in candidates:
        if sparse.issparse(X):
            mn = float(X.data.min()) if X.data.size else 0.0
            mx = float(X.data.max()) if X.data.size else 0.0
        else:
            arr = np.asarray(X)
            mn = float(np.nanmin(arr))
            mx = float(np.nanmax(arr))

        int_like = _is_mostly_integer_nonneg(X)
        nonneg = (mn >= 0.0)
        score = (10 if (nonneg and int_like) else 0) + (3 if nonneg else -100) + (2 if int_like else 0)

        if best is None or score > best[0]:
            best = (score, name, mn, mx, X, var_names)

        if nonneg and int_like and best_counts_like is None:
            best_counts_like = (name, X, var_names, mn, mx)

    if best_counts_like is not None:
        name, X, var_names, mn, mx = best_counts_like
        print(f"[H5AD] counts source picked: {name} | min={mn:.6g}, max={mx:.6g} | sparse={sparse.issparse(X)}")
        return name, X, var_names

    score, name, mn, mx, X, var_names = best
    print(
        f"[H5AD] WARNING: no counts-like (nonneg+integer) matrix found. "
        f"Fallback to {name} | min={mn:.6g}, max={mx:.6g} | sparse={sparse.issparse(X)}.\n"
        f"       Verify that the h5ad contains layers['counts'] or raw counts if negative or non-expression values appear."
    )
    return name, X, var_names


def _get_spatial_coords_from_h5ad(adata: sc.AnnData) -> np.ndarray:
    if "spatial" in adata.obsm:
        coords = np.asarray(adata.obsm["spatial"])
        if coords.ndim != 2 or coords.shape[0] != adata.n_obs:
            raise ValueError(f"[H5AD] adata.obsm['spatial'] shape mismatch: {coords.shape} vs n_obs={adata.n_obs}")
        if coords.shape[1] >= 2:
            return coords[:, :2].astype(float)

    for xcol, ycol in [("x", "y"), ("X", "Y"), ("coord_x", "coord_y"), ("Spot_location_x", "Spot_location_y")]:
        if xcol in adata.obs.columns and ycol in adata.obs.columns:
            coords = adata.obs[[xcol, ycol]].to_numpy(dtype=float)
            if coords.shape[0] != adata.n_obs:
                raise ValueError("[H5AD] obs coord length mismatch.")
            return coords

    raise ValueError("[H5AD] Cannot find spatial coordinates in obsm['spatial'] or common obs columns.")


def drop_nonfinite_spatial_cells(
    adata: sc.AnnData,
    *,
    key: str = "spatial",
    save_path: Optional[str] = None,
    verbose: bool = True,
) -> sc.AnnData:
    if key not in adata.obsm:
        raise ValueError(f"[SPATIAL] adata.obsm['{key}'] not found.")

    coords = np.asarray(adata.obsm[key])
    if coords.ndim != 2 or coords.shape[0] != adata.n_obs:
        raise ValueError(f"[SPATIAL] obsm['{key}'] shape mismatch: {coords.shape} vs n_obs={adata.n_obs}")
    if coords.shape[1] < 2:
        raise ValueError(f"[SPATIAL] obsm['{key}'] has <2 columns: shape={coords.shape}")

    xy = coords[:, :2].astype(float)
    finite = np.isfinite(xy).all(axis=1)

    n_bad = int((~finite).sum())
    if n_bad == 0:
        return adata

    bad_ids = adata.obs_names[~finite].astype(str).to_numpy()
    bad_xy = xy[~finite]

    if verbose:
        print(f"[SPATIAL] Drop non-finite coords cells: {n_bad} / {adata.n_obs}")

    if save_path is not None:
        df_bad = pd.DataFrame({"cell_id": bad_ids, "x": bad_xy[:, 0], "y": bad_xy[:, 1]})
        df_bad.to_csv(save_path, index=False)
        if verbose:
            print(f"[SPATIAL] bad coords saved: {save_path}")

    adata = adata[finite].copy()
    if adata.n_obs == 0:
        raise ValueError("[SPATIAL] All cells dropped due to non-finite spatial coordinates.")
    return adata


# Visium spot adapter.

def read_visium_as_spot_adata(
    h5ad_path: str,
    *,
    h5ad_counts_layer: str = "counts",
    scalefactors_json: str = "",
    to_um: bool = True,
    spot_diameter_um: float = 55.0,
) -> sc.AnnData:
    """Load a Visium h5ad and convert it to one graph node per spot.

    The h5ad must contain an expression matrix in ``X``, ``layers['counts']``,
    or ``raw.X``, plus coordinates in ``obsm['spatial']`` or common coordinate
    columns. ``scalefactors_json`` points to an external scalefactors file.
    """

    if not os.path.isfile(h5ad_path):
        raise ValueError(f"[VISIUM] data_from must be an h5ad file, got: {h5ad_path}")
    if not h5ad_path.endswith(".h5ad"):
        raise ValueError(f"[VISIUM] data_from must end with .h5ad, got: {h5ad_path}")

    print(f"[VISIUM] Loading visium h5ad: {h5ad_path}")
    adata0 = sc.read_h5ad(h5ad_path)
    print(
        f"[VISIUM] H5AD loaded: n_obs={adata0.n_obs}, n_vars={adata0.n_vars} | "
        f"layers={list(adata0.layers.keys())} | raw={'yes' if adata0.raw is not None else 'no'}"
    )

    coordinates = _get_spatial_coords_from_h5ad(adata0)
    _, X_counts, var_names = _pick_counts_matrix_from_h5ad(
        adata0, prefer_layer=h5ad_counts_layer
    )

    obs_df = adata0.obs.copy()
    obs_df.index = adata0.obs_names.astype(str)
    var_df = pd.DataFrame(index=pd.Index(var_names.astype(str), name="gene"))

    adata = sc.AnnData(
        X=X_counts.copy() if sparse.issparse(X_counts) else np.asarray(X_counts).copy(),
        obs=obs_df,
        var=var_df,
    )

    coords = np.asarray(coordinates, dtype=float)[:, :2]

    if to_um:
        sf_path = str(scalefactors_json).strip()
        if sf_path == "":
            raise ValueError(
                "[VISIUM] visium_to_um=True but --visium_scalefactors_json is empty."
            )
        if not os.path.exists(sf_path):
            raise FileNotFoundError(f"[VISIUM] scalefactors json not found: {sf_path}")

        with open(sf_path, "r") as f:
            sf = json.load(f)

        if "spot_diameter_fullres" not in sf:
            raise ValueError(f"[VISIUM] 'spot_diameter_fullres' not found in {sf_path}")

        spot_diam_px = float(sf["spot_diameter_fullres"])
        um_per_px = float(spot_diameter_um) / spot_diam_px
        coords = coords * um_per_px

        adata.uns["visium_um_per_px_fullres"] = um_per_px
        adata.uns["visium_spot_diameter_fullres_px"] = spot_diam_px
        adata.uns["visium_scalefactors_json"] = sf_path

        print(
            f"[VISIUM] coords converted fullres px -> um | "
            f"spot_diameter_fullres_px={spot_diam_px:.6g}, "
            f"spot_diameter_um={spot_diameter_um:.6g}, "
            f"um_per_px={um_per_px:.6g}"
        )

    adata.obsm["spatial"] = coords.astype(np.float32)
    return adata


def merge_visium_spot_celltype_csv(
    adata: sc.AnnData,
    visium_dir: str,
    *,
    csv_name: str = "spot_celltype.csv",
    obs_col: str = "Cell_class",
    fillna: str = "Unknown",
) -> sc.AnnData:
    """Merge ``spot_celltype.csv`` labels into ``adata.obs[obs_col]``.

    The CSV must contain ``cell`` (or barcode) and ``celltype`` columns.
    """
    csv_path = os.path.join(visium_dir, csv_name)
    if not os.path.exists(csv_path):
        print(f"[CELLTYPE] spot_celltype.csv not found: {csv_path} | skip merge.")
        return adata

    ct = pd.read_csv(csv_path, sep=None, engine="python")

    if ("cell" not in ct.columns) or ("celltype" not in ct.columns):
        if ct.shape[1] >= 3:
            ct = ct.iloc[:, :3].copy()
            ct.columns = ["_idx", "cell", "celltype"]
        elif ct.shape[1] >= 2:
            ct = ct.iloc[:, :2].copy()
            ct.columns = ["cell", "celltype"]
        else:
            raise ValueError(f"[CELLTYPE] Invalid celltype csv: {csv_path}, cols={list(ct.columns)}")

    ct = ct[["cell", "celltype"]].drop_duplicates("cell")
    ct["cell"] = ct["cell"].astype(str)
    ct["celltype"] = ct["celltype"].astype("object")
    ct = ct.set_index("cell")

    obs0 = str(adata.obs_names[0])
    idx0 = str(ct.index[0])
    if obs0.endswith("-1") and (not idx0.endswith("-1")):
        ct.index = ct.index + "-1"
    elif (not obs0.endswith("-1")) and idx0.endswith("-1"):
        ct.index = ct.index.str.replace(r"-1$", "", regex=True)

    adata.obs[obs_col] = ct.reindex(adata.obs_names)["celltype"]

    miss = int(adata.obs[obs_col].isna().sum())
    if miss > 0:
        print(f"[CELLTYPE] merged into obs['{obs_col}']: missing={miss}/{adata.n_obs} (fill '{fillna}')")
        adata.obs[obs_col] = adata.obs[obs_col].astype("object").fillna(fillna).astype(str)
    else:
        print(f"[CELLTYPE] merged into obs['{obs_col}']: missing=0/{adata.n_obs}")
        adata.obs[obs_col] = adata.obs[obs_col].astype(str)

    adata.obs[obs_col] = adata.obs[obs_col].astype("category")
    return adata


# Ligand-receptor database loading.

def _read_lr_db_standard(database_path: str) -> pd.DataFrame:
    df = pd.read_csv(database_path)
    cols = {str(c).strip().lower(): c for c in df.columns}

    if ("ligand" in cols) and ("receptor" in cols):
        lig_col = cols["ligand"]
        rec_col = cols["receptor"]
    elif ("ligand_gene" in cols) and ("receptor_gene" in cols):
        lig_col = cols["ligand_gene"]
        rec_col = cols["receptor_gene"]
    elif ("ligand" in cols) and ("receptor_gene" in cols):
        lig_col = cols["ligand"]
        rec_col = cols["receptor_gene"]
    elif ("ligand_gene" in cols) and ("receptor" in cols):
        lig_col = cols["ligand_gene"]
        rec_col = cols["receptor"]
    else:
        raise ValueError(
            f"[LRDB] Columns not recognized in {database_path}. "
            f"Need ligand/receptor OR ligand_gene/receptor_gene. Got={list(df.columns)}"
        )

    df = df.rename(columns={lig_col: "ligand", rec_col: "receptor"})
    df["ligand"] = df["ligand"].astype(str)
    df["receptor"] = df["receptor"].astype(str)
    df = df.dropna(subset=["ligand", "receptor"]).drop_duplicates(subset=["ligand", "receptor"]).reset_index(drop=True)

    if "Ligand" not in df.columns:
        df["Ligand"] = df["ligand"]
    if "Receptor" not in df.columns:
        df["Receptor"] = df["receptor"]


    return df


def extract_contact_lr_pairs(df_db: pd.DataFrame) -> set[tuple[str, str]]:
    ann_col = None
    for c in df_db.columns:
        if str(c).strip().lower() == "annotation":
            ann_col = c
            break

    if ann_col is None:
        print("[LRDB] Annotation column not found; no contact LR constraints will be applied.")
        return set()

    ann = df_db[ann_col].astype(str).str.strip().str.lower()
    mask = ann == "cell-cell contact"

    pairs = set(
        zip(
            df_db.loc[mask, "ligand"].astype(str).str.strip(),
            df_db.loc[mask, "receptor"].astype(str).str.strip(),
        )
    )
    return pairs


def infer_juxtacrine_distance(args, coordinates: np.ndarray) -> float:
    """Resolve the distance cutoff for contact ligand-receptor pairs.

    A positive user-supplied value takes precedence. Otherwise, use the Visium
    spot diameter for coordinates converted to micrometres, or the median
    first-nearest-neighbor distance for other inputs.
    """
    if float(args.juxtacrine_distance) > 0:
        return float(args.juxtacrine_distance)

    dt = normalize_data_type(args.data_type)

    if dt == "visium_spot" and getattr(args, "visium_to_um", True):
        return float(getattr(args, "visium_spot_diameter_um", 55.0))

    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"[JUxta] coordinates must be (N,>=2), got {coords.shape}")
    coords = coords[:, :2]

    tree = cKDTree(coords)
    dists, _ = tree.query(coords, k=2)
    nn = dists[:, 1]
    nn = nn[np.isfinite(nn) & (nn > 0)]

    if nn.size == 0:
        raise ValueError("[JUxta] Failed to infer juxtacrine distance from coordinates.")
    return float(np.median(nn))


# Data loading with counts, quantile-normalized, and log-transformed outputs.

def read_data(args):
    print("[IO] Reading input data...")
    dt = normalize_data_type(args.data_type)
    ensure_dir(args.metadata_to)

    if dt == "h5ad":
        print("[IO] Loading H5AD ...")
        if not os.path.exists(args.data_from):
            raise FileNotFoundError(f"[IO] h5ad not found: {args.data_from}")

        adata0 = sc.read_h5ad(args.data_from)
        print(
            f"[IO] H5AD loaded: n_obs={adata0.n_obs}, n_vars={adata0.n_vars} | "
            f"layers={list(adata0.layers.keys())} | raw={'yes' if adata0.raw is not None else 'no'}"
        )

        coordinates = _get_spatial_coords_from_h5ad(adata0)
        _, X_counts, var_names = _pick_counts_matrix_from_h5ad(
            adata0, prefer_layer=args.h5ad_counts_layer
        )

        obs_df = adata0.obs.copy()
        obs_df.index = adata0.obs_names.astype(str)
        var_df = pd.DataFrame(index=pd.Index(var_names.astype(str), name="gene"))

        adata_counts = sc.AnnData(
            X=X_counts.copy() if sparse.issparse(X_counts) else np.asarray(X_counts).copy(),
            obs=obs_df,
            var=var_df,
        )
        adata_counts.obsm["spatial"] = np.asarray(coordinates, dtype=float)

        bad_path = os.path.join(args.metadata_to, f"{args.data_name}_dropped_bad_spatial.csv")
        adata_counts = drop_nonfinite_spatial_cells(
            adata_counts, key="spatial", save_path=bad_path, verbose=True
        )

        adata_counts = filter_empty_nodes(adata_counts, stage="before gene filtering")

        sc.pp.filter_genes(adata_counts, min_cells=args.filter_min_cell)

        adata_counts = filter_empty_nodes(adata_counts, stage="after gene filtering")

        if adata_counts.n_vars == 0:
            raise ValueError("[QC] No genes remain after filter_genes.")

        cell_barcodes = np.array(adata_counts.obs.index.astype(str))
        coordinates = np.asarray(adata_counts.obsm["spatial"]).astype(float)
        print(f"[IO] H5AD after QC: {adata_counts.n_obs} cells, {adata_counts.n_vars} genes.")

    elif dt == "visium_spot":

        print("[IO] Loading Visium (spot as node) from h5ad + scalefactors_json ...")

        adata_counts = read_visium_as_spot_adata(

            h5ad_path=args.data_from,

            h5ad_counts_layer=args.h5ad_counts_layer,

            scalefactors_json=args.visium_scalefactors_json,

            to_um=args.visium_to_um,

            spot_diameter_um=args.visium_spot_diameter_um,

        )

        bad_path = os.path.join(args.metadata_to, f"{args.data_name}_dropped_bad_spatial.csv")

        adata_counts = drop_nonfinite_spatial_cells(
            adata_counts, key="spatial", save_path=bad_path, verbose=True
        )

        adata_counts = filter_empty_nodes(adata_counts, stage="before gene filtering")

        sc.pp.filter_genes(adata_counts, min_cells=args.filter_min_cell)

        adata_counts = filter_empty_nodes(adata_counts, stage="after gene filtering")

        if adata_counts.n_vars == 0:
            raise ValueError("[QC] No genes remain after filter_genes.")


        cell_barcodes = np.array(adata_counts.obs.index.astype(str))

        coordinates = np.asarray(adata_counts.obsm["spatial"]).astype(float)

        print(f"[IO] Visium after QC: {adata_counts.n_obs} spots, {adata_counts.n_vars} genes.")

    else:
        raise ValueError(
            f"[IO] Unsupported data_type after normalization: '{dt}'. "
            "Use one of: h5ad, visium."
        )

    adata_esa = adata_counts
    N = int(adata_esa.n_obs)
    G = int(adata_esa.n_vars)
    dense_float32_gb = (N * G * 4) / (1024**3)
    print(f"[ESA] qnorm genes = ALL | N={N}, G={G} | dense~{dense_float32_gb:.2f}GB")

    Xc = adata_esa.X
    Xc = Xc.toarray() if sparse.issparse(Xc) else np.asarray(Xc)
    Xc = Xc.astype(np.float32, copy=False)
    temp_q = qnorm.quantile_normalize(Xc.T)
    cell_vs_gene = temp_q.T.astype(np.float32)
    gene_ids = list(map(str, list(adata_esa.var_names)))

    adata_log = adata_counts.copy()
    sc.pp.normalize_total(adata_log, target_sum=1e4)
    sc.pp.log1p(adata_log)

    return cell_vs_gene, gene_ids, coordinates, cell_barcodes, adata_log


# Label export.

def export_celltype_labels(adata_log: sc.AnnData, args, obs_col: str = "Cell_class"):
    if obs_col is None or str(obs_col).strip() == "":
        print("[CELLTYPE] obs_col is empty, skip.")
        return None, None

    if obs_col not in adata_log.obs.columns:
        print(f"[CELLTYPE] WARNING: obs_col='{obs_col}' not in adata_log.obs; skip celltype export.")
        return None, None

    celltype = adata_log.obs[obs_col].astype(str).values
    cats = pd.Categorical(celltype)
    codes = cats.codes.astype(np.int64)
    names = list(map(str, cats.categories))

    codes_path = os.path.join(args.metadata_to, f"{args.data_name}_celltype_codes.npy")
    names_path = os.path.join(args.metadata_to, f"{args.data_name}_celltype_names.json")

    np.save(codes_path, codes)
    with open(names_path, "w") as f:
        json.dump(names, f, indent=2, ensure_ascii=False)

    print(f"[CELLTYPE] codes saved: {codes_path}")
    print(f"[CELLTYPE] names saved: {names_path}")
    print(f"[CELLTYPE] #classes = {len(names)} | obs_col = {obs_col}")

    return codes_path, names_path


def resolve_obs_column(adata_log: sc.AnnData, requested: str, *, aliases: Optional[List[str]] = None) -> Optional[str]:
    if requested is None:
        return None
    requested = str(requested).strip()
    if requested == "":
        return None

    cols = list(map(str, list(adata_log.obs.columns)))
    if requested in cols:
        return requested

    low2orig = {c.lower(): c for c in cols}
    if requested.lower() in low2orig:
        return low2orig[requested.lower()]

    if aliases:
        for a in aliases:
            if a is None:
                continue
            a = str(a).strip()
            if a == "":
                continue
            if a in cols:
                return a
            if a.lower() in low2orig:
                return low2orig[a.lower()]

    return None


# Spatial graph construction with KD-tree radius neighbors.

def _sigma_from_threshold_epsilon(th: float, eps: float) -> float:
    return sigma_from_threshold_epsilon(th, eps)


def build_spatial_graph_from_coords(
    coordinates: np.ndarray,
    *,
    threshold: float = 300.0,
    sigma: Optional[float] = None,
    epsilon: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"[NEIGHBOR] coordinates must be (N,>=2), got {coords.shape}")
    coords = coords[:, :2]

    if not np.isfinite(coords).all():
        raise ValueError("[NEIGHBOR] coordinates contain NaN/Inf.")

    th = float(threshold)
    if th <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")

    if sigma is None:
        sigma = _sigma_from_threshold_epsilon(th, epsilon)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError(f"[NEIGHBOR] gaussian sigma must be > 0, got {sigma}")

    print(
        f"[NEIGHBOR] KDTree fixed-radius neighborhood, threshold = {th} | "
        f"gaussian sigma = {sigma:.4f} | eps@R = {float(epsilon):.4f}"
    )

    tree = cKDTree(coords)
    nbrs_list = tree.query_ball_point(coords, r=th)

    rows, cols, dists = [], [], []
    for i, nbrs in enumerate(nbrs_list):
        if not nbrs:
            continue
        nbrs = [j for j in nbrs if j != i]
        if not nbrs:
            continue
        jj = np.array(nbrs, dtype=int)
        diff = coords[jj] - coords[i]
        ds = np.sqrt(np.sum(diff * diff, axis=1))
        m = (ds > 0) & (ds <= th)
        if not np.any(m):
            continue
        jj = jj[m]
        dd = ds[m]
        rows.extend([i] * len(jj))
        cols.extend(jj.tolist())
        dists.extend(dd.tolist())

    if len(dists) == 0:
        print("[WARN] no edges under given threshold; check coordinates / threshold.")
        return (
            np.zeros((0, 2), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    dists = np.asarray(dists, dtype=np.float32)
    weights = gaussian_distance_weight(dists, sigma=sigma).astype(np.float32)
    weights = np.clip(weights, 0.0, 1.0).astype(np.float32)

    edge_index_spatial = np.stack([np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)], axis=1)
    print(f"[NEIGHBOR] spatial neighbor edges: {edge_index_spatial.shape[0]}")
    return edge_index_spatial, dists, weights


def compute_adaptive_radius_from_knn(
    coordinates: np.ndarray,
    *,
    k: int = 6,
    p: float = 0.9,
    base_radius: float = 200.0,
    workers: int = -1,
    verbose: bool = True,
) -> Tuple[float, Dict[str, float]]:
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"[NEIGHBOR] coordinates must be (N,>=2), got {coords.shape}")
    coords = coords[:, :2]
    if k < 1:
        raise ValueError(f"[NEIGHBOR] k must be >= 1, got {k}")
    if not (0.0 < float(p) < 1.0):
        raise ValueError(f"[NEIGHBOR] p must be in (0,1), got {p}")

    tree = cKDTree(coords)
    try:
        dists, _ = tree.query(coords, k=k + 1, workers=workers)
    except TypeError:
        dists, _ = tree.query(coords, k=k + 1)

    dk = np.asarray(dists)[:, k]
    dk = dk[np.isfinite(dk) & (dk > 0)]
    if dk.size == 0:
        raise ValueError("[NEIGHBOR] Failed to compute finite kNN distances.")

    q = float(np.quantile(dk, float(p)))
    R = float(max(float(base_radius), q))

    stats = {
        "k": float(k),
        "p": float(p),
        "base_radius": float(base_radius),
        "dk_p25": float(np.quantile(dk, 0.25)),
        "dk_p50": float(np.quantile(dk, 0.50)),
        "dk_p75": float(np.quantile(dk, 0.75)),
        "dk_p90": float(np.quantile(dk, 0.90)),
        "dk_p95": float(np.quantile(dk, 0.95)),
        "dk_min": float(np.min(dk)),
        "dk_max": float(np.max(dk)),
        "dk_qp": q,
        "R": R,
        "n_finite": float(dk.size),
    }

    if verbose:
        print(
            f"[NEIGHBOR] Adaptive radius: R = max({base_radius:g}, Q_{p:g}(d_k)) = max({base_radius:g}, {q:.6g}) = {R:.6g} "
            f"| k={k}, finite={dk.size}"
        )
        print(
            "[NEIGHBOR] d_k summary: "
            f"p25/p50/p75={stats['dk_p25']:.6g}/{stats['dk_p50']:.6g}/{stats['dk_p75']:.6g} "
            f"| min/max={stats['dk_min']:.6g}/{stats['dk_max']:.6g}"
        )

    return R, stats


# MGCL auxiliary inputs.

def export_mgcl_aux(
    *,
    args,
    cell_vs_gene: np.ndarray,
    cell_percentile: np.ndarray,
    active_mask: np.ndarray,
    lr_vocab_df: pd.DataFrame,
    gene_index_upper: Dict[str, int],
    coordinates: np.ndarray,
    dist_sigma: Optional[float],
    dist_threshold: Optional[float],
    dist_epsilon: Optional[float] = None,
) -> Dict[str, str]:
    ensure_dir(args.metadata_to)

    coords_xy = np.asarray(coordinates, dtype=np.float32)
    if coords_xy.ndim != 2 or coords_xy.shape[1] < 2:
        raise ValueError(f"[MGCL] coordinates must be (N,>=2). Got {coords_xy.shape}")
    coords_xy = coords_xy[:, :2]

    coords_file = os.path.join(args.metadata_to, f"{args.data_name}_coords_xy.npy")
    np.save(coords_file, coords_xy)

    lr_genes_upper = sorted(set(lr_vocab_df["ligand"].astype(str)) | set(lr_vocab_df["receptor"].astype(str)))
    lr_gene_cols = np.array([gene_index_upper[g] for g in lr_genes_upper], dtype=np.int32)

    expr_lr = cell_vs_gene[:, lr_gene_cols].astype(np.float32)
    expr_file = os.path.join(args.metadata_to, f"{args.data_name}_mgcl_expr_qnorm_lrgenes.npy")
    np.save(expr_file, expr_lr)

    active_lr = active_mask[:, lr_gene_cols].astype(np.bool_)
    active_file = os.path.join(args.metadata_to, f"{args.data_name}_mgcl_active_lrgenes.npy")
    np.save(active_file, active_lr)

    upper2local = {g: i for i, g in enumerate(lr_genes_upper)}
    tmp = lr_vocab_df.sort_values("lrid").reset_index(drop=True)
    lrid2lig = np.array([upper2local[g] for g in tmp["ligand"].astype(str)], dtype=np.int32)
    lrid2rec = np.array([upper2local[g] for g in tmp["receptor"].astype(str)], dtype=np.int32)

    lrid2lig_file = os.path.join(args.metadata_to, f"{args.data_name}_mgcl_lrid2lig_localcol.npy")
    lrid2rec_file = os.path.join(args.metadata_to, f"{args.data_name}_mgcl_lrid2rec_localcol.npy")
    np.save(lrid2lig_file, lrid2lig)
    np.save(lrid2rec_file, lrid2rec)

    dist_cfg = {
        "dist_weight_mode": "gaussian",
        "dist_sigma": float(dist_sigma) if dist_sigma is not None else None,
        "dist_threshold": float(dist_threshold) if dist_threshold is not None else None,
        "gaussian_epsilon": float(dist_epsilon) if dist_epsilon is not None else None,
        "clamp_to_threshold": False,
        "outside_radius_policy": "allow_random_fallback_without_clipping",
    }
    dist_cfg_file = os.path.join(args.metadata_to, f"{args.data_name}_mgcl_dist_cfg.json")
    with open(dist_cfg_file, "w", encoding="utf-8") as f:
        json.dump(dist_cfg, f, indent=2, ensure_ascii=False)

    return {
        "coords_file": coords_file,
        "mgcl_expr_qnorm_lrgenes_file": expr_file,
        "mgcl_active_lrgenes_file": active_file,
        "mgcl_lrid2lig_localcol_file": lrid2lig_file,
        "mgcl_lrid2rec_localcol_file": lrid2rec_file,
        "mgcl_dist_cfg_file": dist_cfg_file,
    }


# ESA candidate-event construction with contact LR rules.

def run_preprocess_esa(
    args,
    cell_vs_gene: np.ndarray,
    coordinates: np.ndarray,
    edge_index_spatial: np.ndarray,
    dist_raw_spatial: np.ndarray,
    dist_weight_spatial: np.ndarray,
    gene_ids: list,
    cell_barcodes: np.ndarray,
    cell_types: Optional[np.ndarray] = None,
    cell_subtypes: Optional[np.ndarray] = None,
    resources=None,
):
    n_cells = int(cell_vs_gene.shape[0])

    print("[ESA] Reading ligand-receptor database...")
    df_db = _read_lr_db_standard(args.database_path)
    print("[ESA] LR database read done.")

    contact_lr_pairs = extract_contact_lr_pairs(df_db)
    block_juxtacrine = int(getattr(args, "block_juxtacrine", 0))
    juxtacrine_distance = float(getattr(args, "_juxtacrine_distance", -1.0))

    print(f"[ESA] contact LR pairs = {len(contact_lr_pairs)}")
    if block_juxtacrine == 1:
        print("[ESA] contact/juxtacrine LR pairs will be blocked.")
    elif juxtacrine_distance > 0:
        print(f"[ESA] contact LR pairs require dist_raw_ij <= {juxtacrine_distance:.6g}")

    gene_ids_clean = [str(g).strip() for g in gene_ids]
    gene_index = {g: i for i, g in enumerate(gene_ids_clean)}
    gene_set = set(gene_ids_clean)

    ligand_dict_dataset = defaultdict(list)
    for _, row in df_db.iterrows():
        lig = str(row["ligand"]).strip()
        rec = str(row["receptor"]).strip()
        if (lig in gene_set) and (rec in gene_set):
            ligand_dict_dataset[lig].append(rec)

    ligand_list = sorted(ligand_dict_dataset.keys())
    print(f"[ESA] Ligands kept after intersect with expression matrix: {len(ligand_list)}")

    l_r_pair = {}
    lr_id = 0
    for lig in sorted(ligand_dict_dataset.keys()):
        recs = sorted(set(ligand_dict_dataset[lig]))
        l_r_pair[lig] = {}
        for rec in recs:
            l_r_pair[lig][rec] = lr_id
            lr_id += 1
    print(f"[ESA] Total LR pairs (vocab size): {lr_id}")

    lr_vocab_rows = []
    for lig in sorted(l_r_pair.keys()):
        for rec in sorted(l_r_pair[lig].keys()):
            idx = l_r_pair[lig][rec]
            lr_vocab_rows.append([idx, lig, rec])
    lr_vocab_df = pd.DataFrame(lr_vocab_rows, columns=["lrid", "ligand", "receptor"])
    ensure_dir(args.metadata_to)
    lr_vocab_csv = os.path.join(args.metadata_to, f"{args.data_name}_lr_vocab.csv")
    lr_vocab_df.to_csv(lr_vocab_csv, index=False)
    print(f"[ESA] LR vocab saved: {lr_vocab_csv}")

    print(f"[ESA] Computing per-cell {args.threshold_gene_exp} percentile thresholds on qnorm matrix...")
    cell_percentile = np.percentile(cell_vs_gene, args.threshold_gene_exp, axis=1).astype(float)

    print("[ESA] Building per-cell active gene mask (>= percentile)...")
    active_mask = cell_vs_gene >= cell_percentile[:, None]

    if getattr(args, "save_mgcl_aux", True):
        mgcl_aux = export_mgcl_aux(
            args=args,
            cell_vs_gene=cell_vs_gene,
            cell_percentile=cell_percentile,
            active_mask=active_mask,
            lr_vocab_df=lr_vocab_df,
            gene_index_upper=gene_index,
            coordinates=coordinates,
            dist_sigma=getattr(args, "_dist_sigma", None),
            dist_threshold=getattr(args, "_dist_threshold", getattr(args, "_neighbor_threshold", None)),
            dist_epsilon=getattr(args, "_dist_epsilon", None),
        )
        setattr(args, "_mgcl_aux", mgcl_aux)
        print(f"[MGCL] Aux files exported under: {args.metadata_to}")

    src_all = edge_index_spatial[:, 0].astype(np.int64)
    dst_all = edge_index_spatial[:, 1].astype(np.int64)
    E_spatial = edge_index_spatial.shape[0]

    pair2lr = defaultdict(list)
    self_edges = defaultdict(list)

    print("[ESA] Scanning LR pairs on spatial neighbor edges ...")
    for g_idx, lig in enumerate(ligand_list):
        li = gene_index[lig]
        rec_list = sorted(set(ligand_dict_dataset[lig]))
        src_active_lig = active_mask[src_all, li]

        for rec in rec_list:
            rj = gene_index[rec]
            lr_idx = l_r_pair[lig][rec]
            dst_active_rec = active_mask[dst_all, rj]
            mask_edges = src_active_lig & dst_active_rec
            if not np.any(mask_edges):
                continue

            edge_ids = np.where(mask_edges)[0]

            # CellNEST-style contact LR rule.
            if (lig, rec) in contact_lr_pairs:
                if block_juxtacrine == 1:
                    continue
                if juxtacrine_distance > 0:
                    keep = dist_raw_spatial[edge_ids] <= juxtacrine_distance
                    if not np.any(keep):
                        continue
                    edge_ids = edge_ids[keep]

            src_sel = src_all[edge_ids]
            dst_sel = dst_all[edge_ids]
            scores = cell_vs_gene[src_sel, li] * cell_vs_gene[dst_sel, rj]

            for i, j, score in zip(src_sel, dst_sel, scores):
                if score <= 0:
                    continue
                pair2lr[(int(i), int(j))].append([lig, rec, float(score), int(lr_idx)])

        if (g_idx + 1) % 10 == 0 or (g_idx + 1) == len(ligand_list):
            print(f"  [{g_idx + 1}/{len(ligand_list)}] ligands processed", end="\r")
    print()

    # Self-loops are controlled only by allow_self_loop. Blocking contact LRs
    # also blocks their self-loop events.
    if getattr(args, "allow_self_loop", False):
        print("[ESA] Scanning autocrine self-loop edges (i->i) ...")
        for g_idx, lig in enumerate(ligand_list):
            li = gene_index[lig]
            rec_list = sorted(set(ligand_dict_dataset[lig]))
            lig_active_cells = active_mask[:, li]

            for rec in rec_list:
                if (lig, rec) in contact_lr_pairs and block_juxtacrine == 1:
                    continue

                rj = gene_index[rec]
                lr_idx = l_r_pair[lig][rec]
                rec_active_cells = active_mask[:, rj]
                mask_cells = lig_active_cells & rec_active_cells
                if not np.any(mask_cells):
                    continue

                cell_ids = np.where(mask_cells)[0]
                scores = cell_vs_gene[cell_ids, li] * cell_vs_gene[cell_ids, rj]

                for i, score in zip(cell_ids, scores):
                    if score <= 0:
                        continue
                    self_edges[(int(i), int(i))].append([lig, rec, float(score), int(lr_idx)])

            if (g_idx + 1) % 10 == 0 or (g_idx + 1) == len(ligand_list):
                print(f"  [{g_idx + 1}/{len(ligand_list)}] ligands processed (self-loop)", end="\r")
        print()
    else:
        print("[ESA] Self-loop disabled: skip autocrine i->i edges.")

    active_pairs, edge_lr_lists = [], []
    dist_raw_edges, dist_weight_edges = [], []
    self_loop_found = defaultdict(dict)

    for e in range(E_spatial):
        i = int(src_all[e])
        j = int(dst_all[e])
        lr_list = pair2lr.get((i, j), [])
        if len(lr_list) > 0:
            active_pairs.append([i, j])
            edge_lr_lists.append(lr_list)
            dist_raw_edges.append(float(dist_raw_spatial[e]))
            dist_weight_edges.append(float(dist_weight_spatial[e]))

    if getattr(args, "allow_self_loop", False):
        for (i, _), lr_list in self_edges.items():
            active_pairs.append([i, i])
            edge_lr_lists.append(lr_list)
            dist_raw_edges.append(0.0)
            dist_weight_edges.append(1.0)
            self_loop_found[i][i] = len(lr_list)

    active_pairs = np.asarray(active_pairs, dtype=np.int64)
    dist_raw_edges = np.asarray(dist_raw_edges, dtype=np.float32)
    dist_weight_edges = np.asarray(dist_weight_edges, dtype=np.float32)
    N = int(n_cells)

    print(f"[ESA] ESA edges (allow_self_loop={getattr(args, 'allow_self_loop', False)}): {active_pairs.shape[0]}")

    if active_pairs.shape[0] > 0:
        n_self_pair = int(np.sum(active_pairs[:, 0] == active_pairs[:, 1]))
    else:
        n_self_pair = 0
    print(f"[CHECK] #self-loop pairs in active_pairs = {n_self_pair}")

    data_base = args.data_to
    meta_base = args.metadata_to
    ensure_dir(data_base)
    ensure_dir(meta_base)

    if cell_types is None:
        cell_types = np.asarray(["Unknown"] * n_cells, dtype=object)
    else:
        cell_types = np.asarray(cell_types).astype(str)
        if cell_types.shape[0] != n_cells:
            raise ValueError(f"[ESA] cell_types length mismatch: got {cell_types.shape[0]}, expected {n_cells}")

    if cell_subtypes is None:
        cell_subtypes = np.asarray([""] * n_cells, dtype=object)
    else:
        ser = pd.Series(cell_subtypes).astype("object")
        ser = ser.where(pd.notnull(ser), "")
        cell_subtypes = ser.astype(str).to_numpy()
        if cell_subtypes.shape[0] != n_cells:
            raise ValueError(f"[ESA] cell_subtypes length mismatch: got {cell_subtypes.shape[0]}, expected {n_cells}")

    rows = []
    edgelrid = 0
    for e_idx, (i, j) in enumerate(active_pairs):
        lr_list = edge_lr_lists[e_idx]
        for lig, rec, score, lr_idx in lr_list:
            rows.append([
                int(e_idx), int(edgelrid),
                int(i), int(j),
                str(cell_barcodes[i]), str(cell_barcodes[j]),
                str(cell_types[i]), str(cell_types[j]),
                str(cell_subtypes[i]), str(cell_subtypes[j]),
                str(lig), str(rec),
                int(lr_idx),
                float(score),
                float(dist_raw_edges[e_idx]),
                float(dist_weight_edges[e_idx]),
            ])
            edgelrid += 1

    df_full = pd.DataFrame(
        rows,
        columns=[
            "edgeid", "edgelrid",
            "src", "dst",
            "src_barcode", "dst_barcode",
            "src_cell_type", "dst_cell_type",
            "src_subtype", "dst_subtype",
            "ligand", "receptor", "lrid",
            "lr_score_input",
            "dist_raw_ij", "distweightij",
        ],
    )

    if len(df_full) > 0:
        n_self_token = int((df_full["src"] == df_full["dst"]).sum())
    else:
        n_self_token = 0
    print(f"[CHECK] #self-loop edge-LR rows in df_full = {n_self_token}")

    token_npz = os.path.join(data_base, f"{args.data_name}_esa_token_graph.npz")

    src_tok = df_full["src"].to_numpy(dtype=np.int64)
    dst_tok = df_full["dst"].to_numpy(dtype=np.int64)
    lr_ids_tok = df_full["lrid"].to_numpy(dtype=np.int64)
    lr_score_tok = df_full["lr_score_input"].to_numpy(dtype=np.float32)
    distw_tok = df_full["distweightij"].to_numpy(dtype=np.float32)
    distr_tok = df_full["dist_raw_ij"].to_numpy(dtype=np.float32)

    np.savez_compressed(
        token_npz,
        src=src_tok,
        dst=dst_tok,
        lr_ids=lr_ids_tok,
        lr_score_input=lr_score_tok,
        dist_weight_ij=distw_tok,
        dist_raw_ij=distr_tok,
        num_nodes=np.int64(N),
        lr_vocab_size=np.int64(lr_id),
        lr_id_base=np.int64(0),
    )
    print(f"[SAVE] token graph saved: {token_npz} | E_token={len(src_tok)}")
    if resources is not None:
        resources.data["dataset"].update(
            num_nodes=N, num_candidate_events=len(src_tok),
            num_lr_pairs_in_vocabulary=int(lr_id),
            num_lr_pairs_with_events=int(np.unique(lr_ids_tok).size),
            candidate_event_definition="Directed (sender, receiver, LR) tokens before confidence/GMM filtering",
        )

    return active_pairs, edge_lr_lists, dist_raw_edges, dist_weight_edges, self_loop_found
def filter_empty_nodes(adata: sc.AnnData, *, stage: str = "") -> sc.AnnData:
    X = adata.X

    if sparse.issparse(X):
        total_counts = np.asarray(X.sum(axis=1)).ravel()
        n_genes_by_counts = np.asarray((X > 0).sum(axis=1)).ravel()
    else:
        X_arr = np.asarray(X)
        total_counts = np.asarray(X_arr.sum(axis=1)).ravel()
        n_genes_by_counts = np.asarray((X_arr > 0).sum(axis=1)).ravel()

    keep = (total_counts > 0) & (n_genes_by_counts > 0)

    before = int(adata.n_obs)
    removed = int((~keep).sum())
    adata = adata[keep].copy()
    after = int(adata.n_obs)

    tag = f" ({stage})" if stage else ""
    print(f"[QC] remove empty nodes{tag}: {before} -> {after} | removed={removed}")

    if after == 0:
        raise ValueError(f"[QC] All nodes removed by empty-node filtering{tag}.")

    return adata

# Command-line entry point.

def main():
    parser = argparse.ArgumentParser()

    # Self-loop switch.
    self_loop_group = parser.add_mutually_exclusive_group()
    self_loop_group.add_argument(
        "--allow_self_loop",
        dest="allow_self_loop",
        action="store_true",
        help="Include autocrine self-loop edges (i->i)."
    )
    self_loop_group.add_argument(
        "--no_self_loop",
        dest="allow_self_loop",
        action="store_false",
        help="Do not include autocrine self-loop edges (i->i)."
    )
    parser.set_defaults(allow_self_loop=False)

    parser.add_argument("--data_name", type=str, required=True)
    parser.add_argument("--data_from", type=str, required=True)

    parser.add_argument(
        "--data_type",
        type=str,
        required=True,
        choices=["h5ad", "visium"]
    )

    parser.add_argument("--h5ad_counts_layer", type=str, default="counts")

    # Visium options.
    parser.add_argument(
        "--visium_scalefactors_json",
        type=str,
        required=False,
        default="",
        help="Path to Visium scalefactors_json.json when data_type=visium and data_from is an h5ad file."
    )
    visium_um_group = parser.add_mutually_exclusive_group()
    visium_um_group.add_argument("--visium_to_um", dest="visium_to_um", action="store_true")
    visium_um_group.add_argument("--visium_no_to_um", dest="visium_to_um", action="store_false")
    parser.set_defaults(visium_to_um=True)
    parser.add_argument("--visium_spot_diameter_um", type=float, default=55.0)

    # Output paths.
    parser.add_argument("--metadata_to", type=str, default="metadata/")
    parser.add_argument("--data_to", type=str, default="input_graph/")

    # Cell-type and subtype column names.
    parser.add_argument("--celltype_obs_col", type=str, default="Cell_class")
    parser.add_argument("--subtype_obs_col", type=str, default="Neuron_cluster_ID")

    # QC
    parser.add_argument("--filter_min_cell", type=int, default=3)
    # Adaptive spatial neighborhood used by the final SETA-CCC model.
    parser.add_argument("--neighbor_base_radius", type=float, default=200.0)
    parser.add_argument("--neighbor_k", type=int, default=6)
    parser.add_argument("--neighbor_p", type=float, default=0.9)

    # Gaussian distance weights.
    parser.add_argument("--dist_sigma", type=float, default=None)
    parser.add_argument("--dist_epsilon", type=float, default=0.1)

    # ESA parameters.
    parser.add_argument("--database_path", type=str, default="database/CellNEST_database.csv")
    parser.add_argument("--threshold_gene_exp", type=float, default=98.0)

    # CellNEST-style contact LR handling.
    parser.add_argument(
        "--juxtacrine_distance",
        type=float,
        default=-1.0,
        help="Max allowed distance for contact/juxtacrine ligand-receptor pairs. If < 0, infer automatically."
    )
    parser.add_argument(
        "--block_juxtacrine",
        type=int,
        default=0,
        choices=[0, 1],
        help="Set to 1 if you want to ignore contact/juxtacrine ligand-receptor pairs."
    )

    parser.add_argument("--global_seed", type=int, default=42)

    args = parser.parse_args()

    if args.data_to == "input_graph/":
        args.data_to = os.path.join(args.data_to, args.data_name)
    if args.metadata_to == "metadata/":
        args.metadata_to = os.path.join(args.metadata_to, args.data_name)
    ensure_dir(args.data_to)
    ensure_dir(args.metadata_to)

    with ResourceRecorder(args.metadata_to, args=vars(args),
                          filename="preprocess_resource_usage.json", track_cuda=False) as resources:
        resources.start_stage("preprocessing")
        _run_preprocessing(args, resources)


def _run_preprocessing(args, resources):
    seed_everything(args.global_seed, deterministic_cuda=False, disable_tf32=True)
    scanpy_fix_random(args.global_seed)
    print(f"[SEED] global_seed = {args.global_seed}")
    print(f"[*] data_to = {args.data_to}")
    print(f"[*] metadata_to = {args.metadata_to}")

    # Load data.
    cell_vs_gene, gene_ids, coordinates, cell_barcodes, adata_log = read_data(args)
    resources.data["dataset"].update(data_name=args.data_name, num_qc_genes=len(gene_ids))
    print("[IO] Data ready for spatial graph & ESA.")

    # Infer juxtacrine_distance unless supplied explicitly.
    args._juxtacrine_distance = infer_juxtacrine_distance(args, coordinates)
    print(f"[JUxta] juxtacrine_distance = {args._juxtacrine_distance:.6g}")
    print(f"[JUxta] block_juxtacrine = {int(args.block_juxtacrine)}")

    if not np.array_equal(adata_log.obs.index.values.astype(str), cell_barcodes.astype(str)):
        raise ValueError("[NODE] adata_log.obs.index and cell_barcodes have inconsistent ordering.")

    # Resolve cell-type and subtype columns.
    celltype_aliases = [
        "Cell_class", "cell_class", "cell_types",
        "celltype", "cell_type", "CellType", "cellType",
        "annotation", "Annotation",
        "cell_subclass", "Cell_subclass", "subclass", "Subclass",
        "louvain", "Louvain",
        "cluster", "Cluster",
    ]
    resolved_celltype_col = resolve_obs_column(adata_log, args.celltype_obs_col, aliases=celltype_aliases)
    if resolved_celltype_col is None:
        print(
            f"[CELLTYPE] WARNING: cannot resolve celltype column from '{args.celltype_obs_col}'. "
            f"Available obs columns (head): {list(adata_log.obs.columns)[:30]} ...\n"
            "           Falling back to 'Unknown' and skipping celltype export."
        )
        args.celltype_obs_col = ""
        cell_types = np.asarray(["Unknown"] * int(adata_log.n_obs), dtype=object)
    else:
        if resolved_celltype_col != args.celltype_obs_col:
            print(f"[CELLTYPE] resolved obs column: '{args.celltype_obs_col}' -> '{resolved_celltype_col}'")
        args.celltype_obs_col = resolved_celltype_col
        cell_types = adata_log.obs[resolved_celltype_col].astype(str).to_numpy()

    subtype_aliases = [
        "Neuron_cluster_ID", "neuron_cluster_id",
        "subcluster", "Subcluster",
        "cell_subtype", "Cell_subtype", "subtype", "Subtype",
        "cell_cluster", "Cell_cluster",
    ]
    resolved_subtype_col = resolve_obs_column(adata_log, args.subtype_obs_col, aliases=subtype_aliases)
    if resolved_subtype_col is None or str(args.subtype_obs_col).strip() == "":
        cell_subtypes = np.asarray([""] * int(adata_log.n_obs), dtype=object)
        args.subtype_obs_col = ""
    else:
        if resolved_subtype_col != args.subtype_obs_col:
            print(f"[SUBTYPE] resolved obs column: '{args.subtype_obs_col}' -> '{resolved_subtype_col}'")
        args.subtype_obs_col = resolved_subtype_col
        ser = adata_log.obs[resolved_subtype_col].astype("object")
        ser = ser.where(pd.notnull(ser), "")
        cell_subtypes = ser.astype(str).to_numpy()

    if "Neuron_cluster_ID" in adata_log.obs.columns:
        adata_log.obs = adata_log.obs.drop(columns=["Neuron_cluster_ID"])

    if "cell_id" in adata_log.obs.columns:
        adata_log.obs = adata_log.obs.drop(columns=["cell_id"])

    for df in (adata_log.obs, adata_log.var):
        for c in df.columns:
            s = df[c]
            if (
                pd.api.types.is_categorical_dtype(s)
                or pd.api.types.is_string_dtype(s)
                or s.dtype == object
            ):
                df[c] = pd.Series(
                    [None if pd.isna(x) else str(x) for x in s.tolist()],
                    index=df.index,
                    dtype=object,
                )

    adata_log.obs.index = pd.Index(
        [str(x) for x in adata_log.obs.index],
        name=adata_log.obs.index.name,
        dtype=object,
    )
    adata_log.var.index = pd.Index(
        [str(x) for x in adata_log.var.index],
        name=adata_log.var.index.name,
        dtype=object,
    )

    celltype_codes_path, celltype_names_path = export_celltype_labels(
        adata_log,
        args,
        obs_col=args.celltype_obs_col if str(args.celltype_obs_col).strip() != "" else "",
    )

    # Node features: log1p -> HVG -> PCA.
    print("[NODE] Building node features: normalize_total+log1p -> HVG -> PCA ...")

    n_top_hvg = min(2000, int(adata_log.n_vars))
    sc.pp.highly_variable_genes(
        adata_log,
        n_top_genes=n_top_hvg,
        flavor="seurat",
        subset=False,
        inplace=True,
    )
    if "highly_variable" not in adata_log.var.columns:
        raise RuntimeError("[NODE] highly_variable_genes failed: no 'highly_variable' in adata_log.var")

    keep_mask = adata_log.var["highly_variable"].values
    n_keep = int(np.sum(keep_mask))
    if n_keep == 0:
        raise RuntimeError("[NODE] No HVGs selected after highly_variable_genes().")

    print(f"[NODE] HVG selected: {n_keep} / {adata_log.n_vars}")
    adata_node = adata_log[:, keep_mask].copy()

    target_n_comps = 32
    n_obs_eff = int(adata_node.n_obs)
    n_vars_eff = int(adata_node.n_vars)
    max_rank = min(n_obs_eff, n_vars_eff)
    if max_rank <= 1:
        raise RuntimeError(
            f"[NODE] Too few samples/features for PCA: n_obs={n_obs_eff}, n_vars={n_vars_eff}."
        )
    n_comps_eff = min(target_n_comps, max_rank)
    svd_solver = "arpack" if n_comps_eff < max_rank else "randomized"
    sc.tl.pca(adata_node, n_comps=n_comps_eff, svd_solver=svd_solver)
    node_feat = adata_node.obsm["X_pca"].astype(np.float32)

    node_feat_path = os.path.join(
        args.data_to, f"{args.data_name}_nodefeat_log1pHVG{n_top_hvg}_pca{n_comps_eff}.npy"
    )
    np.save(node_feat_path, node_feat)
    print(f"[NODE] Node features saved: {node_feat_path}  shape={node_feat.shape}")

    # Spatial neighbors.
    neighbor_threshold, knn_stats = compute_adaptive_radius_from_knn(
        coordinates,
        k=int(args.neighbor_k),
        p=float(args.neighbor_p),
        base_radius=float(args.neighbor_base_radius),
        workers=-1,
        verbose=True,
    )
    args._neighbor_mode = "adaptive_knn_quantile"
    args._neighbor_k = int(args.neighbor_k)
    args._neighbor_p = float(args.neighbor_p)
    args._neighbor_base_radius = float(args.neighbor_base_radius)
    args._neighbor_threshold = float(neighbor_threshold)
    args._neighbor_knn_stats = knn_stats

    dist_epsilon = float(getattr(args, "dist_epsilon", 0.1))
    dist_sigma = getattr(args, "dist_sigma", None)
    if dist_sigma is None:
        dist_sigma = _sigma_from_threshold_epsilon(neighbor_threshold, dist_epsilon)
    else:
        dist_sigma = float(dist_sigma)

    args._dist_weight_mode = "gaussian"
    args._dist_sigma = float(dist_sigma)
    args._dist_threshold = float(neighbor_threshold)
    args._dist_epsilon = float(dist_epsilon)

    edge_index_spatial, dist_raw_spatial, dist_weight_spatial = build_spatial_graph_from_coords(
        coordinates=coordinates,
        threshold=neighbor_threshold,
        sigma=dist_sigma,
        epsilon=dist_epsilon,
    )

    # ESA preprocessing.
    run_preprocess_esa(
        args=args,
        cell_vs_gene=cell_vs_gene,
        coordinates=coordinates,
        edge_index_spatial=edge_index_spatial,
        dist_raw_spatial=dist_raw_spatial,
        dist_weight_spatial=dist_weight_spatial,
        gene_ids=gene_ids,
        cell_barcodes=cell_barcodes,
        cell_types=cell_types,
        cell_subtypes=cell_subtypes,
        resources=resources,
    )

    pre_meta = {
        "data_name": args.data_name,
        "data_from": args.data_from,
        "data_type": args.data_type,
        "data_type_normalized": normalize_data_type(args.data_type),
        "graph_level": "token",
        "resource_usage_file": resources.path.name,
        "token_graph_npz": relative_artifact_path(
            os.path.join(args.data_to, f"{args.data_name}_esa_token_graph.npz"),
            args.metadata_to,
        ),
        "h5ad_counts_layer": getattr(args, "h5ad_counts_layer", None),
        "filter_min_cell": int(args.filter_min_cell),
        "threshold_gene_exp": float(args.threshold_gene_exp),
        "database_path": args.database_path,
        "global_seed": int(args.global_seed),
        "neighbor_threshold_mode": "adaptive",
        "neighbor_base_radius": getattr(args, "neighbor_base_radius", None),
        "neighbor_p": getattr(args, "neighbor_p", None),
        "neighbor_mode": args._neighbor_mode,
        "neighbor_k": args._neighbor_k,
        "neighbor_threshold": args._neighbor_threshold,
        "neighbor_knn_stats": getattr(args, "_neighbor_knn_stats", None),
        "node_feature_file": relative_artifact_path(node_feat_path, args.metadata_to),
        "celltype_obs_col": args.celltype_obs_col,
        "subtype_obs_col": getattr(args, "subtype_obs_col", ""),
        "celltype_codes_file": relative_artifact_path(celltype_codes_path, args.metadata_to),
        "celltype_names_file": relative_artifact_path(celltype_names_path, args.metadata_to),
        "lr_vocab_file": relative_artifact_path(
            os.path.join(args.metadata_to, f"{args.data_name}_lr_vocab.csv"),
            args.metadata_to,
        ),
        "dist_weight_mode": getattr(args, "_dist_weight_mode", None),
        "dist_sigma": getattr(args, "_dist_sigma", None),
        "dist_threshold": getattr(args, "_dist_threshold", None),
        "dist_epsilon": getattr(args, "_dist_epsilon", None),
        "esa_gene_count": int(len(gene_ids)),
        "juxtacrine_distance": float(getattr(args, "_juxtacrine_distance", -1.0)),
        "block_juxtacrine": int(getattr(args, "block_juxtacrine", 0)),
        "allow_self_loop": bool(getattr(args, "allow_self_loop", False)),
    }

    mgcl_aux = getattr(args, "_mgcl_aux", None)
    if isinstance(mgcl_aux, dict):
        for key, value in mgcl_aux.items():
            if key.endswith("_file"):
                pre_meta[key] = relative_artifact_path(value, args.metadata_to)
            else:
                pre_meta[key] = value

    config_path = os.path.join(args.metadata_to, f"{args.data_name}_preprocess_config.json")
    with open(config_path, "w") as f:
        json.dump(pre_meta, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] preprocess config saved: {config_path}")

    print("[DONE] All preprocessing finished.")


if __name__ == "__main__":
    main()
