# -*- coding: utf-8 -*-
"""Token-balanced spatial subgraphs (esa.subgraphs_spa).

This module builds CellNEST-style subgraphs for ESA training, but with a
*token-balanced* constraint to avoid outlier receiver cells (dst) creating
very large subgraphs.

Assumptions
-----------
- The *training graph* is already exploded: each edge corresponds to one
  (src_cell, dst_cell, LR) token. I.e., "edge_count == token_count".
- Per-edge distance features exist (preferred):
    - dist_raw_ij    : Euclidean distance (float)
    - dist_weight_ij : distance weight (float), larger = closer

Outputs
-------
Each subgraph `Data` includes:
- x, pos, edge_index
- per-edge attributes (lr_ids, lr_scores, dist_weight_ij, ... if present)
- `node_global_idx`: local->global node mapping
- `edge_global_idx`: local->global edge mapping (w.r.t. the exploded graph)

Compatibility
-------------
The public entry point `build_style_subgraphs(...)` accepts extra kwargs
and ignores unknown ones, so existing train scripts that pass legacy
arguments (dist_R, verbose, ...) will not crash.
"""

from __future__ import annotations

import os
import json
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch_geometric.data import Data


# -----------------------------
# Metadata / coords utilities
# -----------------------------

def _guess_metadata_dirs(dataset_dir: str) -> Sequence[str]:
    base = os.path.abspath(dataset_dir)
    cand_dirs = []

    cand_dirs.append(base.replace(f"{os.sep}input_graph{os.sep}", f"{os.sep}metadata{os.sep}"))
    cand_dirs.append(os.path.join(os.path.dirname(os.path.dirname(base)), "metadata", os.path.basename(base)))
    cand_dirs.append(os.path.join(os.path.dirname(base), "metadata"))
    cand_dirs.append(os.path.join(base, "metadata"))

    seen = set()
    out = []
    for d in cand_dirs:
        if d in seen:
            continue
        seen.add(d)
        if os.path.isdir(d):
            out.append(d)
    return out


def _find_preprocess_config(dataset_dir: str) -> Optional[str]:
    base = os.path.abspath(dataset_dir)
    data_name = os.path.basename(base)
    cand_dirs = _guess_metadata_dirs(dataset_dir)
    names = [
        f"{data_name}_preprocess_config.json",
        "preprocess_config.json",
    ]
    for d in cand_dirs:
        for nm in names:
            p = os.path.join(d, nm)
            if os.path.isfile(p):
                return p
    return None


def _load_spatial_coords_from_h5ad(tf_tg_expr_file: str, expected_n: int) -> np.ndarray:
    import scanpy as sc

    adata = sc.read_h5ad(tf_tg_expr_file)
    if "spatial" not in adata.obsm:
        raise RuntimeError(f"h5ad {tf_tg_expr_file} missing obsm['spatial']")
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    if coords.shape[0] != expected_n:
        raise RuntimeError(
            f"coords n={coords.shape[0]} != expected_n={expected_n}; "
            "this implementation assumes node order is consistent."
        )
    return coords


def load_spatial_coords_for_dataset(dataset_dir: str, expected_n: int) -> np.ndarray:
    cfg_path = _find_preprocess_config(dataset_dir)
    if cfg_path is None:
        raise FileNotFoundError(
            f"Cannot find *_preprocess_config.json under metadata for dataset_dir={dataset_dir}"
        )

    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    tf_tg_expr_file = cfg.get("tf_tg_expr_file", None)
    if tf_tg_expr_file is None:
        raise KeyError(f"{cfg_path} has no tf_tg_expr_file")

    if os.path.isabs(tf_tg_expr_file) and os.path.isfile(tf_tg_expr_file):
        path = tf_tg_expr_file
    else:
        cand1 = os.path.abspath(tf_tg_expr_file)
        cand2 = os.path.join(os.path.dirname(cfg_path), os.path.basename(tf_tg_expr_file))
        cand3 = os.path.join(os.path.dirname(cfg_path), tf_tg_expr_file)
        path = None
        for cand in (cand1, cand2, cand3):
            if os.path.isfile(cand):
                path = cand
                break
        if path is None:
            raise FileNotFoundError(
                "tf_tg_expr_file does not exist:\n"
                f"  raw: {tf_tg_expr_file}\n"
                f"  tried: {cand1}\n         {cand2}\n         {cand3}"
            )

    return _load_spatial_coords_from_h5ad(path, expected_n=expected_n)


# -----------------------------
# Core subgraph builder
# -----------------------------

def _as_numpy_1d(x) -> Optional[np.ndarray]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _subset_edge_attr(arr, idx: np.ndarray) -> Optional[torch.Tensor]:
    if arr is None:
        return None
    if isinstance(arr, torch.Tensor):
        return arr[idx]
    arr_np = np.asarray(arr)
    return torch.as_tensor(arr_np[idx])


def _inherit_mgcl_aux_local(g_full: Data, g_sub: Data, nodes_global: np.ndarray) -> None:
    """Attach MGCL auxiliary tensors to subgraphs (Scheme A: local slicing).

    IMPORTANT:
    - Per-node matrices MUST be sliced to subgraph node-set, so that after
      PyG batching, their first dimension matches batch.num_nodes (same as x/pos).
    - Small per-LR tables can be shared by reference.

    Required fields for MGCL negative sampling / recompute:
      - mgcl_expr_qnorm_lrgenes: [N_sub, G] float16/float32
      - mgcl_lrid2lig_localcol, mgcl_lrid2rec_localcol: [V] int64
      - mgcl_active_lrgenes (optional): [N_sub, G] bool
    """
    # Mark the auxiliary tensors as local; mgcl_lightning validates this flag.
    g_sub.mgcl_aux_is_global = False

    # nodes_global: numpy[int64] of length N_sub
    nodes_t = torch.as_tensor(nodes_global, dtype=torch.long)

    # slice per-node tensors
    for name in ("mgcl_expr_qnorm_lrgenes", "mgcl_active_lrgenes"):
        t = getattr(g_full, name, None)
        if isinstance(t, torch.Tensor):
            idx = nodes_t.to(device=t.device)
            setattr(g_sub, name, t.index_select(0, idx).contiguous())

    # share small per-LR tables by reference (no slicing needed)
    for name in ("mgcl_lrid2lig_localcol", "mgcl_lrid2rec_localcol"):
        t = getattr(g_full, name, None)
        if isinstance(t, torch.Tensor):
            setattr(g_sub, name, t)

    # dist-weight config (scalar-ish). Keep names aligned with mgcl_lightning.
    for name in (
        "mgcl_dist_weight_mode",
        "mgcl_dist_sigma",
        "mgcl_dist_epsilon",
        "mgcl_dist_threshold",
        "mgcl_dist_clamp_to_threshold",
    ):
        if hasattr(g_full, name):
            v = getattr(g_full, name)
            # avoid 0-dim tensor being collated into weird shapes later
            if torch.is_tensor(v) and v.numel() == 1:
                v = v.reshape(-1)[0].item()
            if isinstance(v, np.generic):
                v = v.item()
            setattr(g_sub, name, v)


def _build_one_subgraph_from_edge_ids(
    g: Data,
    coords: np.ndarray,
    edge_ids: np.ndarray,
    orig_graph_idx: int,
    subgraph_idx: int,
) -> Data:
    """Construct a Data subgraph from a list of global edge indices."""

    ei = g.edge_index
    if not isinstance(ei, torch.Tensor):
        ei = torch.as_tensor(ei, dtype=torch.long)

    src_all = ei[0].detach().cpu().numpy()
    dst_all = ei[1].detach().cpu().numpy()

    src = src_all[edge_ids]
    dst = dst_all[edge_ids]

    nodes = np.unique(np.concatenate([src, dst], axis=0))
    nodes = nodes.astype(np.int64)

    num_nodes_global = int(g.num_nodes)
    map_arr = np.full((num_nodes_global,), -1, dtype=np.int64)
    map_arr[nodes] = np.arange(nodes.size, dtype=np.int64)

    src_sub = map_arr[src]
    dst_sub = map_arr[dst]

    edge_index_sub = torch.as_tensor(np.stack([src_sub, dst_sub], axis=0), dtype=torch.long)

    x_sub = g.x[nodes] if getattr(g, "x", None) is not None else None
    pos_sub = torch.as_tensor(coords[nodes], dtype=torch.float32)

    data_kwargs = {
        "x": x_sub,
        "pos": pos_sub,
        "edge_index": edge_index_sub,
        "node_global_idx": torch.as_tensor(nodes, dtype=torch.long),
        "edge_global_idx": torch.as_tensor(edge_ids, dtype=torch.long),
    }

    # common edge attributes
    for name in [
        "edge_attr",
        "lr_ids",
        "lr_scores",
        "lr_score_input",
        "lr_mask",
        "dist_raw_ij",
        "dist_weight_ij",
        "spatial_w",
        "edge_bins",
    ]:
        val = getattr(g, name, None)
        sub = _subset_edge_attr(val, edge_ids)
        if sub is not None:
            data_kwargs[name] = sub

    # backward compatible alias (some older code used spatial_w)
    if "dist_weight_ij" in data_kwargs and "spatial_w" not in data_kwargs:
        data_kwargs["spatial_w"] = data_kwargs["dist_weight_ij"]

    g_sub = Data(**data_kwargs)

    # attach MGCL aux tensors (Scheme A: slice to local nodes)
    _inherit_mgcl_aux_local(g_full=g, g_sub=g_sub, nodes_global=nodes)

    # extra coordinate aliases for downstream code
    g_sub.coords = g_sub.pos
    g_sub.spatial_pos = g_sub.pos

    # metadata
    if hasattr(g, "num_lr_vocab"):
        g_sub.num_lr_vocab = int(getattr(g, "num_lr_vocab"))
    g_sub.orig_graph_idx = int(orig_graph_idx)
    g_sub.subgraph_idx = int(subgraph_idx)
    g_sub.orig_num_nodes = int(num_nodes_global)

    # helpful for swap_dst_lr: list local dsts
    try:
        g_sub.dst_nodes_local = torch.unique(g_sub.edge_index[1])
    except Exception:
        pass

    return g_sub


def _dst_order_by_xy(coords: np.ndarray, active_dst: np.ndarray) -> List[int]:
    x = coords[:, 0]
    y = coords[:, 1]
    order_xy = np.lexsort((y, x))
    active = set(int(i) for i in active_dst.tolist())
    return [int(i) for i in order_xy if int(i) in active]


def _collect_dst_to_edges(
    edge_index: torch.Tensor,
    dist_raw_ij: Optional[np.ndarray] = None,
    dist_threshold: Optional[float] = None,
) -> Dict[int, List[int]]:
    """Return dst -> list(edge_idx). Optionally filter by dist_raw_ij <= dist_threshold."""

    dst = edge_index[1].detach().cpu().numpy()
    M = int(edge_index.size(1))

    keep = None
    if dist_threshold is not None and dist_raw_ij is not None:
        keep = dist_raw_ij <= float(dist_threshold)
        if keep.shape[0] != M:
            raise RuntimeError("dist_raw_ij length != num_edges")

    dst_to_edges: Dict[int, List[int]] = defaultdict(list)
    if keep is None:
        for e in range(M):
            dst_to_edges[int(dst[e])].append(e)
    else:
        for e in range(M):
            if keep[e]:
                dst_to_edges[int(dst[e])].append(e)

    return dst_to_edges


def _split_and_sort_dst_edges(
    dst_to_edges: Dict[int, List[int]],
    dist_weight_ij: Optional[np.ndarray],
    per_dst_cap: int,
) -> Dict[int, Deque[np.ndarray]]:
    """For each dst: sort edges by dist_weight_ij desc, then split into chunks <= per_dst_cap."""

    out: Dict[int, Deque[np.ndarray]] = {}
    for dst, edges in dst_to_edges.items():
        if not edges:
            continue

        e_arr = np.asarray(edges, dtype=np.int64)
        if dist_weight_ij is not None:
            w = dist_weight_ij[e_arr]
            # descending: larger weight first
            order = np.argsort(-w, kind="mergesort")
            e_arr = e_arr[order]

        chunks: List[np.ndarray] = []
        if per_dst_cap <= 0:
            per_dst_cap = int(e_arr.size)

        for s in range(0, e_arr.size, per_dst_cap):
            chunks.append(e_arr[s : s + per_dst_cap])

        out[dst] = deque(chunks)

    return out


def _pack_chunks_round_robin(
    dst_order: List[int],
    dst_chunks: Dict[int, Deque[np.ndarray]],
    target_tokens: int,
    window_size: int = 64,
    min_fill_ratio: float = 0.6,
) -> List[np.ndarray]:
    """Pack dst chunks into bins of size ~ target_tokens.

    Strategy
    --------
    - Iterate dst in XY order to keep locality.
    - Each bin starts from a sliding window of dsts (size window_size) for locality.
    - Pass-1: take at most one chunk per dst (prevents dst monopoly).
    - Pass-2: allow additional chunks per dst within the same window.
    - Pass-3: if the bin is still underfilled, expand to *global* dst_order
      (wrap-around) to avoid very small subgraphs in low-density regions.
    """

    def any_left() -> bool:
        for dq in dst_chunks.values():
            if dq:
                return True
        return False

    def next_ptr(start: int) -> int:
        n = len(dst_order)
        p = start
        while p < n:
            d = dst_order[p]
            dq = dst_chunks.get(d, None)
            if dq is not None and len(dq) > 0:
                return p
            p += 1
        return n

    if target_tokens <= 0:
        raise ValueError("target_tokens must be > 0")
    if not dst_order:
        return []
    if window_size <= 0:
        window_size = min(64, max(1, len(dst_order)))

    bins: List[np.ndarray] = []
    ptr = 0
    desired_min = max(1, int(round(float(target_tokens) * float(min_fill_ratio))))

    while any_left():
        ptr = next_ptr(ptr)
        if ptr >= len(dst_order):
            # wrap once
            ptr = next_ptr(0)
            if ptr >= len(dst_order):
                break

        win = dst_order[ptr : ptr + window_size]
        if not win:
            win = dst_order

        edges_in_bin: List[np.ndarray] = []
        tok = 0

        # pass-1: at most one chunk per dst (local window)
        for dst in win:
            dq = dst_chunks.get(dst, None)
            if dq is None or len(dq) == 0:
                continue
            chunk = dq[0]
            c = int(chunk.size)
            if tok > 0 and tok + c > target_tokens:
                continue
            dq.popleft()
            edges_in_bin.append(chunk)
            tok += c
            if tok >= target_tokens:
                break

        # pass-2: allow multi-chunk (local window) if underfilled
        if tok < desired_min:
            for dst in win:
                dq = dst_chunks.get(dst, None)
                if dq is None or len(dq) == 0:
                    continue
                while len(dq) > 0:
                    chunk = dq[0]
                    c = int(chunk.size)
                    if tok > 0 and tok + c > target_tokens:
                        break
                    dq.popleft()
                    edges_in_bin.append(chunk)
                    tok += c
                    if tok >= target_tokens:
                        break
                if tok >= target_tokens:
                    break

        # pass-3: still underfilled -> expand globally (wrap-around)
        if tok < desired_min:
            global_order = dst_order[ptr:] + dst_order[:ptr]
            for dst in global_order:
                dq = dst_chunks.get(dst, None)
                if dq is None or len(dq) == 0:
                    continue
                while len(dq) > 0:
                    chunk = dq[0]
                    c = int(chunk.size)
                    if tok > 0 and tok + c > target_tokens:
                        break
                    dq.popleft()
                    edges_in_bin.append(chunk)
                    tok += c
                    if tok >= target_tokens:
                        break
                if tok >= target_tokens:
                    break

        # fallback: if still empty, force-take the next available chunk
        if not edges_in_bin:
            forced = False
            for dst in dst_order:
                dq = dst_chunks.get(dst, None)
                if dq is None or len(dq) == 0:
                    continue
                chunk = dq.popleft()
                edges_in_bin.append(chunk)
                forced = True
                break
            if not forced:
                break

        bins.append(np.concatenate(edges_in_bin, axis=0))

        # move ptr forward to progress spatially
        ptr = min(ptr + max(1, window_size // 2), len(dst_order))

    return bins


def build_style_subgraphs(
    full_graphs: Sequence[Data],
    dataset_dir: str,
    total_subgraphs: int,
    two_hops: bool = False,
    **kwargs,
) -> List[Data]:
    """Build token-balanced spatial subgraphs."""

    if not full_graphs:
        return []

    verbose = bool(kwargs.get("verbose", True))

    all_subgraphs: List[Data] = []

    for g_idx, g0 in enumerate(full_graphs):
        g = g0

        # coords: prefer g.pos (already loaded by train script)
        if getattr(g, "pos", None) is not None:
            if isinstance(g.pos, torch.Tensor):
                coords = g.pos.detach().cpu().numpy()
            else:
                coords = np.asarray(g.pos)
            coords = coords.astype(np.float32, copy=False)
        else:
            coords = load_spatial_coords_for_dataset(dataset_dir, expected_n=int(g.num_nodes))

        if coords.shape[0] != int(g.num_nodes):
            raise RuntimeError("coords.shape[0] != g.num_nodes")

        # Optional explode. We intentionally do NOT support explode inside subgraphing.
        if bool(kwargs.get("explode_first", False)):
            raise RuntimeError(
                "explode_first=True is not supported. Please explode LR bundles into per-LR edges before subgraphing."
            )

        if total_subgraphs <= 0 and kwargs.get("target_tokens", None) is None:
            # no split
            if getattr(g, "pos", None) is None:
                g.pos = torch.as_tensor(coords, dtype=torch.float32)
            all_subgraphs.append(g)
            continue

        edge_index = g.edge_index
        if not isinstance(edge_index, torch.Tensor):
            edge_index = torch.as_tensor(edge_index, dtype=torch.long)

        M = int(edge_index.size(1))
        if M == 0:
            continue

        dist_raw = _as_numpy_1d(getattr(g, "dist_raw_ij", None))
        dist_weight = _as_numpy_1d(getattr(g, "dist_weight_ij", None))

        dist_threshold = kwargs.get("dist_threshold", None)
        if dist_threshold is not None:
            dist_threshold = float(dist_threshold)

        # Derive target_tokens
        target_tokens = kwargs.get("target_tokens", None)
        if target_tokens is None or int(target_tokens) <= 0:
            if total_subgraphs <= 0:
                target_tokens = int(M)
            else:
                target_tokens = int(np.ceil(M / float(total_subgraphs)))
        else:
            target_tokens = int(target_tokens)

        # per-dst cap (must be <= target_tokens)
        per_dst_cap = kwargs.get("per_dst_cap", None)
        if per_dst_cap is None or int(per_dst_cap) <= 0:
            per_dst_cap = max(256, target_tokens // 2)
        per_dst_cap = int(min(int(per_dst_cap), target_tokens))

        window_size = int(kwargs.get("window_size", 64) or 64)
        min_fill_ratio = float(kwargs.get("min_fill_ratio", 0.6))

        # 1) dst -> edges
        dst_to_edges = _collect_dst_to_edges(edge_index, dist_raw_ij=dist_raw, dist_threshold=dist_threshold)
        if not dst_to_edges:
            continue

        active_dst = np.asarray(list(dst_to_edges.keys()), dtype=np.int64)
        dst_order = _dst_order_by_xy(coords, active_dst)

        # 2) sort + split heavy dst into chunks
        dst_chunks = _split_and_sort_dst_edges(dst_to_edges, dist_weight_ij=dist_weight, per_dst_cap=per_dst_cap)

        # 3) pack chunks into token-balanced bins
        bins = _pack_chunks_round_robin(
            dst_order=dst_order,
            dst_chunks=dst_chunks,
            target_tokens=target_tokens,
            window_size=window_size,
            min_fill_ratio=min_fill_ratio,
        )

        # 4) build Data subgraphs
        subgraphs_g: List[Data] = []
        for sid, edge_ids in enumerate(bins):
            g_sub = _build_one_subgraph_from_edge_ids(
                g=g,
                coords=coords,
                edge_ids=edge_ids,
                orig_graph_idx=g_idx,
                subgraph_idx=sid,
            )
            subgraphs_g.append(g_sub)

        if verbose:
            loads = np.array([int(sg.edge_index.size(1)) for sg in subgraphs_g], dtype=np.int64)
            msg = (
                f"[subgraph][g{g_idx}] built {len(subgraphs_g)} | "
                f"target_tokens={target_tokens} per_dst_cap={per_dst_cap} window={window_size} | "
                f"token_load min/med/max = {loads.min()}/{int(np.median(loads))}/{loads.max()}"
            )
            print(msg)

        all_subgraphs.extend(subgraphs_g)

    return all_subgraphs
