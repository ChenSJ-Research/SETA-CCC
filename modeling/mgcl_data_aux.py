# modeling/mgcl_data_aux.py
import os
import json
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

def resolve_meta_file(config_json_path: str, p: Optional[str]) -> Optional[str]:
    if (p is None) or (not isinstance(p, str)) or (p.strip() == ""):
        return None
    if os.path.isabs(p):
        return p if os.path.exists(p) else None

    base = os.path.dirname(os.path.abspath(config_json_path))
    project_root = base
    if os.path.basename(os.path.dirname(base)) == "metadata":
        project_root = os.path.dirname(os.path.dirname(base))

    for cand in (os.path.abspath(p), os.path.join(project_root, p), os.path.join(base, p)):
        if os.path.exists(cand):
            return cand
    return None


def attach_mgcl_aux_to_graph(
        g: Data,
        meta: dict,
        config_json_path: str,
        dataset_root: Optional[str] = None,
        require_coords: bool = False,
        require_lrscore: bool = False,
) -> None:
    def _meta_get_path(key: str) -> Optional[str]:
        if not isinstance(meta, dict):
            return None
        p = meta.get(key, None)
        if not p:
            return None
        return resolve_meta_file(config_json_path, p)

    def _required_meta_file(key: str) -> str:
        path = _meta_get_path(key)
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"[MGCL][aux] required preprocess file missing: {key}")
        return path

    def _optional_meta_file(key: str) -> Optional[str]:
        path = _meta_get_path(key)
        if path and os.path.isfile(path):
            return path
        return None

    # Robust node count inference
    n_nodes = 0
    try:
        nn = getattr(g, "num_nodes", None)
        if nn is not None:
            n_nodes = max(n_nodes, int(nn))
    except Exception:
        pass
    try:
        x = getattr(g, "x", None)
        if torch.is_tensor(x) and x.dim() >= 1:
            n_nodes = max(n_nodes, int(x.size(0)))
    except Exception:
        pass
    try:
        ei = getattr(g, "edge_index", None)
        if torch.is_tensor(ei) and ei.numel() > 0:
            n_nodes = max(n_nodes, int(ei.max().item()) + 1)
    except Exception:
        pass
    try:
        ngi = getattr(g, "node_global_idx", None)
        if torch.is_tensor(ngi) and ngi.numel() > 0:
            n_nodes = max(n_nodes, int(ngi.max().item()) + 1)
    except Exception:
        pass
    if n_nodes <= 0:
        raise ValueError("[MGCL][aux] cannot infer n_nodes (missing num_nodes/x/edge_index).")
    e_edges = int(g.edge_index.size(1)) if hasattr(g, "edge_index") and isinstance(g.edge_index, torch.Tensor) else 0

    # coords
    if (not hasattr(g, "pos")) or (getattr(g, "pos") is None):
        coords_path = _required_meta_file("coords_file") if require_coords else _optional_meta_file("coords_file")
        if coords_path:
            coords = np.load(coords_path, allow_pickle=False)
            if coords.ndim != 2 or coords.shape[0] != n_nodes or coords.shape[1] not in (2, 3):
                raise ValueError(f"[MGCL][coords] invalid coords shape: {tuple(coords.shape)} from {coords_path}")
            g.pos = torch.as_tensor(coords, dtype=torch.float32)

    if require_coords:
        have_pos = hasattr(g, "pos") and (g.pos is not None)
        if not have_pos:
            raise ValueError(
                "[MGCL][coords] required but not available. "
                "Provide coordinates via preprocess config key 'coords_file' (or meta['paths']['coords_file'])."
            )

    expr_f = _meta_get_path("mgcl_expr_qnorm_lrgenes_file")
    ligmap_f = _meta_get_path("mgcl_lrid2lig_localcol_file")
    recmap_f = _meta_get_path("mgcl_lrid2rec_localcol_file")
    active_lrgenes_f = _meta_get_path("mgcl_active_lrgenes_file")
    active_mask_f = _optional_meta_file("mgcl_active_edge_mask_file")
    dist_cfg_f = _optional_meta_file("mgcl_dist_cfg_file")

    if require_lrscore:
        expr_f = _required_meta_file("mgcl_expr_qnorm_lrgenes_file")
        ligmap_f = _required_meta_file("mgcl_lrid2lig_localcol_file")
        recmap_f = _required_meta_file("mgcl_lrid2rec_localcol_file")
        active_lrgenes_f = _required_meta_file("mgcl_active_lrgenes_file")

    # active edge mask optional
    if not hasattr(g, "mgcl_active_edge_mask") or getattr(g, "mgcl_active_edge_mask") is None:
        if active_mask_f and os.path.isfile(active_mask_f):
            m = np.load(active_mask_f, allow_pickle=False)
            if m.ndim == 1 and (not e_edges or m.shape[0] == e_edges):
                g.mgcl_active_edge_mask = torch.as_tensor(m.astype(np.bool_), dtype=torch.bool)
            else:
                raise ValueError(f"[MGCL][aux] invalid active_edge_mask shape: {tuple(m.shape)} from {active_mask_f}")
        elif e_edges:
            g.mgcl_active_edge_mask = torch.ones((e_edges,), dtype=torch.bool)

    ok_expr = expr_f and os.path.isfile(expr_f)
    ok_maps = ligmap_f and os.path.isfile(ligmap_f) and recmap_f and os.path.isfile(recmap_f)

    if require_lrscore:
        if not ok_expr:
            raise ValueError("[MGCL][lrscore] required but expr_qnorm_lrgenes file is missing.")
        if not ok_maps:
            raise ValueError("[MGCL][lrscore] required but lrid->(lig/rec) map files are missing.")

    if ok_expr and ok_maps:
        if not hasattr(g, "mgcl_expr_qnorm_lrgenes") or getattr(g, "mgcl_expr_qnorm_lrgenes") is None:
            expr = np.load(expr_f, allow_pickle=False)
            if expr.ndim != 2 or expr.shape[0] != n_nodes:
                raise ValueError(f"[MGCL][aux] invalid expr shape: {tuple(expr.shape)} from {expr_f}")
            g.mgcl_expr_qnorm_lrgenes = torch.as_tensor(expr, dtype=torch.float32)

        if not hasattr(g, "mgcl_lrid2lig_localcol") or getattr(g, "mgcl_lrid2lig_localcol") is None:
            ligmap = np.load(ligmap_f, allow_pickle=False)
            if ligmap.ndim != 1:
                raise ValueError(f"[MGCL][aux] invalid ligand map shape: {tuple(ligmap.shape)} from {ligmap_f}")
            g.mgcl_lrid2lig_localcol = torch.as_tensor(ligmap.astype(np.int64), dtype=torch.long)

        if not hasattr(g, "mgcl_lrid2rec_localcol") or getattr(g, "mgcl_lrid2rec_localcol") is None:
            recmap = np.load(recmap_f, allow_pickle=False)
            if recmap.ndim != 1:
                raise ValueError(f"[MGCL][aux] invalid receptor map shape: {tuple(recmap.shape)} from {recmap_f}")
            g.mgcl_lrid2rec_localcol = torch.as_tensor(recmap.astype(np.int64), dtype=torch.long)

        if (not hasattr(g, "mgcl_active_lrgenes")) or (getattr(g, "mgcl_active_lrgenes") is None):
            if active_lrgenes_f and os.path.isfile(active_lrgenes_f):
                act = np.load(active_lrgenes_f, allow_pickle=False)
                if act.ndim != 2 or act.shape[0] != n_nodes:
                    raise ValueError(f"[MGCL][aux] invalid active_lrgenes shape: {tuple(act.shape)} from {active_lrgenes_f}")
                g.mgcl_active_lrgenes = torch.as_tensor(act.astype(np.bool_), dtype=torch.bool)
    else:
        if not ok_expr:
            print("[MGCL][aux] mgcl_expr_qnorm_lrgenes missing -> lr_score_input recompute disabled.")
        elif not ok_maps:
            print("[MGCL][aux] lrid2lig/rec localcol map missing -> lr_score_input recompute disabled.")

    # ---- distance weight config ----
    dist_mode = meta.get("dist_weight_mode", None) or "gaussian"
    dist_sigma = meta.get("dist_sigma", None)
    dist_threshold = meta.get("dist_threshold", None)
    dist_eps = meta.get("dist_epsilon", None)

    if dist_cfg_f and os.path.isfile(dist_cfg_f):
        with open(dist_cfg_f, "r", encoding="utf-8") as f:
            dist_cfg = json.load(f)
        dist_mode = dist_cfg.get("dist_weight_mode", dist_mode)
        if dist_sigma is None:
            dist_sigma = dist_cfg.get("dist_sigma", None)
        if dist_threshold is None:
            dist_threshold = dist_cfg.get("dist_threshold", None)
        if dist_eps is None:
            dist_eps = dist_cfg.get("gaussian_epsilon", None)

    g.mgcl_dist_weight_mode = str(dist_mode)
    if dist_sigma is not None:
        g.mgcl_dist_sigma = float(dist_sigma)
    if dist_threshold is not None:
        g.mgcl_dist_threshold = float(dist_threshold)
    if dist_eps is not None:
        g.mgcl_dist_epsilon = float(dist_eps)
    # Preprocessing metadata may request clipping. Random fallback can be outside the
    # radius; always preserve its actual distance when recomputing the kernel.
    g.mgcl_dist_clamp_to_threshold = False

    # active threshold
    g.mgcl_active_expr_thr = float(
        meta.get("mgcl_active_expr_thr", None)
        or 0.0
    )

    g.mgcl_aux_is_global = False
