# modeling/output_csv.py
import os
import json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from modeling.mgcl_data_aux import resolve_meta_file
from modeling.score_protocol import compute_scores

def save_result_csv(
    score_raw,
    confidence,
    mgcl_logit,
    graph: Data,
    src_sub,
    dst_sub,
    out_dir: str,
    config_json_path: str,
):
    """Write complete-candidate CE scores to result.csv.

    All existing result columns are retained for downstream table compatibility.
    The confidence column is the centered DGI/MGCL CE score.
    """
    E = int(graph.edge_index.size(1))
    if torch.is_tensor(score_raw):
        score_raw = score_raw.detach().cpu().numpy()

    _ = confidence
    if torch.is_tensor(mgcl_logit):
        mgcl_logit = mgcl_logit.detach().cpu().numpy()
    scores = compute_scores(score_raw, mgcl_logit, n_events=E)

    edgelrid = getattr(graph, "edgelrid", None)
    if isinstance(edgelrid, torch.Tensor):
        edgelrid = edgelrid.detach().cpu().numpy()
    edgelrid = np.asarray(edgelrid).reshape(-1) if edgelrid is not None else np.arange(E, dtype=int)
    if edgelrid.shape[0] != E:
        raise ValueError(f"edgelrid length mismatch: {edgelrid.shape[0]} != E={E}")
    edgelrid = edgelrid.astype(int)

    lr_ids = getattr(graph, "lr_ids_raw", None)
    if lr_ids is None:
        lr_ids = getattr(graph, "lr_ids", None)
    if isinstance(lr_ids, torch.Tensor):
        lr_ids = lr_ids.detach().cpu().numpy()
    lr_ids = np.asarray(lr_ids).reshape(-1)
    if lr_ids.shape[0] != E:
        raise ValueError(f"lr_ids length mismatch: {lr_ids.shape[0]} != E={E}")
    lrid0 = lr_ids.astype(int)

    src_sub = np.asarray(src_sub, dtype=int).reshape(-1)
    dst_sub = np.asarray(dst_sub, dtype=int).reshape(-1)
    if src_sub.shape[0] != E or dst_sub.shape[0] != E:
        raise ValueError(f"src/dst length mismatch: src={src_sub.shape[0]}, dst={dst_sub.shape[0]}, E={E}")

    if not os.path.exists(config_json_path):
        raise FileNotFoundError(f"config_json_path not found: {config_json_path}")
    with open(config_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    def _resolve(p):
        return resolve_meta_file(config_json_path, p)

    def _required_file(key: str) -> str:
        path = _resolve(meta.get(key, None))
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"preprocess config file not found for '{key}'")
        return path

    ct_codes = np.load(_required_file("celltype_codes_file"), allow_pickle=False)
    with open(_required_file("celltype_names_file"), "r", encoding="utf-8") as f:
        ct_names = json.load(f)

    def _cell_type(i: int) -> str:
        if i < 0 or i >= int(ct_codes.shape[0]):
            raise IndexError(f"cell index out of range for celltype_codes: {i}")
        cid = int(ct_codes[i])
        if cid < 0 or cid >= len(ct_names):
            raise IndexError(f"celltype code out of range: {cid}")
        return str(ct_names[cid])

    src_cell_type = [_cell_type(int(i)) for i in src_sub]
    dst_cell_type = [_cell_type(int(i)) for i in dst_sub]

    lr_vocab_file = _required_file("lr_vocab_file")
    lr_map = {}
    dfv = pd.read_csv(lr_vocab_file)
    cols = {c.lower(): c for c in dfv.columns}
    c_lrid = cols.get("lrid", None)
    c_lig = cols.get("ligand", None)
    c_rec = cols.get("receptor", None)
    if not (c_lrid and c_lig and c_rec):
        raise ValueError(f"lr_vocab_file must contain lrid, ligand, receptor columns: {lr_vocab_file}")
    for _, r in dfv.iterrows():
        lr_map[int(r[c_lrid])] = (str(r[c_lig]), str(r[c_rec]))

    ligands, receptors = [], []
    for lid in lrid0:
        if int(lid) not in lr_map:
            raise KeyError(f"lrid {int(lid)} not found in lr_vocab_file")
        lig, rec = lr_map[int(lid)]
        ligands.append(lig)
        receptors.append(rec)

    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "result.csv")
    if os.path.exists(out_csv):
        raise FileExistsError(f"Refusing to overwrite existing result: {out_csv}")

    frame = pd.DataFrame({
        "edgelrid": edgelrid, "src": src_sub, "dst": dst_sub,
        "src_cell_type": src_cell_type, "dst_cell_type": dst_cell_type,
        "lrid": lrid0, "ligand": ligands, "receptor": receptors,
        **{key: scores[key] for key in ("dgi_logit", "mgcl_logit", "p_dgi",
             "p_mgcl_legacy", "p_mgcl_v2", "confidence_legacy", "confidence_v2")},
        "confidence": scores["confidence_v2"],
        "dgi_enabled": True, "mgcl_enabled": True,
    })
    frame.to_csv(out_csv, index=False, mode="x", float_format="%.17g")
    print(f"[saved] {out_csv}")
    return out_csv
