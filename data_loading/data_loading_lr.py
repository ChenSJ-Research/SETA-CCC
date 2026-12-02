import os
import json
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return obj


def _project_root_from_dirs(dataset_dir: str, meta_dir: str) -> str:
    for d in (dataset_dir, meta_dir):
        parent = os.path.dirname(os.path.abspath(d))
        if os.path.basename(parent) in {"input_graph", "metadata"}:
            return os.path.dirname(parent)
    return os.getcwd()


def _resolve_required_path(project_root: str, meta_dir: str, key: str, maybe_path: Optional[str]) -> str:
    if maybe_path is None or str(maybe_path).strip() == "":
        raise KeyError(f"preprocess_config.json missing required key: {key}")
    p = str(maybe_path)
    if os.path.isabs(p):
        candidates = [p]
    else:
        candidates = [
            os.path.abspath(p),
            os.path.join(project_root, p),
            os.path.join(meta_dir, p),
        ]
    for q in candidates:
        if os.path.exists(q):
            return q
    raise FileNotFoundError(f"File for '{key}' not found. Tried: {candidates}")


def _load_node_features(
    project_root: str,
    meta_dir: str,
    N: int,
    pre_meta: dict,
):
    node_feat_path = _resolve_required_path(
        project_root,
        meta_dir,
        "node_feature_file",
        pre_meta.get("node_feature_file", None),
    )
    x_np = np.load(node_feat_path, allow_pickle=False)
    if x_np.ndim != 2 or x_np.shape[0] != N:
        raise ValueError(f"[load_singlecell_esa] x shape mismatch: {x_np.shape}, expected (N,F) with N={N}")
    x = torch.as_tensor(x_np, dtype=torch.float32)
    print(f"[NODE] loaded node features: {node_feat_path}, shape={tuple(x_np.shape)}")
    return x


def _load_token_graph(
        project_root: str,
        meta_dir: str,
        pre_meta: dict,
):
    """
    Load the preprocess token graph where each edge = cell-LR-cell token.
    Raw LR IDs are kept unchanged; the training script performs the model-side shift.
    """
    npz_path = _resolve_required_path(
        project_root,
        meta_dir,
        "token_graph_npz",
        pre_meta.get("token_graph_npz", None),
    )

    z = np.load(npz_path, allow_pickle=False)

    def _need(key):
        if key not in z:
            raise KeyError(f"[token_graph] missing key '{key}' in {npz_path}")
        return z[key]

    src = _need("src").astype(np.int64)
    dst = _need("dst").astype(np.int64)
    lr_ids = _need("lr_ids").astype(np.int64)
    lr_score_input = _need("lr_score_input").astype(np.float32)
    distw = _need("dist_weight_ij").astype(np.float32)
    dist_raw = z["dist_raw_ij"].astype(np.float32) if "dist_raw_ij" in z else None
    num_nodes = int(_need("num_nodes"))
    lr_vocab_size = int(_need("lr_vocab_size"))

    E = int(src.shape[0])
    if dst.shape[0] != E or lr_ids.shape[0] != E or lr_score_input.shape[0] != E or distw.shape[0] != E:
        raise ValueError(
            f"[token_graph] length mismatch: "
            f"src={src.shape}, dst={dst.shape}, lr_ids={lr_ids.shape}, "
            f"lr_score_input={lr_score_input.shape}, distw={distw.shape}"
        )

    print(f"[TOKEN] Raw IDs loaded: min={lr_ids.min()}, max={lr_ids.max()} (No shift applied)")

    out = {
        "npz_path": npz_path,
        "src": src,
        "dst": dst,
        "lr_ids": lr_ids,
        "lr_score_input": lr_score_input,
        "dist_weight_ij": distw,
        "dist_raw_ij": dist_raw,
        "num_nodes": num_nodes,
        "lr_vocab_size": lr_vocab_size,
        "E": E,
    }
    print(f"[TOKEN] loaded token graph: {npz_path} | E_token={E} | V={lr_vocab_size}")
    return out


def load_singlecell_esa(
    dataset_dir: str,
    *,
    target_name: Optional[str] = None,
    **kwargs,
):
    """
    Load the standard preprocess token graph for SETA-CCC training.
    """
    ig_dir = os.path.abspath(dataset_dir)
    data_name = os.path.basename(os.path.normpath(ig_dir))

    parts = ig_dir.split(os.sep)
    if "input_graph" in parts:
        idx = parts.index("input_graph")
        base = os.sep.join(parts[:idx]) or os.sep
        meta_dir = os.path.join(base, "metadata", data_name)
    else:
        meta_dir = os.path.join(os.path.dirname(os.path.dirname(ig_dir)), "metadata", data_name)

    project_root = _project_root_from_dirs(ig_dir, meta_dir)
    pre_cfg_path = os.path.join(meta_dir, f"{data_name}_preprocess_config.json")
    if not os.path.exists(pre_cfg_path):
        raise FileNotFoundError(f"preprocess_config.json not found: {pre_cfg_path}")
    pre_meta = _load_json(pre_cfg_path)

    tok = _load_token_graph(project_root, meta_dir, pre_meta)
    N = int(tok["num_nodes"])
    x = _load_node_features(project_root, meta_dir, N, pre_meta)

    y = torch.zeros((N, 1), dtype=torch.float32)
    edge_index = torch.as_tensor(
        np.stack([tok["src"], tok["dst"]], axis=0),
        dtype=torch.long
    )
    data = Data(x=x, edge_index=edge_index, edge_attr=None, y=y, num_nodes=N)
    data.node_ids = torch.arange(N, dtype=torch.long)

    data.lr_ids = torch.as_tensor(tok["lr_ids"], dtype=torch.long)
    data.lr_scores = torch.as_tensor(tok["lr_score_input"], dtype=torch.float32)
    data.lr_score_input = data.lr_scores
    data.lr_mask = torch.ones((edge_index.size(1),), dtype=torch.bool)
    data.n_active = torch.ones((edge_index.size(1),), dtype=torch.int64)

    data.dist_weight_ij = torch.as_tensor(tok["dist_weight_ij"], dtype=torch.float32)
    if tok["dist_raw_ij"] is not None:
        data.dist_raw_ij = torch.as_tensor(tok["dist_raw_ij"], dtype=torch.float32)

    data.num_lr_vocab = int(tok["lr_vocab_size"])
    data.max_edge = int(edge_index.size(1))
    data.max_node = int(N)
    data.max_edge_global = data.max_edge
    data.max_node_global = data.max_node

    train = [data]
    val = None
    test = None
    num_classes = int(y.shape[-1])
    task_type = "self_supervised"
    scaler = None
    return train, val, test, num_classes, task_type, scaler


def get_dataset_train_val_test(root: str, batch_size: int = 1, **kwargs):
    train, val, test, num_classes, task_type, scaler = load_singlecell_esa(root, **kwargs)
    return train, val, test
