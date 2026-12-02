"""Train and score SETA-CCC with ESA, DGI, MGCL and EMA."""

import os
import json
import argparse
from typing import Optional

import numpy as np
import torch
import pytorch_lightning as pl
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch_geometric.data import Data

from esa.models import Estimator
from data_loading.data_loading_lr import get_dataset_train_val_test

from modeling.run_logging import set_global_seed, RunLoggerCallback
from modeling.mgcl_data_aux import attach_mgcl_aux_to_graph
from modeling.mgcl_lightning import DGILightning, infer_edge_scores_and_confidence_subgraphs
from modeling.output_csv import save_result_csv
from utils.resource_usage import ResourceRecorder


def build_argparser():
    p = argparse.ArgumentParser()

    # data
    p.add_argument("--dataset-download-dir", type=str, required=True)
    p.add_argument("--config-json-path", type=str, required=True)
    p.add_argument("--out-path", type=str, required=True)

    # training
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimiser-weight-decay", type=float, default=1e-4)
    p.add_argument("--gradient-clip-val", type=float, default=0.5)
    p.add_argument("--accumulate-grad-batches", type=int, default=1)
    p.add_argument("--use-bfloat16", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--ema-decay", type=float, default=0.985)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--frozen-subgraphs", type=str, default="")
    p.add_argument("--save-final-checkpoint", default=True, action=argparse.BooleanOptionalAction)

    # encoder
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--lr-token-embed-dim", type=int, default=64)
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 256, 256, 256, 256, 256])
    p.add_argument("--num-heads", type=int, nargs="+", default=[4, 4, 4, 4, 4, 4])
    p.add_argument("--num-seeds", type=int, default=32)
    p.add_argument("--layer-types", type=str, nargs="+", default=["S", "M", "S", "M", "S", "P"])
    p.add_argument("--mlp-hidden-dim", type=int, default=128)
    p.add_argument("--mlp-num-layers", type=int, default=2)

    # MGCL is part of the final method.
    p.add_argument("--mgcl-temperature", type=float, default=0.2)
    p.add_argument("--mgcl-num-neg", type=int, default=3)
    p.add_argument("--mgcl-balance-lrid", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--mgcl-balance-alpha", type=float, default=0.5)
    p.add_argument("--mask-rate", type=float, default=0.2)

    # total loss
    p.add_argument("--mask-loss-weight", "--mask-loss-lambda", dest="mask_loss_weight", type=float, default=1.25)
    p.add_argument("--dgi-loss-weight", type=float, default=1.0,
                   help="Training-only multiplier for the DGI loss; CE score fusion is unchanged.")

    # distance weighting
    p.add_argument("--distweight-gamma", type=float, default=1.0)

    # chunking
    p.add_argument("--edge-chunk-size", type=int, default=2000)

    # spatial subgraphs
    p.add_argument("--num-subgraphs", type=int, default=2)

    return p


def _normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    # Components of the SETA-CCC model.
    args.dgi_corrupt = "node_feat_shuffle"
    args.xformers_or_torch_attn = "xformers"
    args.apply_attention_on = "edge"
    args.use_mlps = True
    args.mlp_type = "standard"
    args.norm_type = "LN"
    args.pre_or_post = "post"
    lt = list(getattr(args, "layer_types", []) or [])
    if len(lt) == 0:
        lt = ["S", "P"]
    mapped = []
    for t in lt:
        u = str(t).upper()
        if u in ("SAB", "S"):
            mapped.append("S")
        elif u in ("MAB", "M"):
            mapped.append("M")
        elif u in ("PMA", "P"):
            mapped.append("P")
        else:
            mapped.append(str(t))
    args.layer_types = mapped
    L = len(args.layer_types)

    hd = getattr(args, "hidden_dims", None)
    if hd is None:
        hd = [128] * L
    if isinstance(hd, int):
        hd_list = [int(hd)] * L
    else:
        hd_list = [int(x) for x in hd]
        if len(hd_list) == 1 and L > 1:
            hd_list = hd_list * L
    if len(hd_list) != L:
        raise ValueError(f"--hidden-dims length {len(hd_list)} must equal --layer-types length {L}")
    args.hidden_dims = hd_list

    nh = getattr(args, "num_heads", None)
    if nh is None:
        nh = [4] * L
    if isinstance(nh, int):
        nh_list = [int(nh)] * L
    else:
        nh_list = [int(x) for x in nh]
        if len(nh_list) == 1 and L > 1:
            nh_list = nh_list * L
    if len(nh_list) != L:
        raise ValueError(f"--num-heads length {len(nh_list)} must equal --layer-types length {L}")
    args.num_heads = nh_list

    if hasattr(args, "num_seeds"):
        args.num_seeds = int(args.num_seeds) if int(args.num_seeds) > 0 else 32
    return args


def _build_full_edge_keys(full_graph: Data, num_nodes: int, num_lr_vocab_model: int) -> np.ndarray:
    """Key = ((src * N + dst) * V + lrid_shifted), where V = num_lr_vocab_model (=V_real+1)."""
    if not (hasattr(full_graph, "edge_index") and torch.is_tensor(full_graph.edge_index)):
        raise ValueError("full_graph.edge_index missing.")
    if not (hasattr(full_graph, "lr_ids") and torch.is_tensor(full_graph.lr_ids)):
        raise ValueError("full_graph.lr_ids missing.")

    src = full_graph.edge_index[0].long()
    dst = full_graph.edge_index[1].long()
    lrid_raw = full_graph.lr_ids.long()

    if src.numel() != dst.numel() or src.numel() != lrid_raw.numel():
        raise ValueError(f"Key build mismatch: E(src)={src.numel()} E(dst)={dst.numel()} E(lr)={lrid_raw.numel()}")

    N = int(num_nodes)
    V = int(num_lr_vocab_model)

    # The full graph has already been shifted once for the LR embedding table.
    lrid = lrid_raw

    keys_t = (src.to(torch.int64) * N + dst.to(torch.int64)) * V + lrid.to(torch.int64)
    keys = keys_t.detach().cpu().numpy().astype(np.int64, copy=False)
    keys = np.unique(keys)
    return keys


def _propagate_aux_to_subgraph(full_graph: Data, sg: Data) -> None:
    """Attach MGCL aux + dist config to a subgraph."""
    aux_fields = [
        "mgcl_expr_qnorm_lrgenes",
        "mgcl_lrid2lig_localcol",
        "mgcl_lrid2rec_localcol",
        "mgcl_active_lrgenes",
        "mgcl_active_expr_thr",
        "mgcl_active_edge_mask",
        "mgcl_dist_weight_mode",
        "mgcl_dist_sigma",
        "mgcl_dist_threshold",
        "mgcl_dist_epsilon",
        "mgcl_dist_clamp_to_threshold",
    ]
    for k in aux_fields:
        if hasattr(full_graph, k):
            try:
                setattr(sg, k, getattr(full_graph, k))
            except Exception:
                pass

    if hasattr(sg, "node_global_idx") and torch.is_tensor(getattr(sg, "node_global_idx")):
        sg.mgcl_aux_is_global = True
    else:
        for alt in ("n_id", "orig_nid", "global_nid", "orig_node_idx"):
            if hasattr(sg, alt) and torch.is_tensor(getattr(sg, alt)):
                sg.node_global_idx = getattr(sg, alt).long()
                sg.mgcl_aux_is_global = True
                break
        else:
            sg.mgcl_aux_is_global = False

    if hasattr(full_graph, "lr_ids_raw") and torch.is_tensor(getattr(full_graph, "lr_ids_raw")):
        if hasattr(sg, "edge_global_idx") and torch.is_tensor(getattr(sg, "edge_global_idx")):
            try:
                sg.lr_ids_raw = full_graph.lr_ids_raw[sg.edge_global_idx.long()].clone()
            except Exception:
                if hasattr(sg, "lr_ids") and torch.is_tensor(getattr(sg, "lr_ids")):
                    sg.lr_ids_raw = (sg.lr_ids.long().view(-1) - 1).clamp(min=0)
        else:
            if hasattr(sg, "lr_ids") and torch.is_tensor(getattr(sg, "lr_ids")):
                sg.lr_ids_raw = (sg.lr_ids.long().view(-1) - 1).clamp(min=0)

    setattr(sg, "_lr_ids_shifted", True)
    setattr(sg, "_lr_ids_standardized", True)


class EMACallback(pl.Callback):
    """
    Exponential Moving Average callback for PyTorch Lightning.

    EMA is updated only after optimizer steps. This matters when
    accumulate_grad_batches > 1.
    """

    def __init__(self, decay: float = 0.999):
        super().__init__()
        decay = float(decay)
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = decay
        self.ema_state_dict = None
        self._last_global_step = None

    @torch.no_grad()
    def _init_ema(self, pl_module: pl.LightningModule) -> None:
        self.ema_state_dict = {}
        for k, v in pl_module.state_dict().items():
            self.ema_state_dict[k] = v.detach().clone()

    @torch.no_grad()
    def _update_ema(self, pl_module: pl.LightningModule) -> None:
        if self.ema_state_dict is None:
            self._init_ema(pl_module)

        current_state = pl_module.state_dict()

        for k, v in current_state.items():
            v_detached = v.detach()

            if k not in self.ema_state_dict:
                self.ema_state_dict[k] = v_detached.clone()
                continue

            ema_v = self.ema_state_dict[k]

            if ema_v.device != v_detached.device:
                ema_v = ema_v.to(device=v_detached.device)
                self.ema_state_dict[k] = ema_v

            if torch.is_floating_point(ema_v):
                ema_v.mul_(self.decay).add_(v_detached, alpha=1.0 - self.decay)
            else:
                ema_v.copy_(v_detached)

    def on_train_start(self, trainer, pl_module):
        self._init_ema(pl_module)
        self._last_global_step = int(trainer.global_step)
        print(f"[EMA] enabled | decay={self.decay}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args, **kwargs):
        current_step = int(trainer.global_step)

        if self._last_global_step is None:
            self._last_global_step = current_step
            return

        if current_step != self._last_global_step:
            self._update_ema(pl_module)
            self._last_global_step = current_step


def _load_ema_callback_for_inference(
    module: pl.LightningModule,
    ema_callback: Optional[EMACallback],
) -> bool:
    if ema_callback is None or ema_callback.ema_state_dict is None:
        return False
    print("[EMA] Loading EMA weights for inference from memory.")
    state = {k: v.detach().clone() for k, v in ema_callback.ema_state_dict.items()}
    result = module.load_state_dict(state, strict=False)
    if getattr(result, "missing_keys", None):
        print(f"[EMA][WARN] missing_keys={result.missing_keys[:10]} ... total={len(result.missing_keys)}")
    if getattr(result, "unexpected_keys", None):
        print(f"[EMA][WARN] unexpected_keys={result.unexpected_keys[:10]} ... total={len(result.unexpected_keys)}")
    return True


def _assert_infer_edge_coverage(subgraphs_dataset, E: int, name: str = "infer") -> None:
    E = int(E)
    if E <= 0:
        raise ValueError(f"[{name}] invalid full-graph edge count: E={E}")

    cnt = torch.zeros((E,), dtype=torch.long)
    n_graphs = 0
    n_instances = 0

    for k, sg in enumerate(subgraphs_dataset):
        n_graphs += 1

        eg = getattr(sg, "edge_global_idx", None)
        if not torch.is_tensor(eg):
            raise RuntimeError(
                f"[{name}] inference graph {k} missing tensor edge_global_idx"
            )

        eg = eg.detach().cpu().long().view(-1)
        if eg.numel() == 0:
            raise RuntimeError(f"[{name}] inference graph {k} has empty edge_global_idx")

        mn = int(eg.min().item())
        mx = int(eg.max().item())
        if mn < 0 or mx >= E:
            raise RuntimeError(
                f"[{name}] edge_global_idx out of range in inference graph {k}: "
                f"min={mn}, max={mx}, E={E}"
            )

        cnt.index_add_(0, eg, torch.ones_like(eg, dtype=torch.long))
        n_instances += int(eg.numel())

    if n_graphs == 0:
        raise RuntimeError(f"[{name}] empty inference dataset")

    n_missing = int((cnt == 0).sum().item())
    n_duplicated = int((cnt > 1).sum().item())

    print(
        f"[{name}] edge coverage: "
        f"graphs={n_graphs}, "
        f"edge_instances={n_instances}, "
        f"unique_covered={E - n_missing}/{E}, "
        f"missing={n_missing}, "
        f"duplicated={n_duplicated}, "
        f"cnt_min={int(cnt.min().item())}, "
        f"cnt_max={int(cnt.max().item())}"
    )

    if n_missing > 0:
        raise RuntimeError(
            f"[{name}] {n_missing} global edges are not covered by inference graphs. "
            "Stop here; otherwise missing edges would receive invalid scores."
        )


def _run(args, resources):
    resources.start_stage("setup")
    print(f"[DGI] corrupt mode = {args.dgi_corrupt}")

    os.makedirs(args.out_path, exist_ok=True)
    print(f"[out] {args.out_path}")
    print(f"[seed] {args.seed}")
    set_global_seed(int(args.seed))

    try:
        torch.set_float32_matmul_precision("medium")
    except Exception:
        pass

    # Load full graph
    train, val, test = get_dataset_train_val_test(
        root=args.dataset_download_dir,
        batch_size=args.batch_size,
    )

    if len(train) != 1:
        raise ValueError(f"This script expects exactly 1 full graph. Got len(train)={len(train)}")

    full_graph: Data = train[0]
    resources.data["dataset"].update(
        num_nodes=int(full_graph.num_nodes),
        num_candidate_events=int(full_graph.edge_index.size(1)),
        candidate_event_definition="Directed (sender, receiver, LR) tokens before confidence/GMM filtering",
    )

    for _k in ("_lr_ids_standardized", "_lr_ids_shifted"):
        if hasattr(full_graph, _k):
            try:
                delattr(full_graph, _k)
            except Exception:
                pass

    print(f"[data] (loaded graph) nodes={full_graph.num_nodes}, edges={full_graph.edge_index.size(1)}")

    # Load preprocess config
    with open(args.config_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    resources.data["dataset"]["data_name"] = meta.get("data_name")
    resources.link_preprocessing(meta, args.config_json_path)

    # Attach MGCL auxiliary data
    attach_mgcl_aux_to_graph(
        full_graph,
        meta,
        args.config_json_path,
        dataset_root=args.dataset_download_dir,
        require_coords=True,
        require_lrscore=True,
    )
    # LR vocab and single-shift convention
    if not hasattr(full_graph, "num_lr_vocab"):
        raise AttributeError("full_graph has no num_lr_vocab. Check data_loading_lr.")

    V_real = int(full_graph.num_lr_vocab)
    resources.data["dataset"]["num_lr_pairs_in_vocabulary"] = V_real
    resources.data["dataset"]["node_feature_dim"] = int(full_graph.x.size(1))
    if V_real <= 0:
        raise ValueError(f"invalid full_graph.num_lr_vocab={V_real}")

    if not (hasattr(full_graph, "lr_ids_raw") and torch.is_tensor(getattr(full_graph, "lr_ids_raw"))):
        full_graph.lr_ids_raw = full_graph.lr_ids.long().view(-1).clone()
    else:
        full_graph.lr_ids_raw = full_graph.lr_ids_raw.long().view(-1)

    lr_raw = full_graph.lr_ids_raw

    full_graph.lr_ids = (lr_raw + 1).to(dtype=torch.long)
    setattr(full_graph, "_lr_ids_shifted", True)
    setattr(full_graph, "_lr_ids_standardized", True)


    num_lr_vocab_model = V_real + 1

    # Build encoder
    node_feature_dim = int(full_graph.x.size(1))

    encoder = Estimator(
        num_features=node_feature_dim,
        graph_dim=int(args.embed_dim),
        edge_dim=int(args.lr_token_embed_dim) + 2,
        xformers_or_torch_attn=args.xformers_or_torch_attn,
        hidden_dims=args.hidden_dims,
        num_heads=args.num_heads,
        sab_dropout=0.0,
        mab_dropout=0.0,
        pma_dropout=0.0,
        num_pma_seeds=int(args.num_seeds),
        apply_attention_on=args.apply_attention_on,
        layer_types=args.layer_types,
        use_mlps=bool(args.use_mlps),
        set_max_items=int(args.edge_chunk_size) if int(args.edge_chunk_size) > 0 else 0,
        mlp_hidden_size=int(args.mlp_hidden_dim),
        mlp_type=args.mlp_type,
        attn_residual_dropout=0.0,
        norm_type=args.norm_type,
        use_bfloat16=bool(args.use_bfloat16),
        num_mlp_layers=int(args.mlp_num_layers),
        pre_or_post=args.pre_or_post,
        pma_residual_dropout=0.0,
        use_mlp_ln=False,
        mlp_dropout=0.0,
    )
    from esa.adaptive_event_gate import EventResidualGate
    encoder.event_gate = EventResidualGate(encoder.edge_proj.in_features)
    resources.attach_attention(encoder)

    # Build Lightning module
    module = DGILightning(
        encoder=encoder,
        num_lr_vocab=num_lr_vocab_model,
        edge_attr_dim=int(args.lr_token_embed_dim) + 2,
        mask_rate=float(args.mask_rate),
        infer_mask_chunk_size=0,
        infer_mask_chunk_cap=50000,
        mask_loss_weight=float(args.mask_loss_weight),
        dgi_loss_weight=float(args.dgi_loss_weight),
        mgcl_temperature=float(args.mgcl_temperature),
        mgcl_num_neg=int(args.mgcl_num_neg),
        mask_lrscore_rate=0.05,
        mgcl_balance_lrid=bool(args.mgcl_balance_lrid),
        mgcl_balance_alpha=float(args.mgcl_balance_alpha),
        lr=float(args.lr),
        weight_decay=float(args.optimiser_weight_decay),
        embed_dim=int(args.embed_dim),
        use_bf16=bool(args.use_bfloat16),
        lr_token_embed_dim=int(args.lr_token_embed_dim),
        distweight_gamma=float(args.distweight_gamma),
        edge_chunk_size=int(args.edge_chunk_size),
    )

    if hasattr(module, "set_mgcl_global_aux_from_graph"):
        module.set_mgcl_global_aux_from_graph(full_graph)

    for _k in (
        "mgcl_dist_weight_mode",
        "mgcl_dist_sigma",
        "mgcl_dist_threshold",
        "mgcl_dist_epsilon",
        "mgcl_dist_clamp_to_threshold",
    ):
        if hasattr(full_graph, _k):
            try:
                setattr(module, _k, getattr(full_graph, _k))
            except Exception:
                pass

    # Build MGCL full-edge keys
    try:
        keys = _build_full_edge_keys(
            full_graph,
            num_nodes=int(full_graph.num_nodes),
            num_lr_vocab_model=int(num_lr_vocab_model),
        )
        module.mgcl_full_edge_keys = keys
        module.mgcl_key_num_nodes = int(full_graph.num_nodes)
        module.mgcl_key_num_lr = int(num_lr_vocab_model)
        print(
            f"[MGCL] full_edge_keys built: unique={int(keys.size)} "
            f"(E={int(full_graph.edge_index.size(1))})"
        )
    except Exception as e:
        print(
            f"[MGCL][WARN] failed to build full_edge_keys -> "
            f"intersection filter disabled. err={e}"
        )

    full_graph.node_global_idx = torch.arange(full_graph.num_nodes, dtype=torch.long)
    full_graph.edge_global_idx = torch.arange(full_graph.edge_index.size(1), dtype=torch.long)

    # Build training graphs / subgraphs
    from esa.subgraphs_spa import build_style_subgraphs

    if int(args.num_subgraphs) <= 0:
        raise ValueError("--num-subgraphs must be > 0")

    if args.frozen_subgraphs:
        from esa.subgraphs_spa import _build_one_subgraph_from_edge_ids
        parts = np.load(args.frozen_subgraphs, allow_pickle=False)
        train_graphs = [
            _build_one_subgraph_from_edge_ids(
                g=full_graph, coords=full_graph.pos.cpu().numpy(),
                edge_ids=parts[key], orig_graph_idx=0, subgraph_idx=i)
            for i, key in enumerate(sorted(parts.files))
        ]
    else:
        train_graphs = build_style_subgraphs(
            full_graphs=[full_graph],
            dataset_dir=args.dataset_download_dir,
            total_subgraphs=int(args.num_subgraphs),
        )

    for sg in train_graphs:
        _propagate_aux_to_subgraph(full_graph, sg)

    resources.record_graphs("training", train_graphs)

    print(f"[data] token graph: nodes={full_graph.num_nodes}, edges={full_graph.edge_index.size(1)}")
    print(
        f"[train] graphs={len(train_graphs)} | "
        f"sum_edges={sum(int(g.edge_index.size(1)) for g in train_graphs)}"
    )

    train_loader = GeoDataLoader(
        train_graphs,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=int(args.num_workers) > 0,
        prefetch_factor=2 if int(args.num_workers) > 0 else None,
    )

    # Callbacks
    callbacks = [RunLoggerCallback(vars(args), resources=resources)]
    ema_callback = EMACallback(decay=float(args.ema_decay))
    callbacks.append(ema_callback)

    # Do not use early stopping; train for exactly --max-epochs.
    trainer = pl.Trainer(
        max_epochs=int(args.max_epochs),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=callbacks,
        gradient_clip_val=float(args.gradient_clip_val),
        accumulate_grad_batches=int(args.accumulate_grad_batches),
        log_every_n_steps=1,
        enable_checkpointing=False,
        deterministic=True,
        enable_progress_bar=False,
        logger=False,
        precision="bf16-mixed" if bool(args.use_bfloat16) and torch.cuda.is_available() else "32",
    )

    # Train, then use the final in-memory weights for inference
    print("[train] start")
    with resources.stage("training"):
        trainer.fit(module, train_dataloaders=train_loader)
    resources.data["training"] = {
        "requested_epochs": int(args.max_epochs),
        "completed_epochs": len(resources.data["epochs"]),
        "optimizer_steps": int(trainer.global_step),
        "precision": str(trainer.precision),
        "data_loader_workers": int(train_loader.num_workers),
        "num_model_parameters": sum(p.numel() for p in module.parameters()),
    }
    resources.start_stage("inference")
    if args.save_final_checkpoint:
        target = os.path.join(args.out_path, "final_training.ckpt")
        if os.path.exists(target):
            raise FileExistsError(target)
        trainer.save_checkpoint(target)
        if ema_callback is not None:
            torch.save({"decay": ema_callback.decay,
                        "state_dict": ema_callback.ema_state_dict},
                       os.path.join(args.out_path, "ema_state.pt"))

    loaded = _load_ema_callback_for_inference(module, ema_callback)
    if not loaded:
        print("[EMA][WARN] in-memory EMA weights unavailable; using final raw weights.")

    # Inference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = module.to(device)
    module.eval()
    module.float()

    infer_dataset = train_graphs
    infer_mode = "spatial_subgraph"
    resources.record_graphs("inference", infer_dataset)

    print(
        f"[infer] mode={infer_mode} | "
        f"num_infer_graphs={len(infer_dataset)}"
    )

    _assert_infer_edge_coverage(
        infer_dataset,
        E=int(full_graph.edge_index.size(1)),
        name=f"infer:{infer_mode}",
    )

    score_raw, confidence, mgcl_logit, src_sub, dst_sub = infer_edge_scores_and_confidence_subgraphs(
        module=module,
        full_graph=full_graph,
        subgraphs_dataset=infer_dataset,
    )

    resources.start_stage("export")

    _ = save_result_csv(
        score_raw=score_raw,
        mgcl_logit=mgcl_logit,
        confidence=confidence,
        graph=full_graph,
        src_sub=src_sub,
        dst_sub=dst_sub,
        out_dir=args.out_path,
        config_json_path=args.config_json_path,
    )


def main():
    args = _normalize_args(build_argparser().parse_args())
    with ResourceRecorder(args.out_path, args=vars(args)) as resources:
        _run(args, resources)


if __name__ == "__main__":
    main()
