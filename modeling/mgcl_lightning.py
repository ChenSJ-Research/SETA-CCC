import os
from typing import Optional, Tuple
import math
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoDataLoader
from torch.utils.data import Dataset

from esa.edge_mgcl import EdgeMasker, EdgeMGCL
from esa.edge_dgi import EdgeDGI, _get_lr_score_input, _set_lr_score_input
from utils.spatial import gaussian_distance_weight
from modeling.score_protocol import compute_scores


class DGILightning(pl.LightningModule):
    @staticmethod
    def _dbg_tstat(t: Optional[torch.Tensor], name: str = "tensor") -> str:
        if t is None:
            return f"{name}=None"
        try:
            if not isinstance(t, torch.Tensor):
                return f"{name}={type(t)}"
            if t.numel() == 0:
                return f"{name}{tuple(t.shape)} {t.dtype} {t.device} empty"
            tf = t.detach().float()
            mn = tf.min().item()
            mx = tf.max().item()
            mean = tf.mean().item()
            std = tf.std(unbiased=False).item() if tf.numel() > 1 else 0.0
            frac0 = (tf == 0).float().mean().item()
            return (
                f"{name}{tuple(t.shape)} {t.dtype} {t.device} "
                f"min={mn:.6g} mean={mean:.6g} std={std:.6g} max={mx:.6g} frac0={frac0:.4f}"
            )
        except Exception as e:
            return f"{name} stats error: {e}"

    @staticmethod
    def _get_lr_ids(b: Data) -> Optional[torch.Tensor]:
        return getattr(b, "lr_ids", None)

    @staticmethod
    def _get_lr_score_input(b: Data) -> Optional[torch.Tensor]:
        return _get_lr_score_input(b)

    @staticmethod
    def _get_dist_weight_ij(batch) -> Optional[torch.Tensor]:
        dw = getattr(batch, "dist_weight_ij", None)
        if dw is None:
            dw = getattr(batch, "spatial_w", None)
        return dw

    @staticmethod
    def _flag_to_bool(x, default: bool = False) -> bool:
        if x is None:
            return default
        if isinstance(x, bool):
            return x
        if isinstance(x, (int, float)):
            return bool(x)
        if torch.is_tensor(x):
            if x.numel() == 0:
                return default
            if x.numel() == 1:
                return bool(x.reshape(-1)[0].item())
            return bool(x.to(torch.bool).all().item())
        return bool(x)

    @staticmethod
    def _scalar_float(x, default: float = 0.0) -> float:
        """
        Safely convert a possibly-collated value (float/int/tensor/list) to a python float.
        """
        if x is None:
            return float(default)
        if isinstance(x, (list, tuple)):
            if len(x) == 0:
                return float(default)
            x = x[0]
        if isinstance(x, (int, float, np.integer, np.floating)):
            return float(x)
        if torch.is_tensor(x):
            if x.numel() == 0:
                return float(default)
            x1 = x.reshape(-1)
            return float(x1[0].item())
        return float(x)

    @staticmethod
    def _align_node_table_to_batch_nodes(
            b: Data, table: Optional[torch.Tensor], expected_n: int
    ) -> Optional[torch.Tensor]:
        if table is None or (not torch.is_tensor(table)):
            return None
        if expected_n <= 0:
            return None
        if table.dim() < 2:
            return None
        if int(table.size(0)) == int(expected_n):
            return table

        batch_vec = getattr(b, "batch", None)
        ngi = getattr(b, "node_global_idx", None)
        if (batch_vec is None) or (ngi is None) or (not torch.is_tensor(batch_vec)) or (not torch.is_tensor(ngi)):
            return None

        batch_vec = batch_vec.view(-1).to(torch.long)
        ngi = ngi.view(-1).to(torch.long)
        if int(batch_vec.numel()) != int(expected_n) or int(ngi.numel()) != int(expected_n):
            return None

        num_graphs = getattr(b, "num_graphs", None)
        if num_graphs is None:
            try:
                num_graphs = int(batch_vec.max().item()) + 1
            except Exception:
                return None
        num_graphs = int(num_graphs)
        if num_graphs <= 0:
            return None

        total = int(table.size(0))
        if total % num_graphs != 0:
            return None
        fullN = total // num_graphs
        if fullN <= 0:
            return None

        try:
            if int(ngi.max().item()) >= fullN or int(ngi.min().item()) < 0:
                return None
        except Exception:
            return None

        rows = batch_vec * fullN + ngi  # [expected_n]
        if table.device != rows.device:
            table = table.to(rows.device)

        return table.index_select(0, rows)

    @staticmethod
    def _scalar_str(x, default: str = "gaussian") -> str:
        if x is None:
            return str(default)
        if isinstance(x, (list, tuple)):
            if len(x) == 0:
                return str(default)
            x = x[0]
        return str(x)

    @staticmethod
    def _maybe_use_global_node_index(
            b: Data,
            node_idx: torch.Tensor,
            ref_tensor: Optional[torch.Tensor],
    ) -> torch.Tensor:
        node_idx = node_idx.to(torch.long)
        is_global_flag = DGILightning._flag_to_bool(
            getattr(b, "mgcl_aux_is_global", False), default=False
        )
        if (not is_global_flag) or (not hasattr(b, "node_global_idx")):
            return node_idx

        ngi = getattr(b, "node_global_idx", None)
        if not isinstance(ngi, torch.Tensor):
            return node_idx
        if ngi.device != node_idx.device:
            ngi = ngi.to(device=node_idx.device)

        node_g = ngi.index_select(0, node_idx)
        if (ref_tensor is None) or (not isinstance(ref_tensor, torch.Tensor)) or (ref_tensor.numel() == 0):
            return node_g

        try:
            n_ref = int(ref_tensor.size(0))
        except Exception:
            return node_g
        try:
            n_local = int(getattr(b, "num_nodes", 0)) or int(ngi.numel())
            if n_ref == n_local:
                return node_idx
        except Exception:
            pass
        try:
            if node_g.numel() > 0 and int(node_g.max().item()) >= n_ref:
                return node_idx
        except Exception:
            return node_idx
        return node_g

    @staticmethod
    def _align_node_aux_to_batch_nodes(
            b: Data,
            t: Optional[torch.Tensor],
            *,
            name: str,
            pos: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if t is None or (not torch.is_tensor(t)):
            return None
        N = 0
        if torch.is_tensor(pos) and pos.dim() == 2:
            N = int(pos.size(0))
        else:
            try:
                N = int(getattr(b, "num_nodes", 0) or 0)
            except Exception:
                N = 0

        if N <= 0:
            return t
        if int(t.size(0)) == N:
            return t

        ngi = getattr(b, "node_global_idx", None)
        if torch.is_tensor(ngi) and int(ngi.numel()) == N:
            try:
                max_g = int(ngi.max().item()) if ngi.numel() > 0 else -1
            except Exception:
                max_g = -1
            if max_g >= 0 and max_g < int(t.size(0)):
                if ngi.device != t.device:
                    ngi = ngi.to(device=t.device)
                return t.index_select(0, ngi).contiguous()

        raise RuntimeError(
            f"[MGCL-AUX][{name}] shape mismatch: t.size(0)={int(t.size(0))} but num_nodes N={N}. "
            f"Has node_global_idx={torch.is_tensor(getattr(b, 'node_global_idx', None))} "
            f"len(node_global_idx)={int(getattr(b, 'node_global_idx').numel()) if torch.is_tensor(getattr(b, 'node_global_idx', None)) else 'NA'}."
        )

    @staticmethod
    def _make_fixed_lr_table(num_lr_vocab: int, dim: int, seed: int = 0) -> torch.Tensor:
        num_lr_vocab = int(num_lr_vocab)
        dim = int(dim)
        if num_lr_vocab <= 0 or dim <= 0:
            raise ValueError(f"invalid lr table shape: num_lr_vocab={num_lr_vocab}, dim={dim}")

        gen = torch.Generator()
        gen.manual_seed(int(seed))

        w = torch.randn((num_lr_vocab, dim), generator=gen, dtype=torch.float32)
        w[0].zero_()
        if num_lr_vocab > 1:
            w[1:] = F.normalize(w[1:], p=2, dim=-1)
        return w

    def __init__(
            self,
            encoder: nn.Module,
            num_lr_vocab: int,
            edge_attr_dim: int,
            use_mask_module: bool = False,
            mask_rate: float = 0.15,
            infer_mask_chunk_size: int = 0,
            infer_mask_chunk_cap: int = 50000,
            use_dgi: bool = True,
            mask_warmup_epochs: int = 0,
            mask_loss_weight: float = 1.0,
            mask_objective: str = "mgcl",
            mgcl_temperature: float = 0.1,
            mgcl_num_neg: int = 2,
            mask_lrscore: bool = False,
            mask_lrscore_rate: float = 0.0,
            mgcl_balance_lrid: bool = True,
            mgcl_balance_alpha: float = 0.5,
            lr: float = 1e-3,
            weight_decay: float = 1e-3,
            embed_dim: int = 128,
            use_bf16: bool = True,
            contrastive: bool = True,
            lr_token_embed_dim: int = 64,
            dgi_corrupt: str = "lr_dist_shuffle",
            distweight_gamma: float = 1.0,
            edge_chunk_size: int = 2000,
            dgi_loss_weight: float = 1.0,
    ):
        super().__init__()

        # ---- MGCL global aux ----
        self.register_buffer("mgcl_expr_global", None, persistent=False)
        self.register_buffer("mgcl_active_lrgenes_global", None, persistent=False)
        self.register_buffer("mgcl_lrid2lig_localcol_global", None, persistent=False)
        self.register_buffer("mgcl_lrid2rec_localcol_global", None, persistent=False)

        self.save_hyperparameters(ignore=["encoder"])

        self.encoder = encoder
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.embed_dim = int(embed_dim)
        self.use_bf16 = bool(use_bf16)

        self.num_lr_vocab = int(num_lr_vocab)
        self.lr_token_embed_dim = int(lr_token_embed_dim)

        self.register_buffer(
            "lr_table",
            self._make_fixed_lr_table(self.num_lr_vocab, self.lr_token_embed_dim, seed=0),
            persistent=True,
        )

        self.edge_chunk_size = int(edge_chunk_size)
        self.bilin = nn.Bilinear(self.embed_dim, self.embed_dim, 1)

        self.distweight_gamma = float(distweight_gamma)
        if self.distweight_gamma < 0.0:
            raise ValueError(f"distweight_gamma must be >= 0. Got {self.distweight_gamma}")

        self.edge_ln = False
        self._edge_norm = None

        self.use_dgi = bool(use_dgi)
        self.mask_warmup_epochs = int(mask_warmup_epochs)
        if self.mask_warmup_epochs < 0:
            raise ValueError(f"mask_warmup_epochs must be >= 0. Got {self.mask_warmup_epochs}")

        self.dgi_module = (
            EdgeDGI(dgi_corrupt=str(dgi_corrupt), contrastive=bool(contrastive))
            if self.use_dgi else None
        )

        self.use_mask_module = bool(use_mask_module)
        self.mask_loss_weight = float(mask_loss_weight)
        self.dgi_loss_weight = float(dgi_loss_weight)
        if not math.isfinite(self.dgi_loss_weight) or self.dgi_loss_weight <= 0:
            raise ValueError("dgi_loss_weight must be positive and finite")

        self.mgcl_num_neg = int(mgcl_num_neg)
        self.mask_lrscore_all = bool(mask_lrscore)
        self.mask_lrscore_rate = float(mask_lrscore_rate)

        self.infer_mask_chunk_size = int(infer_mask_chunk_size)
        self.infer_mask_chunk_cap = int(infer_mask_chunk_cap)

        self.edge_masker: Optional[EdgeMasker] = None
        self.mgcl_module: Optional[EdgeMGCL] = None

        if self.use_mask_module:
            if str(mask_objective).lower().strip() not in ("mgcl", "contrastive"):
                raise ValueError(f"mask_objective must be 'mgcl' (got {mask_objective})")

            self.mgcl_full_edge_keys = None
            self.mgcl_key_num_nodes = None
            self.mgcl_key_num_lr = None

            self.mgcl_dist_weight_mode = None
            self.mgcl_dist_sigma = None
            self.mgcl_dist_threshold = None
            self.mgcl_dist_epsilon = None
            self.mgcl_dist_clamp_to_threshold = None
            self.mgcl_active_expr_thr = 0.0

            self.edge_masker = EdgeMasker(
                lr_token_embed_dim=int(self.lr_token_embed_dim),
                mask_rate=float(mask_rate),
                ignore_index=0,
                mask_lrscore=bool(self.mask_lrscore_all),
                mask_lrscore_rate=float(self.mask_lrscore_rate),
                lrscore_index=int(self.lr_token_embed_dim),
            )
            self.mgcl_module = EdgeMGCL(
                z_dim=int(self.embed_dim),
                temperature=float(mgcl_temperature),
                num_neg=int(mgcl_num_neg),
                balance_by_lrid=bool(mgcl_balance_lrid),
                balance_alpha=float(mgcl_balance_alpha),
            )

    # ---------------------------------------------------------------------
    # MGCL global auxiliary tables
    # ---------------------------------------------------------------------
    def set_mgcl_global_aux(
            self,
            expr: Optional[torch.Tensor],
            lrid2lig_localcol: Optional[torch.Tensor],
            lrid2rec_localcol: Optional[torch.Tensor],
            active_lrgenes: Optional[torch.Tensor] = None,
    ) -> None:
        self.mgcl_expr_global = expr.detach() if torch.is_tensor(expr) else None
        self.mgcl_lrid2lig_localcol_global = (
            lrid2lig_localcol.detach().long() if torch.is_tensor(lrid2lig_localcol) else None
        )
        self.mgcl_lrid2rec_localcol_global = (
            lrid2rec_localcol.detach().long() if torch.is_tensor(lrid2rec_localcol) else None
        )
        self.mgcl_active_lrgenes_global = (
            active_lrgenes.detach().to(dtype=torch.bool) if torch.is_tensor(active_lrgenes) else None
        )

    def set_mgcl_global_aux_from_graph(self, g: Data) -> None:
        self.set_mgcl_global_aux(
            getattr(g, "mgcl_expr_qnorm_lrgenes", None),
            getattr(g, "mgcl_lrid2lig_localcol", None),
            getattr(g, "mgcl_lrid2rec_localcol", None),
            getattr(g, "mgcl_active_lrgenes", None),
        )
        for k in (
                "mgcl_dist_weight_mode",
                "mgcl_dist_sigma",
                "mgcl_dist_threshold",
                "mgcl_dist_epsilon",
                "mgcl_dist_clamp_to_threshold",
                "mgcl_active_expr_thr",
        ):
            if hasattr(g, k):
                try:
                    setattr(self, k, getattr(g, k))
                except Exception:
                    pass

    def _mgcl_has_global_aux(self) -> bool:
        return (
                torch.is_tensor(getattr(self, "mgcl_expr_global", None))
                and torch.is_tensor(getattr(self, "mgcl_lrid2lig_localcol_global", None))
                and torch.is_tensor(getattr(self, "mgcl_lrid2rec_localcol_global", None))
        )

    @staticmethod
    def _mgcl_map_local_nodes_to_global(b: Data, idx_local: torch.Tensor) -> torch.Tensor:
        idx_local = idx_local.long().view(-1)
        if hasattr(b, "node_global_idx") and torch.is_tensor(getattr(b, "node_global_idx")):
            ngi = getattr(b, "node_global_idx").long().view(-1)
            if ngi.device != idx_local.device:
                ngi = ngi.to(idx_local.device)
            return ngi.index_select(0, idx_local)
        return idx_local

    def _mgcl_slice_global_node_table(self, table_global: torch.Tensor, b: Data) -> torch.Tensor:
        if hasattr(b, "node_global_idx") and torch.is_tensor(getattr(b, "node_global_idx")):
            ngi = getattr(b, "node_global_idx").long().view(-1)
            if ngi.device != table_global.device:
                ngi = ngi.to(table_global.device)
            return table_global.index_select(0, ngi)
        return table_global

    def _mgcl_recompute_lrscore_global(self, b, src_local, dst_local, lr_ids, invalid_id):
        dev = self.device
        target_size = src_local.numel()

        if target_size == 0:
            return torch.zeros(0, device=dev, dtype=torch.float32)

        ligmap = getattr(self, "mgcl_lrid2lig_localcol_global", None)
        recmap = getattr(self, "mgcl_lrid2rec_localcol_global", None)
        expr = getattr(self, "mgcl_expr_global", None)

        if ligmap is None or recmap is None or expr is None:
            return torch.zeros(target_size, device=dev, dtype=torch.float32)

        try:
            if not torch.is_tensor(expr):
                expr = torch.as_tensor(expr, dtype=torch.float32, device=dev)

            src_local = src_local.long().view(-1)
            dst_local = dst_local.long().view(-1)
            lr_ids = lr_ids.long().view(-1).to(dev)

            src_g = self._mgcl_map_local_nodes_to_global(b, src_local).to(dev)
            dst_g = self._mgcl_map_local_nodes_to_global(b, dst_local).to(dev)

            shifted = bool(getattr(b, "_lr_ids_shifted", False))
            lr_raw = (lr_ids - 1) if shifted else lr_ids

            max_lr_idx = int(ligmap.numel())
            valid = (lr_ids.ne(int(invalid_id)) &
                     lr_ids.ne(0) &
                     (lr_raw >= 0) &
                     (lr_raw < max_lr_idx))

            lig_cols = torch.zeros_like(lr_raw, dtype=torch.long, device=dev)
            rec_cols = torch.zeros_like(lr_raw, dtype=torch.long, device=dev)

            if valid.any():
                if not torch.is_tensor(ligmap):
                    ligmap = torch.as_tensor(ligmap, device=dev, dtype=torch.long)
                if not torch.is_tensor(recmap):
                    recmap = torch.as_tensor(recmap, device=dev, dtype=torch.long)

                lig_cols[valid] = ligmap[lr_raw[valid]]
                rec_cols[valid] = recmap[lr_raw[valid]]

            lig_expr = expr[src_g, lig_cols].to(torch.float32)
            rec_expr = expr[dst_g, rec_cols].to(torch.float32)

            score = lig_expr * rec_expr
            score = score.view(-1)

            score[~valid] = 0.0

            if score.numel() != target_size:
                return torch.zeros(target_size, device=dev, dtype=torch.float32)

            return score

        except Exception as e:
            print(f"[MGCL][ERROR] Recompute failed: {e}")
            return torch.zeros(target_size, device=dev, dtype=torch.float32)

    def _ensure_lr_ids_standardized(self, batch):
        if not hasattr(batch, "lr_ids") or batch.lr_ids is None:
            return
        if not torch.is_tensor(batch.lr_ids):
            batch.lr_ids = torch.as_tensor(batch.lr_ids, dtype=torch.long)
        else:
            batch.lr_ids = batch.lr_ids.to(dtype=torch.long)

        V_real = int(self.num_lr_vocab) - 1
        if V_real <= 0:
            raise ValueError(f"invalid num_lr_vocab={self.num_lr_vocab}")

        lr = batch.lr_ids.view(-1)
        mn = int(lr.min().item()) if lr.numel() > 0 else 0
        mx = int(lr.max().item()) if lr.numel() > 0 else 0

        if mn < 0 or mx > V_real:
            raise RuntimeError(
                f"lr_ids out of range: min={mn}, max={mx}, expected in [0..{V_real}] "
                f"(SHIFTED space, padding=0). Check for double-shift or vocab mismatch."
            )

        if not (hasattr(batch, "lr_ids_raw") and torch.is_tensor(getattr(batch, "lr_ids_raw"))):
            raise RuntimeError(
                "SCHEME-1 requires `batch.lr_ids_raw`."
            )

        lr_raw = batch.lr_ids_raw.to(dtype=torch.long).view(-1)
        if lr_raw.numel() != lr.numel():
            raise RuntimeError(f"lr_ids_raw length mismatch: {lr_raw.numel()} vs lr_ids {lr.numel()}")

        mn0 = int(lr_raw.min().item()) if lr_raw.numel() > 0 else 0
        mx0 = int(lr_raw.max().item()) if lr_raw.numel() > 0 else 0
        if mn0 < 0 or mx0 > (V_real - 1):
            raise RuntimeError(
                f"lr_ids_raw out of range: min={mn0}, max={mx0}, expected in [0..{V_real - 1}] "
                f"(RAW 0-based space)."
            )

        if torch.any(lr == 0):
            pass
        else:
            if not torch.equal(lr, lr_raw + 1):
                batch.lr_ids_raw = (lr - 1).to(dtype=torch.long)

        setattr(batch, "_lr_ids_shifted", True)
        setattr(batch, "_lr_ids_standardized", True)

    def _ensure_edge_attr(self, batch):
        if (batch is None) or (not hasattr(batch, "lr_ids")):
            return

        lr_ids = getattr(batch, "lr_ids", None)
        lr_scores = _get_lr_score_input(batch)
        if lr_ids is None or lr_scores is None:
            return

        self._ensure_lr_ids_standardized(batch)
        lr_ids = getattr(batch, "lr_ids", lr_ids)

        if isinstance(lr_ids, torch.Tensor) and (lr_ids.dim() == 2):
            raise RuntimeError(
                "Legacy LR-bundle format detected: lr_ids is [E,K]. Must explode to per-LR edges first."
            )

        if (not isinstance(lr_ids, torch.Tensor)) or (not isinstance(lr_scores, torch.Tensor)):
            return

        lr_ids_1d = lr_ids.long().view(-1)
        lr_scores_1d = lr_scores.view(-1)

        if lr_ids_1d.numel() > 0:
            mn = int(lr_ids_1d.min().item())
            mx = int(lr_ids_1d.max().item())
            if mn < 0 or mx >= int(self.lr_table.size(0)):
                raise RuntimeError(
                    f"lr_ids out of range: min={mn}, max={mx}, table_size={int(self.lr_table.size(0))}"
                )

        lr_scalar = torch.log1p(lr_scores_1d.clamp(min=0)).unsqueeze(-1)

        lr_emb = self.lr_table.index_select(0, lr_ids_1d)
        if self._edge_norm is not None:
            lr_emb = self._edge_norm(lr_emb)
        lr_emb = F.normalize(lr_emb, p=2, dim=-1)

        E = int(lr_ids_1d.numel())
        dw0 = self._get_dist_weight_ij(batch)
        if (dw0 is None) or (not isinstance(dw0, torch.Tensor)) or (dw0.numel() == 0):
            dw = torch.ones((E, 1), device=lr_emb.device, dtype=lr_emb.dtype)
        else:
            dw = dw0.view(-1, 1).to(device=lr_emb.device, dtype=lr_emb.dtype)
        dist_feat = (dw.clamp(min=0) ** float(self.distweight_gamma))

        edge_attr = torch.cat(
            [lr_emb, lr_scalar.to(dtype=lr_emb.dtype), dist_feat.to(dtype=lr_emb.dtype)],
            dim=-1,
        )

        batch.lr_scalar = lr_scalar.squeeze(-1)
        batch.dist_feat = dist_feat.squeeze(-1)
        batch.dist_weight_scale = dist_feat.squeeze(-1)
        batch.edge_attr = edge_attr

    def _shallow_clone_for_neg(self, b: Data) -> Data:
        b2 = copy.copy(b)
        if hasattr(b, "_lr_ids_standardized"):
            b2._lr_ids_standardized = bool(getattr(b, "_lr_ids_standardized", False))
        if hasattr(b, "edge_index") and torch.is_tensor(b.edge_index):
            b2.edge_index = b.edge_index.clone()
        if hasattr(b, "lr_ids") and torch.is_tensor(b.lr_ids):
            b2.lr_ids = b.lr_ids.clone()
        lr_in = _get_lr_score_input(b)
        if torch.is_tensor(lr_in):
            _set_lr_score_input(b2, lr_in.clone())
        if hasattr(b, "lr_scores") and torch.is_tensor(b.lr_scores):
            b2.lr_scores = b.lr_scores.clone()
        if hasattr(b, "lr_score_input") and torch.is_tensor(b.lr_score_input):
            b2.lr_score_input = b.lr_score_input.clone()
        if hasattr(b, "dist_weight_ij") and torch.is_tensor(b.dist_weight_ij):
            b2.dist_weight_ij = b.dist_weight_ij.clone()
        if hasattr(b, "spatial_w") and torch.is_tensor(b.spatial_w):
            b2.spatial_w = b.spatial_w.clone()
        if hasattr(b, "dist_raw_ij") and torch.is_tensor(b.dist_raw_ij):
            b2.dist_raw_ij = b.dist_raw_ij.clone()
        if hasattr(b, "edge_attr") and torch.is_tensor(b.edge_attr):
            b2.edge_attr = b.edge_attr.clone()
        if hasattr(b, "lr_scalar") and torch.is_tensor(b.lr_scalar):
            b2.lr_scalar = b.lr_scalar.clone()
        if hasattr(b, "dist_feat") and torch.is_tensor(b.dist_feat):
            b2.dist_feat = b.dist_feat.clone()
        if hasattr(b, "dist_weight_scale") and torch.is_tensor(b.dist_weight_scale):
            b2.dist_weight_scale = b.dist_weight_scale.clone()
        return b2

    def _make_mgcl_negative_batch(self, b: Data, mask_idx: torch.Tensor, neg_k: int) -> Data:
        if (mask_idx is None) or (not isinstance(mask_idx, torch.Tensor)) or (mask_idx.numel() == 0):
            return b

        edge_index = b.edge_index
        if (not isinstance(edge_index, torch.Tensor)) or edge_index.numel() == 0:
            return b

        E = int(edge_index.size(1))
        # Prefer nearby inactive endpoints; otherwise draw a random endpoint.
        # Both paths exclude the original endpoints and stay in the same graph.
        # Only graphs with no available replacement leave a slot invalid.
        b.mgcl_negative_valid = torch.zeros(E, dtype=torch.bool, device=edge_index.device)
        b.mgcl_negative_fallback = torch.zeros(E, dtype=torch.bool, device=edge_index.device)
        idx = mask_idx.long().view(-1)
        idx = idx[(idx >= 0) & (idx < E)]
        if idx.numel() == 0:
            return b

        if not hasattr(b, "lr_ids"): return b

        if int(neg_k) % 2 == 0:
            op = "swap_src"
        else:
            op = "swap_dst"

        endpoints_changed = False

        act_table = getattr(self, "mgcl_active_lrgenes_global", None)
        ligmap = getattr(self, "mgcl_lrid2lig_localcol_global", None)
        recmap = getattr(self, "mgcl_lrid2rec_localcol_global", None)

        if op == "swap_src" or op == "swap_dst":
            endpoints_changed = True

            pos = getattr(b, "pos", None)
            raw_thr = getattr(b, "mgcl_dist_threshold", None)

            if raw_thr is None:
                raw_thr = getattr(self, "mgcl_dist_threshold", None)

            if raw_thr is None:
                raise ValueError(
                    "[MGCL] Missing mgcl_dist_threshold for endpoint-swap negative sampling. "
                    "Please ensure preprocessing saved the spatial threshold and it is propagated to the graph/subgraph."
                )

            threshold = self._scalar_float(raw_thr, 0.0)

            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError(f"[MGCL] Invalid mgcl_dist_threshold={threshold}")
            shifted = getattr(b, "_lr_ids_shifted", False)

            new_src = edge_index[0, idx].clone()
            new_dst = edge_index[1, idx].clone()

            if (pos is None) or (not torch.is_tensor(pos)) or (act_table is None) or (ligmap is None) or (
                    recmap is None):
                raise RuntimeError("[MGCL] endpoint negative sampling requires pos and MGCL auxiliary tables.")
            else:
                if pos.device != edge_index.device:
                    pos = pos.to(edge_index.device)

                all_local_nodes = torch.arange(b.num_nodes, device=edge_index.device, dtype=torch.long)
                all_global_nodes = self._mgcl_map_local_nodes_to_global(b, all_local_nodes)

                lr_current = b.lr_ids[idx].long()
                lr_raw = (lr_current - 1) if shifted else lr_current
                lr_raw = lr_raw.clamp(0, len(ligmap) - 1)

                lig_cols = ligmap[lr_raw]
                rec_cols = recmap[lr_raw]

                for k in range(idx.numel()):
                    s0 = edge_index[0, idx[k]].long()
                    d0 = edge_index[1, idx[k]].long()

                    if op == "swap_src":
                        fixed_local = d0
                        fixed_pos = pos[fixed_local]
                        dist_all = torch.norm(pos - fixed_pos, dim=1)
                        near_mask = torch.isfinite(dist_all) & (dist_all <= threshold)

                        lig_col_k = lig_cols[k]
                        inactive_mask = ~act_table[all_global_nodes, lig_col_k]

                        valid = near_mask & inactive_mask
                        valid[s0] = False
                        valid[d0] = False
                        node_batch = getattr(b, "batch", None)
                        if torch.is_tensor(node_batch):
                            valid &= node_batch.eq(node_batch[fixed_local])

                        cand = all_local_nodes[valid]
                        if cand.numel() == 0:
                            fallback = torch.isfinite(dist_all)
                            fallback[s0] = False
                            fallback[d0] = False
                            if torch.is_tensor(node_batch):
                                fallback &= node_batch.eq(node_batch[fixed_local])
                            cand = all_local_nodes[fallback]
                            b.mgcl_negative_fallback[idx[k]] = cand.numel() > 0

                        if cand.numel() > 0:
                            pick = cand[torch.randint(0, cand.numel(), (1,), device=cand.device)].item()
                            new_src[k] = int(pick)
                            b.mgcl_negative_valid[idx[k]] = True

                    else:
                        fixed_local = s0
                        fixed_pos = pos[fixed_local]
                        dist_all = torch.norm(pos - fixed_pos, dim=1)
                        near_mask = torch.isfinite(dist_all) & (dist_all <= threshold)

                        rec_col_k = rec_cols[k]
                        inactive_mask = ~act_table[all_global_nodes, rec_col_k]

                        valid = near_mask & inactive_mask
                        valid[d0] = False
                        valid[s0] = False
                        node_batch = getattr(b, "batch", None)
                        if torch.is_tensor(node_batch):
                            valid &= node_batch.eq(node_batch[fixed_local])

                        cand = all_local_nodes[valid]
                        if cand.numel() == 0:
                            fallback = torch.isfinite(dist_all)
                            fallback[s0] = False
                            fallback[d0] = False
                            if torch.is_tensor(node_batch):
                                fallback &= node_batch.eq(node_batch[fixed_local])
                            cand = all_local_nodes[fallback]
                            b.mgcl_negative_fallback[idx[k]] = cand.numel() > 0

                        if cand.numel() > 0:
                            pick = cand[torch.randint(0, cand.numel(), (1,), device=cand.device)].item()
                            new_dst[k] = int(pick)
                            b.mgcl_negative_valid[idx[k]] = True

            if op == "swap_src":
                b.edge_index[0, idx] = new_src
            else:
                b.edge_index[1, idx] = new_dst

        idx = idx[b.mgcl_negative_valid[idx]]
        if idx.numel() == 0:
            return b

        if endpoints_changed:
            dw_t = getattr(b, "dist_weight_ij", None)
            pos = getattr(b, "pos", None)
            if not torch.is_tensor(pos): pos = getattr(b, "spatial_pos", None)
            if not torch.is_tensor(pos): pos = getattr(b, "coords", None)

            if torch.is_tensor(pos):
                try:
                    src1 = b.edge_index[0, idx].long()
                    dst1 = b.edge_index[1, idx].long()
                    if pos.device != src1.device: pos = pos.to(src1.device)

                    dist = torch.norm(pos[src1] - pos[dst1], dim=1)

                    raw_sigma = getattr(b, "mgcl_dist_sigma", None)
                    if raw_sigma is None:
                        raw_sigma = getattr(self, "mgcl_dist_sigma", None)

                    raw_thr = getattr(b, "mgcl_dist_threshold", None)
                    if raw_thr is None:
                        raw_thr = getattr(self, "mgcl_dist_threshold", None)

                    if raw_sigma is None:
                        raise ValueError(
                            "[MGCL-DW] Missing mgcl_dist_sigma. "
                            "Distance-weight recomputation must use the preprocessing distance config."
                        )

                    if raw_thr is None:
                        raise ValueError(
                            "[MGCL-DW] Missing mgcl_dist_threshold. "
                            "Distance-weight recomputation must use the preprocessing graph threshold."
                        )

                    sigma = self._scalar_float(raw_sigma, 0.0)
                    thr = self._scalar_float(raw_thr, 0.0)

                    if sigma <= 0:
                        raise ValueError(f"[MGCL-DW] Invalid mgcl_dist_sigma={sigma}")

                    if thr <= 0:
                        raise ValueError(f"[MGCL-DW] Invalid mgcl_dist_threshold={thr}")

                    # Random fallback may be outside the radius. Always use its
                    # actual distance with the shared C03 kernel, without clipping.
                    if not bool((torch.isfinite(dist) & (dist >= 0)).all()):
                        raise ValueError("MGCL negative endpoint distances must be finite and nonnegative")
                    dw_new = gaussian_distance_weight(dist, sigma=sigma)

                    if not torch.is_tensor(dw_t):
                        E_all = int(b.edge_index.size(1))
                        dw_t = torch.ones((E_all,), device=dw_new.device, dtype=dw_new.dtype)

                    dw_t[idx] = dw_new.to(dw_t.dtype)
                    b.dist_weight_ij = dw_t
                    if torch.is_tensor(getattr(b, "dist_raw_ij", None)):
                        b.dist_raw_ij[idx] = dist.to(b.dist_raw_ij.dtype)

                except Exception as e:
                    raise RuntimeError(f"[MGCL-DW] distance-weight recompute failed: {e}") from e

        try:
            if self._mgcl_has_global_aux():
                src1 = b.edge_index[0, idx]
                dst1 = b.edge_index[1, idx]
                lr1 = b.lr_ids[idx]
                score = self._mgcl_recompute_lrscore_global(b, src1, dst1, lr1, invalid_id=0)

                if hasattr(b, "lr_scores"): b.lr_scores[idx] = score.to(b.lr_scores.dtype)
                lri = _get_lr_score_input(b)
                if torch.is_tensor(lri):
                    lri[idx] = score.to(lri.dtype)
                    _set_lr_score_input(b, lri)
        except Exception:
            pass

        return b

    def _mgcl_loss_streaming_edges(
            self,
            *,
            batch_clean: Data,
            b_pos0: Data,
            b_pos_masked: Data,
            z_pos_edge_full: torch.Tensor,
            cache,
    ):
        if (cache is None) or (not hasattr(cache, "mask_edge_idx")):
            zero = z_pos_edge_full.sum() * 0.
            return zero, {"mgcl_pos_logit_mean": torch.nan, "mgcl_neg_logit_mean": torch.nan,
                          "mgcl_pos_p_mean": torch.nan}

        mi = cache.mask_edge_idx
        if (mi is None) or (not isinstance(mi, torch.Tensor)) or (mi.numel() == 0):
            zero = z_pos_edge_full.sum() * 0.
            return zero, {"mgcl_pos_logit_mean": torch.nan, "mgcl_neg_logit_mean": torch.nan,
                          "mgcl_pos_p_mean": torch.nan}

        mi = mi.view(-1).to(device=z_pos_edge_full.device, dtype=torch.long)

        T = getattr(self.mgcl_module, "temperature", None)
        if T is None:
            T = float(getattr(self.hparams, "mgcl_temperature", 0.2))
        T = max(float(T), 1e-6)

        z_pos_m = z_pos_edge_full.index_select(0, mi)
        z_pos_m = F.normalize(z_pos_m, p=2, dim=-1)
        logit_pos = self.mgcl_module.logits(z_pos_m).view(-1).to(torch.float32) / T
        log_denom = logit_pos.clone()

        neg_logits_sum = torch.zeros((), device=logit_pos.device, dtype=torch.float32)
        neg_cnt = 0
        fallback_cnt = 0
        has_negative = torch.zeros_like(logit_pos, dtype=torch.bool)

        num_neg = max(1, int(getattr(self, "mgcl_num_neg", 1)))
        mask_lrscore_idx = getattr(cache, "mask_lrscore_edge_idx", None)

        for k in range(num_neg):
            with torch.no_grad():
                # Use a shallow clone so the clean batch remains unchanged.
                b_neg = self._shallow_clone_for_neg(batch_clean)
                b_neg = self._make_mgcl_negative_batch(b_neg, mi, neg_k=k)
                valid = b_neg.mgcl_negative_valid.index_select(0, mi)
                fallback_cnt += int(b_neg.mgcl_negative_fallback.index_select(0, mi).sum().item())

            if not bool(valid.any()):
                continue
            has_negative |= valid

            self._ensure_edge_attr(b_neg)

            b_neg, _ = self.edge_masker.apply_mask_fixed(
                b_neg,
                mi,
                mask_lrscore_idx=mask_lrscore_idx,
            )

            out_neg = self.encoder.encode(b_neg)
            z_neg_edge_full = out_neg["edge"]

            z_neg_m = z_neg_edge_full.index_select(0, mi)
            z_neg_m = F.normalize(z_neg_m, p=2, dim=-1)
            logit_neg = self.mgcl_module.logits(z_neg_m).view(-1).to(torch.float32) / T

            # Unavailable negatives must not enter another event's denominator.
            log_denom = torch.logaddexp(log_denom, logit_neg.masked_fill(~valid, -torch.inf))
            neg_logits_sum = neg_logits_sum + logit_neg.detach()[valid].sum()
            neg_cnt += int(valid.sum().item())

        # Positives without any legal negative have no contrastive target.
        loss_vec = (log_denom - logit_pos)[has_negative]
        sampling_aux = {
            "mgcl_negative_valid_rate": logit_pos.new_tensor(neg_cnt / (num_neg * mi.numel())),
            "mgcl_negative_fallback_rate": logit_pos.new_tensor(fallback_cnt / (num_neg * mi.numel())),
            "mgcl_skipped_positive_rate": (~has_negative).float().mean().detach(),
        }
        if loss_vec.numel() == 0:
            zero = z_pos_edge_full.sum() * 0.
            return zero, {
                "mgcl_pos_logit_mean": zero.detach(), "mgcl_neg_logit_mean": zero.detach(),
                "mgcl_pos_p_mean": zero.detach(), **sampling_aux,
            }

        if bool(getattr(self.hparams, "mgcl_balance_lrid", False)) and hasattr(batch_clean, "lr_ids") and isinstance(
                batch_clean.lr_ids, torch.Tensor):
            V = int(self.lr_table.size(0)) if isinstance(getattr(self, "lr_table", None), torch.Tensor) else 0
            if V > 0:
                lr_m = batch_clean.lr_ids.index_select(0, mi[has_negative]).long().clamp(min=0)
                counts = torch.bincount(lr_m, minlength=V).to(loss_vec.dtype)
                alpha = float(getattr(self.hparams, "mgcl_balance_alpha", 0.5))
                w = (counts[lr_m].clamp(min=1.0) ** (-alpha))
                w = w / w.mean().clamp(min=1e-6)
                mgcl_loss = (loss_vec * w.detach()).mean()
            else:
                mgcl_loss = loss_vec.mean()
        else:
            mgcl_loss = loss_vec.mean()

        mgcl_pos = logit_pos.detach()[has_negative].mean()
        mgcl_neg = (neg_logits_sum / max(neg_cnt, 1)).to(dtype=mgcl_pos.dtype)
        mgcl_pos_p = torch.exp((logit_pos - log_denom)[has_negative]).detach().mean()

        aux = {"mgcl_pos_logit_mean": mgcl_pos, "mgcl_neg_logit_mean": mgcl_neg,
               "mgcl_pos_p_mean": mgcl_pos_p, **sampling_aux}
        return mgcl_loss, aux

    def training_step(self, batch, batch_idx):
        if self.dgi_module is not None:
            dgi_loss, aux = self.dgi_module(
                batch,
                encoder=self.encoder,
                bilin=self.bilin,
                ensure_edge_attr=self._ensure_edge_attr,
            )
        else:
            dgi_loss = torch.zeros((), device=batch.edge_index.device, dtype=torch.float32)
            aux = {}

        total_loss = self.dgi_loss_weight * dgi_loss
        bs = int(getattr(batch, "num_graphs", 1))
        self.log("train_dgi_loss", dgi_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=bs)

        if (self.edge_masker is not None) and (self.mgcl_module is not None):
            b_pos = batch.clone()
            self._ensure_edge_attr(b_pos)
            b_pos, cache = self.edge_masker.apply_mask(b_pos)
            out_pos = self.encoder.encode(b_pos)
            z_pos_edge = out_pos["edge"]

            mgcl_loss, mgcl_aux = self._mgcl_loss_streaming_edges(
                batch_clean=batch,
                b_pos0=batch,
                b_pos_masked=b_pos,
                z_pos_edge_full=z_pos_edge,
                cache=cache,
            )

            eff_w = float(self.mask_loss_weight)
            if int(getattr(self, "mask_warmup_epochs", 0)) > 0:
                frac = float(self.current_epoch) / float(self.mask_warmup_epochs)
                frac = min(max(frac, 0.0), 1.0)
                eff_w = eff_w * frac

            total_loss = total_loss + eff_w * mgcl_loss
            self.log("train_mgcl_loss", mgcl_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=bs)
            self.log("train_mask_loss", mgcl_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=bs)
            self.log("mask_weight_eff", eff_w, on_step=False, on_epoch=True, sync_dist=True, batch_size=bs)
            # Weight fractions by masked-event count, not by graph count.
            masked_count = max(1, int(cache.mask_edge_idx.numel()))
            for name in ("mgcl_negative_valid_rate", "mgcl_negative_fallback_rate", "mgcl_skipped_positive_rate"):
                if name in mgcl_aux:
                    self.log(name, mgcl_aux[name], on_step=False, on_epoch=True,
                             sync_dist=True, batch_size=masked_count)

            try:
                self.log("mgcl_pos_logit_mean", mgcl_aux.get("mgcl_pos_logit_mean", torch.nan), on_step=False,
                         on_epoch=True, sync_dist=True, batch_size=bs)
                self.log("mgcl_neg_logit_mean", mgcl_aux.get("mgcl_neg_logit_mean", torch.nan), on_step=False,
                         on_epoch=True, sync_dist=True, batch_size=bs)
                self.log("mgcl_pos_p_mean", mgcl_aux.get("mgcl_pos_p_mean", torch.nan), on_step=False, on_epoch=True,
                         sync_dist=True, batch_size=bs)
            except Exception:
                pass

        self.log("train_total_loss", total_loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True,
                 batch_size=bs)

        try:
            self.log("pos_logit_mean", aux.get("pos_logit_mean", torch.nan), on_step=False, on_epoch=True,
                     sync_dist=True, batch_size=bs)
            self.log("neg_logit_mean", aux.get("neg_logit_mean", torch.nan), on_step=False, on_epoch=True,
                     sync_dist=True, batch_size=bs)
        except Exception:
            pass

        return total_loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)


class EdgeChunkDataset(Dataset):
    def __init__(self, full_graph: Data, edge_chunk_size: int):
        super().__init__()
        if not isinstance(full_graph, Data):
            raise TypeError("full_graph must be torch_geometric.data.Data")
        if not hasattr(full_graph, "edge_index") or not isinstance(full_graph.edge_index, torch.Tensor):
            raise AttributeError("full_graph.edge_index is required")
        self.g = full_graph
        self.edge_chunk_size = max(int(edge_chunk_size), 1)
        self.E = int(full_graph.edge_index.size(1))
        self.n = (self.E + self.edge_chunk_size - 1) // self.edge_chunk_size

        self._x = getattr(full_graph, "x", None)
        if not isinstance(self._x, torch.Tensor):
            raise AttributeError("full_graph.x is required")

        self._pos = getattr(full_graph, "pos", None)
        if not isinstance(self._pos, torch.Tensor):
            self._pos = getattr(full_graph, "spatial_pos", None)
        if not isinstance(self._pos, torch.Tensor):
            self._pos = getattr(full_graph, "coords", None)

        self._lr_ids = getattr(full_graph, "lr_ids", None)
        if not isinstance(self._lr_ids, torch.Tensor):
            raise AttributeError("full_graph.lr_ids is required")

        self._lr_ids_raw = getattr(full_graph, "lr_ids_raw", None)
        if not isinstance(self._lr_ids_raw, torch.Tensor):
            self._lr_ids_raw = None

        self._lr_score_input = _get_lr_score_input(full_graph)
        if not isinstance(self._lr_score_input, torch.Tensor):
            raise AttributeError("full_graph must have lr_score_input")

        self._distw = getattr(full_graph, "dist_weight_ij", None)
        if self._distw is None:
            self._distw = getattr(full_graph, "spatial_w", None)

        self._expr_lr = getattr(full_graph, "mgcl_expr_qnorm_lrgenes", None)
        self._ligmap = getattr(full_graph, "mgcl_lrid2lig_localcol", None)
        self._recmap = getattr(full_graph, "mgcl_lrid2rec_localcol", None)
        self._active_lrgenes = getattr(full_graph, "mgcl_active_lrgenes", None)

        self._dw_mode = getattr(full_graph, "mgcl_dist_weight_mode", None)
        self._dw_sigma = getattr(full_graph, "mgcl_dist_sigma", None)
        self._dw_eps = getattr(full_graph, "mgcl_dist_epsilon", None)
        self._dw_th = getattr(full_graph, "mgcl_dist_threshold", None)
        self._dw_clamp = getattr(full_graph, "mgcl_dist_clamp_to_threshold", None)

    def __len__(self):
        return self.n

    def __getitem__(self, i: int) -> Data:
        if i < 0 or i >= self.n:
            raise IndexError(i)
        s = i * self.edge_chunk_size
        t = min((i + 1) * self.edge_chunk_size, self.E)
        eids = torch.arange(s, t, dtype=torch.long)

        ei = self.g.edge_index[:, eids]
        nodes, inv = torch.unique(ei.reshape(-1), sorted=True, return_inverse=True)
        ei_sub = inv.view(2, -1)

        sg = Data()
        sg.x = self._x[nodes].contiguous()
        sg.edge_index = ei_sub.contiguous()

        sg.node_global_idx = nodes.contiguous()
        sg.edge_global_idx = eids.contiguous()

        sg.mgcl_aux_is_global = False
        if isinstance(self._expr_lr, torch.Tensor):
            sg.mgcl_expr_qnorm_lrgenes = self._expr_lr[nodes].contiguous()
        if isinstance(self._active_lrgenes, torch.Tensor):
            sg.mgcl_active_lrgenes = self._active_lrgenes[nodes].contiguous()
        if isinstance(self._ligmap, torch.Tensor):
            sg.mgcl_lrid2lig_localcol = self._ligmap
        if isinstance(self._recmap, torch.Tensor):
            sg.mgcl_lrid2rec_localcol = self._recmap

        if self._dw_mode is not None:
            sg.mgcl_dist_weight_mode = self._dw_mode
        if self._dw_sigma is not None:
            sg.mgcl_dist_sigma = float(self._dw_sigma)
        if self._dw_eps is not None:
            sg.mgcl_dist_epsilon = float(self._dw_eps)
        if self._dw_th is not None:
            sg.mgcl_dist_threshold = float(self._dw_th)
        if self._dw_clamp is not None:
            sg.mgcl_dist_clamp_to_threshold = bool(self._dw_clamp)

        if isinstance(self._pos, torch.Tensor):
            sg.pos = self._pos[nodes].to(dtype=torch.float32).contiguous()
            sg.coords = sg.pos
            sg.spatial_pos = sg.pos

        sg.lr_ids = self._lr_ids[eids].contiguous()
        sg._lr_ids_standardized = True
        if self._lr_ids_raw is not None and self._lr_ids_raw.numel() == self._lr_ids.numel():
            sg.lr_ids_raw = self._lr_ids_raw[eids].contiguous()

        _set_lr_score_input(sg, self._lr_score_input[eids].contiguous())

        if isinstance(self._distw, torch.Tensor):
            if self._distw.dim() == 2 and self._distw.size(0) == self.E:
                sg.dist_weight_ij = self._distw[eids, :].contiguous()
            elif self._distw.dim() == 1 and self._distw.numel() == self.E:
                sg.dist_weight_ij = self._distw[eids].contiguous()

        return sg


def infer_edge_scores_and_confidence_subgraphs(
        module: DGILightning,
        full_graph: Data,
        subgraphs_dataset,
        gate_trace=None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Aggregate raw logits over the full candidate set, then compute V2 once.

    The second returned array is V2 confidence. Missing enabled-branch coverage
    is an error, and never falls back to the other discriminator.
    """
    module.eval()
    device = next(module.parameters()).device

    E = int(full_graph.edge_index.size(1))
    if E == 0:
        raise ValueError("Inference requires a nonempty complete candidate set")
    score_sum = torch.zeros((E,), device=device, dtype=torch.float32)
    score_cnt = torch.zeros((E,), device=device, dtype=torch.float32)
    mgcl_sum = torch.zeros((E,), device=device, dtype=torch.float32)
    mgcl_cnt = torch.zeros((E,), device=device, dtype=torch.float32)

    use_dgi = bool(getattr(module, "use_dgi", True))
    use_mgcl = bool(getattr(module, "use_mask_module", False))
    if use_mgcl and (getattr(module, "mgcl_module", None) is None or
                     getattr(module, "edge_masker", None) is None):
        raise ValueError("MGCL is enabled but its discriminator or masker is missing")

    loader = GeoDataLoader(subgraphs_dataset, batch_size=1, shuffle=False)

    with torch.no_grad():
        for sg in loader:
            sg = sg.to(device)
            module._ensure_edge_attr(sg)

            if gate_trace is not None:
                gate_trace.arm_final()
            out = module.encoder.encode(sg)
            z_edge = out["edge"]
            s_graph = out["graph"]
            gid = out["edge_graph_id"].long()
            s_match = s_graph[gid]

            if hasattr(sg, "edge_global_idx") and torch.is_tensor(sg.edge_global_idx):
                eg = sg.edge_global_idx.view(-1).long()
            else:
                raise RuntimeError("Inference subgraph missing edge_global_idx.")
            if eg.numel() != z_edge.size(0) or bool(((eg < 0) | (eg >= E)).any()):
                raise ValueError("Inference edge_global_idx does not match the complete candidate set")

            if use_dgi:
                score_raw = module.bilin(z_edge, s_match).view(-1).to(torch.float32)
                score_sum.index_add_(0, eg, score_raw)
                score_cnt.index_add_(0, eg, torch.ones_like(score_raw))

            if use_mgcl:
                masker = module.edge_masker
                mgcl = module.mgcl_module

                e_sub = int(sg.edge_index.size(1))
                all_idx = torch.arange(e_sub, device=device, dtype=torch.long)

                chunk_arg = int(getattr(module, "infer_mask_chunk_size", 0))
                cap = int(getattr(module, "infer_mask_chunk_cap", 50000))
                if chunk_arg > 0:
                    chunk = max(1, chunk_arg)
                else:
                    p_mask = float(getattr(masker, "mask_rate", 0.15))
                    chunk = max(1, int(round(p_mask * e_sub)))
                    if cap > 0:
                        chunk = min(chunk, cap)

                for s in range(0, e_sub, chunk):
                    cidx = all_idx[s:s + chunk]

                    b2 = sg.clone()
                    module._ensure_edge_attr(b2)

                    ms_idx = cidx.new_zeros((0,), dtype=torch.long)
                    p_lr = float(getattr(masker, "mask_lrscore_rate", 0.0))
                    if p_lr >= 1.0:
                        ms_idx = cidx
                    elif p_lr > 0.0:
                        step = max(1, int(round(1.0 / p_lr)))
                        ms_idx = cidx[torch.arange(cidx.numel(), device=device) % step == 0]

                    b2, cache2 = masker.apply_mask_fixed(b2, cidx, mask_lrscore_idx=ms_idx)
                    if cache2.mask_edge_idx.numel() == 0:
                        continue

                    out2 = module.encoder.encode(b2)
                    z2 = out2["edge"]
                    z_m = z2.index_select(0, cache2.mask_edge_idx)
                    z_m = F.normalize(z_m, p=2, dim=-1)
                    T = getattr(mgcl, "temperature", None)
                    if T is None:
                        T = float(getattr(getattr(module, "hparams", None), "mgcl_temperature", 0.2))
                    T = max(float(T), 1e-6)
                    
                    logit_m = mgcl.logits(z_m).view(-1).to(torch.float32)

                    eg_m = eg.index_select(0, cache2.mask_edge_idx)
                    mgcl_sum.index_add_(0, eg_m, logit_m)
                    mgcl_cnt.index_add_(0, eg_m, torch.ones_like(logit_m))

    coverage = {"n_events": E}
    for name, counts, enabled in (("dgi", score_cnt, use_dgi), ("mgcl", mgcl_cnt, use_mgcl)):
        missing = torch.where(counts == 0)[0]
        coverage[name] = {"enabled": enabled, "covered_events": int((counts > 0).sum().item()),
                          "missing_events": int(missing.numel()) if enabled else 0,
                          "first_missing_event_indices": missing[:20].cpu().tolist() if enabled else [],
                          "min_visits": int(counts.min().item()), "max_visits": int(counts.max().item())}
    module.last_inference_coverage = coverage
    for name in ("dgi", "mgcl"):
        if coverage[name]["enabled"] and coverage[name]["missing_events"]:
            raise ValueError(f"{name.upper()}: {coverage[name]['missing_events']}/{E} uncovered events; "
                             f"first indices={coverage[name]['first_missing_event_indices']}; "
                             "cross-branch substitution is forbidden")
    score_np = (score_sum / score_cnt.clamp(min=1)).cpu().numpy() if use_dgi else None
    mgcl_np = (mgcl_sum / mgcl_cnt.clamp(min=1)).cpu().numpy() if use_mgcl else None
    scores = compute_scores(score_np, mgcl_np, n_events=E,
                            dgi_enabled=use_dgi, mgcl_enabled=use_mgcl)

    ei = full_graph.edge_index.detach().cpu().numpy()
    src_np = ei[0].astype(np.int64)
    dst_np = ei[1].astype(np.int64)

    return (
        scores["dgi_logit"],
        scores["confidence_v2"],
        mgcl_np,
        src_np,
        dst_np,
    )
