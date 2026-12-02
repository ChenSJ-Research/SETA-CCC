# esa/edge_dgi.py
from __future__ import annotations

import copy
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data


def _get_lr_score_input(obj):
    """Prefer lr_score_input; fall back to legacy lr_scores."""
    v = getattr(obj, "lr_score_input", None)
    if v is None:
        v = getattr(obj, "lr_scores", None)
    return v


def _set_lr_score_input(obj, v):
    """Set both names for compatibility."""
    try:
        setattr(obj, "lr_score_input", v)
    except Exception:
        pass
    try:
        setattr(obj, "lr_scores", v)
    except Exception:
        pass


class EdgeDGI(nn.Module):
    """
    Edge-level DGI wrapper for ESA-style encoders.

    Expects:
      encoder.encode(batch) -> dict with keys:
        - "edge": [E, D]
        - "graph": [G, D]
        - "edge_graph_id": [E]  (edge -> which graph in batch)
      bilin(z_edge, s_graph_matched) -> [E] logits

    Corrupt modes:
      - "lr_dist_shuffle": shuffle LR and distance fields
      - "lr_shuffle": shuffle (lr_ids, lr_scores) only; keep dist fields
      - "node_feat_shuffle": shuffle node features (and PE) within graphs
    """

    def __init__(
            self,
            *,
            dgi_corrupt: str = "lr_dist_shuffle",
            contrastive: bool = True,
    ):
        super().__init__()
        self.dgi_corrupt = str(dgi_corrupt)
        self.contrastive = bool(contrastive)
        self.bce = nn.BCEWithLogitsLoss()

    @staticmethod
    def _clone_batch(batch: Data) -> Data:
        try:
            return batch.clone()
        except Exception:
            return copy.copy(batch)

    @staticmethod
    def _corrupt_node_features(batch: Data) -> Data:
        """Shuffle node features (and PE if present). Keeps structure fixed."""
        if (not hasattr(batch, "x")) or (batch.x is None) or (not isinstance(batch.x, torch.Tensor)):
            return batch
        x = batch.x
        N = int(x.size(0))
        if N <= 1:
            return batch

        batch_vec = getattr(batch, "batch", None)
        if (batch_vec is None) or (not isinstance(batch_vec, torch.Tensor)) or (batch_vec.numel() != N):
            perm = torch.randperm(N, device=x.device)
        else:
            perm = torch.empty(N, dtype=torch.long, device=x.device)
            for gid in torch.unique(batch_vec, sorted=True):
                idx = (batch_vec == gid).nonzero(as_tuple=False).view(-1)
                if idx.numel() <= 1:
                    perm[idx] = idx
                else:
                    perm[idx] = idx[torch.randperm(idx.numel(), device=x.device)]

        batch.x = x[perm]

        # also permute PE-like tensors if present
        for key in ("pestat_LapPE", "pestat_RRWP", "pos_enc", "node_pe"):
            if hasattr(batch, key):
                t = getattr(batch, key)
                if isinstance(t, torch.Tensor) and (t.size(0) == N):
                    setattr(batch, key, t[perm])
        return batch

    @staticmethod
    def _corrupt_edge_bundle(
        batch: Data,
        *,
        shuffle_dist: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Data:
        """Shuffle LR (and optionally distance) attributes across edges."""
        if not hasattr(batch, "lr_ids"):
            return batch

        lr_ids = getattr(batch, "lr_ids", None)
        lr_scores = _get_lr_score_input(batch)
        lr_mask = getattr(batch, "lr_mask", None)

        if not isinstance(lr_ids, torch.Tensor):
            return batch

        E = int(lr_ids.size(0))
        if E <= 1:
            return batch

        perm = torch.randperm(E, device=lr_ids.device, generator=generator)

        batch.lr_ids = lr_ids[perm]
        if isinstance(lr_scores, torch.Tensor) and int(lr_scores.size(0)) == E:
            _set_lr_score_input(batch, lr_scores[perm])
        if isinstance(lr_mask, torch.Tensor) and int(lr_mask.size(0)) == E:
            batch.lr_mask = lr_mask[perm]

        if not shuffle_dist:
            return batch

        def _permute_edge_tensor(t: torch.Tensor) -> torch.Tensor:
            if (not isinstance(t, torch.Tensor)) or (t.numel() == 0):
                return t
            if int(t.size(0)) != E:
                return t
            return t[perm]

        dw = getattr(batch, "dist_weight_ij", None)
        sw = getattr(batch, "spatial_w", None)

        if isinstance(dw, torch.Tensor):
            batch.dist_weight_ij = _permute_edge_tensor(dw)
        if isinstance(sw, torch.Tensor):
            batch.spatial_w = _permute_edge_tensor(sw)

        # mirror missing fields
        if (not isinstance(getattr(batch, "dist_weight_ij", None), torch.Tensor)) and isinstance(getattr(batch, "spatial_w", None), torch.Tensor):
            batch.dist_weight_ij = batch.spatial_w
        if (not isinstance(getattr(batch, "spatial_w", None), torch.Tensor)) and isinstance(getattr(batch, "dist_weight_ij", None), torch.Tensor):
            batch.spatial_w = batch.dist_weight_ij

        for k in ("dist_raw_ij", "dist_bin", "edge_bin", "edge_bins"):
            t = getattr(batch, k, None)
            if isinstance(t, torch.Tensor) and (t.numel() > 0) and (int(t.size(0)) == E):
                setattr(batch, k, t[perm])

        return batch

    @staticmethod
    def _match_graph_summary(out: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        z_edge = out["edge"]
        s_graph = out["graph"]
        gid = out["edge_graph_id"].long()
        s_match = s_graph[gid]
        return z_edge, s_match

    def forward(
        self,
        batch: Data,
        *,
        encoder,
        bilin: nn.Module,
        ensure_edge_attr: Callable[[Data], None],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
          loss, aux
        aux contains positive/negative logit means for training diagnostics.
        """
        # ---- positive ----
        ensure_edge_attr(batch)
        out_pos = encoder.encode(batch)
        z_pos, s_match_pos = self._match_graph_summary(out_pos)
        pos_logit = bilin(z_pos, s_match_pos).view(-1)

        if not self.contrastive:
            loss = -pos_logit.mean()
            return loss, {"pos_logit_mean": pos_logit.mean().detach()}

        # ---- negative ----
        neg_batch = self._clone_batch(batch)
        mode = str(self.dgi_corrupt)

        if mode == "lr_dist_shuffle":
            neg_batch = self._corrupt_edge_bundle(neg_batch, shuffle_dist=True)
        elif mode == "lr_shuffle":
            neg_batch = self._corrupt_edge_bundle(neg_batch, shuffle_dist=False)
        elif mode == "node_feat_shuffle":
            neg_batch = self._corrupt_node_features(neg_batch)
        else:
            raise ValueError(
                f"[EdgeDGI] Unknown dgi_corrupt={mode!r}. "
                "Use one of: ['lr_dist_shuffle', 'lr_shuffle', 'node_feat_shuffle']"
            )

        ensure_edge_attr(neg_batch)
        out_neg = encoder.encode(neg_batch)
        z_neg = out_neg["edge"]
        neg_graph_id = out_neg["edge_graph_id"].long()
        s_match_pos_for_neg = out_pos["graph"][neg_graph_id]
        neg_logit = bilin(z_neg, s_match_pos_for_neg).view(-1)

        logits = torch.cat([pos_logit, neg_logit], dim=0)
        labels = torch.cat([torch.ones_like(pos_logit), torch.zeros_like(neg_logit)], dim=0)
        loss = F.binary_cross_entropy_with_logits(logits, labels)

        aux = {
            "pos_logit_mean": pos_logit.mean().detach(),
            "neg_logit_mean": neg_logit.mean().detach(),
        }
        return loss, aux
