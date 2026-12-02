# esa/edge_dgi.py
from __future__ import annotations

import copy
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data


def _get_lr_score_input(obj):
    """Read the scalar LR expression input."""
    v = getattr(obj, "lr_score_input", None)
    if v is None:
        v = getattr(obj, "lr_scores", None)
    return v


def _set_lr_score_input(obj, v):
    """Set the scalar LR expression input and its graph alias."""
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

    Node features are randomly permuted within each graph.
    """

    @staticmethod
    def _clone_batch(batch: Data) -> Data:
        try:
            return batch.clone()
        except Exception:
            return copy.copy(batch)

    @staticmethod
    def _corrupt_node_features(batch: Data) -> Data:
        """Shuffle node features within each graph while keeping its structure fixed."""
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

        neg_batch = self._corrupt_node_features(self._clone_batch(batch))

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
