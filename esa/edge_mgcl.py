# esa/edge_mgcl.py (MGCL-only: edge masking + contrastive edge scoring)
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class MaskCache:
    """Cache returned by apply_mask*() for MGCL masked-edge scoring."""

    mask_edge_idx: torch.Tensor   # (M,)
    mask_lrscore_edge_idx: torch.Tensor  # (Ms,) subset of masked edges where LRscore is also masked
    target_v: torch.Tensor        # (M, d_lr)
    valid_edge: torch.Tensor      # (E,) bool
    saved_v: torch.Tensor         # (M, d_lr)


class EdgeMasker(nn.Module):
    """Lightweight edge masker: masks v_lr (LR id embedding) and optionally LRscore in edge_attr.

    This is the encoder-side part of MGCL edge masking:
      - Positive edges: the masked true edges (their indices are returned in cache.mask_edge_idx)
      - The model is trained to give these masked edges high scores, while giving corrupted/non-edge samples low scores.
    """

    def __init__(
        self,
        lr_token_embed_dim: int,
        *,
        mask_rate: float = 0.3,
        ignore_index: int = 0,
        mask_lrscore_rate: float = 0.0,
        lrscore_index: Optional[int] = None,
    ):
        super().__init__()
        self.d_lr = int(lr_token_embed_dim)
        self.mask_rate = float(mask_rate)
        self.ignore_index = int(ignore_index)

        self.mask_lr_enc_token = nn.Parameter(torch.zeros(1, self.d_lr))
        nn.init.xavier_normal_(self.mask_lr_enc_token)

        # Optionally mask the scalar LRscore (lrscoreinput) that follows the LR embedding block.
        # By default we assume edge_attr = [v_lr(d_lr), lr_scalar(1), dist_feat(1), ...].
        rate = float(mask_lrscore_rate)
        rate = max(0.0, min(1.0, rate))
        self.mask_lrscore_rate = rate
        self.mask_lrscore = rate > 0.0
        self.lrscore_index = int(lrscore_index) if lrscore_index is not None else None
        if self.mask_lrscore:
            self.mask_lrscore_token = nn.Parameter(torch.zeros(1, 1))
            nn.init.normal_(self.mask_lrscore_token, mean=0.0, std=0.02)

    def _compute_valid_edge(self, batch) -> torch.Tensor:
        E = int(batch.edge_attr.size(0))
        lr_ids = getattr(batch, "lr_ids", None)
        if not isinstance(lr_ids, torch.Tensor):
            valid_edge = torch.ones((E,), device=batch.edge_attr.device, dtype=torch.bool)
        else:
            lr_ids = lr_ids.long().view(-1)
            valid_edge = lr_ids.ne(int(self.ignore_index))
            lr_mask = getattr(batch, "lr_mask", None)
            if isinstance(lr_mask, torch.Tensor):
                valid_edge = valid_edge & lr_mask.to(dtype=torch.bool).view(-1)
        return valid_edge

    def apply_mask(self, batch) -> Tuple[object, MaskCache]:
        if not hasattr(batch, "edge_attr") or batch.edge_attr is None:
            raise AttributeError("batch.edge_attr is required before apply_mask()")

        E = int(batch.edge_attr.size(0))
        if E == 0:
            empty = batch.edge_attr.new_zeros((0, self.d_lr))
            cache = MaskCache(
                mask_edge_idx=batch.edge_attr.new_zeros((0,), dtype=torch.long),
                mask_lrscore_edge_idx=batch.edge_attr.new_zeros((0,), dtype=torch.long),
                target_v=empty,
                valid_edge=batch.edge_attr.new_zeros((0,), dtype=torch.bool),
                saved_v=empty,
            )
            return batch, cache

        valid_edge = self._compute_valid_edge(batch)
        prob = torch.rand((E,), device=batch.edge_attr.device)
        mask_edge = (prob < self.mask_rate) & valid_edge
        mask_idx = mask_edge.nonzero(as_tuple=False).view(-1)
        if mask_idx.numel() == 0 and valid_edge.any():
            mask_idx = valid_edge.nonzero(as_tuple=False).view(-1)[:1]
        return self.apply_mask_fixed(batch, mask_idx)

    def apply_mask_fixed(self, batch, mask_idx: torch.Tensor, *, mask_lrscore_idx: Optional[torch.Tensor] = None) -> Tuple[object, MaskCache]:
        if not hasattr(batch, "edge_attr") or batch.edge_attr is None:
            raise AttributeError("batch.edge_attr is required before apply_mask_fixed()")

        E = int(batch.edge_attr.size(0))
        if E == 0:
            empty = batch.edge_attr.new_zeros((0, self.d_lr))
            cache = MaskCache(
                mask_edge_idx=batch.edge_attr.new_zeros((0,), dtype=torch.long),
                mask_lrscore_edge_idx=batch.edge_attr.new_zeros((0,), dtype=torch.long),
                target_v=empty,
                valid_edge=batch.edge_attr.new_zeros((0,), dtype=torch.bool),
                saved_v=empty,
            )
            return batch, cache

        valid_edge = self._compute_valid_edge(batch)

        mask_idx = mask_idx.long().view(-1)
        mask_idx = mask_idx[(mask_idx >= 0) & (mask_idx < E)]
        if mask_idx.numel() == 0:
            empty = batch.edge_attr.new_zeros((0, self.d_lr))
            cache = MaskCache(mask_edge_idx=mask_idx, mask_lrscore_edge_idx=mask_idx.new_zeros((0,), dtype=torch.long), target_v=empty, valid_edge=valid_edge, saved_v=empty)
            return batch, cache

        mask_idx = mask_idx[valid_edge.index_select(0, mask_idx)]
        if mask_idx.numel() == 0:
            empty = batch.edge_attr.new_zeros((0, self.d_lr))
            cache = MaskCache(mask_edge_idx=mask_idx, mask_lrscore_edge_idx=mask_idx.new_zeros((0,), dtype=torch.long), target_v=empty, valid_edge=valid_edge, saved_v=empty)
            return batch, cache

        saved_v = batch.edge_attr.index_select(0, mask_idx)[:, : self.d_lr].clone()
        batch.edge_attr[mask_idx, : self.d_lr] = self.mask_lr_enc_token.expand(mask_idx.numel(), -1)

        # Optionally mask LRscore (scalar lrscoreinput) on a subset of the masked edges.
        mask_lrscore_edge_idx = mask_idx.new_zeros((0,), dtype=torch.long)
        if self.mask_lrscore:
            j = int(self.lrscore_index) if self.lrscore_index is not None else int(self.d_lr)
            if j >= 0 and j < int(batch.edge_attr.size(1)):
                if mask_lrscore_idx is not None:
                    # Use the provided LRscore-masked edge indices (for symmetric masking across views).
                    ms = mask_lrscore_idx.long().view(-1)
                    ms = ms[(ms >= 0) & (ms < E)]
                    # Intersect with mask_idx to avoid masking LRscore on edges whose LRid is not masked.
                    if ms.numel() > 0:
                        try:
                            mask_lrscore_edge_idx = mask_idx[torch.isin(mask_idx, ms)]
                        except Exception:
                            ms_set = set(ms.detach().cpu().tolist())
                            keep = [e for e in mask_idx.detach().cpu().tolist() if e in ms_set]
                            mask_lrscore_edge_idx = torch.tensor(keep, device=batch.edge_attr.device, dtype=torch.long) if len(keep) > 0 else mask_idx.new_zeros((0,), dtype=torch.long)

                else:
                    # Sample a subset from mask_idx according to mask_lrscore_rate.
                    if float(self.mask_lrscore_rate) >= 1.0:
                        mask_lrscore_edge_idx = mask_idx
                    elif float(self.mask_lrscore_rate) > 0.0:
                        p = float(self.mask_lrscore_rate)
                        sel = torch.rand((int(mask_idx.numel()),), device=batch.edge_attr.device) < p
                        mask_lrscore_edge_idx = mask_idx[sel]
                if mask_lrscore_edge_idx.numel() > 0:
                    batch.edge_attr[mask_lrscore_edge_idx, j : j + 1] = self.mask_lrscore_token.expand(mask_lrscore_edge_idx.numel(), 1)

        cache = MaskCache(mask_edge_idx=mask_idx, mask_lrscore_edge_idx=mask_lrscore_edge_idx, target_v=saved_v, valid_edge=valid_edge, saved_v=saved_v)
        return batch, cache


class EdgeMGCL(nn.Module):
    """Discriminator for masked-event contrastive logits.

    The streaming InfoNCE loss and inverse-frequency weights are computed by
    DGILightning. Logits and CE scores are not calibrated probabilities.
    """

    def __init__(
        self,
        z_dim: int,
        *,
        hidden_dim: Optional[int] = None,
        temperature: float = 0.2,
    ):
        super().__init__()
        z_dim = int(z_dim)
        h = int(hidden_dim) if hidden_dim is not None else z_dim
        self.temperature = float(temperature)
        self.disc = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, h),
            nn.ReLU(),
            nn.Linear(h, 1),
        )

    def logits(self, z_edge: torch.Tensor) -> torch.Tensor:
        if z_edge.numel() == 0:
            return z_edge.new_zeros((0,), dtype=torch.float32)
        return self.disc(z_edge).view(-1)
