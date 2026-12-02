# esa/edge_mgcl.py (MGCL-only: edge masking + contrastive edge scoring)
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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

    This is the encoder-side part of SpaMask/MGCL style edge masking:
      - Positive edges: the masked true edges (their indices are returned in cache.mask_edge_idx)
      - The model is trained to give these masked edges high probability, while giving corrupted/non-edge samples low probability.
    """

    def __init__(
        self,
        lr_token_embed_dim: int,
        *,
        mask_rate: float = 0.3,
        ignore_index: int = 0,
        mask_lrscore: bool = False,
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
        # Two controls:
        #   - mask_lrscore=True  => mask LRscore for ALL masked edges
        #   - mask_lrscore=False with mask_lrscore_rate in (0,1) => additionally mask LRscore for a small subset
        rate = 1.0 if bool(mask_lrscore) else float(mask_lrscore_rate)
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
    """Masked Graph Contrastive Learning (MGCL) head for edge probability.

    Given ESA event-token embeddings z_edge, train a discriminator D_psi(z_e)
    to assign high score to masked true edges, and low score to corrupted/non-edge samples.

    Output:
      - logits: real-valued scores
      - p: sigmoid(logits) in (0,1), usable as "communication probability" per LR-edge token
    """

    def __init__(
        self,
        z_dim: int,
        *,
        hidden_dim: Optional[int] = None,
        temperature: float = 0.2,
        num_neg: int = 1,
        balance_by_lrid: bool = True,
        balance_alpha: float = 0.5,
        # Effective-number class balancing: w_l is proportional to 1 / E(n_l).
        # E(n) = (1 - beta^n) / (1 - beta). Using balance_alpha as a tempering exponent:
        #   w_l = (1 / E(n_l))^balance_alpha
        cb_beta: float = 0.9999,
        # Weight clipping (applied after mean-normalization, then re-normalized)
        weight_clip_min: float = 0.2,
        weight_clip_max: float = 5.0,
    ):
        super().__init__()
        z_dim = int(z_dim)
        h = int(hidden_dim) if hidden_dim is not None else z_dim
        self.temperature = float(temperature)
        self.num_neg = int(num_neg)
        self.balance_by_lrid = bool(balance_by_lrid)
        self.balance_alpha = float(balance_alpha)

        # Class-balanced weighting controls
        if not (0.0 < cb_beta < 1.0):
            raise ValueError(f"cb_beta must be in (0,1), got {cb_beta}")
        if weight_clip_min <= 0:
            raise ValueError(f"weight_clip_min must be > 0, got {weight_clip_min}")
        if weight_clip_max < weight_clip_min:
            raise ValueError(f"weight_clip_max must be >= weight_clip_min, got {weight_clip_max}")

        self.cb_beta = float(cb_beta)
        self.weight_clip_min = float(weight_clip_min)
        self.weight_clip_max = float(weight_clip_max)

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

    @torch.no_grad()
    def prob(self, z_edge: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(z_edge)).to(torch.float32)

    def _per_sample_weights(self, lr_ids_masked: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Per-edge weights to mitigate LR long-tail frequency bias.

        We use the effective-number (class-balanced) weighting:
            E(n) = (1 - beta^n) / (1 - beta)
            w_class = (1 / E(n))^alpha
        where alpha = self.balance_alpha (tempering; default 0.5 gives inverse-sqrt for small n),
        then normalize to mean 1, apply clipping, and re-normalize to mean 1.
        """
        if (not self.balance_by_lrid) or (lr_ids_masked is None) or (not isinstance(lr_ids_masked, torch.Tensor)) or (lr_ids_masked.numel() == 0):
            return None

        ids = lr_ids_masked.long().view(-1)
        max_id = int(ids.max().item())
        cnt = torch.bincount(ids, minlength=max_id + 1).to(dtype=torch.float32)

        # Effective number: E(n) = (1 - beta^n) / (1 - beta)
        beta = torch.tensor(self.cb_beta, device=cnt.device, dtype=cnt.dtype)
        one_minus_beta = torch.clamp(1.0 - beta, min=1e-12)
        beta_pow_n = torch.pow(beta, cnt)  # beta^n
        eff_num = (1.0 - beta_pow_n) / one_minus_beta  # E(n)

        # Class weight: w = (1/E(n))^alpha (alpha tempers aggressiveness)
        w_class = torch.zeros_like(eff_num)
        nonzero = cnt > 0
        w_class[nonzero] = torch.pow(1.0 / torch.clamp(eff_num[nonzero], min=1.0), self.balance_alpha)

        # Map to per-edge weights
        w = w_class.index_select(0, ids)

        # Normalize mean to 1, clip, then re-normalize
        w = w / torch.clamp(w.mean(), min=1e-8)
        w = torch.clamp(w, min=self.weight_clip_min, max=self.weight_clip_max)
        w = w / torch.clamp(w.mean(), min=1e-8)
        return w


    def infonce_loss(
        self,
        *,
        pos_logits: torch.Tensor,
        neg_logits_list: list[torch.Tensor],
        lr_ids_masked: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """InfoNCE over (1 positive + K negatives) per masked edge."""
        if pos_logits.numel() == 0:
            return torch.tensor(0.0, device=pos_logits.device)

        K = len(neg_logits_list)
        if K <= 0:
            # degenerate: maximize positive logits
            return -pos_logits.mean()

        neg = torch.stack([t.view(-1) for t in neg_logits_list], dim=1)  # [M, K]
        pos = pos_logits.view(-1, 1)                                     # [M, 1]
        logits = torch.cat([pos, neg], dim=1) / max(self.temperature, 1e-6)  # [M, 1+K]

        # manual per-sample CE to allow sample weights
        log_denom = torch.logsumexp(logits, dim=1)
        loss_vec = -(logits[:, 0] - log_denom)

        w = self._per_sample_weights(lr_ids_masked)
        if w is None:
            return loss_vec.mean()
        return (loss_vec * w).sum() / torch.clamp(w.sum(), min=1e-8)

    def loss_from_z(
        self,
        *,
        z_pos_edge: torch.Tensor,
        z_neg_edges: list[torch.Tensor],
        mask_idx: torch.Tensor,
        lr_ids_full: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute MGCL loss using only masked edges.

        Inputs:
          z_pos_edge: [E, D] embeddings from the masked-positive graph
          z_neg_edges: list of [E, D] embeddings from K corrupted graphs
          mask_idx: [M] indices of masked edges (positive set)
          lr_ids_full: [E] lr_ids (optional, for class balancing)
        """
        if (mask_idx is None) or (not isinstance(mask_idx, torch.Tensor)) or (mask_idx.numel() == 0):
            return torch.tensor(0.0, device=z_pos_edge.device), {}

        idx = mask_idx.long().view(-1)
        z_pos = z_pos_edge.index_select(0, idx)
        pos_logits = self.logits(z_pos)

        neg_logits_list = []
        for z_neg_edge in z_neg_edges:
            z_neg = z_neg_edge.index_select(0, idx)
            neg_logits_list.append(self.logits(z_neg))

        lr_ids_masked = None
        if isinstance(lr_ids_full, torch.Tensor) and int(lr_ids_full.numel()) == int(z_pos_edge.size(0)):
            lr_ids_masked = lr_ids_full.index_select(0, idx)

        loss = self.infonce_loss(pos_logits=pos_logits, neg_logits_list=neg_logits_list, lr_ids_masked=lr_ids_masked)

        aux = {
            "mgcl_pos_logit_mean": pos_logits.detach().mean(),
            "mgcl_neg_logit_mean": torch.stack(neg_logits_list).detach().mean() if len(neg_logits_list) > 0 else torch.tensor(float("nan"), device=pos_logits.device),
            "mgcl_pos_p_mean": torch.sigmoid(pos_logits.detach()).mean(),
        }
        return loss, aux
