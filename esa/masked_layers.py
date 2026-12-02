import torch
import admin_torch

from torch import nn
from torch.nn import functional as F
from utils.norm_layers import BN, LN
from esa.mha import SAB, PMA
from esa.mlp_utils import SmallMLP


def _edge_adjacency_from_edge_index(sub_ei: torch.Tensor) -> torch.Tensor:
    """
    Build ESA shared-endpoint adjacency for directed edge tokens.

    Directed edges e1=(u,v) and e2=(x,y) are adjacent when they share a
    source, share a target, or the source of either edge is the target of the
    other edge. ``sub_ei`` has shape [2, m], and the returned boolean matrix
    has shape [m, m]. True means that the two edge tokens can attend to one
    another.
    """
    src, dst = sub_ei[0], sub_ei[1]  # [m]

    # Expand to [m, m] for pairwise comparisons.
    src_i = src.view(-1, 1)   # rows
    src_j = src.view(1, -1)   # columns
    dst_i = dst.view(-1, 1)
    dst_j = dst.view(1, -1)

    # 1) Same source.
    same_src = src_i.eq(src_j)

    # 2) Same target.
    same_dst = dst_i.eq(dst_j)

    # 3) Source of the row edge equals target of the column edge.
    src_eq_dst = src_i.eq(dst_j)

    # 4) Target of the row edge equals source of the column edge.
    dst_eq_src = dst_i.eq(src_j)

    # Any shared endpoint makes the pair adjacent.
    Eadj = same_src | same_dst | src_eq_dst | dst_eq_src

    # A token is not its own structural neighbor.
    Eadj.fill_diagonal_(False)
    return Eadj



# ----------------------------
# Node-level adjacency (placeholder; project uses edge-tokens path)
# ----------------------------
@torch.no_grad()
def get_adj_mask_from_edge_index_node(
    edge_index: torch.Tensor,
    batch_size: int,
    max_items: int,                  # Current-batch K_eff = X.shape[1].
    batch_mapping: torch.Tensor,     # Node graph IDs; node mode normally has N entries.
    xformers_or_torch_attn: str,
    use_bfloat16: bool = True,
    device: str | torch.device = "cuda:0",
):
    """Return a fully visible block mask for the optional node-token path."""
    if xformers_or_torch_attn != "xformers":
        raise ValueError("Explicit torch attention is disabled (C02); select xformers.")
    B = batch_size
    K = int(max_items)

    dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    mask = torch.zeros((B, K, K), dtype=dtype, device=device)       # 0 = visible
    mask[:] = -1e9
    for b in range(B):
        mask[b, :K, :K] = 0

    return mask.unsqueeze(1)  # [B,1,K,K]


# ----------------------------
# Edge-level adjacency (STRUCTURALLY SPARSE, size bounded by K_eff)
#@torch.no_grad()
def get_adj_mask_from_edge_index_edge(
    edge_index: torch.Tensor,        # [2, E_total] for all edges in this batch.
    batch_size: int,                 # B
    max_items: int,                  # Actual K for this batch, bounded by ESA.forward.
    batch_mapping: torch.Tensor,     # [N_nodes_total] -> graph_id
    xformers_or_torch_attn: str,
    use_bfloat16: bool = True,
    device: str | torch.device | None = None,
):
    """Return an additive [B, 1, K_eff, K_eff] structural attention mask.

    For each graph, only the first ``m_b`` rows and columns contain real edge
    tokens. Structurally adjacent pairs receive zero bias and all other pairs
    are blocked. The explicit boolean SDPA branch is intentionally disabled.
    """
    if xformers_or_torch_attn != "xformers":
        raise ValueError("Explicit torch attention is disabled (C02); select xformers.")
    device = device or edge_index.device
    B = int(batch_size)
    K_eff = int(max_items)
    assert K_eff > 0, "max_items(K_eff) must be > 0"

    dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    neg_inf = torch.finfo(torch.float32).min if not use_bfloat16 else -1e4
    mask = torch.full((B, K_eff, K_eff), neg_inf, dtype=dtype, device=device)

    # Assign each edge to the graph containing its source node.
    edge_batch_mapping = batch_mapping.index_select(0, edge_index[0])  # [E_total]

    for b in range(B):
        eid = (edge_batch_mapping == b).nonzero(as_tuple=True)[0]      # Batch-global edge IDs.
        m = int(eid.numel())
        if m == 0:
            continue

        m_b = min(m, K_eff)                       # Build only the real-token sub-block.
        sub_ei = edge_index[:, eid[:m_b]]         # [2, m_b]
        Eadj = _edge_adjacency_from_edge_index(sub_ei)  # [m_b, m_b] bool

        fill_value = mask.min().item()
        blk = mask.new_full((m_b, m_b), fill_value)
        blk[Eadj] = 0
        mask[b, :m_b, :m_b] = blk

    return mask.unsqueeze(1)  # [B, 1, K_eff, K_eff]


# ----------------------------
# Blocks
# ----------------------------
def _with_padding_key_mask(attn_bias, token_mask, query_length, reference):
    """Block padding keys with an additive bias of the actual query/key shape."""
    if attn_bias is None:
        # Materialize query rows too: xformers does not broadcast a singleton
        # query dimension, and PMA's seed count differs from the event count.
        attn_bias = reference.new_zeros(
            (reference.size(0), 1, query_length, token_mask.size(1))
        )
    return attn_bias.masked_fill(~token_mask[:, None, None, :], float("-inf"))


class SABComplete(nn.Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        num_heads,
        dropout,
        idx,
        norm_type,
        use_mlp=False,
        mlp_hidden_size=64,
        mlp_type="standard",
        node_or_edge="edge",
        xformers_or_torch_attn="xformers",
        residual_dropout=0,
        set_max_items=0,
        use_bfloat16=True,
        num_mlp_layers=3,
        pre_or_post="pre",
        num_layers_for_residual=0,
        use_mlp_ln=False,
        mlp_dropout=0,
    ):
        super().__init__()

        self.dim_in = dim_in
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.use_mlp = use_mlp
        self.idx = idx
        self.mlp_hidden_size = mlp_hidden_size
        self.node_or_edge = node_or_edge
        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.residual_dropout = residual_dropout
        self.set_max_items = set_max_items
        self.use_bfloat16 = use_bfloat16
        self.num_mlp_layers = num_mlp_layers
        self.pre_or_post = pre_or_post

        if self.pre_or_post == "post":
            self.residual_attn = admin_torch.as_module(num_layers_for_residual)
            self.residual_mlp  = admin_torch.as_module(num_layers_for_residual)

        if dim_in != dim_out:
            self.proj_1 = nn.Linear(dim_in, dim_out)

        self.sab = SAB(dim_in, dim_out, num_heads, dropout, xformers_or_torch_attn)

        if self.idx != 2:
            bn_dim = self.set_max_items
        else:
            bn_dim = 32

        if norm_type == "LN":
            if self.pre_or_post == "post":
                self.norm = LN(dim_out, num_elements=self.set_max_items) if self.idx != 2 else LN(dim_out)
            else:
                self.norm = LN(dim_in,  num_elements=self.set_max_items) if self.idx != 2 else LN(dim_in)
        else:
            self.norm = BN(bn_dim)

        self.mlp_type = mlp_type
        if self.use_mlp:
            if self.mlp_type != "standard":
                raise ValueError("The release model supports only standard MLP blocks")
            self.mlp = SmallMLP(
                in_dim=dim_out, out_dim=dim_out, inter_dim=mlp_hidden_size,
                dropout_p=mlp_dropout, num_layers=num_mlp_layers, use_ln=use_mlp_ln
            )

        if norm_type == "LN":
            self.norm_mlp = LN(dim_out, num_elements=self.set_max_items) if self.idx != 2 else LN(dim_out)
        else:
            self.norm_mlp = BN(bn_dim)

    def forward(self, inp):
        X, edge_index, batch_mapping, max_items, adj_mask = inp[:5]
        token_mask = inp[5] if len(inp) > 5 else None

        if self.pre_or_post == "pre":
            X = self.norm(X)

        # Only MAB (idx == 1) uses the structural mask. Decoder SAB does not.
        attn_bias = adj_mask if self.idx == 1 else None
        if token_mask is not None:
            attn_bias = _with_padding_key_mask(attn_bias, token_mask, X.size(1), X)
        out_attn = self.sab(X, attn_bias)

        if out_attn.shape[-1] != X.shape[-1]:
            X = self.proj_1(X)

        if self.pre_or_post == "pre":
            out = X + out_attn
        else:
            out = self.residual_attn(X, out_attn)
            out = self.norm(out)

        if self.use_mlp:
            if self.pre_or_post == "pre":
                out_mlp = self.norm_mlp(out)
                out_mlp = self.mlp(out_mlp)
                if out.shape[-1] == out_mlp.shape[-1]:
                    out = out + out_mlp
            else:
                out_mlp = self.mlp(out)
                if out.shape[-1] == out_mlp.shape[-1]:
                    out = self.residual_mlp(out, out_mlp)
                out = self.norm_mlp(out)

        if self.residual_dropout > 0:
            out = F.dropout(out, p=self.residual_dropout)

        if token_mask is not None:
            out = out.masked_fill(~token_mask[:, :, None], 0)

        return out, edge_index, batch_mapping, max_items, adj_mask, *inp[5:]


class PMAComplete(nn.Module):
    def __init__(
        self,
        dim_hidden,
        num_heads,
        num_outputs,
        norm_type,
        dropout=0,
        use_mlp=False,
        mlp_hidden_size=64,
        mlp_type="standard",
        xformers_or_torch_attn="xformers",
        set_max_items=0,
        use_bfloat16=True,
        num_mlp_layers=3,
        pre_or_post="pre",
        num_layers_for_residual=0,   # Retained for interface compatibility; unused here.
        residual_dropout=0,
        use_mlp_ln=False,
        mlp_dropout=0,
    ):
        super().__init__()
        self.use_mlp = use_mlp
        self.mlp_hidden_size = mlp_hidden_size
        self.num_heads = num_heads
        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.set_max_items = set_max_items
        self.use_bfloat16 = use_bfloat16
        self.residual_dropout = residual_dropout
        self.num_mlp_layers = num_mlp_layers
        self.pre_or_post = pre_or_post
        self.mlp_type = mlp_type

        # PMA pools with ``num_outputs`` learned seeds.
        self.pma = PMA(dim_hidden, num_heads, num_outputs, dropout, xformers_or_torch_attn)

        # Normalization.
        if norm_type == "LN":
            self.norm = LN(dim_hidden)
            self.norm_mlp = LN(dim_hidden)
        else:
            # For [B, K, D] tensors, set_max_items supplies BN's sequence length.
            self.norm = BN(self.set_max_items if self.set_max_items > 0 else 32)
            self.norm_mlp = BN(self.set_max_items if self.set_max_items > 0 else 32)

        # Optional MLP.
        if self.use_mlp:
            if self.mlp_type != "standard":
                raise ValueError("The release model supports only standard MLP blocks")
            self.mlp = SmallMLP(
                in_dim=dim_hidden, out_dim=dim_hidden, inter_dim=mlp_hidden_size,
                dropout_p=mlp_dropout, num_layers=num_mlp_layers, use_ln=use_mlp_ln
            )

    def forward(self, inp):
        """Pool event tokens while preserving the SABComplete tuple interface.

        Input ``X`` has shape [B, K, D]. The pooled seed representation ``Z``
        has shape [B, num_outputs, D].
        """
        X, edge_index, batch_mapping, max_items, adj_mask = inp[:5]
        token_mask = inp[5] if len(inp) > 5 else None

        # Match SABComplete's pre-norm or post-norm convention.
        if self.pre_or_post == "pre":
            X_in = self.norm(X)
        else:
            X_in = X

        # PMA uses seed->event attention: exclude padding, without applying the
        # event->event structural mask to the seeds.
        pool_bias = None
        if token_mask is not None:
            pool_bias = _with_padding_key_mask(
                None, token_mask, self.pma.S.size(1), X_in
            )
        Z = self.pma(X_in, pool_bias)  # [B, num_outputs, D]

        # Optional MLP and residual connection.
        if self.use_mlp:
            if self.pre_or_post == "pre":
                Z_mlp = self.norm_mlp(Z)
                Z_mlp = self.mlp(Z_mlp)
                if Z_mlp.shape == Z.shape:
                    Z = Z + Z_mlp
            else:
                Z_mlp = self.mlp(Z)
                if Z_mlp.shape == Z.shape:
                    Z = Z + Z_mlp
                Z = self.norm_mlp(Z)

        if self.residual_dropout > 0:
            Z = F.dropout(Z, p=self.residual_dropout)

        if len(inp) > 5:
            # Every output seed is valid. The event masks no longer apply to
            # decoder self-attention after this pooling step.
            return Z, edge_index, batch_mapping, max_items, None, None
        return Z, edge_index, batch_mapping, max_items, adj_mask



class ESA(nn.Module):
    def __init__(
        self,
        num_outputs,
        dim_output,
        dim_hidden,
        num_heads,
        layer_types,
        node_or_edge="edge",
        xformers_or_torch_attn="xformers",
        pre_or_post="pre",
        norm_type="LN",
        sab_dropout=0.0,
        mab_dropout=0.0,
        pma_dropout=0.0,
        residual_dropout=0.0,
        pma_residual_dropout=0.0,
        use_mlps=False,
        mlp_hidden_size=64,
        num_mlp_layers=2,
        mlp_type="gated_mlp",
        mlp_dropout=0.0,
        use_mlp_ln=False,
        set_max_items=0,
        use_bfloat16=True,
    ):
        super().__init__()

        assert len(layer_types) == len(dim_hidden) and len(layer_types) == len(num_heads)

        self.dim_hidden = dim_hidden
        self.num_heads = num_heads
        self.layer_types = layer_types
        self.node_or_edge = node_or_edge
        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.pre_or_post = pre_or_post
        self.norm_type = norm_type
        self.sab_dropout = sab_dropout
        self.mab_dropout = mab_dropout
        self.pma_dropout = pma_dropout
        self.residual_dropout = residual_dropout
        self.pma_residual_dropout = pma_residual_dropout
        self.use_mlps = use_mlps
        self.mlp_hidden_size = mlp_hidden_size
        self.num_mlp_layers = num_mlp_layers
        self.mlp_type = mlp_type
        self.mlp_dropout = mlp_dropout
        self.use_mlp_ln = use_mlp_ln
        self.set_max_items = set_max_items
        self.use_bfloat16 = use_bfloat16

        layer_tracker = 0
        self.encoder = []
        pma_encountered = False
        dim_pma = -1
        has_pma = "P" in self.layer_types

        for lt in self.layer_types:
            layer_in_dim = dim_hidden[layer_tracker]
            layer_num_heads = num_heads[layer_tracker]

            if lt != "P":
                layer_out_dim = dim_hidden[layer_tracker + 1] if has_pma else dim_hidden[layer_tracker]
            else:
                layer_out_dim = -1

            if lt == "S" and not pma_encountered:
                self.encoder.append(
                    SABComplete(
                        layer_in_dim, layer_out_dim, layer_num_heads,
                        idx=0, dropout=sab_dropout,
                        node_or_edge=self.node_or_edge,
                        xformers_or_torch_attn=self.xformers_or_torch_attn,
                        pre_or_post=self.pre_or_post,
                        residual_dropout=self.residual_dropout,
                        use_mlp=self.use_mlps,
                        mlp_hidden_size=self.mlp_hidden_size,
                        mlp_dropout=self.mlp_dropout,
                        num_mlp_layers=self.num_mlp_layers,
                        use_mlp_ln=self.use_mlp_ln,
                        norm_type=self.norm_type,
                        mlp_type=self.mlp_type,
                        set_max_items=self.set_max_items,
                        use_bfloat16=self.use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                    )
                )
                print(f"Added encoder SAB ({layer_in_dim}, {layer_out_dim}, {layer_num_heads})")

            if lt == "M" and not pma_encountered:
                self.encoder.append(
                    SABComplete(
                        layer_in_dim, layer_out_dim, layer_num_heads,
                        idx=1, dropout=mab_dropout,
                        node_or_edge=self.node_or_edge,
                        xformers_or_torch_attn=self.xformers_or_torch_attn,
                        pre_or_post=self.pre_or_post,
                        residual_dropout=self.residual_dropout,
                        use_mlp=self.use_mlps,
                        mlp_hidden_size=self.mlp_hidden_size,
                        mlp_dropout=self.mlp_dropout,
                        num_mlp_layers=self.num_mlp_layers,
                        use_mlp_ln=self.use_mlp_ln,
                        norm_type=self.norm_type,
                        mlp_type=self.mlp_type,
                        set_max_items=self.set_max_items,
                        use_bfloat16=self.use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                    )
                )
                print(f"Added encoder MAB ({layer_in_dim}, {layer_out_dim}, {layer_num_heads})")

            if lt == "P":
                pma_encountered = True
                dim_pma = layer_in_dim
                self.decoder = [
                    PMAComplete(
                        layer_in_dim, layer_num_heads, num_outputs,
                        dropout=self.pma_dropout,
                        residual_dropout=self.pma_residual_dropout,
                        xformers_or_torch_attn=self.xformers_or_torch_attn,
                        pre_or_post=self.pre_or_post,
                        use_mlp=self.use_mlps,
                        mlp_hidden_size=self.mlp_hidden_size,
                        mlp_dropout=self.mlp_dropout,
                        num_mlp_layers=self.num_mlp_layers,
                        use_mlp_ln=self.use_mlp_ln,
                        norm_type=self.norm_type,
                        mlp_type=self.mlp_type,
                        set_max_items=self.set_max_items,
                        use_bfloat16=self.use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                    )
                ]
                print(f"Added decoder PMA ({layer_in_dim}, {layer_num_heads})")

            if lt == "S" and pma_encountered:
                self.decoder.append(
                    SABComplete(
                        layer_in_dim, layer_out_dim, layer_num_heads,
                        idx=2, dropout=sab_dropout,
                        node_or_edge=self.node_or_edge,
                        xformers_or_torch_attn=self.xformers_or_torch_attn,
                        pre_or_post=self.pre_or_post,
                        residual_dropout=self.residual_dropout,
                        use_mlp=self.use_mlps,
                        mlp_hidden_size=self.mlp_hidden_size,
                        mlp_dropout=self.mlp_dropout,
                        num_mlp_layers=self.num_mlp_layers,
                        use_mlp_ln=self.use_mlp_ln,
                        norm_type=self.norm_type,
                        mlp_type=self.mlp_type,
                        set_max_items=self.set_max_items,
                        use_bfloat16=self.use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                    )
                )
                print(f"Added decoder SAB ({layer_in_dim}, {layer_out_dim}, {layer_num_heads})")

            if lt != "P":
                layer_tracker += 1

        self.encoder = nn.Sequential(*self.encoder)
        if pma_encountered:
            self.decoder = nn.Sequential(*self.decoder)

        self.decoder_linear = nn.Linear(dim_hidden[-1], dim_output, bias=True)

        if has_pma and dim_hidden[0] != dim_pma:
            self.out_proj = nn.Linear(dim_hidden[0], dim_pma)
            self.dim_pma = dim_pma

    def forward(self, X, edge_index, batch_mapping, num_max_items, return_tokens: bool = False,
                token_mask: torch.Tensor | None = None):
        # X: [B,K,D] (densified)
        B, K_eff = X.shape[0], X.shape[1]

        valid_tokens = None
        if B > 1:
            # C05: enable padding handling only for an actual multi-graph batch.
            # Single-graph inputs retain the original attention computation.
            if token_mask is None:
                item_graph_id = (batch_mapping.index_select(0, edge_index[0])
                                 if self.node_or_edge == "edge" else batch_mapping)
                counts = torch.bincount(item_graph_id, minlength=B)
                token_mask = torch.arange(K_eff, device=X.device)[None, :] < counts[:, None]
            if token_mask.dtype != torch.bool or tuple(token_mask.shape) != (B, K_eff):
                raise ValueError("token_mask must be boolean with shape [batch_size, token_count]")
            token_mask = token_mask.to(X.device)
            if not bool(token_mask.any(dim=1).all()):
                raise ValueError("Multi-graph ESA requires at least one real token per graph")
            if not bool(token_mask.all()):
                valid_tokens = token_mask
                X = X.masked_fill(~valid_tokens[:, :, None], 0)

        if self.node_or_edge == "edge":
            adj_mask = get_adj_mask_from_edge_index_edge(
                edge_index=edge_index,
                batch_size=B,
                max_items=K_eff,
                batch_mapping=batch_mapping,
                xformers_or_torch_attn=self.xformers_or_torch_attn,
                use_bfloat16=self.use_bfloat16,
                device=X.device,
            )
        else:
            adj_mask = get_adj_mask_from_edge_index_node(
                edge_index=edge_index,
                batch_size=B,
                max_items=K_eff,
                batch_mapping=batch_mapping,
                xformers_or_torch_attn=self.xformers_or_torch_attn,
                use_bfloat16=self.use_bfloat16,
                device=X.device,
            )

        encoder_input = (X, edge_index, batch_mapping, num_max_items, adj_mask)
        if valid_tokens is not None:
            encoder_input = (*encoder_input, valid_tokens)
        enc = self.encoder(encoder_input)[0]

        if hasattr(self, "dim_pma") and self.dim_hidden[0] != self.dim_pma:
            X = self.out_proj(X)

        enc = enc + X
        if valid_tokens is not None:
            enc = enc.masked_fill(~valid_tokens[:, :, None], 0)

        if hasattr(self, "decoder"):
            decoder_input = (enc, edge_index, batch_mapping, num_max_items, adj_mask)
            if valid_tokens is not None:
                decoder_input = (*decoder_input, valid_tokens)
            out = self.decoder(decoder_input)[0]
            out = out.mean(dim=1)
        else:
            out = enc

        graph_out = F.mish(self.decoder_linear(out))

        if return_tokens:
            return graph_out, enc

        return graph_out
