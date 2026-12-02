import torch
import math
import pytorch_lightning as pl

from torch import nn
from torch_geometric.utils import to_dense_batch
from typing import List

from utils.norm_layers import LN
from esa.masked_layers import ESA
from esa.mlp_utils import SmallMLP

def nearest_multiple_of_8(n):
    return math.ceil(n / 8) * 8


class Estimator(pl.LightningModule):
    def __init__(
        self,
        num_features: int,
        graph_dim: int,
        edge_dim: int,
        xformers_or_torch_attn: str = "xformers",
        hidden_dims: List[int] = None,
        num_heads: int = None,
        sab_dropout: float = 0.0,
        mab_dropout: float = 0.0,
        pma_dropout: float = 0.0,
        num_pma_seeds: int = 32,
        apply_attention_on: str = "edge",
        layer_types: List[str] = None,
        use_mlps: bool = False,
        set_max_items: int = 0,
        mlp_hidden_size: int = 64,
        mlp_type: str = "standard",
        attn_residual_dropout: float = 0.0,
        norm_type: str = "LN",
        use_bfloat16: bool = True,
        num_mlp_layers: int = 3,
        pre_or_post: str = "post",
        pma_residual_dropout: float = 0,
        use_mlp_ln: bool = False,
        mlp_dropout: float = 0,
    ):
        super().__init__()
        if norm_type != "LN" or apply_attention_on != "edge" or pre_or_post != "post":
            raise ValueError("SETA-CCC uses edge attention with post-layer normalization (LN).")

        self.graph_dim = graph_dim
        self.edge_dim = edge_dim

        self.num_features = num_features
        self.mlp_hidden_size = mlp_hidden_size
        self.norm_type = norm_type
        self.set_max_items = set_max_items
        self.num_pma_seeds = num_pma_seeds
        self.use_mlp_ln = use_mlp_ln
        self.pre_or_post = pre_or_post
        self.mlp_dropout = mlp_dropout

        self.use_mlps = use_mlps
        self.mlp_type = mlp_type
        self.attn_residual_dropout = attn_residual_dropout
        self.pma_residual_dropout = pma_residual_dropout
        self.use_bfloat16 = use_bfloat16
        self.layer_types = layer_types


        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.hidden_dims = hidden_dims
        self.num_heads = num_heads
        self.sab_dropout = sab_dropout
        self.mab_dropout = mab_dropout
        self.pma_dropout = pma_dropout
        self.apply_attention_on = apply_attention_on
        self.num_mlp_layers = num_mlp_layers

        norm_fn = LN

        in_dim = self.num_features
        in_dim = in_dim * 2
        if self.edge_dim is not None:
            in_dim += self.edge_dim

        if self.mlp_type != "standard":
            raise ValueError("The release model supports only standard MLP blocks")
        self.node_edge_mlp = SmallMLP(
            in_dim=in_dim,
            inter_dim=128,
            out_dim=self.hidden_dims[0],
            use_ln=False,
            dropout_p=0,
            num_layers=self.num_mlp_layers,
        )

        self.mlp_norm = norm_fn(self.hidden_dims[0])

        st_args = dict(
            num_outputs=self.num_pma_seeds,
            dim_output=self.graph_dim,
            xformers_or_torch_attn=self.xformers_or_torch_attn,
            dim_hidden=self.hidden_dims,
            num_heads=self.num_heads,
            sab_dropout=self.sab_dropout,
            mab_dropout=self.mab_dropout,
            pma_dropout=self.pma_dropout,
            use_mlps=self.use_mlps,
            mlp_hidden_size=self.mlp_hidden_size,
            mlp_type=self.mlp_type,
            norm_type=self.norm_type,
            node_or_edge=self.apply_attention_on,
            residual_dropout=self.attn_residual_dropout,
            set_max_items=nearest_multiple_of_8(self.set_max_items + 1),
            use_bfloat16=self.use_bfloat16,
            layer_types=self.layer_types,
            num_mlp_layers=self.num_mlp_layers,
            pre_or_post=self.pre_or_post,
            pma_residual_dropout=self.pma_residual_dropout,
            use_mlp_ln=self.use_mlp_ln,
            mlp_dropout=self.mlp_dropout,
        )

        self.st_fast = ESA(**st_args)

        self.event_gate = None
        self.edge_proj = nn.Linear(self.hidden_dims[0], self.graph_dim)

        # Retain this checkpoint tensor and its initialization RNG consumption.
        # CE encoding bypasses it; removing it changes later discriminator initialization.
        self.output_mlp = nn.Linear(self.graph_dim, 1)

    def encode(self, batch):
        dev = self.edge_proj.weight.device

        x: torch.Tensor = batch.x.to(dev, non_blocking=True)
        edge_index: torch.Tensor = batch.edge_index.to(dev, non_blocking=True)
        if hasattr(batch, "batch") and (batch.batch is not None):
            batch_mapping: torch.Tensor = batch.batch.to(dev, non_blocking=True)
        else:
            if hasattr(batch, "x") and isinstance(batch.x, torch.Tensor):
                N = batch.x.size(0)
            else:
                N = int(batch.edge_index.max().item()) + 1
            batch_mapping = torch.zeros(N, dtype=torch.long, device=dev)
        edge_attr: torch.Tensor | None = getattr(batch, "edge_attr", None)
        if edge_attr is not None:
            edge_attr = edge_attr.to(dev, dtype=x.dtype, non_blocking=True)

        src, dst = edge_index[0], edge_index[1]
        source = x.index_select(0, src)
        target = x.index_select(0, dst)
        h = torch.cat((source, target), dim=1)
        if (self.edge_dim is not None) and (edge_attr is not None):
            h = torch.cat((h, edge_attr), dim=1)

        h = h.to(device=dev, dtype=self.node_edge_mlp.mlp[0].weight.dtype, non_blocking=True)
        h = self.node_edge_mlp(h)

        edge_gid = batch_mapping.index_select(0, src)
        num_graphs = int(edge_gid.max().item()) + 1 if edge_gid.numel() > 0 else 1
        per_graph_E = torch.bincount(edge_gid, minlength=num_graphs)
        kmax = int(per_graph_E.max().item()) if per_graph_E.numel() > 0 else 1

        K = max(1, kmax)
        tokens, token_mask = to_dense_batch(
            h,
            edge_gid,
            fill_value=0,
            max_num_nodes=K,
        )

        graph_emb, zL_dense = self.st_fast(
            tokens,
            edge_index,
            batch_mapping,
            num_max_items=K,
            return_tokens=True,
            token_mask=token_mask,
        )

        edge_pos = torch.empty_like(edge_gid)
        for g in range(num_graphs):
            idx = (edge_gid == g).nonzero(as_tuple=False).view(-1)
            edge_pos[idx] = torch.arange(idx.numel(), device=dev, dtype=torch.long)

        zL = zL_dense[edge_gid, edge_pos]
        mixed = self.event_gate(h, zL) if self.event_gate is not None else zL
        z_edge = self.edge_proj(mixed)

        # DGI requires event and graph embeddings in the same space.
        assert z_edge.size(1) == graph_emb.size(1) == self.graph_dim

        return {
            "edge": z_edge,
            "graph": graph_emb,
            "edge_graph_id": edge_gid,
        }
