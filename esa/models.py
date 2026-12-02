import torch
import math
import numpy as np
import pytorch_lightning as pl

from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch
from collections import defaultdict
from typing import Optional, List

from utils.norm_layers import BN, LN
from esa.masked_layers import ESA
from esa.mlp_utils import SmallMLP

# Task names retained by the generic estimator interface.
pept_struct_target_names = [
    "Inertia_mass_a", "Inertia_mass_b", "Inertia_mass_c",
    "Inertia_valence_a", "Inertia_valence_b", "Inertia_valence_c",
    "length_a", "length_b", "length_c", "Spherocity", "Plane_best_fit"
]


def nearest_multiple_of_8(n):
    return math.ceil(n / 8) * 8


class Estimator(pl.LightningModule):
    def __init__(
        self,
        task_type: str,
        num_features: int,
        graph_dim: int,
        edge_dim: int,
        batch_size: int = 32,
        lr: float = 0.001,
        linear_output_size: int = 1,
        scaler=None,
        monitor_loss_name: str = "val_loss",
        xformers_or_torch_attn: str = "xformers",
        hidden_dims: List[int] = None,
        num_heads: int = None,
        num_sabs: int = None,
        sab_dropout: float = 0.0,
        mab_dropout: float = 0.0,
        pma_dropout: float = 0.0,
        num_pma_seeds: int = 32,
        apply_attention_on: str = "edge",
        layer_types: List[str] = None,
        use_mlps: bool = False,
        set_max_items: int = 0,
        regression_loss_fn: str = "mae",
        early_stopping_patience: int = 30,
        optimiser_weight_decay: float = 1e-3,
        mlp_hidden_size: int = 64,
        mlp_type: str = "standard",
        attn_residual_dropout: float = 0.0,
        norm_type: str = "LN",
        triu_attn_mask: bool = False,
        output_save_dir: str = None,
        use_bfloat16: bool = True,
        is_node_task: bool = False,
        train_mask=None,
        val_mask=None,
        test_mask=None,
        posenc: str = None,
        num_mlp_layers: int = 3,
        pre_or_post: str = "pre",
        pma_residual_dropout: float = 0,
        use_mlp_ln: bool = False,
        mlp_dropout: float = 0,
        **kwargs,
    ):
        super().__init__()
        assert task_type in ["binary_classification", "multi_classification", "regression"]

        self.graph_dim = graph_dim
        self.task_type = task_type
        self.edge_dim = edge_dim

        self.num_features = num_features
        self.lr = lr
        self.batch_size = batch_size
        self.scaler = scaler
        self.linear_output_size = linear_output_size
        self.monitor_loss_name = monitor_loss_name
        self.mlp_hidden_size = mlp_hidden_size
        self.norm_type = norm_type
        self.set_max_items = set_max_items
        self.num_pma_seeds = num_pma_seeds
        self.output_save_dir = output_save_dir
        self.is_node_task = is_node_task
        self.use_mlp_ln = use_mlp_ln
        self.pre_or_post = pre_or_post
        self.mlp_dropout = mlp_dropout

        self.use_mlps = use_mlps
        self.early_stopping_patience = early_stopping_patience
        self.optimiser_weight_decay = optimiser_weight_decay
        self.regression_loss_fn = regression_loss_fn
        self.mlp_type = mlp_type
        self.attn_residual_dropout = attn_residual_dropout
        self.pma_residual_dropout = pma_residual_dropout
        self.triu_attn_mask = triu_attn_mask
        self.use_bfloat16 = use_bfloat16
        self.layer_types = layer_types

        self.train_mask = train_mask
        self.val_mask = val_mask
        self.test_mask = test_mask

        # Store model outputs per epoch (for train, valid) or test run; used to compute the reporting metrics
        self.train_output = defaultdict(list)
        self.val_output = defaultdict(list)
        self.val_test_output = defaultdict(list)
        self.test_output = defaultdict(list)

        self.val_preds = defaultdict(list)

        self.test_true = defaultdict(list)
        self.val_true = defaultdict(list)

        # Keep track of how many times we called test
        self.num_called_test = 1

        # Metrics per epoch (for train, valid); for test use above variable to register metrics per test-run
        self.train_metrics = {}
        self.val_metrics = {}
        self.val_test_metrics = {}
        self.test_metrics = {}

        # Holds final graphs embeddings
        self.test_graph_embeddings = defaultdict(list)
        self.val_graph_embeddings = defaultdict(list)
        self.train_graph_embeddings = defaultdict(list)

        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.hidden_dims = hidden_dims
        self.num_heads = num_heads
        self.num_sabs = num_sabs
        self.sab_dropout = sab_dropout
        self.mab_dropout = mab_dropout
        self.pma_dropout = pma_dropout
        self.apply_attention_on = apply_attention_on
        self.posenc = "" if posenc is None else str(posenc).strip().lower()
        if self.posenc not in {"", "none"}:
            raise ValueError("The release Full model does not use positional encodings")

        self.num_mlp_layers = num_mlp_layers

        if self.norm_type == "BN":
            norm_fn = BN
        elif self.norm_type == "LN":
            norm_fn = LN

        if self.apply_attention_on == "node":
            in_dim = self.num_features

            if self.mlp_type != "standard":
                raise ValueError("The release model supports only standard MLP blocks")
            self.node_mlp = SmallMLP(
                in_dim=in_dim,
                inter_dim=128,
                out_dim=self.hidden_dims[0],
                use_ln=False,
                dropout_p=0,
                num_layers=self.num_mlp_layers if self.num_mlp_layers > 1 else self.num_mlp_layers + 1,
            )

        elif self.apply_attention_on == "edge":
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

        # Project contextualized event tokens into graph_dim for contrastive scoring.
        self.event_gate = None
        self.edge_proj = nn.Linear(self.hidden_dims[0], self.graph_dim)  # [D_hidden] -> [graph_dim]

        # Supervised forward() head; self-supervised encode() bypasses it.
        # C07: construct only the Linear that was actually retained.
        self.output_mlp = nn.Linear(self.graph_dim, self.linear_output_size)

    # DGI/MGCL encoding interface for full graphs and spatial subgraphs.
    def encode(self, batch):
        """Return event, graph, and event-to-graph embeddings."""
        # Use a registered parameter to select the model device.
        dev = self.edge_proj.weight.device

        # Required graph tensors.
        x: torch.Tensor = batch.x.to(dev, non_blocking=True)
        edge_index: torch.Tensor = batch.edge_index.to(dev, non_blocking=True)
        # Build a safe node-to-graph mapping.
        if hasattr(batch, "batch") and (batch.batch is not None):
            # GeoDataLoader supplies this mapping during training.
            batch_mapping: torch.Tensor = batch.batch.to(dev, non_blocking=True)
        else:
            # A bare Data object is treated as one graph.
            if hasattr(batch, "x") and isinstance(batch.x, torch.Tensor):
                N = batch.x.size(0)
            else:
                # Fall back to the largest node ID.
                N = int(batch.edge_index.max().item()) + 1
            batch_mapping = torch.zeros(N, dtype=torch.long, device=dev)
        edge_attr: torch.Tensor | None = getattr(batch, "edge_attr", None)
        if edge_attr is not None:
            edge_attr = edge_attr.to(dev, dtype=x.dtype, non_blocking=True)

        # 1) Construct event-token states h with shape [E, hidden_dims[0]].
        src, dst = edge_index[0], edge_index[1]
        source = x.index_select(0, src)
        target = x.index_select(0, dst)
        h = torch.cat((source, target), dim=1)  # [E, 2*node_dim(+posenc)]
        if (self.edge_dim is not None) and (edge_attr is not None):
            # edge_attr already matches the model device and dtype.
            h = torch.cat((h, edge_attr), dim=1)  # [E, 2*node_dim + edge_dim]

        # Match the input to the event MLP parameter device and dtype.
        h = h.to(device=dev, dtype=self.node_edge_mlp.mlp[0].weight.dtype, non_blocking=True)
        h = self.node_edge_mlp(h)  # [E, hidden_dims[0]]

        # 2) Graph ID for each event token.
        edge_gid = batch_mapping.index_select(0, src)  # [E]
        num_graphs = int(edge_gid.max().item()) + 1 if edge_gid.numel() > 0 else 1
        per_graph_E = torch.bincount(edge_gid, minlength=num_graphs)  # [B]
        kmax = int(per_graph_E.max().item()) if per_graph_E.numel() > 0 else 1

        # 3) densify & ESA -> graph emb
        K = max(1, kmax)
        tokens, token_mask = to_dense_batch(
            h,
            edge_gid,
            fill_value=0,
            max_num_nodes=K,
        )  # tokens = Z0_dense, [B,K,H]

        graph_emb, zL_dense = self.st_fast(
            tokens,
            edge_index,
            batch_mapping,
            num_max_items=K,
            return_tokens=True,
            token_mask=token_mask,
        )  # graph_emb: [B, graph_dim], zL_dense: [B,K,H]

        # restore dense token output back to original sparse edge order
        edge_pos = torch.empty_like(edge_gid)
        for g in range(num_graphs):
            idx = (edge_gid == g).nonzero(as_tuple=False).view(-1)
            edge_pos[idx] = torch.arange(idx.numel(), device=dev, dtype=torch.long)

        zL = zL_dense[edge_gid, edge_pos]  # [E,H], contextualized edge tokens
        mixed = self.event_gate(h, zL) if self.event_gate is not None else zL
        z_edge = self.edge_proj(mixed)  # [E,graph_dim]

        # DGI requires event and graph embeddings in the same space.
        assert z_edge.size(1) == graph_emb.size(1) == self.graph_dim

        return {
            "edge": z_edge,
            "graph": graph_emb,
            "edge_graph_id": edge_gid,
        }

    def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            batch_mapping: torch.Tensor,
            edge_attr: torch.Tensor,
            num_max_items: int,
            batch,
    ):
        # Align devices and dtypes.
        dev = self.edge_proj.weight.device
        x = x.to(dev, non_blocking=True)
        edge_index = edge_index.to(dev, non_blocking=True)
        batch_mapping = batch_mapping.to(dev, non_blocking=True)
        if edge_attr is not None:
            edge_attr = edge_attr.to(dev, dtype=x.dtype, non_blocking=True)

        # === ESA ===
        if self.apply_attention_on == "edge":
            src, dst = edge_index[0], edge_index[1]
            source = x.index_select(0, src)
            target = x.index_select(0, dst)
            h = torch.cat((source, target), dim=1)
            if self.edge_dim is not None and edge_attr is not None:
                h = torch.cat((h, edge_attr), dim=1)

            h = h.to(device=dev, dtype=self.node_edge_mlp.mlp[0].weight.dtype, non_blocking=True)
            h = self.node_edge_mlp(h)

            edge_batch_index = batch_mapping.index_select(0, src)
            h, token_mask = to_dense_batch(h, edge_batch_index, fill_value=0, max_num_nodes=num_max_items)
            h = self.st_fast(h, edge_index, batch_mapping, num_max_items=num_max_items,
                             token_mask=token_mask)

        else:  # Optional node-token mode.
            h = self.mlp_norm(self.node_mlp(x.to(dtype=self.node_mlp.mlp[0].weight.dtype)))
            h, dense_batch_index = to_dense_batch(h, batch_mapping, fill_value=0, max_num_nodes=num_max_items)
            h = self.st_fast(h, edge_index, batch_mapping, num_max_items=num_max_items,
                             token_mask=dense_batch_index)
            if self.is_node_task:
                h = h[dense_batch_index]

        predictions = torch.flatten(self.output_mlp(h))
        return predictions

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.optimiser_weight_decay)

        self.monitor_loss_name = "Validation MCC" if "MCC" in self.monitor_loss_name or self.monitor_loss_name == "MCC" else self.monitor_loss_name
        mode = "max" if "MCC" in self.monitor_loss_name else "min"

        opt_dict = {
            "optimizer": opt,
            "monitor": self.monitor_loss_name,
        }

        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode=mode, factor=0.5, patience=self.early_stopping_patience // 2, verbose=True
        )
        if self.monitor_loss_name != "train_loss":
            opt_dict["lr_scheduler"] = sched

        return opt_dict

    def _batch_loss(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        y: Optional[torch.Tensor],
        batch_mapping: Optional[torch.Tensor],
        num_max_items: int,
        edge_attr: Optional[torch.Tensor] = None,
        step_type: Optional[str] = None,
        batch=None,
    ):
        predictions = self.forward(
            x, edge_index, batch_mapping, edge_attr=edge_attr, num_max_items=num_max_items, batch=batch
        )

        if self.task_type == "multi_classification":
            predictions = predictions.reshape(-1, self.linear_output_size)

            # Graph-level task
            if self.train_mask is None:
                task_loss = F.cross_entropy(predictions.squeeze().float(), y.squeeze().long())
            # Node-level task
            else:
                predictions = predictions.squeeze().float()
                y = y.squeeze().long()

                if step_type == "train" and self.train_mask is not None:
                    predictions = predictions[self.train_mask]
                    y = y[self.train_mask]

                if step_type == "validation" and self.val_mask is not None:
                    predictions = predictions[self.val_mask]
                    y = y[self.val_mask]

                if "test" in step_type and self.test_mask is not None:
                    predictions = predictions[self.test_mask]
                    y = y[self.test_mask]

                task_loss = F.cross_entropy(predictions, y)

        elif self.task_type == "binary_classification":
            y = y.view(predictions.shape)
            task_loss = F.binary_cross_entropy_with_logits(predictions.float(), y.float())

        else:
            if self.regression_loss_fn == "mse":
                task_loss = F.mse_loss(torch.flatten(predictions), torch.flatten(y.float()))
            elif self.regression_loss_fn == "mae":
                task_loss = F.l1_loss(torch.flatten(predictions), torch.flatten(y.float()))

        return task_loss, predictions, y

    def _step(self, batch: torch.Tensor, step_type: str):
        assert step_type in ["train", "validation", "test", "validation_test"]

        x, edge_index, y, batch_mapping, edge_attr = batch.x, batch.edge_index, batch.y, batch.batch, batch.edge_attr

        # If global maxima are absent, infer the dense token count from this batch.
        if hasattr(batch, "max_node_global") and hasattr(batch, "max_edge_global"):
            max_node, max_edge = batch.max_node_global, batch.max_edge_global
            base_num_max = max_edge if self.apply_attention_on == "edge" else max_node
            base_num_max = torch.max(base_num_max).item()
            num_max_items = nearest_multiple_of_8(base_num_max + 1)
        else:
            if self.apply_attention_on == "edge":
                src = edge_index[0]
                edge_graph_id = batch_mapping.index_select(0, src)
                num_graphs = int(edge_graph_id.max().item()) + 1 if edge_graph_id.numel() > 0 else 1
                per_graph_E = torch.bincount(edge_graph_id, minlength=num_graphs)
                kmax = int(per_graph_E.max().item()) if per_graph_E.numel() > 0 else 1
                num_max_items = nearest_multiple_of_8(kmax + 1)
            else:
                num_graphs = int(batch_mapping.max().item()) + 1 if batch_mapping.numel() > 0 else 1
                per_graph_N = torch.bincount(batch_mapping, minlength=num_graphs)
                kmax = int(per_graph_N.max().item()) if per_graph_N.numel() > 0 else 1
                num_max_items = nearest_multiple_of_8(kmax + 1)

        task_loss, predictions, y = self._batch_loss(
            x, edge_index, y, batch_mapping, edge_attr=edge_attr, num_max_items=num_max_items, step_type=step_type, batch=batch
        )

        predictions = predictions.detach().squeeze()

        if self.task_type == "regression":
            output = (predictions.cpu(), y.cpu())
        elif "classification" in self.task_type:
            output = (predictions.cpu(), y.cpu())

        if step_type == "train":
            self.train_output[self.current_epoch].append(output)
        elif step_type == "validation":
            self.val_output[self.current_epoch].append(output)
        elif step_type == "validation_test":
            self.val_test_output[self.current_epoch].append(output)
        elif step_type == "test":
            self.test_output[self.num_called_test].append(output)

        return task_loss

    def training_step(self, batch: torch.Tensor, batch_idx: int):
        train_total_loss = self._step(batch, "train")

        if train_total_loss:
            self.log("train_loss", train_total_loss, prog_bar=True)

        return train_total_loss

    def validation_step(self, batch: torch.Tensor, batch_idx: int, dataloader_idx: int = 0):
        if dataloader_idx == 0:
            val_total_loss = self._step(batch, "validation")

            self.log("val_loss", val_total_loss)

            return val_total_loss

        if dataloader_idx == 1:
            val_test_total_loss = self._step(batch, "validation_test")

            self.log("val_test_loss", val_test_total_loss)

            return val_test_total_loss

    def test_step(self, batch: torch.Tensor, batch_idx: int):
        test_total_loss = self._step(batch, "test")

        self.log("test_loss", test_total_loss)

        return test_total_loss

    def _epoch_end_report(self, epoch_outputs, epoch_type):
        def flatten_list_of_tensors(lst):
            try:
                return np.array([item.item() for sublist in lst for item in sublist])
            except:
                return torch.cat(lst, dim=0)

        if self.task_type == "regression":
            y_pred = flatten_list_of_tensors([item[0] for item in epoch_outputs]).reshape(-1, self.linear_output_size)
            y_true = flatten_list_of_tensors([item[1] for item in epoch_outputs]).reshape(-1, self.linear_output_size)
        else:
            if self.batch_size > 1:
                y_pred = torch.cat([item[0] for item in epoch_outputs], dim=0)
                y_true = torch.cat([item[1] for item in epoch_outputs], dim=0)
            else:
                y_pred = torch.cat([item[0].unsqueeze(0) for item in epoch_outputs], dim=0).squeeze()
                y_true = torch.cat([item[1].unsqueeze(0) for item in epoch_outputs], dim=0).squeeze()

        if self.scaler:
            if self.linear_output_size > 1:
                y_pred = self.scaler.inverse_transform(y_pred.reshape(-1, self.linear_output_size))
                y_true = self.scaler.inverse_transform(y_true.reshape(-1, self.linear_output_size))
            else:
                y_pred = self.scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
                y_true = self.scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()

            y_pred = torch.from_numpy(y_pred)
            y_true = torch.from_numpy(y_true)

        if self.task_type == "binary_classification" and self.linear_output_size > 1:
            y_true = y_true.detach().cpu().reshape(-1, self.linear_output_size).long()
            y_pred = y_pred.detach().cpu().reshape(-1, self.linear_output_size)

            metrics = get_cls_metrics_multilabel_pt(y_true, y_pred, self.linear_output_size)

            self.log(f"{epoch_type} AUROC", metrics[0], batch_size=self.batch_size)
            self.log(f"{epoch_type} MCC", metrics[1], batch_size=self.batch_size)
            self.log(f"{epoch_type} Accuracy", metrics[2], batch_size=self.batch_size)
            self.log(f"{epoch_type} F1", metrics[3], batch_size=self.batch_size)

        elif self.task_type == "binary_classification" and self.linear_output_size == 1:
            metrics = get_cls_metrics_binary_pt(y_true, y_pred)

            self.log(f"{epoch_type} AUROC", metrics[0], batch_size=self.batch_size)
            self.log(f"{epoch_type} MCC", metrics[1], batch_size=self.batch_size)
            self.log(f"{epoch_type} Accuracy", metrics[2], batch_size=self.batch_size)
            self.log(f"{epoch_type} F1", metrics[3], batch_size=self.batch_size)

        elif self.task_type == "multi_classification" and self.linear_output_size > 1:
            metrics = get_cls_metrics_multiclass_pt(y_true, y_pred, self.linear_output_size)

            self.log(f"{epoch_type} AUROC", metrics[0], batch_size=self.batch_size)
            self.log(f"{epoch_type} MCC", metrics[1], batch_size=self.batch_size)
            self.log(f"{epoch_type} Accuracy", metrics[2], batch_size=self.batch_size)
            self.log(f"{epoch_type} F1", metrics[3], batch_size=self.batch_size)
            self.log(f"{epoch_type} AP", metrics[4], batch_size=self.batch_size)

        elif self.task_type == "regression":
            if self.linear_output_size != 11:
                metrics = get_regr_metrics_pt(y_true.squeeze(), y_pred.squeeze())

                self.log(f"{epoch_type} R2", metrics["R2"], batch_size=self.batch_size)
                self.log(f"{epoch_type} MAE", metrics["MAE"], batch_size=self.batch_size)
                self.log(f"{epoch_type} RMSE", metrics["RMSE"], batch_size=self.batch_size)
                self.log(f"{epoch_type} SMAPE", metrics["SMAPE"], batch_size=self.batch_size)
            else:
                mae_avg = []
                for idx in range(11):
                    target_name = pept_struct_target_names[idx]
                    metrics = get_regr_metrics_pt(y_true.squeeze()[:, idx], y_pred.squeeze()[:, idx])

                    mae_avg.append(metrics["MAE"])

                    self.log(f"{epoch_type} {target_name} R2", metrics["R2"], batch_size=self.batch_size)
                    self.log(f"{epoch_type} {target_name} MAE", metrics["MAE"], batch_size=self.batch_size)
                    self.log(f"{epoch_type} {target_name} RMSE", metrics["RMSE"], batch_size=self.batch_size)
                    self.log(f"{epoch_type} {target_name} SMAPE", metrics["SMAPE"], batch_size=self.batch_size)

                mae_avg = np.mean(np.array(mae_avg))
                self.log(f"{epoch_type} AVERAGE MAE", mae_avg, batch_size=self.batch_size)

        return metrics, y_pred, y_true

    def on_train_epoch_end(self):
        self.train_metrics[self.current_epoch], y_pred, y_true = self._epoch_end_report(
            self.train_output[self.current_epoch], epoch_type="Train"
        )

        del y_pred
        del y_true
        del self.train_output[self.current_epoch]

    def on_validation_epoch_end(self):
        if len(self.val_output[self.current_epoch]) > 0:
            self.val_metrics[self.current_epoch], y_pred, y_true = self._epoch_end_report(
                self.val_output[self.current_epoch], epoch_type="Validation"
            )

            del y_pred
            del y_true
            del self.val_output[self.current_epoch]

        if len(self.val_test_output[self.current_epoch]) > 0:
            self.val_test_metrics[self.current_epoch], y_pred, y_true = self._epoch_end_report(
                self.val_test_output[self.current_epoch], epoch_type="ValidationTest"
            )

            del y_pred
            del y_true
            del self.val_test_output[self.current_epoch]

    def on_test_epoch_end(self):
        test_outputs_per_epoch = self.test_output[self.num_called_test]
        self.test_metrics[self.num_called_test], y_pred, y_true = self._epoch_end_report(
            test_outputs_per_epoch, epoch_type="Test"
        )
        self.test_output[self.num_called_test] = y_pred
        self.test_true[self.num_called_test] = y_true

        self.num_called_test += 1
