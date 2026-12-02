"""Deterministic, sparse event-gate sampling on the native clean encode path."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from torch.nn import functional as F


def record_initialization(module, out_dir):
    common = hashlib.sha256()
    gate_names = []
    for name, value in sorted(module.state_dict().items()):
        if name.startswith("encoder.event_gate."):
            gate_names.append(name)
            continue
        tensor = value.detach().cpu().contiguous()
        common.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}\n".encode())
        common.update(tensor.numpy().tobytes())
    receipt = {
        "common_state_sha256": common.hexdigest(),
        "cpu_rng_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        "gate_state_keys": gate_names,
    }
    (Path(out_dir) / "initialization.json").write_text(json.dumps(receipt, indent=2) + "\n")


class GateTrace(pl.Callback):
    def __init__(self, out_dir, gate):
        self.path = Path(out_dir) / "gate_trace.tsv"
        self.gate = gate
        self.final_samples = []
        self.final_step = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx == 0:
            self.arm("train_clean_pre_first_step", trainer.current_epoch + 1, trainer.global_step)

    def arm(self, phase, epoch, step):
        @torch.no_grad()
        def capture(anchor, correction, alpha):
            self.gate.capture = None
            if len(anchor) == 0:
                return
            indices = torch.arange(min(256, len(anchor)), device=anchor.device)
            indices = indices * len(anchor) // len(indices)
            local = anchor.index_select(0, indices)
            adjustment = correction.index_select(0, indices)
            samples = torch.stack((
                alpha.index_select(0, indices).flatten(),
                adjustment.norm(dim=-1) / (local.norm(dim=-1) + 1e-8),
                F.cosine_similarity(local, adjustment, dim=-1, eps=1e-8),
            )).cpu().numpy()
            if phase == "final_clean":
                self.final_samples.append(samples)
            else:
                self.write(phase, epoch, step, samples)
        self.gate.capture = capture

    def arm_final(self):
        self.arm("final_clean", self.final_epoch, self.final_step)

    def finish(self):
        if self.final_samples:
            self.write("final_clean", self.final_epoch, self.final_step,
                       np.concatenate(self.final_samples, axis=1))

    def write(self, phase, epoch, step, samples):
        row = dict(phase=phase, epoch=epoch, optimizer_step=step, sample_n=samples.shape[1])
        for name, values in zip(("alpha", "correction_to_local", "cosine"), samples):
            row[f"{name}_mean"] = float(values.mean())
            row[f"{name}_sd"] = float(values.std())
            for p, q in zip((0, 5, 25, 50, 75, 95, 100),
                            np.percentile(values, (0, 5, 25, 50, 75, 95, 100))):
                row[f"{name}_p{p:02d}"] = float(q)
        header = not self.path.exists()
        with self.path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row), delimiter="\t")
            if header:
                writer.writeheader()
            writer.writerow(row)
