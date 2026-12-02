# modeling/run_logging.py
import json
import time
import numpy as np
import torch
import pytorch_lightning as pl


def set_global_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RunLoggerCallback(pl.Callback):
    def __init__(self, args_dict: dict, resources=None):
        super().__init__()
        self.args_dict = dict(args_dict)
        self.resources = resources
        self._t_fit0 = None
        self._t_epoch0 = None
        self._global_max_alloc = 0
        self._global_max_reserved = 0

    @staticmethod
    def _now() -> float:
        return time.perf_counter()

    @staticmethod
    def _fmt_seconds(sec: float) -> str:
        sec = float(sec)
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = sec - 3600 * h - 60 * m
        return f"{h:02d}:{m:02d}:{s:06.3f}"

    @staticmethod
    def _to_float(x):
        if x is None:
            return float("nan")
        if isinstance(x, (float, int)):
            return float(x)
        if isinstance(x, torch.Tensor):
            try:
                x = x.detach()
                if x.numel() == 1:
                    return float(x.cpu().item())
                return float(x.mean().cpu().item())
            except Exception:
                return float("nan")
        try:
            return float(x)
        except Exception:
            return float("nan")

    @staticmethod
    def _get_metric(trainer, key: str):
        m = getattr(trainer, "callback_metrics", {}) or {}
        if key in m:
            return m.get(key)
        m2 = getattr(trainer, "logged_metrics", {}) or {}
        return m2.get(key, None)

    def on_fit_start(self, trainer, pl_module):
        self._t_fit0 = self._now()
        try:
            print("[params]", json.dumps(self.args_dict, ensure_ascii=False, sort_keys=True), flush=True)
        except Exception:
            print("[params]", self.args_dict, flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                if self.resources is not None:
                    self.resources.capture_cuda()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        self._t_epoch0 = self._now()

    def on_train_epoch_end(self, trainer, pl_module):
        if not getattr(trainer, "is_global_zero", True):
            return

        epoch = int(getattr(trainer, "current_epoch", 0)) + 1
        max_epochs = int(getattr(trainer, "max_epochs", 0) or 0)

        total = self._to_float(self._get_metric(trainer, "train_total_loss"))
        dgi = self._to_float(self._get_metric(trainer, "train_dgi_loss"))
        mgcl = self._to_float(self._get_metric(trainer, "train_mgcl_loss"))
        if not np.isfinite(mgcl):
            mgcl = self._to_float(self._get_metric(trainer, "train_mask_loss"))

        dgi_pos = self._to_float(self._get_metric(trainer, "pos_logit_mean"))
        dgi_neg = self._to_float(self._get_metric(trainer, "neg_logit_mean"))
        mgcl_pos = self._to_float(self._get_metric(trainer, "mgcl_pos_logit_mean"))
        mgcl_neg = self._to_float(self._get_metric(trainer, "mgcl_neg_logit_mean"))
        mgcl_p = self._to_float(self._get_metric(trainer, "mgcl_pos_p_mean"))
        negative_valid_rate = self._to_float(self._get_metric(trainer, "mgcl_negative_valid_rate"))
        negative_fallback_rate = self._to_float(self._get_metric(trainer, "mgcl_negative_fallback_rate"))
        skipped_positive_rate = self._to_float(self._get_metric(trainer, "mgcl_skipped_positive_rate"))

        mem_epoch_alloc = float("nan")
        mem_epoch_resv = float("nan")
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                a = int(torch.cuda.max_memory_allocated())
                self._global_max_alloc = max(self._global_max_alloc, a)
                mem_epoch_alloc = a / (1024 ** 3)
            except Exception:
                pass
            try:
                if hasattr(torch.cuda, "max_memory_reserved"):
                    r = int(torch.cuda.max_memory_reserved())
                    self._global_max_reserved = max(self._global_max_reserved, r)
                    mem_epoch_resv = r / (1024 ** 3)
            except Exception:
                pass

        dt = self._now() - (self._t_epoch0 or self._now())
        if self.resources is not None:
            self.resources.capture_cuda()
            self.resources.data["epochs"].append({
                "epoch": epoch, "wall_time_seconds": dt,
                "gpu_peak_allocated_bytes": int(round(mem_epoch_alloc * 1024**3)) if np.isfinite(mem_epoch_alloc) else None,
                "gpu_peak_reserved_bytes": int(round(mem_epoch_resv * 1024**3)) if np.isfinite(mem_epoch_resv) else None,
            })
            self.resources.flush()

        print(
            f"[epoch] {epoch}/{max_epochs} "
            f"total={total:.6g} dgi={dgi:.6g} mgcl={mgcl:.6g} "
            f"| dgi_pos={dgi_pos:.6g} dgi_neg={dgi_neg:.6g} "
            f"| mgcl_pos={mgcl_pos:.6g} mgcl_neg={mgcl_neg:.6g} mgcl_pos_p={mgcl_p:.6g} "
            f"| neg_valid_rate={negative_valid_rate:.6g} skipped_pos_rate={skipped_positive_rate:.6g} "
            f"neg_fallback_rate={negative_fallback_rate:.6g} "
            f"| epoch_time={self._fmt_seconds(dt)} "
            f"| epoch_max_alloc_GB={mem_epoch_alloc:.3f} epoch_max_reserved_GB={mem_epoch_resv:.3f}",
            flush=True
        )

    def on_fit_end(self, trainer, pl_module):
        if not getattr(trainer, "is_global_zero", True):
            return
        dt = self._now() - (self._t_fit0 or self._now())
        if torch.cuda.is_available():
            print(
                "[mem] "
                f"global_max_alloc_GB={self._global_max_alloc / (1024 ** 3):.3f} "
                f"global_max_reserved_GB={self._global_max_reserved / (1024 ** 3):.3f}",
                flush=True
            )
        print(f"[time] total_fit_time={self._fmt_seconds(dt)}", flush=True)
