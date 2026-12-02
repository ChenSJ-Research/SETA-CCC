"""Persist run/stage resource measurements without changing model computations.

RSS is sampled for this process and its children. The process-tree RSS sum can
double-count shared pages; it is not system-wide RAM usage. CUDA peaks describe
PyTorch's allocator on the selected device, not all GPU processes or the driver.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import os
import platform
import sys
import threading
import time

import psutil
import torch


def _memory():
    return {
        "cpu_peak_rss_bytes_sampled": None,
        "cpu_peak_process_tree_rss_sum_bytes_sampled": None,
        "gpu_peak_allocated_bytes": None,
        "gpu_peak_reserved_bytes": None,
    }


class ResourceRecorder:
    def __init__(self, output_dir, *, args=None, filename="resource_usage.json",
                 track_cuda=True, sample_interval_seconds=0.1):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / filename
        # Reserve a new report; repeated runs must not overwrite an earlier run.
        while True:
            try:
                with self.path.open("x", encoding="utf-8") as stream:
                    json.dump({"status": "initializing"}, stream)
                break
            except FileExistsError:
                stem, suffix = Path(filename).stem, Path(filename).suffix
                self.path = self.output_dir / f"{stem}_{time.time_ns()}_{os.getpid()}{suffix}"
        self.interval = max(float(sample_interval_seconds), 0.01)
        self._track_cuda = bool(track_cuda and torch.cuda.is_available())
        self._device = None
        self._process = psutil.Process()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._started = None
        self._phase_name = None
        self._phase_started = None
        self._hooks = []
        self.data = {
            "schema_version": 1,
            "status": "initializing",
            "units": {"time": "seconds", "memory": "bytes (divide by 1024**3 for GiB)"},
            "scope": "Current command after argument parsing; excludes interpreter/import startup and separate GMM commands",
            "arguments": dict(args or {}),
            "environment": {
                "python": sys.version.split()[0], "platform": platform.platform(),
                "cpu_model": platform.processor(),
                "cpu_logical_count": psutil.cpu_count(),
                "cpu_physical_count": psutil.cpu_count(logical=False),
                "system_ram_total_bytes": int(psutil.virtual_memory().total),
                "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
                "gpu": None,
            },
            "dataset": {}, "graph_sets": {}, "stages": {}, "epochs": [],
            "attention": {"layers": {}, "backend_calls": {},
                "scope": "SAB is global within each input graph/subgraph; padding masks do not impose spatial locality",
                "shape_note": "Sequence lengths include padding; decoder SAB lengths refer to pooled seeds, not candidate events",
                "cost_note": "Dense pair-slot counts describe input size, not allocated attention-matrix memory"},
            "memory": _memory(), "warnings": [],
            "measurement_notes": [
                "CPU RSS peaks are sampled, including stage boundaries; short-lived peaks may be missed.",
                "Process-tree RSS is a simultaneous sum including DataLoader workers and can double-count shared pages.",
                "OS process-lifetime RSS high-water mark, when available, includes imports and is reported separately.",
                "GPU peaks are PyTorch allocated/reserved memory, including persistent model state; CUDA context and external allocations are excluded.",
                "CUDA is synchronized at stage/epoch boundaries, not at every attention call; timings include light recording overhead.",
            ],
        }

    def _warn(self, text):
        if text not in self.data["warnings"]:
            self.data["warnings"].append(text)

    def __enter__(self):
        self._started = time.perf_counter()
        self.data.update(status="running", started_at_utc=datetime.now(timezone.utc).isoformat())
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    self.data["environment"]["cpu_model"] = line.partition(":")[2].strip()
                    break
        if self._track_cuda:
            self._device = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(self._device)
            self.data["environment"]["gpu"] = {"device_index": self._device, "name": props.name,
                "total_memory_bytes": int(props.total_memory)}
        self._sample_cpu()
        self._thread = threading.Thread(target=self._monitor, name="resource-usage", daemon=True)
        self._thread.start()
        self.flush()
        print(f"[resources] {self.path}", flush=True)
        return self

    @staticmethod
    def _update_peak(target, key, value):
        old = target.get(key)
        target[key] = value if old is None else max(old, value)

    def _sample_cpu(self):
        try:
            rss = int(self._process.memory_info().rss)
            tree_rss = rss
            for child in self._process.children(recursive=True):
                try:
                    tree_rss += int(child.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            with self._lock:
                memories = [self.data["memory"]]
                if self._phase_name is not None:
                    memories.append(self.data["stages"][self._phase_name]["memory"])
                for memory in memories:
                    self._update_peak(memory, "cpu_peak_rss_bytes_sampled", rss)
                    self._update_peak(memory, "cpu_peak_process_tree_rss_sum_bytes_sampled", tree_rss)
        except (psutil.Error, OSError) as exc:
            self._warn(f"CPU memory sampling unavailable: {type(exc).__name__}")

    def _monitor(self):
        while not self._stop.wait(self.interval):
            self._sample_cpu()

    def synchronize(self):
        if self._track_cuda:
            try:
                torch.cuda.synchronize(self._device)
            except RuntimeError as exc:
                self._warn(f"CUDA synchronization failed: {exc}")

    def capture_cuda(self):
        """Call before any other callback resets CUDA's allocator peak counters."""
        if not self._track_cuda:
            return
        try:
            values = {"gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self._device)),
                      "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(self._device))}
            for key, value in values.items():
                self._update_peak(self.data["memory"], key, value)
                if self._phase_name is not None:
                    self._update_peak(self.data["stages"][self._phase_name]["memory"], key, value)
        except RuntimeError as exc:
            self._warn(f"CUDA peak query failed: {exc}")

    def _end_stage(self, status="completed"):
        if self._phase_name is None:
            return
        self.synchronize()
        self.capture_cuda()
        self._sample_cpu()
        elapsed = time.perf_counter() - self._phase_started
        with self._lock:
            self.data["stages"][self._phase_name].update(wall_time_seconds=elapsed, status=status)
            self._phase_name = None

    def start_stage(self, name):
        self._end_stage()
        if name in self.data["stages"]:
            raise ValueError(f"Stage already recorded: {name}")
        self.synchronize()
        if self._track_cuda:
            torch.cuda.reset_peak_memory_stats(self._device)
        with self._lock:
            self._phase_name = name
            self._phase_started = time.perf_counter()
            self.data["stages"][name] = {"status": "running", "memory": _memory()}
        self._sample_cpu()
        self.flush()

    @contextmanager
    def stage(self, name):
        self.start_stage(name)
        try:
            yield
        except BaseException:
            self._end_stage("failed")
            raise
        else:
            self._end_stage()
            self.flush()

    def record_graphs(self, name, graphs):
        counts = [int(g.edge_index.size(1)) for g in graphs]
        self.data["graph_sets"][name] = {
            "graph_count": len(counts), "events_per_graph": counts,
            "sum_events_with_overlap": sum(counts),
            "min_events_per_graph": min(counts, default=0),
            "max_events_per_graph": max(counts, default=0),
            "note": "Subgraphs may overlap; summed events are not the number of unique candidate events",
        }

    def attach_attention(self, encoder):
        """Observe shapes/backend selections only; hooks never read GPU tensor values."""
        for name, layer in encoder.named_modules():
            if layer.__class__.__name__ == "SABComplete":
                kind = {0: "global_event_SAB", 1: "structure_masked_event_attention",
                        2: "global_decoder_seed_SAB"}.get(layer.idx, "self_attention")
                def before(block, inputs, layer_name=name, layer_kind=kind):
                    x = inputs[0][0]
                    b, k, d = map(int, x.shape)
                    stage = self._phase_name or "outside_stage"
                    entry = self.data["attention"]["layers"].setdefault(stage, {}).setdefault(layer_name,
                        {"kind": layer_kind, "calls": 0, "min_sequence_length_including_padding": k,
                         "max_sequence_length_including_padding": k, "max_batch_graphs": b,
                         "hidden_dim": d, "num_heads": int(block.num_heads), "dtypes": [],
                         "max_dense_pair_slots_including_padding": 0})
                    entry["calls"] += 1
                    entry["min_sequence_length_including_padding"] = min(entry["min_sequence_length_including_padding"], k)
                    entry["max_sequence_length_including_padding"] = max(entry["max_sequence_length_including_padding"], k)
                    entry["max_batch_graphs"] = max(entry["max_batch_graphs"], b)
                    entry["max_dense_pair_slots_including_padding"] = max(entry["max_dense_pair_slots_including_padding"], b*k*k*int(block.num_heads))
                    if str(x.dtype) not in entry["dtypes"]:
                        entry["dtypes"].append(str(x.dtype))
                self._hooks.append(layer.register_forward_pre_hook(before))
            elif layer.__class__.__name__ == "MAB":
                def after(block, inputs, output):
                    stage = self._phase_name or "outside_stage"
                    backend = getattr(block, "last_attention_backend", "unknown")
                    counts = self.data["attention"]["backend_calls"].setdefault(stage, {})
                    counts[backend] = counts.get(backend, 0) + 1
                self._hooks.append(layer.register_forward_hook(after))

    def link_preprocessing(self, config, config_path):
        value = config.get("resource_usage_file")
        if not value:
            self.data["preprocessing"] = {"status": "NOT RECORDED", "reason": "Preprocessing config has no resource report; historical runtime/memory cannot be recovered"}
            return
        p = Path(value)
        if not p.is_absolute():
            p = Path(config_path).resolve().parent / p
        try:
            report = json.loads(p.read_text(encoding="utf-8"))
            self.data["preprocessing"] = {"report_file": str(p), "status": report["status"],
                "total_wall_time_seconds": report.get("total_wall_time_seconds"),
                "memory": report.get("memory"), "environment": report.get("environment"),
                "note": "Separate preprocessing invocation, not part of this command's total time/memory"}
        except (OSError, ValueError, KeyError) as exc:
            self.data["preprocessing"] = {"status": "NOT VERIFIED", "report_file": str(p), "reason": str(exc)}

    def flush(self):
        with self._lock:
            snapshot = copy.deepcopy(self.data)
        temporary = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    def __exit__(self, exc_type, exc, traceback):
        try:
            self._end_stage("failed" if exc_type else "completed")
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=2)
            self._sample_cpu()
            self.capture_cuda()
            self.data.update(status="failed" if exc_type else "completed",
                finished_at_utc=datetime.now(timezone.utc).isoformat(),
                total_wall_time_seconds=time.perf_counter()-self._started,
                cpu_memory_sampling_interval_seconds=self.interval)
            try:
                import resource
                value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                self.data["memory"]["cpu_process_lifetime_peak_rss_bytes_os"] = int(value if sys.platform == "darwin" else value*1024)
            except ImportError:
                self.data["memory"]["cpu_process_lifetime_peak_rss_bytes_os"] = None
            if exc_type:
                self.data["error"] = {"type": exc_type.__name__, "message": str(exc)[:2000]}
            def gib(key):
                value = self.data["memory"].get(key)
                return None if value is None else value / 1024**3
            self.data["summary"] = {
                "num_candidate_events": self.data["dataset"].get("num_candidate_events"),
                "total_wall_time_seconds": self.data["total_wall_time_seconds"],
                "training_wall_time_seconds": self.data["stages"].get("training", {}).get("wall_time_seconds"),
                "inference_wall_time_seconds": self.data["stages"].get("inference", {}).get("wall_time_seconds"),
                "cpu_peak_rss_gib_sampled": gib("cpu_peak_rss_bytes_sampled"),
                "cpu_peak_process_tree_rss_sum_gib_sampled": gib("cpu_peak_process_tree_rss_sum_bytes_sampled"),
                "gpu_peak_allocated_gib": gib("gpu_peak_allocated_bytes"),
                "gpu_peak_reserved_gib": gib("gpu_peak_reserved_bytes"),
            }
            self.flush()
        finally:
            self._stop.set()
            for hook in self._hooks:
                hook.remove()
        print(f"[resources] saved {self.path} ({self.data['status']})", flush=True)
        return False
