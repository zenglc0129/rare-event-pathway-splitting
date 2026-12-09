"""Experiment manifest logging, seed isolation, resource caps, and checkpoint utilities."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "logs" / "EXPERIMENT_MANIFEST.jsonl"

EXPLORATORY_SEED_RANGE = (1000, 1999)
CONFIRMATORY_SEED_RANGE = (10000, 99999)
AUDITOR_RESERVED_SEED_RANGE = (900000, 999999)


def enforce_resource_limits(
    max_threads: int = 8,
    max_vram_gb: float = 6.5,
) -> dict[str, Any]:
    """Apply soft CPU thread and GPU VRAM limits."""
    max_threads = int(max_threads)
    if max_threads < 1 or max_threads > 12:
        raise ValueError(f"max_threads must be in [1, 12], got {max_threads}")

    os.environ["OMP_NUM_THREADS"] = str(max_threads)
    os.environ["MKL_NUM_THREADS"] = str(max_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(max_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(max_threads)
    torch.set_num_threads(max_threads)

    vram_fraction_applied: float | None = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_vram_gb = props.total_memory / (1024.0**3)
        frac = min(max_vram_gb / total_vram_gb, 0.95)
        if frac > 0.0:
            torch.cuda.set_per_process_memory_fraction(frac, device=0)
            vram_fraction_applied = round(frac, 4)

    return {
        "max_threads": max_threads,
        "max_vram_gb": max_vram_gb,
        "vram_fraction_applied": vram_fraction_applied,
    }


def validate_seed(seed: int, tier: str = "exploratory") -> int:
    """Validate seed against PROJECT EREBUS seed-isolation policy.

    - Exploratory: [1000, 1999]
    - Confirmatory: [10000, 99999] (frozen configs only)
    - [900000, 999999] is strictly reserved for AGENT-5 and always rejected here.
    """
    seed = int(seed)
    lo_res, hi_res = AUDITOR_RESERVED_SEED_RANGE
    if lo_res <= seed <= hi_res:
        raise ValueError(
            f"Seed {seed} lies in [{lo_res}, {hi_res}], reserved exclusively for AGENT-5."
        )
    if tier == "exploratory":
        lo, hi = EXPLORATORY_SEED_RANGE
        if not (lo <= seed <= hi):
            raise ValueError(f"Exploratory seed {seed} must lie in [{lo}, {hi}].")
    elif tier == "confirmatory":
        lo, hi = CONFIRMATORY_SEED_RANGE
        if not (lo <= seed <= hi):
            raise ValueError(f"Confirmatory seed {seed} must lie in [{lo}, {hi}].")
    elif tier == "any_non_auditor":
        pass
    else:
        raise ValueError(f"Unknown seed tier: {tier!r}")
    return seed


def make_rng(seed: int, tier: str = "exploratory") -> np.random.Generator:
    """Create a deterministic NumPy Generator via SeedSequence."""
    validated = validate_seed(seed, tier=tier)
    ss = np.random.SeedSequence(validated)
    return np.random.Generator(np.random.PCG64(ss))


def make_torch_generator(
    seed: int,
    device: str | torch.device = "cpu",
    tier: str = "exploratory",
) -> torch.Generator:
    """Create a deterministic PyTorch Generator on CPU or CUDA."""
    validated = validate_seed(seed, tier=tier)
    gen = torch.Generator(device=device)
    gen.manual_seed(validated)
    return gen


def get_git_info(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Return current Git commit hash and dirty status."""
    repo_root = Path(repo_root)
    try:
        commit = (
            subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        status_out = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"commit": commit, "dirty": bool(status_out)}
    except Exception:
        return {"commit": "unknown", "dirty": True}


def get_hardware_info() -> dict[str, Any]:
    """Collect CPU, RAM, and GPU hardware details."""
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / (1024.0**3), 3),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024.0**3), 3)
    return info


def get_software_versions() -> dict[str, str]:
    """Collect software package versions."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "psutil": psutil.__version__,
    }
    for pkg in ("scipy", "numba", "sympy", "mpmath"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def append_manifest_record(
    record: dict[str, Any],
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> Path:
    """Append a single JSON record to EXPERIMENT_MANIFEST.jsonl."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=_json_default, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    return path


class ExperimentTracker:
    """Context manager to track runtime, memory, compute cost, and manifest entry."""

    def __init__(
        self,
        experiment_name: str,
        config: dict[str, Any],
        seed: int | list[int],
        seed_tier: str = "exploratory",
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        raw_data_paths: list[str | Path] | None = None,
        processed_data_paths: list[str | Path] | None = None,
        claim_ids: list[str] | None = None,
        notes: str | None = None,
    ) -> None:
        if isinstance(seed, (list, tuple)):
            for s in seed:
                validate_seed(int(s), tier=seed_tier)
        else:
            validate_seed(int(seed), tier=seed_tier)

        self.run_id = f"{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        self.experiment_name = experiment_name
        self.config = config
        self.seed = seed
        self.seed_tier = seed_tier
        self.manifest_path = Path(manifest_path)
        self.raw_data_paths = [str(p) for p in (raw_data_paths or [])]
        self.processed_data_paths = [str(p) for p in (processed_data_paths or [])]
        self.claim_ids = claim_ids or []
        self.notes = notes

        self.total_sde_steps: int = 0
        self.total_force_evals: int = 0
        self.extra_metrics: dict[str, Any] = {}
        self.status: str = "running"
        self.failure_reason: str | None = None
        self._start_time_iso: str = ""
        self._t0: float = 0.0
        self._peak_ram_mb: float = 0.0
        self._peak_vram_mb: float = 0.0

    def add_compute(self, sde_steps: int = 0, force_evals: int = 0) -> None:
        self.total_sde_steps += int(sde_steps)
        self.total_force_evals += int(force_evals)

    def update_peak_memory(self) -> None:
        rss_mb = psutil.Process().memory_info().rss / (1024.0**2)
        if rss_mb > self._peak_ram_mb:
            self._peak_ram_mb = rss_mb
        if torch.cuda.is_available():
            vram_mb = torch.cuda.max_memory_allocated() / (1024.0**2)
            if vram_mb > self._peak_vram_mb:
                self._peak_vram_mb = vram_mb

    def __enter__(self) -> "ExperimentTracker":
        enforce_resource_limits(max_threads=8, max_vram_gb=6.5)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._start_time_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self._t0 = time.perf_counter()
        self.update_peak_memory()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        wall_time = time.perf_counter() - self._t0
        end_time_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self.update_peak_memory()

        if exc_type is None:
            self.status = "success"
            self.failure_reason = None
        else:
            self.status = "failure"
            self.failure_reason = f"{exc_type.__name__}: {exc_val}"

        record = {
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "git": get_git_info(),
            "config": self.config,
            "seed": self.seed,
            "seed_tier": self.seed_tier,
            "hardware": get_hardware_info(),
            "software_versions": get_software_versions(),
            "start_time": self._start_time_iso,
            "end_time": end_time_iso,
            "compute_cost": {
                "total_sde_steps": int(self.total_sde_steps),
                "total_force_evals": int(self.total_force_evals),
                "wall_time_sec": round(wall_time, 6),
                "peak_ram_mb": round(self._peak_ram_mb, 3),
                "peak_vram_mb": round(self._peak_vram_mb, 3),
            },
            "raw_data_paths": self.raw_data_paths,
            "processed_data_paths": self.processed_data_paths,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "claim_ids": self.claim_ids,
            "metrics": self.extra_metrics,
            "notes": self.notes,
        }
        append_manifest_record(record, manifest_path=self.manifest_path)
        return False


def save_checkpoint(
    checkpoint_dir: str | Path,
    name: str,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
) -> Path:
    """Atomically save checkpoint metadata (JSON) and optional NumPy arrays (NPZ)."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ckpt_dir / f"{name}.meta.json"
    npz_path = ckpt_dir / f"{name}.arrays.npz"

    payload = dict(metadata)
    if arrays is not None:
        tmp_npz = ckpt_dir / f".{name}.{uuid.uuid4().hex[:6]}.tmp.npz"
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, npz_path)
        payload["arrays_file"] = npz_path.name
    else:
        payload["arrays_file"] = None

    tmp_meta = ckpt_dir / f".{name}.{uuid.uuid4().hex[:6]}.tmp.json"
    with tmp_meta.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    os.replace(tmp_meta, meta_path)
    return meta_path


def load_checkpoint(
    checkpoint_dir: str | Path,
    name: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load checkpoint metadata and optional NumPy arrays."""
    ckpt_dir = Path(checkpoint_dir)
    meta_path = ckpt_dir / f"{name}.meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    arrays: dict[str, np.ndarray] = {}
    arrays_file = metadata.get("arrays_file")
    if arrays_file:
        npz_path = ckpt_dir / arrays_file
        with np.load(npz_path, allow_pickle=False) as data:
            for k in data.files:
                arrays[k] = data[k]
    return metadata, arrays
