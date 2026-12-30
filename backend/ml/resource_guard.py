"""
System Resource Guard for Safe Offline ML Downloads, Benchmarking & Training.

Checks available RAM, free disk space, and current process RSS before heavy
operations so local CPU/RAM limits are never silently exceeded.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import psutil


@dataclass(frozen=True)
class ResourceSnapshot:
    cpu_logical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    ram_used_pct: float
    process_rss_mb: float
    disk_total_gb: float
    disk_free_gb: float
    disk_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def capture_resource_snapshot(path: str | Path = ".") -> ResourceSnapshot:
    """Capture current CPU, RAM, process RSS, and disk availability."""
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    disk = shutil.disk_usage(str(path))
    return ResourceSnapshot(
        cpu_logical_cores=os.cpu_count() or 1,
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        ram_used_pct=round(float(vm.percent), 1),
        process_rss_mb=round(proc.memory_info().rss / (1024**2), 1),
        disk_total_gb=round(disk.total / (1024**3), 2),
        disk_free_gb=round(disk.free / (1024**3), 2),
        disk_path=str(Path(path).resolve()),
    )


def assert_sufficient_resources(
    *,
    min_free_disk_gb: float = 10.0,
    min_available_ram_gb: float = 2.0,
    path: str | Path = ".",
) -> ResourceSnapshot:
    """Verify minimum RAM and disk thresholds before starting a download or training run."""
    snap = capture_resource_snapshot(path=path)
    issues = []
    if snap.disk_free_gb < min_free_disk_gb:
        issues.append(
            f"Insufficient free disk: {snap.disk_free_gb:.2f} GiB < {min_free_disk_gb:.2f} GiB required."
        )
    if snap.ram_available_gb < min_available_ram_gb:
        issues.append(
            f"Insufficient available RAM: {snap.ram_available_gb:.2f} GiB < {min_available_ram_gb:.2f} GiB required."
        )
    if issues:
        raise RuntimeError("Resource guard check failed: " + " ".join(issues))
    return snap
