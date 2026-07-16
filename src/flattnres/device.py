"""Device selection: cuda (freest idle GPU via nvidia-smi) -> mps -> cpu.

Training boxes are often shared, so on cuda we refuse to land on a card someone
else is using: a GPU is "free" when it holds < ~1 GB (idle cards still hold a
few hundred MB). Override with an explicit device string or CUDA_VISIBLE_DEVICES,
both respected as-is.
"""

from __future__ import annotations

import os
import subprocess

import torch

# A GPU using less than this many MB is treated as free.
GPU_FREE_MEM_MB = 1024


def parse_gpu_stats(csv_text: str) -> list[dict]:
    """Parse `nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu
    --format=csv,noheader,nounits` output into a list of dicts."""
    stats = []
    for line in csv_text.strip().splitlines():
        if not line.strip():
            continue
        idx, used, total, util = (p.strip() for p in line.split(","))
        stats.append(
            {
                "index": int(idx),
                "mem_used": int(used),
                "mem_total": int(total),
                "util": int(util),
            }
        )
    return stats


def query_gpu_stats() -> list[dict]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    return parse_gpu_stats(out)


def pick_free_gpu(stats: list[dict], free_mem_mb: int = GPU_FREE_MEM_MB):
    """Return the index of the freest idle GPU (least memory used, then least
    utilization), or None if every GPU is already in use."""
    free = [g for g in stats if g["mem_used"] < free_mem_mb]
    if not free:
        return None
    free.sort(key=lambda g: (g["mem_used"], g["util"]))
    return free[0]["index"]


def get_device(override: str | None = None) -> str:
    """Resolve the device for a run. ``override`` (e.g. "cpu", "cuda:1", "mps")
    wins; otherwise cuda with the free-GPU check, then mps, then cpu."""
    if override is not None:
        return override
    if torch.cuda.is_available():
        if os.environ.get("CUDA_VISIBLE_DEVICES"):  # respect an externally pinned GPU
            return "cuda"
        stats = query_gpu_stats()
        if not stats:  # CUDA present but nvidia-smi unavailable — let torch choose
            print("nvidia-smi unavailable; using default cuda device")
            return "cuda"
        idx = pick_free_gpu(stats)
        if idx is None:
            busy = ", ".join(f"cuda:{g['index']}({g['mem_used']}MB)" for g in stats)
            raise RuntimeError(
                f"No free GPU: all in use (>= {GPU_FREE_MEM_MB}MB) [{busy}]. "
                f"Pass an explicit device to override (e.g. 'cuda:1' or 'cpu')."
            )
        used = next(g["mem_used"] for g in stats if g["index"] == idx)
        print(f"selected free GPU cuda:{idx} ({used}MB used, {len(stats)} GPUs total)")
        return f"cuda:{idx}"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
