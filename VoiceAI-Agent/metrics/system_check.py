"""Health checks before loading models: memory headroom and other loaded Ollama models.

Windows fails with "The paging file is too small" when a process reserves more memory than the
commit limit (RAM + page file) allows, even if physical RAM is free. Loading torch's CUDA
libraries reserves a lot at once, so check the *commit* headroom, not free RAM.
"""

from __future__ import annotations

import ctypes
import sys

import httpx

# Measured: a full Nexa engine (Parakeet x2 + Kokoro + torch CUDA) reserves ~5-6 GB of commit.
ENGINE_COMMIT_GB = 6.0


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def memory_gb() -> dict[str, float]:
    """{'commit_limit', 'commit_free', 'ram_free'} in GB (Windows). Empty elsewhere."""
    if sys.platform != "win32":
        return {}
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    gb = 1024 ** 3
    return {"commit_limit": status.ullTotalPageFile / gb, "commit_free": status.ullAvailPageFile / gb,
            "ram_free": status.ullAvailPhys / gb}


def memory_warning(needed_gb: float = ENGINE_COMMIT_GB) -> str | None:
    """A readable warning if loading `needed_gb` more would likely fail, else None."""
    mem = memory_gb()
    if not mem or mem["commit_free"] >= needed_gb:
        return None
    return (f"Low memory: only {mem['commit_free']:.1f} GB of {mem['commit_limit']:.1f} GB can still be "
            f"reserved, ~{needed_gb:.0f} GB is needed. Close other apps (or another Nexa window) and try again.")


def loaded_models(url: str) -> list[dict]:
    try:
        return httpx.get(f"{url.rstrip('/')}/api/ps", timeout=3).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return []


def unload_other_models(url: str, keep: str) -> list[str]:
    """Unload every Ollama model except `keep` (they take VRAM and memory). Returns their names."""
    unloaded = []
    for model in loaded_models(url):
        name = model.get("name") or model.get("model", "")
        if name and name != keep:
            try:
                httpx.post(f"{url.rstrip('/')}/api/generate", json={"model": name, "keep_alive": 0}, timeout=10)
                unloaded.append(name)
            except httpx.HTTPError:
                pass
    return unloaded


def preflight(needed_gb: float = ENGINE_COMMIT_GB, llm_url: str | None = None, keep_model: str | None = None) -> None:
    """For benches: free other Ollama models, then stop early (clear message) if memory is short."""
    if llm_url and keep_model:
        for name in unload_other_models(llm_url, keep_model):
            print(f"Unloaded {name} from Ollama to free memory")
    warning = memory_warning(needed_gb)
    if warning:
        raise SystemExit(warning)
