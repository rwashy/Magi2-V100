"""One per-request GPU admission policy for the encoder, sampler and decoder."""
import json
import os
import time

import psutil
import pynvml as nv

_KEY = "MAGI_AV_DEVICE_CLIENTS"
_seen = {}
_verified = {}


def _identity(pid):
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        return None


def _graphics(card):
    try:
        return {p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(card)}
    except nv.NVMLError:
        return set()


def bind_parent():
    """Called only in the fresh worker, before any CUDA context is created."""
    global _seen
    nv.nvmlInit()
    parent = os.getppid()
    if not parent or _identity(parent) is None:
        raise RuntimeError("Cannot identify the ComfyUI parent process")
    _seen = {}
    _verified.clear()
    for i in range(min(2, nv.nvmlDeviceGetCount())):
        card = nv.nvmlDeviceGetHandleByIndex(i)
        # Bind actual clients on this physical device. Never grant by executable name.
        compute = {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(card)}
        display = _graphics(card)
        allowed = {}
        for pid in compute & (display | {parent}):
            born = _identity(pid)
            if born is not None:
                allowed[str(pid)] = [born, pid == parent]
        _seen[str(i)] = allowed
    os.environ[_KEY] = json.dumps(_seen, separators=(",", ":"))


def foreign_client(physical, card):
    if not _seen:
        _seen.update(json.loads(os.environ.get(_KEY, "{}")))
    allowed = _seen.get(str(physical), {})
    now = time.monotonic()
    display = None
    for proc in nv.nvmlDeviceGetComputeRunningProcesses(card):
        if proc.pid == os.getpid():
            continue
        ident = allowed.get(str(proc.pid))
        if ident is None:
            return proc.pid
        # Revalidate known clients on a short interval. New PIDs never use the cache.
        key = (physical, proc.pid)
        if _verified.get(key, 0) > now:
            continue
        born, host = ident
        if _identity(proc.pid) != born:
            return proc.pid
        if not host:
            if display is None:
                display = _graphics(card)
            if proc.pid not in display:
                return proc.pid
        _verified[key] = now + .25
    return None


def guard(physical, initial=False):
    card = nv.nvmlDeviceGetHandleByIndex(physical)
    if foreign_client(physical, card) is not None:
        raise RuntimeError(f"GPU {physical} has another compute task")
    if initial:
        # The largest allocator fraction is .83. Keep another 7% free for
        # contexts, external allocations and fragmentation. Allow idle host VRAM.
        mem = nv.nvmlDeviceGetMemoryInfo(card)
        if mem.free < .90 * mem.total:
            raise RuntimeError(f"GPU {physical} busy: insufficient free VRAM")
        # Windows sometimes reports a stale utilization sample after CUDA teardown.
        for attempt in range(5):
            if not nv.nvmlDeviceGetUtilizationRates(card).gpu:
                break
            if attempt == 4:
                raise RuntimeError(f"GPU {physical} busy")
            time.sleep(.20)
            if foreign_client(physical, card) is not None:
                raise RuntimeError(f"GPU {physical} has another compute task")
    return card
