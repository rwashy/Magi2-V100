"""Per-clip resource planning for MAGI-2. No device discovery at import time."""
from dataclasses import replace
import logging
import math

from .weights import Swap, _GIB, _available_ram, _canonical_device, _cuda_headroom

log = logging.getLogger(__name__)

_STEP_GIB = 0.125  # 128 MiB: exact binary fraction, bounds rounding loss without float drift.


def _floor_gib(value):
    return max(0, math.floor(value / _STEP_GIB) * _STEP_GIB)


def _batch_limits(vram_gib, spare, tokens):
    # A graph exported from a 96 GB server can ask for very large batches.
    # Reduce them on smaller devices and as longer clips fill the residuals.
    if vram_gib < 9 or spare < 4:
        return 8, 256
    if vram_gib < 17 or spare < 7:
        return 16, 512
    if vram_gib < 33 or spare < 10:
        return 32, 1024
    if vram_gib < 65 or spare < 13 or tokens > 65536:
        return 64, 2048
    return 128, 4096


def requested_limits(experts=0, chunk=0, prefetch=True, grouped=True, ram=-1, vram=-1):
    """Expand automatic UI values to upper bounds. Explicit zero caches stay off."""
    if ram < -1 or vram < -1 or chunk < 0:
        raise ValueError("Invalid MAGI-2 memory setting")
    return Swap(experts or 128, chunk or 4096, prefetch, grouped,
                512 if ram == -1 else ram, 256 if vram == -1 else vram)


def activation_reserve(tokens):
    # Keep a conservative allowance for residual streams, attention, the
    # portable fallback and allocator overhead, even when reusing Q.
    return max(8, math.ceil((4 + tokens * 128 / 1024**2) / _STEP_GIB) * _STEP_GIB)


def fit_limits(options, tokens, ram_gib, vram_gib, *, retain=False):
    """Choose upper bounds from reclaimable memory, including any reusable cache."""
    reserve = activation_reserve(tokens) + (4 if retain else 0)
    # Leave space for the desktop, codec and allocator fragmentation. Keep
    # two streamed shards' worth of file cache on machines which can afford it.
    ram = _floor_gib(min(ram_gib * .85, ram_gib - max(12, min(ram_gib / 2, 26))))
    vram = _floor_gib(min(vram_gib * .83, vram_gib - reserve))
    if vram_gib < 13:
        vram = 0
    elif vram_gib < 40:
        vram = min(vram, _floor_gib(vram_gib / 2))
    ram = min(ram, options.ram_cache_gb)
    vram = min(vram, options.vram_cache_gb)

    spare = vram_gib - vram - tokens * 112 / 1024**2
    experts, chunk = _batch_limits(vram_gib, spare, tokens)
    return replace(options, experts_per_batch=min(experts, options.experts_per_batch),
                   token_chunk=min(chunk, options.token_chunk), ram_cache_gb=ram, vram_cache_gb=vram)


def plan_clip(options, tokens, device, session=None):
    target = _canonical_device(device)
    cpu, gpu = session.retained_gib(target) if session else (0, 0)
    ram_gib = _available_ram() / _GIB + cpu
    vram_gib = _cuda_headroom(target) / _GIB + gpu if target.type == "cuda" else 0
    safe = fit_limits(options, tokens, ram_gib, vram_gib, retain=session is not None)
    if session is not None and cpu + gpu > 0:
        # Keep a warm session through small increases in available memory.
        # Shrinking limits always take precedence, even for one 128 MiB step.
        previous = session.retained_budget(target)
        if previous is not None:
            ram, vram = previous
            if (0 <= safe.ram_cache_gb - ram <= 1 and
                    0 <= safe.vram_cache_gb - vram <= .5):
                safe = replace(safe, ram_cache_gb=ram, vram_cache_gb=vram)
    log.info("MAGI-2 planned %d experts, %d tokens/chunk, RAM cache ≤ %g GiB and VRAM cache ≤ %g GiB "
             "for %d tokens with %.1f GiB available VRAM",
             safe.experts_per_batch, safe.token_chunk, safe.ram_cache_gb,
             safe.vram_cache_gb, tokens, vram_gib)
    return safe
