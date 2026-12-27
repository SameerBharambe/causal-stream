"""Python ctypes bridge to the compiled C++20 LockFreeSpscRing shared library."""

from __future__ import annotations

import ctypes
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NativeEvent:
    """ctypes-friendly telemetry cell matching the C++ event struct layout."""

    cell_id: int
    timestamp_ns: int
    signal_score: float
    uplift_weight: float


def _load_shared_lib() -> ctypes.CDLL | None:
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build-rel" / "libcausal_ring_c.so",
        repo_root / "build-rel" / "libcausal_ring_c.dylib",
        repo_root / "build-rel" / "Release" / "causal_ring_c.dll",
        repo_root / "build-rel" / "causal_ring_c.dll",
    ]
    env_path = os.environ.get("CAUSAL_RING_LIB_PATH", "").strip()
    if env_path:
        candidates.insert(0, Path(env_path))
    for path in candidates:
        if path.exists():
            lib = ctypes.CDLL(str(path))
            lib.causal_ring_create.restype = ctypes.c_void_p
            lib.causal_ring_destroy.argtypes = [ctypes.c_void_p]
            lib.causal_ring_push.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_float,
                ctypes.c_float,
            ]
            lib.causal_ring_push.restype = ctypes.c_int
            lib.causal_ring_pop.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.causal_ring_pop.restype = ctypes.c_int
            return lib
    return None


class NativeSpscQueueBridge:
    """Zero-dependency ctypes wrapper over C++20 LockFreeSpscRing (with clean deque fallback)."""

    def __init__(self) -> None:
        self._lib = _load_shared_lib()
        self._handle = self._lib.causal_ring_create() if self._lib is not None else None
        self._fallback: deque[NativeEvent] = deque(maxlen=4095)

    @property
    def using_native_cpp(self) -> bool:
        """Return whether the compiled C++ ring is active instead of the Python fallback."""
        return self._handle is not None

    def try_push(self, ev: NativeEvent) -> bool:
        """Attempt to enqueue one event, returning False when the ring is full."""
        if self._lib is not None and self._handle is not None:
            return bool(
                self._lib.causal_ring_push(
                    self._handle, ev.cell_id, ev.timestamp_ns, ev.signal_score, ev.uplift_weight
                )
            )
        if len(self._fallback) >= 4095:
            return False
        self._fallback.append(ev)
        return True

    def try_pop(self) -> NativeEvent | None:
        """Dequeue the oldest event, or return None when the ring is empty."""
        if self._lib is not None and self._handle is not None:
            cid = ctypes.c_uint64()
            ts = ctypes.c_uint64()
            sig = ctypes.c_float()
            up = ctypes.c_float()
            ok = self._lib.causal_ring_pop(
                self._handle,
                ctypes.byref(cid),
                ctypes.byref(ts),
                ctypes.byref(sig),
                ctypes.byref(up),
            )
            if not ok:
                return None
            return NativeEvent(
                int(cid.value), int(ts.value), round(float(sig.value), 5), round(float(up.value), 5)
            )
        return self._fallback.popleft() if self._fallback else None

    def close(self) -> None:
        """Release the native ring handle and library reference."""
        if self._lib is not None and self._handle is not None:
            self._lib.causal_ring_destroy(self._handle)
            self._handle = None
