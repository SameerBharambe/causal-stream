"""Geospatial hexagonal indexing (Uber H3 compatible) & Graphon-style spillover adjacency."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import numpy as np


try:
    import h3 as _h3  # type: ignore
except ImportError:  # pragma: no cover - optional extra
    _h3 = None


def latlon_to_hex(lat: float, lon: float, resolution: int = 8) -> str:
    """Maps (lat, lon) to an H3 index when h3 is installed, else deterministic axial hex key."""
    if _h3 is not None:
        return str(_h3.latlng_to_cell(lat, lon, resolution))

    # Deterministic flat-top axial hex binning (~1km scale at res=8).
    scale = 10.0 * (2.0 ** (resolution - 5))
    x = lon * scale * math.cos(math.radians(lat))
    y = lat * scale
    q = (2.0 / 3.0) * x
    r = (-1.0 / 3.0) * x + (math.sqrt(3.0) / 3.0) * y
    return _axial_round_key(q, r, resolution)


def _axial_round_key(q: float, r: float, resolution: int) -> str:
    s = -q - r
    rq, rr, rs = round(q), round(r), round(s)
    dq, dr, ds = abs(rq - q), abs(rr - r), abs(rs - s)
    if dq > dr and dq > ds:
        rq = -rr - rs
    elif dr > ds:
        rr = -rq - rs
    return f"hex{resolution}:{rq}:{rr}"


def hex_neighbors(cell_id: str, k: int = 1) -> List[str]:
    """Returns k-ring neighbors excluding self."""
    if _h3 is not None and not cell_id.startswith("hex"):
        return [str(c) for c in _h3.grid_disk(cell_id, k) if str(c) != cell_id]

    parts = cell_id.split(":")
    if len(parts) != 3:
        return []
    prefix, cq, cr = parts[0], int(parts[1]), int(parts[2])
    out: List[str] = []
    for dq in range(-k, k + 1):
        for dr in range(max(-k, -dq - k), min(k, -dq + k) + 1):
            if dq == 0 and dr == 0:
                continue
            out.append(f"{prefix}:{cq + dq}:{cr + dr}")
    return out


def build_spillover_matrix(cell_ids: Iterable[str], k_ring: int = 1) -> Tuple[List[str], np.ndarray]:
    """Constructs row-normalized spatial adjacency matrix W for network interference/graphon smoothing."""
    ordered = list(dict.fromkeys(cell_ids))
    idx_map: Dict[str, int] = {cid: i for i, cid in enumerate(ordered)}
    n = len(ordered)
    mat = np.zeros((n, n), dtype=float)

    for i, cid in enumerate(ordered):
        for nb in hex_neighbors(cid, k=k_ring):
            j = idx_map.get(nb)
            if j is not None:
                mat[i, j] = 1.0
        row_sum = float(mat[i].sum())
        if row_sum > 0.0:
            mat[i] /= row_sum
    return ordered, mat
