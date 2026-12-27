"""CausalStream research benchmark toolkit.

This package contains the protocol primitives used by the real-world dataset
benchmark program: clustered and seed-aware resampling, ranking and calibration
metrics, content-addressed experiment manifests, and the global final-test
consumption ledger. It is deliberately independent of the production API so a
research run can be reproduced and audited in isolation.
"""

from __future__ import annotations

__all__ = [
    "lock",
    "metrics",
    "stats",
]
