"""Optional OBD reference parity test against sb-obp (BLK-06).

Runs the same verification as ``research/benchmarks/verify_obd_reference_parity.py``
on the frozen days 3-6 evaluation window. Skips when the optional ``sb-obp``
package or the OBD cache is absent.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "research" / "benchmarks" / "verify_obd_reference_parity.py"
CACHE = ROOT / "research" / "cache" / "processed" / "obd_random_men.npz"
ESTIMATORS = ("ips", "snips", "dm", "dr", "dros", "switch")
TOLERANCE = 1e-12


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_obd_reference_parity", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_obd_reference_parity_matches_sb_obp() -> None:
    pytest.importorskip("obp", reason="sb-obp is an optional research dependency")
    if not CACHE.exists():
        pytest.skip("Open Bandit Dataset cache is not present")
    artifact = _load_module().run_parity()
    assert artifact["parity_pass"] is True
    assert artifact["max_abs_delta"] <= TOLERANCE
    assert set(artifact["policies"]) == {"uniform_random", "empirical_greedy_eps"}
    for entry in artifact["policies"].values():
        for key in ESTIMATORS:
            assert entry["comparison"][key]["abs_delta"] <= TOLERANCE
        per_position = entry["causalstream"]["per_position"]
        assert per_position["position_1"]["rows"] > 0
        assert entry["causalstream"]["ess_fraction_macro"] > 0.0
