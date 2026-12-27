#!/usr/bin/env python3
"""Deterministic synthetic validation for the causal sensitivity helpers.

This is not real-data causal evidence. It exercises clipping sweeps, weight
concentration, weight-perturbation bounds, permutation placebo checks and the
random-policy sanity check in ``causal_stream.sensitivity`` and records the
numbers for the acceptance report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_stream.sensitivity import (  # noqa: E402
    confounding_sensitivity_bounds,
    placebo_treatment_check,
    propensity_clipping_sweep,
    random_policy_check,
    weight_diagnostics,
)


def run_validation(seed: int = 20261225) -> dict[str, Any]:
    """Return deterministic synthetic sensitivity diagnostics."""
    rng = np.random.default_rng(seed)
    n = 400
    # Log-normal importance weights mimic heavy-tailed inverse propensities.
    weights = np.exp(rng.normal(0.0, 1.6, size=n))
    weights = weights / float(np.mean(weights))
    rewards = 0.25 + 0.15 * rng.normal(size=n)
    target_value = float(np.sum(weights * rewards) / np.sum(weights))
    random_value = float(np.mean(rewards))

    treatment = rng.integers(0, 2, size=n)
    outcomes_null = rng.normal(size=n)
    outcomes_effect = outcomes_null + 2.5 * treatment

    return {
        "seed": seed,
        "status": "SYNTHETIC_DIAGNOSTIC_ONLY",
        "seeds": [seed],
        "n": n,
        "limitations": [
            "Synthetic fixture; not real logged bandit, experiment or customer data.",
            "Weight-perturbation bounds and placebo checks are diagnostic screens, "
            "not causal identification or confidence intervals.",
            "Random-policy sanity check trusts the caller-supplied CI; no interval "
            "is computed here.",
        ],
        "weight_diagnostics": weight_diagnostics(weights),
        "propensity_clipping_sweep": propensity_clipping_sweep(weights, rewards),
        "confounding_sensitivity_bounds": {
            str(gamma): confounding_sensitivity_bounds(rewards, weights, gamma=gamma)
            for gamma in (1.0, 1.25, 1.5, 2.0, 3.0)
        },
        "placebo_null": placebo_treatment_check(
            treatment, outcomes_null, weights=weights, permutations=300, seed=seed
        ),
        "placebo_strong_effect": placebo_treatment_check(
            treatment, outcomes_effect, weights=weights, permutations=300, seed=seed
        ),
        "random_policy_check_observed": random_policy_check(
            target_value,
            random_value,
            target_ci=(target_value - 0.05, target_value + 0.05),
        ),
        "random_policy_check_synthetic_pass": random_policy_check(
            random_value + 0.1,
            random_value,
            target_ci=(random_value + 0.05, random_value + 0.15),
        ),
        "random_policy_check_null": random_policy_check(
            float(np.mean(rewards)),
            float(np.mean(rewards)),
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_validation(seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "status": result["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
