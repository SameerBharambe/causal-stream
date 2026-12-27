"""Experimentation design, assignment diagnostics and sequential inference helpers.

The module is intentionally dependency-light (stdlib + NumPy) and deterministic.
It provides:

* deterministic weighted user, cluster and switchback assignment;
* A/A simulation diagnostics;
* sample-ratio-mismatch (SRM) tests for two and multi-arm experiments, using
  exact chi-square survival probabilities (regularized incomplete gamma) and an
  exact two-sided binomial helper for two arms;
* CUPED variance reduction with pre-period covariates;
* time-uniform empirical-Bernstein confidence sequences, O'Brien-Fleming and
  Pocock alpha-spending boundaries, and a Bernoulli mixture SPRT;
* Welch confidence intervals, Holm-Bonferroni multiplicity correction and
  fail-closed segment regression checks;
* normal-approximation sample-size, power and MDE helpers plus an experiment
  validation workflow.

All public results are dataclasses with plain Python values and are
JSON-serializable. Monte Carlo and asymptotic helpers carry explicit caveats.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

_EPS = 1e-12
_TINY = 1e-300


# ---------------------------------------------------------------------------
# Validation and small numeric utilities
# ---------------------------------------------------------------------------


def _as_1d_float(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _normalize_weights(
    arms: Mapping[str, float] | Sequence[str] | None = None,
    *,
    weights: Mapping[str, float] | Sequence[float] | None = None,
) -> dict[str, float]:
    """Return validated normalized arm weights preserving arm order."""
    if arms is None and weights is None:
        raise ValueError("arms or weights are required")
    if weights is None:
        if arms is None:
            raise ValueError("arms are required")
        if isinstance(arms, Mapping):
            raw_names = list(arms.keys())
            raw_weights = [float(arms[name]) for name in raw_names]
        else:
            raw_names = list(arms)
            raw_weights = [1.0] * len(raw_names)
    else:
        if isinstance(weights, Mapping):
            raw_names = list(weights.keys())
            raw_weights = [float(weights[name]) for name in raw_names]
        else:
            raw_weights = [float(w) for w in weights]
            raw_names = (
                list(arms) if arms is not None else [f"arm_{i}" for i in range(len(raw_weights))]
            )
    if not raw_names:
        raise ValueError("At least one arm is required")
    if len(raw_names) != len(raw_weights):
        raise ValueError("arms and weights must have the same length")
    if any(not isinstance(name, str) or not name.strip() for name in raw_names):
        raise ValueError("arm names must be non-empty strings")
    if len(set(raw_names)) != len(raw_names):
        raise ValueError("arm names must be unique")
    for weight in raw_weights:
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("arm weights must be finite and non-negative")
    total = sum(raw_weights)
    if total <= 0.0:
        raise ValueError("arm weights must sum to a positive value")
    return {name: weight / total for name, weight in zip(raw_names, raw_weights, strict=True)}


def _hash_uniform(*parts: str) -> float:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _hash_order(items: Sequence[str], *parts: str) -> list[str]:
    return sorted(
        items,
        key=lambda item: hashlib.sha256("|".join((*parts, item)).encode("utf-8")).hexdigest(),
    )


def normal_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def normal_sf(x: float) -> float:
    """Standard normal survival function."""
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


def normal_ppf(probability: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    p = float(probability)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError("probability must be in [0, 1]")
    if p == 0.0:
        return -math.inf
    if p == 1.0:
        return math.inf
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        result = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        result = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        result = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    # One Halley refinement step for near machine precision in the central region.
    if 0.0 < p < 1.0:
        error = normal_cdf(result) - p
        pdf = math.exp(-0.5 * result * result) / math.sqrt(2.0 * math.pi)
        if pdf > 0.0:
            result -= error / pdf
    return float(result)


# ---------------------------------------------------------------------------
# Incomplete gamma / beta and Student-t helpers
# ---------------------------------------------------------------------------


def _gamma_p_series(a: float, x: float) -> float:
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(1, 1000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-15:
            break
    return float(total * math.exp(-x + a * math.log(x) - math.lgamma(a)))


def _gamma_q_cf(a: float, x: float) -> float:
    b = x + 1.0 - a
    c = 1.0 / _TINY
    d = 1.0 / b if abs(b) > _TINY else 1.0 / _TINY
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return float(h * math.exp(-x + a * math.log(x) - math.lgamma(a)))


def regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function Q(a, x)."""
    if not math.isfinite(a) or a <= 0.0:
        raise ValueError("a must be finite and positive")
    if not math.isfinite(x) or x < 0.0:
        raise ValueError("x must be finite and non-negative")
    if x == 0.0:
        return 1.0
    value = 1.0 - _gamma_p_series(a, x) if x < a + 1.0 else _gamma_q_cf(a, x)
    return min(1.0, max(0.0, float(value)))


def chi_square_survival(statistic: float, degrees_of_freedom: int) -> float:
    """Return P(ChiSquare_df >= statistic) using the regularized gamma function."""
    stat = float(statistic)
    if not math.isfinite(stat) or stat < 0.0:
        raise ValueError("statistic must be finite and non-negative")
    df = int(degrees_of_freedom)
    if df < 1 or df != degrees_of_freedom:
        raise ValueError("degrees_of_freedom must be a positive integer")
    if stat == 0.0:
        return 1.0
    return regularized_gamma_q(df / 2.0, stat / 2.0)


def _beta_cf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, 500):
        m2 = 2.0 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return float(h)


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be finite and positive")
    if not math.isfinite(x) or x < 0.0 or x > 1.0:
        raise ValueError("x must be in [0, 1]")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        value = bt * _beta_cf(a, b, x) / a
    else:
        value = 1.0 - bt * _beta_cf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, float(value)))


def student_t_two_sided_p_value(statistic: float, degrees_of_freedom: float) -> float:
    """Two-sided Student-t p-value for a non-negative statistic."""
    t = abs(float(statistic))
    df = float(degrees_of_freedom)
    if not math.isfinite(t):
        return 0.0
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError("degrees_of_freedom must be finite and positive")
    if t == 0.0:
        return 1.0
    x = df / (df + t * t)
    return regularized_incomplete_beta(x, df / 2.0, 0.5)


def student_t_critical(
    degrees_of_freedom: float, alpha: float = 0.05, *, two_sided: bool = True
) -> float:
    """Return the Student-t critical value via bisection on the beta CDF."""
    df = float(degrees_of_freedom)
    a = float(alpha)
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError("degrees_of_freedom must be finite and positive")
    if not math.isfinite(a) or not 0.0 < a < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    target = a if two_sided else 2.0 * a
    low = 0.0
    high = 1.0
    while student_t_two_sided_p_value(high, df) > target and high < 1e12:
        high *= 2.0
    for _ in range(120):
        mid = 0.5 * (low + high)
        if student_t_two_sided_p_value(mid, df) > target:
            low = mid
        else:
            high = mid
    return float(0.5 * (low + high))


def _normal_critical(alpha: float, *, two_sided: bool) -> float:
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return normal_ppf(1.0 - alpha / 2.0) if two_sided else normal_ppf(1.0 - alpha)


# ---------------------------------------------------------------------------
# Deterministic assignment and A/A validation
# ---------------------------------------------------------------------------


def assign_arm(
    unit_id: str | int,
    experiment_id: str,
    arms: Mapping[str, float] | Sequence[str],
    *,
    salt: str = "",
    unit_type: str = "user",
) -> str:
    """Assign one unit deterministically by weighted SHA-256 hashing."""
    if not str(unit_id):
        raise ValueError("unit_id must be non-empty")
    if not experiment_id:
        raise ValueError("experiment_id must be non-empty")
    weights = _normalize_weights(arms)
    draw = _hash_uniform(salt, experiment_id, unit_type, str(unit_id))
    cumulative = 0.0
    last_name = next(reversed(weights))
    for name, weight in weights.items():
        cumulative += weight
        if draw < cumulative:
            return name
    return last_name


def assign_cluster(
    cluster_id: str | int,
    experiment_id: str,
    arms: Mapping[str, float] | Sequence[str],
    *,
    salt: str = "",
) -> str:
    """Assign a cluster (for example a user cluster or switchback unit) deterministically."""
    return assign_arm(cluster_id, experiment_id, arms, salt=salt, unit_type="cluster")


@dataclasses.dataclass(frozen=True)
class AssignmentArmBalance:
    """Observed versus expected assignment fraction for one arm."""

    arm: str
    assigned: int
    observed_fraction: float
    expected_fraction: float
    difference: float


@dataclasses.dataclass(frozen=True)
class AssignmentBalance:
    """Assignment balance summary including an SRM diagnostic when possible."""

    total: int
    arms: list[AssignmentArmBalance]
    max_abs_deviation: float
    srm: SRMDiagnostic


def assignment_diagnostics(
    assignments: Sequence[str] | Mapping[str, str],
    expected_weights: Mapping[str, float] | Sequence[str] | None = None,
    *,
    min_expected_count: float = 5.0,
    alpha: float = 0.001,
) -> AssignmentBalance:
    """Summarize assignment counts against expected arm weights."""
    assigned = list(assignments.values()) if isinstance(assignments, Mapping) else list(assignments)
    if not assigned:
        raise ValueError("assignments must be non-empty")
    arm_names = (
        list(_normalize_weights(expected_weights).keys())
        if expected_weights is not None
        else list(dict.fromkeys(assigned))
    )
    unknown = [arm for arm in assigned if arm not in arm_names]
    if unknown:
        raise ValueError(f"assignments contain unknown arm {unknown[0]!r}")
    weights = (
        _normalize_weights(expected_weights)
        if expected_weights is not None
        else _normalize_weights(arm_names)
    )
    counts = {arm: assigned.count(arm) for arm in arm_names}
    total = len(assigned)
    rows = [
        AssignmentArmBalance(
            arm=arm,
            assigned=counts[arm],
            observed_fraction=counts[arm] / total,
            expected_fraction=weights[arm],
            difference=counts[arm] / total - weights[arm],
        )
        for arm in arm_names
    ]
    srm = srm_diagnostic(counts, weights, min_expected_count=min_expected_count, alpha=alpha)
    return AssignmentBalance(
        total=total,
        arms=rows,
        max_abs_deviation=max((abs(row.difference) for row in rows), default=0.0),
        srm=srm,
    )


@dataclasses.dataclass(frozen=True)
class SwitchbackBlock:
    """One deterministic switchback time block."""

    index: int
    start_ts: float
    end_ts: float
    arm: str


@dataclasses.dataclass(frozen=True)
class SwitchbackSchedule:
    """Deterministic switchback schedule with balance diagnostics."""

    experiment_id: str
    block_size_s: float
    start_ts: float
    blocks: list[SwitchbackBlock]
    arm_counts: dict[str, int]
    expected_weights: dict[str, float]
    balance_max_abs_deviation: float

    def arm_at(self, timestamp: float) -> str:
        """Return the scheduled arm at ``timestamp``."""
        ts = float(timestamp)
        if not math.isfinite(ts):
            raise ValueError("timestamp must be finite")
        index = int(math.floor((ts - self.start_ts) / self.block_size_s))
        if index < 0 or index >= len(self.blocks):
            raise ValueError("timestamp is outside the switchback schedule")
        return self.blocks[index].arm


def switchback_schedule(
    experiment_id: str,
    arms: Mapping[str, float] | Sequence[str],
    block_size_s: float,
    n_blocks: int,
    *,
    salt: str = "",
    start_ts: float = 0.0,
) -> SwitchbackSchedule:
    """Build a deterministic switchback schedule.

    Equal-weight arms are balanced exactly per complete cycle of ``len(arms)``
    blocks using a salted hash-shuffled order. Unequal weights use the same
    weighted hash as ``assign_arm`` on the block index. Block boundaries are
    half-open ``[start, end)`` intervals.
    """
    if not experiment_id:
        raise ValueError("experiment_id must be non-empty")
    size = float(block_size_s)
    if not math.isfinite(size) or size <= 0.0:
        raise ValueError("block_size_s must be finite and positive")
    if isinstance(n_blocks, bool) or int(n_blocks) != n_blocks or n_blocks < 1:
        raise ValueError("n_blocks must be a positive integer")
    if int(n_blocks) > 100_000:
        raise ValueError("n_blocks must be at most 100000")
    if not math.isfinite(float(start_ts)):
        raise ValueError("start_ts must be finite")
    weights = _normalize_weights(arms)
    names = list(weights)
    equal = max(weights.values()) - min(weights.values()) < 1e-12
    blocks: list[SwitchbackBlock] = []
    counts = {name: 0 for name in names}
    for index in range(int(n_blocks)):
        if equal:
            cycle, position = divmod(index, len(names))
            order = _hash_order(names, salt, "switchback", experiment_id, str(cycle))
            arm = order[position]
        else:
            arm = assign_arm(str(index), experiment_id, weights, salt=f"{salt}|switchback")
        start = float(start_ts) + index * size
        blocks.append(SwitchbackBlock(index=index, start_ts=start, end_ts=start + size, arm=arm))
        counts[arm] += 1
    deviations = [abs(counts[name] / len(blocks) - weights[name]) for name in names]
    return SwitchbackSchedule(
        experiment_id=experiment_id,
        block_size_s=size,
        start_ts=float(start_ts),
        blocks=blocks,
        arm_counts=counts,
        expected_weights=weights,
        balance_max_abs_deviation=max(deviations, default=0.0),
    )


# ---------------------------------------------------------------------------
# Sample-ratio mismatch (SRM)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SRMArmRow:
    """Observed and expected counts for one arm."""

    arm: str
    observed: int
    expected: float
    relative_difference: float


@dataclasses.dataclass(frozen=True)
class SRMDiagnostic:
    """Sample-ratio-mismatch diagnostic for two or more arms."""

    arms: list[SRMArmRow]
    total: int
    expected_weights: dict[str, float]
    chi_square: float | None
    degrees_of_freedom: int
    p_value: float | None
    alpha: float
    min_expected_count: float
    underpowered: bool
    srm_detected: bool
    status: Literal["ok", "srm_detected", "underpowered"]


@dataclasses.dataclass(frozen=True)
class BinomialSRMResult:
    """Exact two-sided binomial SRM test for a two-arm experiment."""

    observed_a: int
    observed_b: int
    total: int
    expected_ratio_a: float
    p_value: float
    alpha: float
    underpowered: bool
    srm_detected: bool
    status: Literal["ok", "srm_detected", "underpowered"]


def srm_diagnostic(
    observed: Mapping[str, int] | Sequence[int],
    expected_weights: Mapping[str, float] | Sequence[float] | None = None,
    *,
    min_expected_count: float = 5.0,
    alpha: float = 0.001,
) -> SRMDiagnostic:
    """Run a Pearson chi-square SRM diagnostic with an expected-count floor."""
    if not math.isfinite(min_expected_count) or min_expected_count < 0.0:
        raise ValueError("min_expected_count must be finite and non-negative")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if isinstance(observed, Mapping):
        arm_names = list(observed.keys())
        observed_counts = [observed[name] for name in arm_names]
    else:
        observed_counts = list(observed)
        arm_names = [f"arm_{i}" for i in range(len(observed_counts))]
    if len(arm_names) < 2:
        raise ValueError("SRM requires at least two arms")
    if any(
        isinstance(count, bool) or int(count) != count or int(count) < 0
        for count in observed_counts
    ):
        raise ValueError("observed counts must be non-negative integers")
    counts = [int(count) for count in observed_counts]
    total = sum(counts)
    if total <= 0:
        raise ValueError("total observed count must be positive")
    if expected_weights is None:
        weights = {name: 1.0 / len(arm_names) for name in arm_names}
    elif isinstance(expected_weights, Mapping):
        if list(expected_weights.keys()) != arm_names:
            missing = set(arm_names) - set(expected_weights)
            extra = set(expected_weights) - set(arm_names)
            if missing or extra:
                raise ValueError("expected_weights keys must match observed arm names")
        weights = _normalize_weights({name: float(expected_weights[name]) for name in arm_names})
    else:
        raw = [float(weight) for weight in expected_weights]
        if len(raw) != len(arm_names):
            raise ValueError("expected_weights length must match observed arms")
        weights = _normalize_weights(dict(zip(arm_names, raw, strict=True)))
    expected_counts = [total * weights[name] for name in arm_names]
    rows = [
        SRMArmRow(
            arm=name,
            observed=count,
            expected=expected,
            relative_difference=(count - expected) / expected if expected > 0 else 0.0,
        )
        for name, count, expected in zip(arm_names, counts, expected_counts, strict=True)
    ]
    df = len(arm_names) - 1
    underpowered = any(expected < min_expected_count for expected in expected_counts)
    if underpowered:
        return SRMDiagnostic(
            arms=rows,
            total=total,
            expected_weights=weights,
            chi_square=None,
            degrees_of_freedom=df,
            p_value=None,
            alpha=alpha,
            min_expected_count=min_expected_count,
            underpowered=True,
            srm_detected=False,
            status="underpowered",
        )
    statistic = sum(
        (count - expected) ** 2 / expected
        for count, expected in zip(counts, expected_counts, strict=True)
    )
    p_value = chi_square_survival(statistic, df)
    detected = p_value < alpha
    return SRMDiagnostic(
        arms=rows,
        total=total,
        expected_weights=weights,
        chi_square=float(statistic),
        degrees_of_freedom=df,
        p_value=float(p_value),
        alpha=alpha,
        min_expected_count=min_expected_count,
        underpowered=False,
        srm_detected=detected,
        status="srm_detected" if detected else "ok",
    )


def binomial_two_sided_p_value(successes: int, trials: int, probability: float) -> float:
    """Exact two-sided binomial p-value using the method of small tails."""
    if isinstance(trials, bool) or int(trials) != trials or trials < 1:
        raise ValueError("trials must be a positive integer")
    if isinstance(successes, bool) or int(successes) != successes or not 0 <= successes <= trials:
        raise ValueError("successes must be an integer in [0, trials]")
    p = float(probability)
    if not math.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError("probability must be in (0, 1)")
    n = int(trials)
    k = int(successes)
    if k == 0 or k == n:
        # All outcomes on one side: the opposite extreme is equally or less likely only at 0/1.
        return float(2.0 * min(p**n, (1.0 - p) ** n)) if k in (0, n) else 1.0
    # Sum over all x whose pmf is <= pmf(k) (two-sided "as or more extreme").
    observed_log = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    total = 0.0
    for x in range(n + 1):
        log_pmf = (
            math.lgamma(n + 1)
            - math.lgamma(x + 1)
            - math.lgamma(n - x + 1)
            + x * math.log(p)
            + (n - x) * math.log1p(-p)
        )
        if log_pmf <= observed_log + 1e-12:
            total += math.exp(log_pmf)
    return float(min(1.0, total))


def binomial_srm_test(
    observed_a: int,
    observed_b: int,
    *,
    expected_ratio: float = 0.5,
    min_expected_count: float = 5.0,
    alpha: float = 0.001,
) -> BinomialSRMResult:
    """Exact binomial SRM test for a two-arm split."""
    for name, value in (("observed_a", observed_a), ("observed_b", observed_b)):
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    ratio = float(expected_ratio)
    if not math.isfinite(ratio) or not 0.0 < ratio < 1.0:
        raise ValueError("expected_ratio must be in (0, 1)")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    a, b = int(observed_a), int(observed_b)
    total = a + b
    if total <= 0:
        raise ValueError("total observed count must be positive")
    expected_a = total * ratio
    expected_b = total * (1.0 - ratio)
    underpowered = min(expected_a, expected_b) < float(min_expected_count)
    if underpowered:
        return BinomialSRMResult(
            observed_a=a,
            observed_b=b,
            total=total,
            expected_ratio_a=ratio,
            p_value=0.0,
            alpha=alpha,
            underpowered=True,
            srm_detected=False,
            status="underpowered",
        )
    p_value = binomial_two_sided_p_value(a, total, ratio)
    detected = p_value < alpha
    return BinomialSRMResult(
        observed_a=a,
        observed_b=b,
        total=total,
        expected_ratio_a=ratio,
        p_value=float(p_value),
        alpha=alpha,
        underpowered=False,
        srm_detected=detected,
        status="srm_detected" if detected else "ok",
    )


@dataclasses.dataclass(frozen=True)
class AAResult:
    """Diagnostics from repeated A/A simulations with one true outcome rate."""

    experiment_id: str
    arms: list[str]
    n_units: int
    n_replicates: int
    seed: int
    alpha: float
    outcome_probability: float
    srm_false_positive_rate: float
    outcome_false_positive_rate: float
    mean_max_balance_error: float
    underpowered_replicates: int
    monte_carlo_margin: float
    passed: bool
    caveat: str


def aa_validation(
    experiment_id: str,
    arms: Mapping[str, float] | Sequence[str],
    n_units: int,
    *,
    salt: str = "",
    seed: int = 0,
    n_replicates: int = 100,
    alpha: float = 0.05,
    outcome_probability: float = 0.2,
) -> AAResult:
    """Simulate repeated A/A assignments and measure false-positive diagnostics.

    Every replicate assigns ``n_units`` units deterministically with a
    replicate-specific salt and generates outcomes from the same Bernoulli
    distribution for every arm. SRM false positives are the fraction of
    adequately powered replicates flagged at ``alpha``; outcome false positives
    use a multi-arm chi-square test of equal success rates. The pass rule allows
    a three-standard-error Monte Carlo margin around ``alpha``.
    """
    if not experiment_id:
        raise ValueError("experiment_id must be non-empty")
    if isinstance(n_units, bool) or int(n_units) != n_units or n_units < 2:
        raise ValueError("n_units must be an integer >= 2")
    if isinstance(n_replicates, bool) or int(n_replicates) != n_replicates or n_replicates < 1:
        raise ValueError("n_replicates must be a positive integer")
    if int(n_replicates) > 5000 or int(n_units) > 1_000_000:
        raise ValueError(
            "A/A simulation size is too large; use <= 5000 replicates and <= 1e6 units"
        )
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    p = float(outcome_probability)
    if not math.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError("outcome_probability must be in (0, 1)")
    weights = _normalize_weights(arms)
    names = list(weights)
    if len(names) < 2:
        raise ValueError("A/A validation requires at least two arms")
    n = int(n_units)
    replicates = int(n_replicates)
    rng = np.random.default_rng(int(seed))
    srm_flags = 0
    srm_valid = 0
    outcome_flags = 0
    outcome_valid = 0
    underpowered = 0
    balance_errors: list[float] = []
    for replicate in range(replicates):
        outcomes = rng.random(n) < p
        counts = {name: 0 for name in names}
        successes = {name: 0 for name in names}
        for index in range(n):
            arm = assign_arm(str(index), experiment_id, weights, salt=f"{salt}|aa|{replicate}")
            counts[arm] += 1
            successes[arm] += int(outcomes[index])
        diag = srm_diagnostic(counts, weights, alpha=alpha)
        if diag.underpowered:
            underpowered += 1
        else:
            srm_valid += 1
            if diag.srm_detected:
                srm_flags += 1
        balance_errors.append(max(abs(counts[name] / n - weights[name]) for name in names))
        total_successes = sum(successes.values())
        total_failures = n - total_successes
        table_ok = total_successes > 0 and total_failures > 0
        if table_ok:
            expected_cells = []
            observed_cells = []
            for name in names:
                expected_s = counts[name] * (total_successes / n)
                expected_f = counts[name] * (total_failures / n)
                expected_cells.extend([expected_s, expected_f])
                observed_cells.extend([successes[name], counts[name] - successes[name]])
            if min(expected_cells) < 5.0:
                table_ok = False
            else:
                stat = sum(
                    (obs - exp) ** 2 / exp
                    for obs, exp in zip(observed_cells, expected_cells, strict=True)
                    if exp > 0
                )
                if chi_square_survival(stat, len(names) - 1) < alpha:
                    outcome_flags += 1
        if table_ok:
            outcome_valid += 1
    srm_rate = srm_flags / srm_valid if srm_valid else 0.0
    outcome_rate = outcome_flags / outcome_valid if outcome_valid else 0.0
    margin = 3.0 * math.sqrt(alpha * (1.0 - alpha) / replicates)
    passed = (
        srm_valid > 0
        and outcome_valid > 0
        and srm_rate <= alpha + margin
        and outcome_rate <= alpha + margin
    )
    return AAResult(
        experiment_id=experiment_id,
        arms=names,
        n_units=n,
        n_replicates=replicates,
        seed=int(seed),
        alpha=alpha,
        outcome_probability=p,
        srm_false_positive_rate=float(srm_rate),
        outcome_false_positive_rate=float(outcome_rate),
        mean_max_balance_error=float(np.mean(balance_errors)) if balance_errors else 0.0,
        underpowered_replicates=int(underpowered),
        monte_carlo_margin=float(margin),
        passed=bool(passed),
        caveat=(
            "Monte Carlo false-positive rates have sampling error; the pass rule uses a "
            "three-standard-error margin. A/A diagnostics do not replace an actual A/B test."
        ),
    )


# ---------------------------------------------------------------------------
# CUPED
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CUPEDResult:
    """Result of CUPED covariate adjustment on one outcome vector."""

    n: int
    theta: float
    raw_mean: float
    adjusted_mean: float
    raw_variance: float
    adjusted_variance: float
    variance_reduction: float
    correlation: float
    adjusted_outcomes: list[float]
    caveat: str


def cuped_adjust(
    outcomes: Sequence[float] | np.ndarray,
    pre_period: Sequence[float] | np.ndarray,
    *,
    theta: float | None = None,
) -> CUPEDResult:
    """Adjust outcomes with a pre-period covariate using CUPED."""
    y = _as_1d_float(outcomes, "outcomes")
    x = _as_1d_float(pre_period, "pre_period")
    if y.shape != x.shape:
        raise ValueError("outcomes and pre_period must have the same length")
    if y.size < 2:
        raise ValueError("CUPED requires at least two observations")
    mean_y = float(np.mean(y))
    mean_x = float(np.mean(x))
    var_y = float(np.var(y, ddof=1))
    var_x = float(np.var(x, ddof=1))
    if theta is None:
        cov_xy = float(np.sum((x - mean_x) * (y - mean_y)) / (x.size - 1))
        if var_x <= _EPS:
            raise ValueError("pre_period variance must be positive to estimate theta")
        theta_value = cov_xy / var_x
    else:
        theta_value = float(theta)
        if not math.isfinite(theta_value):
            raise ValueError("theta must be finite")
    adjusted = y - theta_value * (x - mean_x)
    adjusted_mean = float(np.mean(adjusted))
    adjusted_var = float(np.var(adjusted, ddof=1))
    reduction = 1.0 - adjusted_var / var_y if var_y > _EPS else 0.0
    corr = 0.0
    if var_y > _EPS and var_x > _EPS:
        corr = float(np.corrcoef(x, y)[0, 1])
    return CUPEDResult(
        n=int(y.size),
        theta=float(theta_value),
        raw_mean=mean_y,
        adjusted_mean=adjusted_mean,
        raw_variance=var_y,
        adjusted_variance=adjusted_var,
        variance_reduction=float(reduction),
        correlation=corr,
        adjusted_outcomes=[float(v) for v in adjusted],
        caveat=(
            "CUPED variance reduction is a sample estimate and assumes the covariate is "
            "pre-treatment and unaffected by assignment; it does not remove confounding."
        ),
    )


@dataclasses.dataclass(frozen=True)
class CUPEDEffect:
    """CUPED-adjusted two-arm effect and Welch interval."""

    theta: float
    treatment_mean_adjusted: float
    control_mean_adjusted: float
    difference: float
    interval: IntervalEstimate
    variance_reduction_treatment: float
    variance_reduction_control: float
    caveat: str


def cuped_effect(
    treatment_outcomes: Sequence[float] | np.ndarray,
    control_outcomes: Sequence[float] | np.ndarray,
    treatment_pre: Sequence[float] | np.ndarray,
    control_pre: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> CUPEDEffect:
    """Compute a pooled-theta CUPED treatment effect with a Welch interval."""
    yt = _as_1d_float(treatment_outcomes, "treatment_outcomes")
    yc = _as_1d_float(control_outcomes, "control_outcomes")
    xt = _as_1d_float(treatment_pre, "treatment_pre")
    xc = _as_1d_float(control_pre, "control_pre")
    if yt.size < 2 or yc.size < 2:
        raise ValueError("CUPED effect requires at least two observations per arm")
    if yt.shape != xt.shape or yc.shape != xc.shape:
        raise ValueError("outcomes and pre_period vectors must align within each arm")
    all_y = np.concatenate([yt, yc])
    all_x = np.concatenate([xt, xc])
    pooled = cuped_adjust(all_y, all_x)
    adj_t = cuped_adjust(yt, xt, theta=pooled.theta)
    adj_c = cuped_adjust(yc, xc, theta=pooled.theta)
    interval = welch_confidence_interval(
        adj_t.adjusted_outcomes, adj_c.adjusted_outcomes, alpha=alpha
    )
    return CUPEDEffect(
        theta=pooled.theta,
        treatment_mean_adjusted=adj_t.adjusted_mean,
        control_mean_adjusted=adj_c.adjusted_mean,
        difference=interval.estimate,
        interval=interval,
        variance_reduction_treatment=adj_t.variance_reduction,
        variance_reduction_control=adj_c.variance_reduction,
        caveat=(
            "Pooled theta is estimated on observed data; CUPED variance reduction is a "
            "diagnostic, not a guarantee, and the covariate must be pre-treatment."
        ),
    )


# ---------------------------------------------------------------------------
# Confidence intervals, multiplicity and segment safety
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class IntervalEstimate:
    """Difference estimate with a Welch or normal confidence interval."""

    estimate: float
    lower: float
    upper: float
    standard_error: float
    critical_value: float
    degrees_of_freedom: float | None
    p_value: float
    method: Literal["welch", "normal"]
    alpha: float
    finite_sample_caveat: str


def welch_confidence_interval(
    treatment: Sequence[float] | np.ndarray,
    control: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    method: Literal["welch", "normal"] = "welch",
) -> IntervalEstimate:
    """Difference-in-means interval using Welch's t or a normal approximation."""
    if method not in {"welch", "normal"}:
        raise ValueError("method must be 'welch' or 'normal'")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    yt = _as_1d_float(treatment, "treatment")
    yc = _as_1d_float(control, "control")
    nt, nc = int(yt.size), int(yc.size)
    diff = float(np.mean(yt) - np.mean(yc))
    vt = float(np.var(yt, ddof=1)) if nt > 1 else 0.0
    vc = float(np.var(yc, ddof=1)) if nc > 1 else 0.0
    se = math.sqrt(vt / nt + vc / nc)
    df: float | None = None
    if se <= _EPS:
        critical = 0.0
        p_value = 1.0 if abs(diff) <= _EPS else 0.0
        lower = upper = diff
    else:
        if method == "welch":
            term_t = vt / nt
            term_c = vc / nc
            denominator = 0.0
            if nt > 1:
                denominator += term_t**2 / (nt - 1)
            if nc > 1:
                denominator += term_c**2 / (nc - 1)
            if denominator <= _EPS:
                df = float(nt + nc - 2)
            else:
                df = float((term_t + term_c) ** 2 / denominator)
            critical = student_t_critical(df, alpha, two_sided=True)
            p_value = student_t_two_sided_p_value(abs(diff) / se, df)
        else:
            critical = _normal_critical(alpha, two_sided=True)
            p_value = float(2.0 * normal_sf(abs(diff) / se))
        lower = diff - critical * se
        upper = diff + critical * se
    caveat = ""
    if method == "normal" or min(nt, nc) < 30:
        caveat = (
            "Normal or small-sample approximation; intervals assume independent observations "
            "and finite variance, and may under-cover for skewed or heavy-tailed outcomes."
        )
    return IntervalEstimate(
        estimate=float(diff),
        lower=float(lower),
        upper=float(upper),
        standard_error=float(se),
        critical_value=float(critical),
        degrees_of_freedom=df,
        p_value=float(p_value),
        method=method,
        alpha=alpha,
        finite_sample_caveat=caveat,
    )


@dataclasses.dataclass(frozen=True)
class HolmEntry:
    """One Holm-Bonferroni adjusted hypothesis."""

    name: str
    p_value: float
    adjusted_p_value: float
    rank: int
    rejected: bool


@dataclasses.dataclass(frozen=True)
class HolmResult:
    """Holm-Bonferroni step-down multiple-testing result."""

    entries: list[HolmEntry]
    alpha: float
    rejected: list[str]
    method: str


def holm_bonferroni(
    p_values: Mapping[str, float] | Sequence[float],
    *,
    alpha: float = 0.05,
    names: Sequence[str] | None = None,
) -> HolmResult:
    """Apply Holm-Bonferroni step-down adjustment and return monotone adjusted p-values."""
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if isinstance(p_values, Mapping):
        items = [(str(name), float(value)) for name, value in p_values.items()]
    else:
        values = [float(value) for value in p_values]
        if names is None:
            labels = [f"hypothesis_{i}" for i in range(len(values))]
        else:
            labels = [str(name) for name in names]
            if len(labels) != len(values):
                raise ValueError("names length must match p_values")
        items = list(zip(labels, values, strict=True))
    if len({name for name, _ in items}) != len(items):
        raise ValueError("hypothesis names must be unique")
    for name, value in items:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"p-value for {name!r} must be in [0, 1]")
    if not items:
        return HolmResult(entries=[], alpha=alpha, rejected=[], method="holm_bonferroni")
    m = len(items)
    ordered = sorted(items, key=lambda pair: pair[1])
    adjusted_values: list[float] = []
    running = 0.0
    for rank, (_, p_value) in enumerate(ordered):
        candidate = min(1.0, (m - rank) * p_value)
        running = max(running, candidate)
        adjusted_values.append(running)
    entries: list[HolmEntry] = []
    rejected_names: list[str] = []
    for rank, ((name, p_value), adjusted) in enumerate(
        zip(ordered, adjusted_values, strict=True), start=1
    ):
        rejected = adjusted <= alpha
        if rejected:
            rejected_names.append(name)
        entries.append(
            HolmEntry(
                name=name,
                p_value=float(p_value),
                adjusted_p_value=float(adjusted),
                rank=rank,
                rejected=bool(rejected),
            )
        )
    return HolmResult(
        entries=entries, alpha=alpha, rejected=rejected_names, method="holm_bonferroni"
    )


@dataclasses.dataclass(frozen=True)
class SegmentInput:
    """Outcome arrays for one experiment segment."""

    name: str
    treatment: Sequence[float] | np.ndarray
    control: Sequence[float] | np.ndarray


@dataclasses.dataclass(frozen=True)
class SegmentResult:
    """Per-segment regression analysis result."""

    name: str
    n_treatment: int
    n_control: int
    estimate: float
    lower: float
    upper: float
    p_value: float | None
    adjusted_p_value: float | None
    status: Literal["ok", "regressed", "insufficient_data"]
    point_regression: bool


@dataclasses.dataclass(frozen=True)
class SegmentRegressionResult:
    """Multi-segment guardrail analysis with fail-closed semantics."""

    segments: list[SegmentResult]
    alpha: float
    min_segment_size: int
    max_segment_regression: float | None
    require_significance: bool
    gate_passed: bool
    failed_segments: list[str]
    method: str
    caveat: str


def segment_regression_analysis(
    segments: Sequence[SegmentInput]
    | Mapping[str, SegmentInput | tuple[Sequence[float], Sequence[float]]],
    *,
    alpha: float = 0.05,
    min_segment_size: int = 30,
    max_segment_regression: float | None = None,
    require_significance: bool = False,
    correction: Literal["holm", "none"] = "holm",
) -> SegmentRegressionResult:
    """Check segment guardrails with optional fail-closed sample and regression rules.

    A segment is marked ``insufficient_data`` when either arm has fewer than
    ``min_segment_size`` observations. When ``max_segment_regression`` is set,
    a point estimate below ``-max_segment_regression`` is marked regressed
    (or only when the multiplicity-adjusted p-value is at most ``alpha`` if
    ``require_significance`` is true). Missing or insufficient segments set
    ``gate_passed`` to false when a regression threshold is supplied.
    """
    if (
        not isinstance(min_segment_size, int)
        or isinstance(min_segment_size, bool)
        or min_segment_size < 2
    ):
        raise ValueError("min_segment_size must be an integer >= 2")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if max_segment_regression is not None:
        threshold = float(max_segment_regression)
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("max_segment_regression must be finite and non-negative")
    else:
        threshold = None
    if correction not in {"holm", "none"}:
        raise ValueError("correction must be 'holm' or 'none'")
    inputs: list[SegmentInput] = []
    if isinstance(segments, Mapping):
        for name, value in segments.items():
            if isinstance(value, SegmentInput):
                if value.name != name:
                    raise ValueError("segment mapping key and input name must match")
                inputs.append(value)
            else:
                if len(value) != 2:
                    raise ValueError("segment mapping values must be (treatment, control)")
                inputs.append(SegmentInput(name=str(name), treatment=value[0], control=value[1]))
    else:
        inputs = list(segments)
    if not inputs:
        raise ValueError("segments must be non-empty")
    if len({segment.name for segment in inputs}) != len(inputs):
        raise ValueError("segment names must be unique")
    prelim: list[dict[str, Any]] = []
    p_values: dict[str, float] = {}
    for segment in inputs:
        yt = _as_1d_float(segment.treatment, f"segment {segment.name!r} treatment")
        yc = _as_1d_float(segment.control, f"segment {segment.name!r} control")
        if yt.size < min_segment_size or yc.size < min_segment_size:
            prelim.append(
                {
                    "name": segment.name,
                    "n_t": int(yt.size),
                    "n_c": int(yc.size),
                    "insufficient": True,
                    "interval": None,
                }
            )
            continue
        interval = welch_confidence_interval(yt, yc, alpha=alpha)
        prelim.append(
            {
                "name": segment.name,
                "n_t": int(yt.size),
                "n_c": int(yc.size),
                "insufficient": False,
                "interval": interval,
            }
        )
        p_values[segment.name] = interval.p_value
    holm = holm_bonferroni(p_values, alpha=alpha) if correction == "holm" and p_values else None
    adjusted_map = (
        {entry.name: entry.adjusted_p_value for entry in holm.entries}
        if holm is not None
        else {name: value for name, value in p_values.items()}
    )
    results: list[SegmentResult] = []
    failed: list[str] = []
    for item in prelim:
        name = str(item["name"])
        if item["insufficient"]:
            results.append(
                SegmentResult(
                    name=name,
                    n_treatment=int(item["n_t"]),
                    n_control=int(item["n_c"]),
                    estimate=0.0,
                    lower=0.0,
                    upper=0.0,
                    p_value=None,
                    adjusted_p_value=None,
                    status="insufficient_data",
                    point_regression=False,
                )
            )
            if threshold is not None:
                failed.append(name)
            continue
        interval = item["interval"]
        assert isinstance(interval, IntervalEstimate)
        point_regression = threshold is not None and interval.estimate < -threshold
        adjusted_p = adjusted_map.get(name)
        significant = adjusted_p is not None and adjusted_p <= alpha
        regressed = point_regression and (significant or not require_significance)
        status: Literal["ok", "regressed", "insufficient_data"] = "regressed" if regressed else "ok"
        if regressed:
            failed.append(name)
        results.append(
            SegmentResult(
                name=name,
                n_treatment=int(item["n_t"]),
                n_control=int(item["n_c"]),
                estimate=float(interval.estimate),
                lower=float(interval.lower),
                upper=float(interval.upper),
                p_value=float(interval.p_value),
                adjusted_p_value=float(adjusted_p) if adjusted_p is not None else None,
                status=status,
                point_regression=bool(point_regression),
            )
        )
    gate_passed = (
        not failed
        if threshold is not None
        else all(segment.status != "insufficient_data" for segment in results)
    )
    if threshold is None:
        # Without a regression threshold, report insufficient data as a warning in failed list.
        failed = [segment.name for segment in results if segment.status == "insufficient_data"]
    return SegmentRegressionResult(
        segments=results,
        alpha=alpha,
        min_segment_size=min_segment_size,
        max_segment_regression=threshold,
        require_significance=bool(require_significance),
        gate_passed=bool(gate_passed),
        failed_segments=failed,
        method=f"welch_t_{correction}",
        caveat=(
            "Segments are observational slices; Welch intervals assume independent observations, "
            "and multiplicity adjustment controls family-wise error only under valid assumptions."
        ),
    )


# ---------------------------------------------------------------------------
# Sequential monitoring
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ConfidenceSequencePoint:
    """One empirical-Bernstein confidence-sequence point."""

    n: int
    alpha_used: float
    mean: float
    variance: float
    lower: float
    upper: float
    half_width: float


@dataclasses.dataclass(frozen=True)
class ConfidenceSequenceResult:
    """Final empirical-Bernstein confidence sequence interval."""

    n: int
    alpha: float
    alpha_used_at_n: float
    mean: float
    variance: float
    lower: float
    upper: float
    half_width: float
    value_min: float
    value_max: float
    method: str
    caveat: str


def _empirical_bernstein_normalised(
    values: np.ndarray, alpha: float, value_min: float, value_max: float
) -> ConfidenceSequencePoint:
    n = int(values.size)
    scale = value_max - value_min
    norm = (values - value_min) / scale
    mean = float(np.mean(norm))
    if n == 1:
        return ConfidenceSequencePoint(
            n=1,
            alpha_used=alpha / 2.0,
            mean=float(np.mean(values)),
            variance=0.0,
            lower=value_min,
            upper=value_max,
            half_width=scale / 2.0,
        )
    # Union bound over all looks t >= 2: sum_{t=2}^inf 1/(t(t+1)) = 1/2.
    alpha_t = alpha / (n * (n + 1))
    delta_t = alpha_t
    log_term = math.log(2.0 / delta_t)
    variance_norm = float(np.mean((norm - mean) ** 2))
    half_norm = math.sqrt(2.0 * variance_norm * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))
    lower_norm = max(0.0, mean - half_norm)
    upper_norm = min(1.0, mean + half_norm)
    return ConfidenceSequencePoint(
        n=n,
        alpha_used=float(alpha_t),
        mean=float(np.mean(values)),
        variance=float(variance_norm * scale * scale),
        lower=float(value_min + lower_norm * scale),
        upper=float(value_min + upper_norm * scale),
        half_width=float(half_norm * scale),
    )


def empirical_bernstein_path(
    values: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    value_min: float = 0.0,
    value_max: float = 1.0,
) -> list[ConfidenceSequencePoint]:
    """Return the anytime-valid empirical-Bernstein confidence sequence path."""
    arr = _as_1d_float(values, "values")
    a = float(alpha)
    lower_b = float(value_min)
    upper_b = float(value_max)
    if not math.isfinite(a) or not 0.0 < a < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not math.isfinite(lower_b) or not math.isfinite(upper_b) or upper_b <= lower_b:
        raise ValueError("value_max must be finite and greater than value_min")
    if np.any(arr < lower_b - 1e-12) or np.any(arr > upper_b + 1e-12):
        raise ValueError("values must lie within [value_min, value_max]")
    clipped = np.clip(arr, lower_b, upper_b)
    return [
        _empirical_bernstein_normalised(clipped[:index], a, lower_b, upper_b)
        for index in range(1, clipped.size + 1)
    ]


def empirical_bernstein_cs(
    values: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    value_min: float = 0.0,
    value_max: float = 1.0,
) -> ConfidenceSequenceResult:
    """Compute a time-uniform empirical-Bernstein confidence sequence interval."""
    arr = _as_1d_float(values, "values")
    a = float(alpha)
    lower_b = float(value_min)
    upper_b = float(value_max)
    if not math.isfinite(a) or not 0.0 < a < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not math.isfinite(lower_b) or not math.isfinite(upper_b) or upper_b <= lower_b:
        raise ValueError("value_max must be finite and greater than value_min")
    if np.any(arr < lower_b - 1e-12) or np.any(arr > upper_b + 1e-12):
        raise ValueError("values must lie within [value_min, value_max]")
    clipped = np.clip(arr, lower_b, upper_b)
    point = _empirical_bernstein_normalised(clipped, a, lower_b, upper_b)
    return ConfidenceSequenceResult(
        n=point.n,
        alpha=float(alpha),
        alpha_used_at_n=point.alpha_used,
        mean=point.mean,
        variance=point.variance,
        lower=point.lower,
        upper=point.upper,
        half_width=point.half_width,
        value_min=float(value_min),
        value_max=float(value_max),
        method="empirical_bernstein_union_bound",
        caveat=(
            "Bounded-outcome confidence sequence using a fixed-time empirical Bernstein bound "
            "with union-bound alpha split alpha/(t*(t+1)); conservative for small samples. "
            "Observations must be bounded and independent (or a valid martingale difference)."
        ),
    )


@dataclasses.dataclass(frozen=True)
class AlphaSpendingPoint:
    """Cumulative alpha spending and boundary at one information fraction."""

    method: Literal["obrien_fleming", "pocock"]
    information_fraction: float
    cumulative_alpha_spent: float
    incremental_alpha_spent: float
    z_boundary: float
    two_sided: bool


def _spending_from_previous(
    previous_spent: float,
    *,
    alpha: float,
    information_fraction: float,
    method: Literal["obrien_fleming", "pocock"],
) -> AlphaSpendingPoint:
    t = float(information_fraction)
    a = float(alpha)
    prev = float(previous_spent)
    if not math.isfinite(t) or not 0.0 < t <= 1.0:
        raise ValueError("information_fraction must be in (0, 1]")
    if not math.isfinite(a) or not 0.0 < a < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not math.isfinite(prev) or prev < 0.0 or prev > a + 1e-12:
        raise ValueError("previous_spent must be in [0, alpha]")
    if method == "obrien_fleming":
        z_alpha_half = normal_ppf(1.0 - a / 2.0)
        cumulative = 2.0 * normal_sf(z_alpha_half / math.sqrt(t))
    elif method == "pocock":
        cumulative = a * math.log(1.0 + (math.e - 1.0) * t)
    else:
        raise ValueError("method must be 'obrien_fleming' or 'pocock'")
    cumulative = min(a, max(prev, cumulative))
    incremental = max(0.0, cumulative - prev)
    boundary = math.inf if cumulative <= 0.0 else normal_ppf(1.0 - cumulative / 2.0)
    return AlphaSpendingPoint(
        method=method,
        information_fraction=t,
        cumulative_alpha_spent=float(cumulative),
        incremental_alpha_spent=float(incremental),
        z_boundary=float(boundary),
        two_sided=True,
    )


def alpha_spending_boundary(
    alpha: float,
    information_fraction: float,
    *,
    method: Literal["obrien_fleming", "pocock"] = "obrien_fleming",
    previous_spent: float = 0.0,
) -> AlphaSpendingPoint:
    """Return cumulative alpha spending and two-sided z boundary at one look."""
    return _spending_from_previous(
        previous_spent,
        alpha=alpha,
        information_fraction=information_fraction,
        method=method,
    )


def alpha_spending_schedule(
    alpha: float,
    information_fractions: Sequence[float],
    *,
    method: Literal["obrien_fleming", "pocock"] = "obrien_fleming",
) -> list[AlphaSpendingPoint]:
    """Return monotone alpha spending across increasing information fractions."""
    fractions = [float(value) for value in information_fractions]
    if not fractions:
        raise ValueError("information_fractions must be non-empty")
    if any(not math.isfinite(value) or not 0.0 < value <= 1.0 for value in fractions):
        raise ValueError("information fractions must be in (0, 1]")
    if any(b < a for a, b in zip(fractions, fractions[1:], strict=False)):
        raise ValueError("information fractions must be nondecreasing")
    if fractions[-1] > 1.0:
        raise ValueError("information fractions must end at or below 1")
    points: list[AlphaSpendingPoint] = []
    spent = 0.0
    for fraction in fractions:
        point = _spending_from_previous(
            spent, alpha=alpha, information_fraction=fraction, method=method
        )
        points.append(point)
        spent = point.cumulative_alpha_spent
    return points


@dataclasses.dataclass(frozen=True)
class SequentialDifferenceResult:
    """Anytime-valid lower/upper bounds for a treatment-minus-control difference."""

    method: str
    estimate: float
    lower: float
    upper: float
    threshold: float
    threshold_met: bool
    decision: Literal["continue", "stop_better", "stop_worse"]
    alpha: float
    n_treatment: int
    n_control: int
    treatment: ConfidenceSequenceResult
    control: ConfidenceSequenceResult
    caveat: str


def sequential_difference(
    treatment: Sequence[float] | np.ndarray,
    control: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    value_min: float = 0.0,
    value_max: float = 1.0,
    threshold: float = 0.0,
) -> SequentialDifferenceResult:
    """Compute anytime-valid bounds for a difference using two confidence sequences.

    Each arm receives an anytime-valid ``(1 - alpha/2)`` empirical-Bernstein
    sequence; the difference interval is ``[L_t - U_c, U_t - L_c]``.
    """
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    yt = _as_1d_float(treatment, "treatment")
    yc = _as_1d_float(control, "control")
    arm_alpha = alpha / 2.0
    t_cs = empirical_bernstein_cs(yt, alpha=arm_alpha, value_min=value_min, value_max=value_max)
    c_cs = empirical_bernstein_cs(yc, alpha=arm_alpha, value_min=value_min, value_max=value_max)
    estimate = t_cs.mean - c_cs.mean
    lower = t_cs.lower - c_cs.upper
    upper = t_cs.upper - c_cs.lower
    if lower > threshold:
        decision: Literal["continue", "stop_better", "stop_worse"] = "stop_better"
    elif upper < 0.0:
        decision = "stop_worse"
    else:
        decision = "continue"
    return SequentialDifferenceResult(
        method="empirical_bernstein_union_bound",
        estimate=float(estimate),
        lower=float(lower),
        upper=float(upper),
        threshold=float(threshold),
        threshold_met=bool(lower > threshold),
        decision=decision,
        alpha=alpha,
        n_treatment=int(yt.size),
        n_control=int(yc.size),
        treatment=t_cs,
        control=c_cs,
        caveat=(
            "Time-uniform difference bounds use a union bound across both arms. They are "
            "conservative and do not adjust for delayed outcomes or interference."
        ),
    )


@dataclasses.dataclass(frozen=True)
class MSPRTResult:
    """Bernoulli mixture sequential probability ratio test result."""

    successes_treatment: int
    n_treatment: int
    successes_control: int
    n_control: int
    treatment_rate: float
    control_rate: float
    log_bayes_factor: float
    bayes_factor: float
    threshold: float
    reject: bool
    direction: Literal["treatment_better", "treatment_worse", "inconclusive"]
    alpha: float
    prior_tau: float
    caveat: str


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    if not math.isfinite(maximum):
        return maximum
    return maximum + math.log(float(np.sum(np.exp(values - maximum))))


def msprt_two_arm(
    successes_treatment: int,
    n_treatment: int,
    successes_control: int,
    n_control: int,
    *,
    alpha: float = 0.05,
    prior_tau: float = 0.25,
    n_grid: int = 41,
) -> MSPRTResult:
    """Mixture SPRT for a two-arm Bernoulli experiment with a normal prior on log-odds lift.

    The control rate is conditioned on as the baseline rate; the treatment
    log-odds is ``logit(p_control) + delta`` with ``delta ~ N(0, prior_tau^2)``.
    The Bayes factor is the integrated likelihood ratio against ``delta = 0``.
    The test rejects when ``BF >= 1 / alpha``.
    """
    for name, value, minimum in (
        ("n_treatment", n_treatment, 1),
        ("n_control", n_control, 1),
    ):
        if isinstance(value, bool) or int(value) != value or int(value) < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name, value, maximum in (
        ("successes_treatment", successes_treatment, n_treatment),
        ("successes_control", successes_control, n_control),
    ):
        if isinstance(value, bool) or int(value) != value or not 0 <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not math.isfinite(prior_tau) or prior_tau <= 0.0:
        raise ValueError("prior_tau must be finite and positive")
    if isinstance(n_grid, bool) or int(n_grid) != n_grid or n_grid < 11:
        raise ValueError("n_grid must be an integer >= 11")
    if int(n_grid) > 501:
        raise ValueError("n_grid must be at most 501")
    st, nt = int(successes_treatment), int(n_treatment)
    sc, nc = int(successes_control), int(n_control)
    # Smoothed baseline rate for the log-odds parameterisation.
    p_control = (sc + 0.5) / (nc + 1.0)
    logit_control = math.log(p_control / (1.0 - p_control))
    grid = np.linspace(-6.0 * prior_tau, 6.0 * prior_tau, int(n_grid))
    log_prior_weights = -0.5 * (grid / prior_tau) ** 2
    log_prior_weights -= _logsumexp(log_prior_weights)
    log_likelihoods = np.empty_like(grid)
    for index, delta in enumerate(grid):
        logit_t = logit_control + float(delta)
        # Stable evaluation of log(sigmoid(logit_t)) and log(1 - sigmoid(logit_t)).
        if logit_t >= 0:
            log_p_t = -math.log1p(math.exp(-logit_t))
            log_1mp_t = -math.log1p(math.exp(logit_t))
        else:
            log_p_t = logit_t - math.log1p(math.exp(logit_t))
            log_1mp_t = -math.log1p(math.exp(-logit_t)) + logit_t
        log_likelihoods[index] = st * log_p_t + (nt - st) * log_1mp_t
    log_marginal_alt = _logsumexp(log_likelihoods + log_prior_weights)
    p_t_null = p_control
    log_null = st * math.log(p_t_null) + (nt - st) * math.log1p(-p_t_null)
    log_bf = float(log_marginal_alt - log_null)
    log_bf = max(-700.0, min(700.0, log_bf))
    bayes_factor = float(math.exp(log_bf))
    threshold = 1.0 / alpha
    reject = log_bf >= math.log(threshold)
    posterior = np.exp(log_likelihoods + log_prior_weights - log_marginal_alt)
    posterior_mean_delta = float(np.sum(posterior * grid))
    if reject and posterior_mean_delta > 0:
        direction: Literal["treatment_better", "treatment_worse", "inconclusive"] = (
            "treatment_better"
        )
    elif reject and posterior_mean_delta < 0:
        direction = "treatment_worse"
    else:
        direction = "inconclusive"
    return MSPRTResult(
        successes_treatment=st,
        n_treatment=nt,
        successes_control=sc,
        n_control=nc,
        treatment_rate=st / nt,
        control_rate=sc / nc,
        log_bayes_factor=float(log_bf),
        bayes_factor=bayes_factor,
        threshold=float(threshold),
        reject=bool(reject),
        direction=direction,
        alpha=alpha,
        prior_tau=float(prior_tau),
        caveat=(
            "mSPRT conditions on the control rate and integrates a normal prior on the "
            "treatment log-odds lift; results depend on prior_tau and do not replace a "
            "preregistered primary endpoint."
        ),
    )


@dataclasses.dataclass(frozen=True)
class SequentialAnalysisResult:
    """Unified sequential monitoring result with bounds, decision and alpha budget."""

    method: str
    estimate: float
    lower: float | None
    upper: float | None
    threshold: float
    threshold_met: bool
    decision: str
    alpha: float
    alpha_spent: float | None
    alpha_remaining: float | None
    n_treatment: int
    n_control: int
    details: dict[str, Any]
    caveat: str


def sequential_analysis(
    treatment: Sequence[float] | np.ndarray,
    control: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    method: Literal["empirical_bernstein", "msprt"] = "empirical_bernstein",
    value_min: float = 0.0,
    value_max: float = 1.0,
    threshold: float = 0.0,
    msprt_tau: float = 0.25,
    msprt_n_grid: int = 41,
    spending_method: Literal["obrien_fleming", "pocock"] = "obrien_fleming",
    information_fraction: float | None = None,
) -> SequentialAnalysisResult:
    """Run sequential monitoring with an explicit anytime-valid method."""
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    yt = _as_1d_float(treatment, "treatment")
    yc = _as_1d_float(control, "control")
    spent: float | None = None
    remaining: float | None = None
    if information_fraction is not None:
        spend_point = alpha_spending_boundary(alpha, information_fraction, method=spending_method)
        spent = spend_point.cumulative_alpha_spent
        remaining = max(0.0, alpha - spent)
    if method == "empirical_bernstein":
        result = sequential_difference(
            yt,
            yc,
            alpha=alpha,
            value_min=value_min,
            value_max=value_max,
            threshold=threshold,
        )
        if spent is None:
            # Union-bound budget consumed by looks t=2..n: sum 1/(t(t+1)) = 1/2 - 1/(n+1).
            n_looks = min(int(yt.size), int(yc.size))
            union_fraction = 0.5 - 1.0 / (n_looks + 1.0) if n_looks >= 2 else 0.0
            spent = max(0.0, alpha * union_fraction)
            remaining = max(0.0, alpha - spent)
        details = {
            "treatment_bounds": [
                result.treatment.lower,
                result.treatment.upper,
            ],
            "control_bounds": [result.control.lower, result.control.upper],
            "worst_case_looks": min(int(yt.size), int(yc.size)),
        }
        return SequentialAnalysisResult(
            method="empirical_bernstein",
            estimate=result.estimate,
            lower=result.lower,
            upper=result.upper,
            threshold=threshold,
            threshold_met=result.threshold_met,
            decision=result.decision,
            alpha=alpha,
            alpha_spent=float(spent),
            alpha_remaining=float(remaining if remaining is not None else 0.0),
            n_treatment=int(yt.size),
            n_control=int(yc.size),
            details=details,
            caveat=result.caveat,
        )
    if method == "msprt":
        if not (np.all((yt == 0.0) | (yt == 1.0)) and np.all((yc == 0.0) | (yc == 1.0))):
            raise ValueError("msprt requires binary 0/1 outcomes in both arms")
        st, nt = int(np.sum(yt)), int(yt.size)
        sc, nc = int(np.sum(yc)), int(yc.size)
        m = msprt_two_arm(st, nt, sc, nc, alpha=alpha, prior_tau=msprt_tau, n_grid=msprt_n_grid)
        decision = "continue"
        if m.reject and m.direction == "treatment_better":
            decision = "stop_better"
        elif m.reject and m.direction == "treatment_worse":
            decision = "stop_worse"
        interval = welch_confidence_interval(yt, yc, alpha=alpha)
        details = {
            "msprt": dataclasses.asdict(m),
            "descriptive_interval": {
                "lower": interval.lower,
                "upper": interval.upper,
                "method": interval.method,
            },
            "note": "Descriptive Welch interval is not a sequential boundary.",
        }
        return SequentialAnalysisResult(
            method="msprt",
            estimate=m.treatment_rate - m.control_rate,
            lower=None,
            upper=None,
            threshold=threshold,
            threshold_met=bool(m.reject and m.direction == "treatment_better"),
            decision=decision,
            alpha=alpha,
            alpha_spent=spent,
            alpha_remaining=remaining,
            n_treatment=nt,
            n_control=nc,
            details=details,
            caveat=m.caveat,
        )
    raise ValueError("method must be 'empirical_bernstein' or 'msprt'")


# ---------------------------------------------------------------------------
# Experiment design, power and workflow
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SampleSizeResult:
    """Normal-approximation sample size for a two-arm proportion test."""

    baseline_rate: float
    treatment_rate: float
    mde_absolute: float
    mde_relative: float
    alpha: float
    power: float
    two_sided: bool
    variance_reduction: float
    per_arm: int
    total: int
    method: str
    caveat: str


@dataclasses.dataclass(frozen=True)
class MDEResult:
    """Minimum detectable absolute effect for a fixed per-arm sample size."""

    baseline_rate: float
    n_per_arm: int
    alpha: float
    power_target: float
    achieved_power: float
    mde_absolute: float
    mde_relative: float
    method: str


def proportion_power(
    baseline_rate: float,
    treatment_rate: float,
    n_per_arm: int,
    *,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> float:
    """Normal-approximation power for a two-arm proportion test."""
    p1 = float(baseline_rate)
    p2 = float(treatment_rate)
    n = int(n_per_arm)
    if not (math.isfinite(p1) and math.isfinite(p2)) or not (0.0 < p1 < 1.0 and 0.0 < p2 < 1.0):
        raise ValueError("baseline_rate and treatment_rate must be in (0, 1)")
    if isinstance(n_per_arm, bool) or int(n_per_arm) != n_per_arm or n < 1:
        raise ValueError("n_per_arm must be a positive integer")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    z_alpha = _normal_critical(alpha, two_sided=two_sided)
    pbar = 0.5 * (p1 + p2)
    denom = math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    if denom <= _EPS:
        return 1.0 if p1 != p2 else 0.0
    z_beta = (abs(p2 - p1) * math.sqrt(n) - z_alpha * math.sqrt(2.0 * pbar * (1.0 - pbar))) / denom
    return float(normal_cdf(z_beta))


def proportion_sample_size(
    baseline_rate: float,
    mde_absolute: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> SampleSizeResult:
    """Compute per-arm sample size for an absolute proportion lift."""
    p1 = float(baseline_rate)
    delta = float(mde_absolute)
    if not math.isfinite(p1) or not 0.0 < p1 < 1.0:
        raise ValueError("baseline_rate must be in (0, 1)")
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError("mde_absolute must be finite and positive")
    p2 = p1 + delta
    if p2 >= 1.0:
        raise ValueError("baseline_rate + mde_absolute must be below 1")
    if not math.isfinite(power) or not 0.5 <= power < 1.0:
        raise ValueError("power must be in [0.5, 1)")
    reduction = float(variance_reduction)
    if not math.isfinite(reduction) or not 0.0 <= reduction < 1.0:
        raise ValueError("variance_reduction must be in [0, 1)")
    z_alpha = _normal_critical(alpha, two_sided=two_sided)
    z_beta = normal_ppf(power)
    pbar = 0.5 * (p1 + p2)
    numerator = (
        z_alpha * math.sqrt(2.0 * pbar * (1.0 - pbar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    raw_n = numerator / (p2 - p1) ** 2
    adjusted_n = raw_n / (1.0 - reduction)
    per_arm = max(1, int(math.ceil(adjusted_n)))
    return SampleSizeResult(
        baseline_rate=p1,
        treatment_rate=p2,
        mde_absolute=delta,
        mde_relative=delta / p1,
        alpha=alpha,
        power=power,
        two_sided=two_sided,
        variance_reduction=reduction,
        per_arm=per_arm,
        total=2 * per_arm,
        method="normal_approximation",
        caveat=(
            "Normal approximation without continuity correction; small rates or small "
            "samples require exact or simulation-based sizing. Variance reduction scales "
            "the sample size linearly under ideal CUPED assumptions."
        ),
    )


def minimum_detectable_effect(
    n_per_arm: int,
    baseline_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> MDEResult:
    """Return the absolute MDE for a fixed per-arm sample size via bisection."""
    p1 = float(baseline_rate)
    if not math.isfinite(p1) or not 0.0 < p1 < 1.0:
        raise ValueError("baseline_rate must be in (0, 1)")
    if isinstance(n_per_arm, bool) or int(n_per_arm) != n_per_arm or n_per_arm < 2:
        raise ValueError("n_per_arm must be an integer >= 2")
    if not math.isfinite(power) or not 0.5 <= power < 1.0:
        raise ValueError("power must be in [0.5, 1)")
    high_p = 1.0 - 1e-9
    high_power = proportion_power(p1, high_p, n_per_arm, alpha=alpha, two_sided=two_sided)
    if high_power < power:
        raise ValueError("sample size is too small to reach the requested power below p=1")
    low = p1
    high = high_p
    for _ in range(100):
        mid = 0.5 * (low + high)
        if proportion_power(p1, mid, n_per_arm, alpha=alpha, two_sided=two_sided) < power:
            low = mid
        else:
            high = mid
    delta = high - p1
    return MDEResult(
        baseline_rate=p1,
        n_per_arm=int(n_per_arm),
        alpha=alpha,
        power_target=power,
        achieved_power=proportion_power(p1, high, n_per_arm, alpha=alpha, two_sided=two_sided),
        mde_absolute=float(delta),
        mde_relative=float(delta / p1),
        method="normal_approximation_bisection",
    )


@dataclasses.dataclass(frozen=True)
class WorkflowStep:
    """One experiment validation workflow step."""

    name: str
    status: Literal["pass", "warning", "fail", "pending"]
    detail: str
    blocking: bool


@dataclasses.dataclass(frozen=True)
class ExperimentDesign:
    """Experiment design summary and readiness verdict."""

    name: str
    arms: list[str]
    sample_size: SampleSizeResult
    mde_at_available: MDEResult | None
    available_units: int | None
    ready: bool
    caveat: str


def experiment_design(
    name: str,
    arms: Mapping[str, float] | Sequence[str],
    baseline_rate: float,
    mde_absolute: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
    available_units: int | None = None,
) -> ExperimentDesign:
    """Build an experiment design summary from arm ratios and a target lift."""
    if not name:
        raise ValueError("name must be non-empty")
    weights = _normalize_weights(arms)
    sample = proportion_sample_size(
        baseline_rate,
        mde_absolute,
        alpha=alpha,
        power=power,
        two_sided=two_sided,
        variance_reduction=variance_reduction,
    )
    if available_units is not None:
        if (
            isinstance(available_units, bool)
            or int(available_units) != available_units
            or available_units < 2
        ):
            raise ValueError("available_units must be an integer >= 2")
        min_weight = min(weights.values())
        smallest_arm = max(2, int(math.floor(available_units * min_weight)))
    else:
        smallest_arm = sample.per_arm
    if available_units is not None:
        try:
            mde = minimum_detectable_effect(
                smallest_arm, baseline_rate, alpha=alpha, power=power, two_sided=two_sided
            )
        except ValueError:
            mde = None
        ready = available_units >= sample.total
    else:
        mde = None
        ready = True
    return ExperimentDesign(
        name=name,
        arms=list(weights),
        sample_size=sample,
        mde_at_available=mde,
        available_units=int(available_units) if available_units is not None else None,
        ready=bool(ready),
        caveat=(
            "Sample-size calculations use a normal approximation and assume independent "
            "units; unequal allocation, clustering and sequential monitoring may change "
            "the required sample size."
        ),
    )


@dataclasses.dataclass(frozen=True)
class ExperimentWorkflowResult:
    """Status of experiment readiness checks."""

    steps: list[WorkflowStep]
    ready: bool
    blocking_steps: list[str]


def experiment_validation_workflow(
    design: ExperimentDesign,
    *,
    observed_counts: Mapping[str, int] | None = None,
    aa_result: AAResult | None = None,
    guardrails_configured: bool = True,
    sequential_monitoring: bool = True,
    alpha: float = 0.001,
) -> ExperimentWorkflowResult:
    """Evaluate experiment readiness steps without claiming production validation."""
    steps: list[WorkflowStep] = []
    steps.append(
        WorkflowStep(
            name="assignment",
            status="pass" if aa_result is None or aa_result.passed else "fail",
            detail=(
                "Deterministic hash assignment is reproducible; A/A simulation passed."
                if aa_result is not None and aa_result.passed
                else (
                    "A/A simulation failed its Monte Carlo balance/false-positive checks."
                    if aa_result is not None
                    else "Assignment helper is available; run A/A simulation before launch."
                )
            ),
            blocking=aa_result is not None and not aa_result.passed,
        )
    )
    if observed_counts is not None:
        try:
            srm = srm_diagnostic(
                observed_counts,
                _normalize_weights(design.arms),
                alpha=alpha,
            )
        except ValueError:
            srm = None
        if srm is None or srm.underpowered:
            steps.append(
                WorkflowStep(
                    name="srm",
                    status="pending" if srm is not None else "fail",
                    detail="SRM check is underpowered or counts do not match the design arms.",
                    blocking=srm is None,
                )
            )
        elif srm.srm_detected:
            steps.append(
                WorkflowStep(
                    name="srm",
                    status="fail",
                    detail="Sample-ratio mismatch detected; do not trust unadjusted results.",
                    blocking=True,
                )
            )
        else:
            steps.append(
                WorkflowStep(
                    name="srm",
                    status="pass",
                    detail=f"Observed counts pass SRM check (p={srm.p_value:.4g}).",
                    blocking=False,
                )
            )
    else:
        steps.append(
            WorkflowStep(
                name="srm",
                status="pending",
                detail="No observed assignment counts supplied yet.",
                blocking=False,
            )
        )
    if aa_result is None:
        steps.append(
            WorkflowStep(
                name="aa_validation",
                status="pending",
                detail="Run A/A validation before relying on assignment diagnostics.",
                blocking=False,
            )
        )
    else:
        steps.append(
            WorkflowStep(
                name="aa_validation",
                status="pass" if aa_result.passed else "fail",
                detail=(
                    f"A/A SRM FPR={aa_result.srm_false_positive_rate:.3f}, "
                    f"outcome FPR={aa_result.outcome_false_positive_rate:.3f}."
                ),
                blocking=not aa_result.passed,
            )
        )
    steps.append(
        WorkflowStep(
            name="power",
            status="pass" if design.ready else "fail",
            detail=(
                f"Requires {design.sample_size.total} total units; available="
                f"{design.available_units if design.available_units is not None else 'not set'}."
            ),
            blocking=not design.ready,
        )
    )
    steps.append(
        WorkflowStep(
            name="guardrails",
            status="pass" if guardrails_configured else "warning",
            detail=(
                "Guardrail metrics are configured."
                if guardrails_configured
                else "No guardrail metrics configured; segment regressions may go unnoticed."
            ),
            blocking=False,
        )
    )
    steps.append(
        WorkflowStep(
            name="sequential_monitoring",
            status="pass" if sequential_monitoring else "warning",
            detail=(
                "Sequential alpha spending/confidence sequence monitoring is selected."
                if sequential_monitoring
                else "Fixed-horizon analysis selected; peeking invalidates nominal intervals."
            ),
            blocking=False,
        )
    )
    blocking = [step.name for step in steps if step.blocking]
    failed = [step.name for step in steps if step.status == "fail"]
    return ExperimentWorkflowResult(
        steps=steps,
        ready=not blocking and not failed,
        blocking_steps=blocking,
    )


def result_to_dict(result: Any) -> dict[str, Any]:
    """Convert a result dataclass (possibly nested) to a JSON-friendly dictionary."""
    if not dataclasses.is_dataclass(result) or isinstance(result, type):
        raise TypeError("result must be a dataclass instance")
    data = {field.name: getattr(result, field.name) for field in dataclasses.fields(result)}
    return _to_plain(data)


def _to_plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_plain(
            {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
        )
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


__all__ = [
    "AAResult",
    "AlphaSpendingPoint",
    "AssignmentArmBalance",
    "AssignmentBalance",
    "BinomialSRMResult",
    "CUPEDEffect",
    "CUPEDResult",
    "ConfidenceSequencePoint",
    "ConfidenceSequenceResult",
    "ExperimentDesign",
    "ExperimentWorkflowResult",
    "HolmEntry",
    "HolmResult",
    "IntervalEstimate",
    "MDEResult",
    "MSPRTResult",
    "SRMArmRow",
    "SRMDiagnostic",
    "SampleSizeResult",
    "SegmentInput",
    "SegmentRegressionResult",
    "SegmentResult",
    "SequentialAnalysisResult",
    "SequentialDifferenceResult",
    "SwitchbackBlock",
    "SwitchbackSchedule",
    "WorkflowStep",
    "aa_validation",
    "alpha_spending_boundary",
    "alpha_spending_schedule",
    "assign_arm",
    "assign_cluster",
    "assignment_diagnostics",
    "binomial_srm_test",
    "binomial_two_sided_p_value",
    "chi_square_survival",
    "cuped_adjust",
    "cuped_effect",
    "empirical_bernstein_cs",
    "empirical_bernstein_path",
    "experiment_design",
    "experiment_validation_workflow",
    "holm_bonferroni",
    "minimum_detectable_effect",
    "msprt_two_arm",
    "normal_cdf",
    "normal_ppf",
    "normal_sf",
    "proportion_power",
    "proportion_sample_size",
    "regularized_gamma_q",
    "regularized_incomplete_beta",
    "result_to_dict",
    "segment_regression_analysis",
    "sequential_analysis",
    "sequential_difference",
    "srm_diagnostic",
    "student_t_critical",
    "student_t_two_sided_p_value",
    "switchback_schedule",
    "welch_confidence_interval",
]
