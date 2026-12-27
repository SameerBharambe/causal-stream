import numpy as np
import pytest

from causal_stream.causal_dml import estimate_dml_cate, uplift_auuc
from causal_stream.forecasting import split_conformal_interval, walk_forward_evaluate
from causal_stream.lakehouse import PointInTimeFeatureStore
from causal_stream.recsys_ranker import (
    TwoStageCausalRanker,
    doubly_robust_policy_value,
    expected_calibration_error,
    inverse_propensity_score,
    ndcg_at_k,
)
from causal_stream.spatial_grid import build_spillover_matrix, hex_neighbors, latlon_to_hex


def test_spatial_hex_and_spillover_matrix() -> None:
    c0 = latlon_to_hex(34.0224, -118.2851, resolution=8)
    nbs = hex_neighbors(c0, k=1)
    assert len(nbs) == 6
    cells, w = build_spillover_matrix([c0] + nbs[:3], k_ring=1)
    assert w.shape == (4, 4)
    assert abs(w[0].sum() - 1.0) < 1e-6


def test_point_in_time_feature_store_no_leakage() -> None:
    store = PointInTimeFeatureStore()
    store.write("hex_1", 100.0, {"demand": 10.0})
    store.write("hex_1", 200.0, {"demand": 50.0})
    assert store.get_as_of("hex_1", 150.0) == {"demand": 10.0}
    assert store.get_as_of("hex_1", 250.0) == {"demand": 50.0}
    assert store.get_online("hex_1") == {"demand": 50.0}


def test_walk_forward_forecasting_and_dml_causal_refutations() -> None:
    t = np.arange(70, dtype=float)
    series = 50.0 + 0.4 * t + 8.0 * np.sin(2.0 * np.pi * t / 7.0)
    wf = walk_forward_evaluate(series, min_train=35, horizon=7, step=7)
    assert wf.folds >= 4
    assert wf.tsfm_rmse < wf.sm_rmse + 5.0

    rng = np.random.default_rng(7)
    n = 600
    x = rng.normal(0.0, 1.0, size=(n, 3))
    prop = 1.0 / (1.0 + np.exp(-(0.5 * x[:, 0] - 0.3 * x[:, 1])))
    treat = rng.binomial(1, prop).astype(float)
    spill = rng.uniform(0.0, 0.4, size=n)
    true_cate = 2.0 + 1.2 * x[:, 0]
    y = (
        1.5 * x[:, 0]
        - 0.8 * x[:, 1]
        + 0.5 * spill
        + true_cate * treat
        + rng.normal(0.0, 0.3, size=n)
    )

    est = estimate_dml_cate(x, treat, y, spillover_treatment=spill)
    assert 1.5 < est.ate < 2.5
    assert est.refutation_passed is True
    assert est.ate_se > 0.0
    assert est.ate_ci_low < est.ate < est.ate_ci_high
    assert est.n_clusters == n
    assert uplift_auuc(treat, y, est.cate) > 0.2
    clusters = np.arange(n) % 25
    clustered = estimate_dml_cate(
        x, treat, y, spillover_treatment=spill, cluster_ids=clusters, confidence=0.9
    )
    assert clustered.n_clusters == 25
    assert clustered.ate_se > 0.0
    assert clustered.ate_ci_low < clustered.ate < clustered.ate_ci_high
    with pytest.raises(ValueError, match="cluster_ids"):
        estimate_dml_cate(x, treat, y, cluster_ids=np.arange(3))
    with pytest.raises(ValueError, match="confidence"):
        estimate_dml_cate(x, treat, y, confidence=1.5)


def test_dml_standard_error_matches_sampling_variability() -> None:
    rng = np.random.default_rng(2026)
    ates: list[float] = []
    ses: list[float] = []
    cluster_ates: list[float] = []
    cluster_ses: list[float] = []
    for rep in range(24):
        n = 800
        clusters = np.repeat(np.arange(40), n // 40)
        shock = rng.normal(0.0, 1.0, size=40)[clusters]
        x = rng.normal(0.0, 1.0, size=(n, 2)) + 0.5 * shock[:, None]
        propensity = 1.0 / (1.0 + np.exp(-(0.4 * x[:, 0] + 0.4 * shock)))
        treat = rng.binomial(1, propensity).astype(float)
        y = 1.2 * x[:, 0] - 0.4 * x[:, 1] + 1.5 * treat + shock + rng.normal(0.0, 0.5, n)
        est = estimate_dml_cate(x, treat, y, seed=rep)
        clustered = estimate_dml_cate(x, treat, y, cluster_ids=clusters, seed=rep)
        ates.append(est.ate)
        ses.append(est.ate_se)
        cluster_ates.append(clustered.ate)
        cluster_ses.append(clustered.ate_se)
    ratio = float(np.mean(ses) / np.std(ates, ddof=1))
    cluster_ratio = float(np.mean(cluster_ses) / np.std(cluster_ates, ddof=1))
    assert 0.6 < ratio < 1.6
    assert 0.6 < cluster_ratio < 1.6
    assert abs(float(np.mean(ates)) - 1.5) < 0.3


def test_two_stage_recsys_and_eval_metrics() -> None:
    rng = np.random.default_rng(11)
    embs = rng.normal(0.0, 1.0, size=(200, 16))
    uplifts = rng.uniform(0.0, 1.0, size=200)
    ranker = TwoStageCausalRanker(embs)
    ranked = ranker.rank(rng.normal(0.0, 1.0, size=16), uplifts, top_k_retrieve=40, top_n_final=10)
    assert len(ranked) == 10
    assert ndcg_at_k([3, 2, 1, 0, 1], k=5) > 0.8
    assert expected_calibration_error([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) < 0.2
    assert inverse_propensity_score([1.0, 0.0, 1.0], [0.5, 0.5, 0.5]) > 1.0
    dr_val = doubly_robust_policy_value(
        rewards=[1.0, 0.0, 1.0, 0.5],
        propensities=[0.5, 0.5, 0.5, 0.5],
        predicted_rewards=[0.8, 0.1, 0.9, 0.4],
    )
    assert dr_val > 0.5

    lo, hi, q = split_conformal_interval(
        calib_preds=np.zeros(50),
        calib_actuals=np.linspace(-1.0, 1.0, 50),
        test_preds=np.array([10.0, 20.0]),
        alpha=0.10,
    )
    assert q >= 0.8 and np.all(hi > lo)


def test_pytorch_two_tower_mmoe_ranker() -> None:
    pytest.importorskip("torch")
    from causal_stream.neural_ranker import train_and_evaluate_mmoe

    res = train_and_evaluate_mmoe(epochs=35, seed=42)
    assert res.ndcg_10 > res.baseline_cosine_ndcg_10 + 0.10
    assert res.auuc > 0.2 and res.ece <= res.ece_uncalibrated and res.ece < 0.15


def test_native_spsc_queue_bridge() -> None:
    from causal_stream.native_ring import NativeEvent, NativeSpscQueueBridge

    bridge = NativeSpscQueueBridge()
    ev = NativeEvent(cell_id=42, timestamp_ns=123456789, signal_score=0.85, uplift_weight=0.22)
    assert bridge.try_push(ev) is True
    popped = bridge.try_pop()
    assert popped is not None and popped.cell_id == 42 and abs(popped.signal_score - 0.85) < 1e-4
    bridge.close()
