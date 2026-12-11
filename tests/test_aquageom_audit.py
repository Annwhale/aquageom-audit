"""
Deterministic unit tests for AquaGeom-Audit mathematical invariants and zero-leakage guarantees.
All tests run completely offline without external media or GPU resources.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from aquageom_audit import (
    audit_clip_grouped_cv,
    audit_crw_quantization,
    audit_loeo_transfer,
    audit_longitudinal_plasticity,
    audit_optical_distortion_shift,
    calibrate_planar_checkerboard,
    compute_hessian_ridge_response,
    compute_lattice_diagnostics,
    extract_track_kinematics,
    generate_static_lattice,
)


def test_planar_trivalent_vertex_tautology():
    """Voronoi and perturbed hexagonal planar lattices must satisfy r_vtx in [-0.55, -0.45]."""
    for model, param in [("M1_Poisson_CSR", 0.0), ("M3_Lloyd_CVT", 15.0), ("M4_Perturbed_Hex", 0.08)]:
        polys, adj = generate_static_lattice(model, param=param, n_sites=256, seed=20261202)
        tol = 1e-4 if model != "M4_Perturbed_Hex" else 1e-3
        diag = compute_lattice_diagnostics(polys, adj, vertex_tol=tol)
        assert -0.55 <= diag["shared_vertex_r_vtx"] <= -0.45, f"{model} r_vtx={diag['shared_vertex_r_vtx']}"


def test_morans_i_separates_cumulative_drift_from_local_jitter():
    """Open-loop drift M5 must yield much higher Moran's I than locally bounded jitter M4."""
    m4_polys, m4_adj = generate_static_lattice("M4_Perturbed_Hex", param=0.08, n_sites=256, seed=20261202)
    m5_polys, m5_adj = generate_static_lattice("M5_Cumulative_Drift", param=6.0, n_sites=256, seed=20261202)
    d4 = compute_lattice_diagnostics(m4_polys, m4_adj, vertex_tol=1e-3)
    d5 = compute_lattice_diagnostics(m5_polys, m5_adj, vertex_tol=1e-3)
    assert d4["morans_i_ang"] < 0.25
    assert d5["morans_i_ang"] > 0.35
    assert d4["morans_i_area"] < 0.0
    assert d5["morans_i_area"] > 0.45


def test_crw_quantization_elimination():
    """Body-length arc-length resampling must cut pixel-grid 0/45/90 deg turning aliasing sharply."""
    res = audit_crw_quantization(n_tracks=60, ds_bl=0.15, body_length_px=49.5, step_px=1.6, seed=20261202)
    assert res["raw_grid_aligned_frac"] > 0.40
    assert res["resampled_grid_aligned_frac"] < 0.05


def test_kinematics_extraction_and_optical_distortion_audit():
    """Verify identity distortion audit returns rho=1.0 and injected radial barrel distortion shifts lag-1."""
    rng = np.random.default_rng(20261202)
    rows_mm, rows_px = [], []
    t = np.arange(80, dtype=float)
    for k in range(30):
        # Smoothly meandering trajectory in mm
        angles = np.cumsum(rng.normal(0.0, 0.22, size=len(t) - 1))
        steps = np.column_stack([np.cos(angles), np.sin(angles)]) * 3.0
        xy_mm = np.vstack([[rng.uniform(40, 260), rng.uniform(40, 200)], np.cumsum(steps, axis=0) + np.array([150.0, 120.0])])
        feat_mm = extract_track_kinematics(xy_mm, t, body_length=15.0, ds_bl=0.15)
        assert feat_mm["valid"]

        # Apply strong nonlinear peripheral barrel warp in px to mimic wide-angle housing
        c = np.array([150.0, 120.0])
        dxy = (xy_mm - c) / 150.0
        r2 = np.sum(dxy ** 2, axis=1, keepdims=True)
        xy_warped = c + (xy_mm - c) * (1.0 - 0.35 * r2) * 4.5
        feat_px = extract_track_kinematics(xy_warped, t, body_length=15.0 * 4.5, ds_bl=0.15)
        assert feat_px["valid"]
        rows_mm.append(feat_mm)
        rows_px.append(feat_px)

    df_mm = pd.DataFrame(rows_mm)
    df_id = audit_optical_distortion_shift(df_mm, df_mm, ["straightness_index", "pause_fraction", "turn_autocorr_lag1"])
    assert np.allclose(df_id["spearman_rho"].to_numpy(), 1.0)
    assert np.allclose(df_id["median_abs_pct_shift"].to_numpy(), 0.0)

    df_warp = audit_optical_distortion_shift(df_mm, pd.DataFrame(rows_px), ["straightness_index", "turn_autocorr_lag1"])
    shift_str = float(df_warp.loc[df_warp["feature"] == "straightness_index", "median_abs_pct_shift"].iloc[0])
    shift_lag1 = float(df_warp.loc[df_warp["feature"] == "turn_autocorr_lag1", "median_abs_pct_shift"].iloc[0])
    assert shift_lag1 > shift_str


def test_planar_checkerboard_homography_recovers_zero_error():
    """Homography fit on undistorted synthetic 9x4 grid must yield near-zero RMSE."""
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    obj = np.array([[c * 50.0, r * 50.0] for r in range(4) for c in range(9)], dtype=np.float64)
    pts_px = obj * 4.2 + np.array([250.0, 120.0])
    cal = calibrate_planar_checkerboard(pts_px, (9, 4), K, dist, square_mm=50.0)
    assert cal["ok"]
    assert cal["rmse_mm"] < 1e-6
    assert cal["anisotropy_pct"] < 1e-6


def test_zero_leakage_grouped_cv_and_loeo_and_longitudinal():
    """Verify StratifiedGroupKFold, longitudinal Friedman/Wilcoxon, and LOEO pipeline invariants."""
    rng = np.random.default_rng(20261202)
    # 1) Clip-grouped trajectory CV
    n = 120
    clips = np.repeat(np.arange(20), 6)
    y = np.array([1 if (c % 2 == 0) else 0 for c in clips])
    df_tr = pd.DataFrame({
        "clip_id": clips,
        "y": y,
        "straightness_index": rng.normal(0.75, 0.1, n),
        "pause_fraction": np.where(y == 1, rng.normal(0.35, 0.08, n), rng.normal(0.85, 0.08, n)),
    })
    cv = audit_clip_grouped_cv(df_tr, ["straightness_index", "pause_fraction"], "y", "clip_id", n_splits=5)
    assert cv["folds_verified_disjoint"] is True
    assert cv["random_forest"]["roc_auc"] > 0.85

    # 2) Longitudinal Friedman test + BH-FDR
    rows_l = []
    for cid in range(12):
        base = rng.uniform(1.8, 2.5)
        rows_l.append({"container_uid": f"c{cid}", "phase": "Baseline", "mixed_layer_mm": base})
        rows_l.append({"container_uid": f"c{cid}", "phase": "Stress", "mixed_layer_mm": base + 1.4})
        rows_l.append({"container_uid": f"c{cid}", "phase": "Recovery", "mixed_layer_mm": base + 2.2})
    long_res = audit_longitudinal_plasticity(pd.DataFrame(rows_l), ["mixed_layer_mm"])
    assert long_res["mixed_layer_mm"]["status"] == "ok"
    assert long_res["mixed_layer_mm"]["friedman_p"] < 1e-4
    assert long_res["mixed_layer_mm"]["Baseline_vs_Recovery"]["rank_biserial_r"] > 0.99

    # 3) LOEO metric rescue synthetic check
    b_rows = []
    for exp in ["ExpA", "ExpB", "MHW"]:
        for cid in range(8):
            for _ in range(10):
                b_rows.append({
                    "exp": exp,
                    "container_uid": f"{exp}_{cid}",
                    "y": 1,
                    "aspect": 1.05 + rng.normal(0, 0.08),
                    "area_mm2": 22.0 + rng.normal(0, 3.0),
                })
                b_rows.append({
                    "exp": exp,
                    "container_uid": f"{exp}_{cid}",
                    "y": 0,
                    "aspect": (1.05 if exp == "MHW" else 1.55) + rng.normal(0, 0.08),
                    "area_mm2": 4.5 + rng.normal(0, 1.0),
                })
    loeo = audit_loeo_transfer(pd.DataFrame(b_rows), ["aspect", "area_mm2"], ["aspect"], "y", "container_uid", "exp", n_splits=4)
    auc_full = loeo["full_metric_geometry"]["leave_one_experiment_out"]["test_MHW"]["random_forest"]["roc_auc"]
    auc_shape = loeo["scale_free_shape_only"]["leave_one_experiment_out"]["test_MHW"]["random_forest"]["roc_auc"]
    assert auc_full > 0.95
    assert auc_shape < 0.70


def test_pure_3d_hessian_ridge_shift_invariance():
    """Hessian ridge curvature must detect synthetic topographic ridges identically under uniform offset."""
    yy, xx = np.indices((64, 64))
    z = 5.0 * np.exp(-((yy - 32.0) ** 2) / (2.0 * 4.0 ** 2))
    r1 = compute_hessian_ridge_response(z, sigma=3.0)
    r2 = compute_hessian_ridge_response(z + 42.5, sigma=3.0)
    assert np.allclose(r1, r2, atol=1e-9)
    assert float(r1[32, 32]) > float(r1[8, 32]) * 10.0
