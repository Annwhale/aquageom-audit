"""
Benchmark II module: underwater intrinsic undistortion, planar checkerboard
homography rectification, and optical distortion sensitivity auditing.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .benthic_audit import bh_fdr


def apply_underwater_homography(
    xy_px: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    H_u_mm: np.ndarray,
) -> np.ndarray:
    """Undistort pixel coordinates via (K, dist) and project via H_u_mm onto calibrated planar mm."""
    pts_arr = np.asarray(xy_px, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) array, got shape {pts_arr.shape}")
    pts = pts_arr.reshape(-1, 1, 2)
    pts_u = cv2.undistortPoints(pts, np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64), P=np.asarray(K, dtype=np.float64))
    out = cv2.perspectiveTransform(pts_u, np.asarray(H_u_mm, dtype=np.float64)).reshape(-1, 2)
    return out


def calibrate_planar_checkerboard(
    pts_ord_px: np.ndarray,
    pattern_size: Tuple[int, int],
    K_fixed: np.ndarray,
    dist_fixed: np.ndarray,
    square_mm: float = 50.0,
) -> Dict:
    """Fit undistorted planar homography H_u_mm from ordered inner checkerboard corners and report RMSE."""
    cols, rows = pattern_size
    if len(pts_ord_px) != cols * rows:
        raise ValueError(f"Expected {cols * rows} points for pattern {pattern_size}, got {len(pts_ord_px)}")
    pts_ord = np.asarray(pts_ord_px, dtype=np.float64).reshape(-1, 2)
    objp_mm = np.array([[float(c), float(r)] for r in range(rows) for c in range(cols)], dtype=np.float64) * float(square_mm)

    H_raw, _ = cv2.findHomography(pts_ord, objp_mm, 0)
    if H_raw is None:
        return {"ok": False}
    raw_mm = cv2.perspectiveTransform(pts_ord.reshape(-1, 1, 2), H_raw).reshape(-1, 2)
    rmse_mm_raw = float(np.sqrt(np.mean(np.sum((raw_mm - objp_mm) ** 2, axis=1))))

    pts_und = cv2.undistortPoints(pts_ord.reshape(-1, 1, 2), K_fixed, dist_fixed, P=K_fixed).reshape(-1, 2)
    H_u_mm, _ = cv2.findHomography(pts_und, objp_mm, 0)
    if H_u_mm is None:
        return {"ok": False}

    proj_mm = apply_underwater_homography(pts_ord, K_fixed, dist_fixed, H_u_mm)
    proj_px_und = cv2.perspectiveTransform(objp_mm.reshape(-1, 1, 2), np.linalg.inv(H_u_mm)).reshape(-1, 2)
    rmse_mm = float(np.sqrt(np.mean(np.sum((proj_mm - objp_mm) ** 2, axis=1))))
    rmse_px = float(np.sqrt(np.mean(np.sum((proj_px_und - pts_und) ** 2, axis=1))))

    grid_u = pts_und.reshape(rows, cols, 2)
    dx_px = float(np.median(np.linalg.norm(np.diff(grid_u, axis=1), axis=-1)))
    dy_px = float(np.median(np.linalg.norm(np.diff(grid_u, axis=0), axis=-1)))
    anisotropy_pct = float(abs(dx_px - dy_px) / max(1e-6, 0.5 * (dx_px + dy_px)) * 100.0)

    return {
        "ok": True,
        "H_u_mm": H_u_mm,
        "square_mm": float(square_mm),
        "rmse_mm_raw": rmse_mm_raw,
        "rmse_mm": rmse_mm,
        "rmse_px": rmse_px,
        "dx_px_per_sq": dx_px,
        "dy_px_per_sq": dy_px,
        "anisotropy_pct": anisotropy_pct,
    }


def audit_optical_distortion_shift(
    df_mm: pd.DataFrame,
    df_px: pd.DataFrame,
    features: Sequence[str],
) -> pd.DataFrame:
    """Compare rectified metric (mm) vs unrectified pixel (px) descriptors across matched tracks."""
    if len(df_mm) != len(df_px):
        raise ValueError(f"Matched track count mismatch: {len(df_mm)} vs {len(df_px)}")

    rows = []
    pvals = []
    for feat in features:
        v_mm = df_mm[feat].to_numpy(dtype=float)
        v_px = df_px[feat].to_numpy(dtype=float)
        mask = np.isfinite(v_mm) & np.isfinite(v_px)
        a, b = v_mm[mask], v_px[mask]
        if len(a) < 5:
            rows.append({
                "feature": feat,
                "n": int(len(a)),
                "rectified_median": float("nan"),
                "unrectified_median": float("nan"),
                "median_abs_pct_shift": float("nan"),
                "spearman_rho": float("nan"),
                "wilcoxon_p": 1.0,
            })
            pvals.append(1.0)
            continue

        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            rho = 1.0 if np.allclose(a, b) else 0.0
        else:
            rho = float(spearmanr(a, b).statistic)

        diff = b - a
        if np.allclose(diff, 0.0, atol=1e-12):
            p_w = 1.0
        else:
            p_w = float(wilcoxon(a, b, zero_method="wilcox").pvalue)

        rel_shift = np.abs(diff) / np.maximum(1e-4, np.abs(a)) * 100.0
        rows.append({
            "feature": feat,
            "n": int(len(a)),
            "rectified_median": float(np.median(a)),
            "unrectified_median": float(np.median(b)),
            "median_abs_pct_shift": float(np.median(rel_shift)),
            "spearman_rho": float(rho),
            "wilcoxon_p": float(p_w),
        })
        pvals.append(p_w)

    qvals = bh_fdr(pvals)
    for r, q in zip(rows, qvals):
        r["fdr_bh"] = float(q)
    return pd.DataFrame(rows)
