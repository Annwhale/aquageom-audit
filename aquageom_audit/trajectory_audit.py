"""
Benchmark I module: body-length arc-length trajectory resampling, discrete grid
quantization auditing, intermittent pause rescue, and leakage-free grouped CV.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SPATIAL_FEATURE_COLS: List[str] = [
    "mean_abs_turn_deg",
    "median_abs_turn_deg",
    "turn_iqr_deg",
    "turn_kurtosis",
    "frac_sharp_60",
    "frac_sharp_90",
    "directional_persistence",
    "straightness_index",
    "local_straightness_w5",
    "mean_straight_run_bl",
    "turn_autocorr_lag1",
    "abs_turn_autocorr_lag1",
]

FULL_FEATURE_COLS: List[str] = SPATIAL_FEATURE_COLS + ["pause_fraction"]


def resample_arc_length_bl(
    xy: np.ndarray,
    body_length: float,
    ds_bl: float = 0.15,
) -> np.ndarray:
    """Resample a 2D trajectory at uniform continuous body-length arc-length intervals."""
    if body_length <= 0.0:
        raise ValueError(f"body_length must be positive, got {body_length}")
    if ds_bl <= 0.0:
        raise ValueError(f"ds_bl must be positive, got {ds_bl}")
    xy_arr = np.asarray(xy, dtype=float)
    if xy_arr.ndim != 2 or xy_arr.shape[1] != 2 or len(xy_arr) < 2:
        return xy_arr / body_length

    xy_norm = xy_arr / float(body_length)
    diffs = np.diff(xy_norm, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], ds > 1e-12])
    xy_clean = xy_norm[keep]
    if len(xy_clean) < 2:
        return xy_clean

    diffs = np.diff(xy_clean, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    total_s = float(s[-1])
    if total_s < ds_bl:
        return xy_clean[:1]

    s_grid = np.arange(0.0, total_s + 1e-12, ds_bl)
    x_new = np.interp(s_grid, s, xy_clean[:, 0])
    y_new = np.interp(s_grid, s, xy_clean[:, 1])
    return np.column_stack([x_new, y_new])


def compute_turning_angles(pts: np.ndarray) -> np.ndarray:
    """Compute signed turning angles (radians, in [-pi, pi]) between successive step vectors."""
    pts_arr = np.asarray(pts, dtype=float)
    if len(pts_arr) < 3:
        return np.array([], dtype=float)
    vecs = np.diff(pts_arr, axis=0)
    norms = np.linalg.norm(vecs, axis=1)
    vecs = vecs[norms > 1e-12]
    if len(vecs) < 2:
        return np.array([], dtype=float)
    v1 = vecs[:-1]
    v2 = vecs[1:]
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    return np.arctan2(cross, dot)


def extract_track_kinematics(
    xy: np.ndarray,
    timestamps: Sequence[float] | np.ndarray,
    body_length: float,
    ds_bl: float = 0.15,
    pause_bl_per_step: float = 0.05,
    min_path_bl: float = 1.0,
    min_res_steps: int = 6,
) -> Dict:
    """Extract the 12 spatial kinematic features plus pause_fraction after BL normalization."""
    xy_arr = np.asarray(xy, dtype=float)
    ts_arr = np.asarray(timestamps, dtype=float)
    if body_length <= 0.0 or len(xy_arr) < 4 or len(ts_arr) != len(xy_arr):
        return {"valid": False}

    xy_norm = xy_arr / float(body_length)
    raw_steps = np.linalg.norm(np.diff(xy_norm, axis=0), axis=1)
    total_path_bl = float(np.sum(raw_steps))
    net_disp_bl = float(np.linalg.norm(xy_norm[-1] - xy_norm[0]))
    if total_path_bl < min_path_bl:
        return {"valid": False}

    res = resample_arc_length_bl(xy_arr, body_length=body_length, ds_bl=ds_bl)
    n_res_steps = len(res) - 1
    if n_res_steps < min_res_steps:
        return {"valid": False}

    turns_rad = compute_turning_angles(res)
    if len(turns_rad) < 3:
        return {"valid": False}

    abs_turns_deg = np.degrees(np.abs(turns_rad))
    turns_deg = np.degrees(turns_rad)

    mean_abs_turn = float(np.mean(abs_turns_deg))
    median_abs_turn = float(np.median(abs_turns_deg))
    turn_iqr = float(np.percentile(abs_turns_deg, 75) - np.percentile(abs_turns_deg, 25))
    turn_kurt = (
        float(kurtosis(turns_deg, fisher=True, bias=False))
        if np.std(turns_deg) > 1e-6 and len(turns_deg) >= 4
        else 0.0
    )
    frac_sharp_60 = float(np.mean(abs_turns_deg > 60.0))
    frac_sharp_90 = float(np.mean(abs_turns_deg > 90.0))
    directional_persistence = float(np.mean(np.cos(turns_rad)))

    res_diffs = np.diff(res, axis=0)
    res_path = float(np.sum(np.linalg.norm(res_diffs, axis=1)))
    res_net = float(np.linalg.norm(res[-1] - res[0]))
    straightness_index = float(res_net / res_path) if res_path > 1e-12 else 0.0

    w = min(5, n_res_steps)
    w_vals = []
    for i in range(0, len(res) - w):
        seg_net = float(np.linalg.norm(res[i + w] - res[i]))
        seg_path = float(np.sum(np.linalg.norm(res_diffs[i : i + w], axis=1)))
        if seg_path > 1e-12:
            w_vals.append(seg_net / seg_path)
    local_straightness_w5 = float(np.mean(w_vals)) if w_vals else straightness_index

    straight_flags = abs_turns_deg < 20.0
    run_lengths_bl: List[float] = []
    cur_run = 0
    for fl in straight_flags:
        if fl:
            cur_run += 1
        elif cur_run > 0:
            run_lengths_bl.append((cur_run + 1) * ds_bl)
            cur_run = 0
    if cur_run > 0:
        run_lengths_bl.append((cur_run + 1) * ds_bl)
    mean_straight_run_bl = float(np.mean(run_lengths_bl)) if run_lengths_bl else float(ds_bl)

    if len(turns_rad) >= 4 and np.std(turns_rad[:-1]) > 1e-7 and np.std(turns_rad[1:]) > 1e-7:
        turn_autocorr_lag1 = float(np.corrcoef(turns_rad[:-1], turns_rad[1:])[0, 1])
    else:
        turn_autocorr_lag1 = 0.0

    if len(abs_turns_deg) >= 4 and np.std(abs_turns_deg[:-1]) > 1e-7 and np.std(abs_turns_deg[1:]) > 1e-7:
        abs_turn_autocorr_lag1 = float(np.corrcoef(abs_turns_deg[:-1], abs_turns_deg[1:])[0, 1])
    else:
        abs_turn_autocorr_lag1 = 0.0

    dt = np.diff(ts_arr)
    median_dt = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 1.0
    step_units = np.maximum(1.0, dt / max(1e-9, median_dt))
    speeds_bl_per_step = raw_steps / step_units
    pause_fraction = float(np.mean(speeds_bl_per_step < pause_bl_per_step))

    return {
        "valid": True,
        "n_samples": int(len(xy_arr)),
        "total_path_bl": total_path_bl,
        "net_disp_bl": net_disp_bl,
        "n_res_steps": int(n_res_steps),
        "mean_abs_turn_deg": mean_abs_turn,
        "median_abs_turn_deg": median_abs_turn,
        "turn_iqr_deg": turn_iqr,
        "turn_kurtosis": turn_kurt,
        "frac_sharp_60": frac_sharp_60,
        "frac_sharp_90": frac_sharp_90,
        "directional_persistence": directional_persistence,
        "straightness_index": straightness_index,
        "local_straightness_w5": local_straightness_w5,
        "mean_straight_run_bl": mean_straight_run_bl,
        "turn_autocorr_lag1": turn_autocorr_lag1,
        "abs_turn_autocorr_lag1": abs_turn_autocorr_lag1,
        "pause_fraction": pause_fraction,
    }


def _grid_aligned_fraction(angles_deg: np.ndarray) -> float:
    if len(angles_deg) == 0:
        return 0.0
    mask = (
        np.isclose(angles_deg, 0.0, atol=1e-6)
        | np.isclose(angles_deg, 45.0, atol=1e-6)
        | np.isclose(angles_deg, 90.0, atol=1e-6)
    )
    return float(np.mean(mask))


def audit_crw_quantization(
    n_tracks: int = 100,
    ds_bl: float = 0.15,
    body_length_px: float = 49.5,
    step_px: float = 1.6,
    seed: int = 20261202,
) -> Dict:
    """Verify elimination of integer-pixel 0/45/90 deg turning spikes via BL resampling."""
    rng = np.random.default_rng(seed)
    raw_grid_fracs: List[float] = []
    res_grid_fracs: List[float] = []

    for _ in range(n_tracks):
        n_fr = 80
        turns = rng.normal(0.0, math.radians(15.0), size=n_fr - 1)
        angles = np.cumsum(np.concatenate([[rng.uniform(0.0, 2.0 * math.pi)], turns]))
        steps = np.column_stack([np.cos(angles), np.sin(angles)]) * step_px
        xy_cont = np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])
        xy_px = np.round(xy_cont)

        t_raw_p = np.degrees(np.abs(compute_turning_angles(xy_px)))
        if len(t_raw_p) > 0:
            raw_grid_fracs.append(_grid_aligned_fraction(t_raw_p))

        r_p = resample_arc_length_bl(xy_px, body_length=body_length_px, ds_bl=ds_bl)
        t_res_p = np.degrees(np.abs(compute_turning_angles(r_p)))
        if len(t_res_p) > 0:
            res_grid_fracs.append(_grid_aligned_fraction(t_res_p))

    return {
        "n_tracks": int(n_tracks),
        "ds_bl": float(ds_bl),
        "raw_grid_aligned_frac": float(np.mean(raw_grid_fracs)),
        "resampled_grid_aligned_frac": float(np.mean(res_grid_fracs)),
    }


def audit_clip_grouped_cv(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    group_col: str,
    n_splits: int = 5,
    seed: int = 20261202,
) -> Dict:
    """Run leakage-free StratifiedGroupKFold classification using Logistic Regression and Random Forest."""
    X = df[list(feature_cols)].to_numpy(dtype=float)
    y = df[label_col].to_numpy(dtype=int)
    groups = df[group_col].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, te_idx in sgkf.split(X, y, groups):
        overlap = set(groups[tr_idx]).intersection(set(groups[te_idx]))
        if overlap:
            raise AssertionError(f"Group leakage detected across CV fold: {overlap}")
        splits.append((tr_idx, te_idx))

    models = {
        "logistic_regression": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=1
        ),
    }

    results: Dict = {"n_samples": int(len(df)), "n_groups": int(len(np.unique(groups))), "folds_verified_disjoint": True}
    for mname, maker in models.items():
        oof_prob = np.zeros(len(y), dtype=float)
        oof_pred = np.zeros(len(y), dtype=int)
        for tr_idx, te_idx in splits:
            clf = maker()
            clf.fit(X[tr_idx], y[tr_idx])
            oof_prob[te_idx] = clf.predict_proba(X[te_idx])[:, 1]
            oof_pred[te_idx] = clf.predict(X[te_idx])
        results[mname] = {
            "roc_auc": float(roc_auc_score(y, oof_prob)),
            "balanced_accuracy": float(balanced_accuracy_score(y, oof_pred)),
            "macro_f1": float(f1_score(y, oof_pred, average="macro")),
        }
    return results
