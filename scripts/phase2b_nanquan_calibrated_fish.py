#!/usr/bin/env python3
"""Phase 2b: Underwater-calibrated (50 mm grid) Nanquan aquaculture tracking & Brackish->Nanquan transfer."""

import json
import os
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer2_brackish_trajectories as l2

BASE_DIR = Path(__file__).resolve().parents[1]
DERIVED_DIR = BASE_DIR / "data" / "derived"
FIG_DIR = BASE_DIR / "figures"
NANQUAN_DIR = Path(os.environ.get("AQUAGEOM_NANQUAN_DIR", BASE_DIR / "data/raw/nanquan"))
KIRO_CALIB_YAML = Path(os.environ.get("AQUAGEOM_CALIB_YAML", BASE_DIR / "data/raw/nanquan/calibration_params.yaml"))

SEED = 20261202
N_CLIPS = 5
MAX_DECODED_15FPS = 2560
CALIB_DECODED_END = 360
MIN_RESAMPLED_STEPS = 8
MIN_PATH_BL = 2.0
MIN_TRACK_FRAMES = 25

SPATIAL_FEATS = [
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
FULL_FEATS = SPATIAL_FEATS + ["pause_fraction"]


def load_underwater_intrinsics(yaml_path: Path) -> Dict:
    """Read verified 5.0 cm underwater top-camera calibration parameters read-only."""
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    top = data["top"]
    K_fixed = np.array(top["camera_matrix"], dtype=np.float64)
    dist_fixed = np.array(top["distortion_coefficients"], dtype=np.float64).reshape(1, -1)
    square_mm = float(top["square_size"]) * 1000.0
    cam_dist_mm = float(top["camera_distance_m"]) * 1000.0
    return {
        "source_yaml": str(yaml_path),
        "K_fixed": K_fixed,
        "dist_fixed": dist_fixed,
        "square_mm": square_mm,
        "camera_distance_mm": cam_dist_mm,
        "kiro_top_rms_px": float(top["rms_error"]),
        "scale_per_height_px_per_m": {str(k): float(v) for k, v in top.get("scale_per_height", {}).items()},
    }


def rectify_pts(K: np.ndarray, dist: np.ndarray, H_u_mm: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Undistort (N, 2) pixel points with underwater (K, dist) and map via H_u_mm to bottom-plane mm."""
    pts = pts_xy.reshape(-1, 1, 2).astype(np.float64)
    pts_u = cv2.undistortPoints(pts, K, dist, P=K)
    out = cv2.perspectiveTransform(pts_u, H_u_mm).reshape(-1, 2)
    return out


def calibrate_homography(
    bg_gray: np.ndarray,
    K_fixed: np.ndarray,
    dist_fixed: np.ndarray,
    square_mm: float = 50.0,
) -> Dict:
    """Detect inner (9, 4) corners on blurred 0.5x crop, refine full-res, undistort with underwater K/dist, fit H_u_mm."""
    x_off, y_off = 40, 60
    crop = bg_gray[y_off:1010, x_off:1880]
    half = cv2.resize(cv2.GaussianBlur(crop, (5, 5), 0), (0, 0), fx=0.5, fy=0.5)

    found, corners = cv2.findChessboardCornersSB(half, (9, 4), cv2.CALIB_CB_EXHAUSTIVE)
    if not found or corners is None:
        return {"ok": False}

    pts_init = corners.reshape(-1, 2) * 2.0 + np.array([float(x_off), float(y_off)])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    pts_ref = cv2.cornerSubPix(
        bg_gray, pts_init.reshape(-1, 1, 2).astype(np.float32), (11, 11), (-1, -1), criteria
    ).reshape(-1, 2)

    grid = pts_ref.reshape(4, 9, 2)
    if grid[0, 0, 1] > grid[-1, 0, 1]:
        grid = grid[::-1]
    if grid[0, 0, 0] > grid[0, -1, 0]:
        grid = grid[:, ::-1]
    pts_ord = grid.reshape(-1, 2).astype(np.float64)

    objp_sq = np.array([[float(c), float(r)] for r in range(4) for c in range(9)], dtype=np.float64)
    objp_mm = objp_sq * float(square_mm)

    H_raw, _ = cv2.findHomography(pts_ord, objp_mm, 0)
    if H_raw is None:
        return {"ok": False}
    raw_mm = cv2.perspectiveTransform(pts_ord.reshape(-1, 1, 2), H_raw).reshape(-1, 2)
    raw_px = cv2.perspectiveTransform(objp_mm.reshape(-1, 1, 2), np.linalg.inv(H_raw)).reshape(-1, 2)
    rmse_mm_raw = float(np.sqrt(np.mean(np.sum((raw_mm - objp_mm) ** 2, axis=1))))
    rmse_px_raw = float(np.sqrt(np.mean(np.sum((raw_px - pts_ord) ** 2, axis=1))))

    pts_und = cv2.undistortPoints(pts_ord.reshape(-1, 1, 2), K_fixed, dist_fixed, P=K_fixed).reshape(-1, 2)
    H_u_mm, _ = cv2.findHomography(pts_und, objp_mm, 0)
    if H_u_mm is None:
        return {"ok": False}

    proj_mm = rectify_pts(K_fixed, dist_fixed, H_u_mm, pts_ord)
    proj_px_und = cv2.perspectiveTransform(objp_mm.reshape(-1, 1, 2), np.linalg.inv(H_u_mm)).reshape(-1, 2)
    rmse_mm = float(np.sqrt(np.mean(np.sum((proj_mm - objp_mm) ** 2, axis=1))))
    rmse_px = float(np.sqrt(np.mean(np.sum((proj_px_und - pts_und) ** 2, axis=1))))

    grid_u = pts_und.reshape(4, 9, 2)
    dx_px = float(np.median(np.linalg.norm(np.diff(grid_u, axis=1), axis=-1)))
    dy_px = float(np.median(np.linalg.norm(np.diff(grid_u, axis=0), axis=-1)))

    return {
        "ok": True,
        "K": K_fixed,
        "dist": dist_fixed,
        "H_u_mm": H_u_mm,
        "square_mm": float(square_mm),
        "corners_px": pts_ord,
        "rmse_mm": rmse_mm,
        "rmse_sq": rmse_mm / float(square_mm),
        "rmse_px": rmse_px,
        "rmse_mm_raw": rmse_mm_raw,
        "rmse_sq_raw": rmse_mm_raw / float(square_mm),
        "rmse_px_raw": rmse_px_raw,
        "dx_px_per_50mm": dx_px,
        "dy_px_per_50mm": dy_px,
        "anisotropy_pct": float(abs(dx_px - dy_px) / max(1e-6, 0.5 * (dx_px + dy_px)) * 100.0),
    }


def detect_foreground_blobs(
    gray: np.ndarray,
    bg_gray: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    H_u_mm: np.ndarray,
    square_mm: float,
    morph_open: np.ndarray,
    morph_close: np.ndarray,
) -> List[Dict]:
    """Segment sparse fish blobs excluding OSD margins and project to bottom-plane mm (and sq)."""
    diff = cv2.absdiff(gray, bg_gray)
    bw = (diff > 22).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, morph_open)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, morph_close)

    # Mask static OSD timestamp regions explicitly
    bw[:90, :] = 0
    bw[1010:, :] = 0
    bw[:, :40] = 0
    bw[:, 1880:] = 0

    n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    dets: List[Dict] = []
    for k in range(1, n_lbl):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < 150 or area > 6000:
            continue
        x1 = int(stats[k, cv2.CC_STAT_LEFT])
        y1 = int(stats[k, cv2.CC_STAT_TOP])
        w = int(stats[k, cv2.CC_STAT_WIDTH])
        h = int(stats[k, cv2.CC_STAT_HEIGHT])
        if w <= 0 or h <= 0 or max(w / h, h / w) >= 8.0:
            continue
        cx, cy = float(centroids[k, 0]), float(centroids[k, 1])
        if not (40.0 <= cx <= 1880.0 and 90.0 <= cy <= 1010.0):
            continue

        pts_mm = rectify_pts(K, dist, H_u_mm, np.array([[cx, cy], [float(x1), float(y1)], [float(x1 + w), float(y1 + h)]]))
        X_mm, Y_mm = float(pts_mm[0, 0]), float(pts_mm[0, 1])
        X_sq, Y_sq = X_mm / square_mm, Y_mm / square_mm
        if not (-2.5 <= X_sq <= 10.5 and -2.5 <= Y_sq <= 5.5):
            continue
        diag_mm = float(np.linalg.norm(pts_mm[2] - pts_mm[1]))
        diag_sq = diag_mm / square_mm
        diag_px = float(math.hypot(w, h))
        dets.append({
            "x_mm": X_mm,
            "y_mm": Y_mm,
            "diag_mm": diag_mm,
            "x_sq": X_sq,
            "y_sq": Y_sq,
            "diag_sq": diag_sq,
            "cx_px": cx,
            "cy_px": cy,
            "diag_px": diag_px,
            "area_px": area,
        })
    return dets


def track_clip_sequential(
    video_path: Path,
    clip_idx: int,
    intrinsics: Dict,
    fallback_calib: Optional[Dict],
) -> Tuple[List[Dict], Dict, Optional[np.ndarray], Optional[Dict]]:
    """Decode every 4th raw 60-fps frame sequentially (15.0 fps), calibrate H_u_mm, and track via Hungarian."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    dec_stride = max(1, int(round(raw_fps / 15.0)))
    eff_fps = raw_fps / dec_stride

    raw_frames: List[Tuple[int, np.ndarray]] = []
    raw_idx = 0
    dec_idx = 0
    while dec_idx < MAX_DECODED_15FPS:
        ok = cap.grab()
        if not ok:
            break
        if raw_idx % dec_stride == 0:
            ok_ret, frame = cap.retrieve()
            if not ok_ret or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            raw_frames.append((dec_idx, gray))
            dec_idx += 1
        raw_idx += 1
    cap.release()

    n_decoded = len(raw_frames)
    if n_decoded < 100:
        raise RuntimeError(f"Too few decoded frames ({n_decoded}) in {video_path.name}")

    cal_end = CALIB_DECODED_END if n_decoded >= 800 else min(120, n_decoded // 4)
    buf = [raw_frames[i][1] for i in range(0, cal_end, 4)]
    bg_gray = np.median(np.stack(buf, axis=0), axis=0).astype(np.uint8)
    qa_bgr = cv2.cvtColor(bg_gray, cv2.COLOR_GRAY2BGR)

    square_mm = intrinsics["square_mm"]
    calib = calibrate_homography(bg_gray, intrinsics["K_fixed"], intrinsics["dist_fixed"], square_mm=square_mm)
    if calib["ok"]:
        h_source = "self"
    elif fallback_calib is not None:
        calib = dict(fallback_calib)
        h_source = "session_fallback"
    else:
        raise RuntimeError(f"Chessboard detection failed on first clip {video_path.name}")
    K_mat, dist_vec, H_u_mm = calib["K"], calib["dist"], calib["H_u_mm"]

    morph_open = np.ones((3, 3), np.uint8)
    morph_close = np.ones((7, 7), np.uint8)

    # Online Hungarian tracker in bottom-plane mm (equivalent to 0.55 sq and 0.35 sq)
    max_dist_mm = 0.55 * square_mm
    max_gap = 2
    close_split_mm = 0.35 * square_mm

    active: Dict[int, Dict] = {}
    finished: List[Dict] = []
    next_tid = 1

    for t_idx, gray in raw_frames[cal_end:]:
        dets = detect_foreground_blobs(gray, bg_gray, K_mat, dist_vec, H_u_mm, square_mm, morph_open, morph_close)

        aids = list(active.keys())
        colliding = set()
        if len(aids) >= 2:
            pos_a = np.array([active[aid]["last_mm"] for aid in aids])
            dmat = np.linalg.norm(pos_a[:, None, :] - pos_a[None, :, :], axis=-1)
            for i in range(len(aids)):
                for j in range(i + 1, len(aids)):
                    if dmat[i, j] < close_split_mm:
                        colliding.add(aids[i])
                        colliding.add(aids[j])
        for aid in colliding:
            finished.append(active.pop(aid))

        aids = list(active.keys())
        matched_a = set()
        matched_d = set()
        if aids and dets:
            cost = np.full((len(aids), len(dets)), 1e6, dtype=np.float64)
            for i, aid in enumerate(aids):
                ax, ay = active[aid]["last_mm"]
                for j, dt in enumerate(dets):
                    dist = math.hypot(dt["x_mm"] - ax, dt["y_mm"] - ay)
                    if dist <= max_dist_mm:
                        cost[i, j] = dist
            r_ind, c_ind = linear_sum_assignment(cost)
            for r, c in zip(r_ind, c_ind):
                if cost[r, c] <= max_dist_mm:
                    aid = aids[r]
                    dt = dets[c]
                    ambig = any(
                        j != c and math.hypot(dets[j]["x_mm"] - dt["x_mm"], dets[j]["y_mm"] - dt["y_mm"]) < close_split_mm
                        for j in range(len(dets))
                    )
                    if ambig:
                        finished.append(active.pop(aid))
                        matched_a.add(aid)
                        matched_d.add(c)
                        continue
                    tr = active[aid]
                    tr["frames"].append(t_idx)
                    tr["xy_mm"].append([dt["x_mm"], dt["y_mm"]])
                    tr["xy_px"].append([dt["cx_px"], dt["cy_px"]])
                    tr["diag_mm"].append(dt["diag_mm"])
                    tr["diag_px"].append(dt["diag_px"])
                    tr["last_mm"] = (dt["x_mm"], dt["y_mm"])
                    tr["missed"] = 0
                    matched_a.add(aid)
                    matched_d.add(c)

        for aid in list(active.keys()):
            if aid not in matched_a:
                active[aid]["missed"] += 1
                if active[aid]["missed"] > max_gap:
                    finished.append(active.pop(aid))

        for j, dt in enumerate(dets):
            if j in matched_d:
                continue
            ambig_new = any(
                k != j and math.hypot(dets[k]["x_mm"] - dt["x_mm"], dets[k]["y_mm"] - dt["y_mm"]) < close_split_mm
                for k in range(len(dets))
            )
            if ambig_new:
                continue
            active[next_tid] = {
                "track_id": f"nq_c{clip_idx}_t{next_tid}",
                "clip_name": video_path.name,
                "clip_idx": clip_idx,
                "eff_fps": eff_fps,
                "frames": [t_idx],
                "xy_mm": [[dt["x_mm"], dt["y_mm"]]],
                "xy_px": [[dt["cx_px"], dt["cy_px"]]],
                "diag_mm": [dt["diag_mm"]],
                "diag_px": [dt["diag_px"]],
                "last_mm": (dt["x_mm"], dt["y_mm"]),
                "missed": 0,
            }
            next_tid += 1

    for tr in active.values():
        finished.append(tr)

    clip_meta = {
        "clip_idx": clip_idx,
        "clip_name": video_path.name,
        "raw_fps": raw_fps,
        "effective_fps": eff_fps,
        "n_decoded_15fps": n_decoded,
        "cal_end_frame": cal_end,
        "track_frames_processed": n_decoded - cal_end,
        "h_source": h_source,
        "rmse_mm": calib["rmse_mm"],
        "rmse_sq": calib["rmse_sq"],
        "rmse_px": calib["rmse_px"],
        "rmse_mm_raw": calib["rmse_mm_raw"],
        "rmse_sq_raw": calib["rmse_sq_raw"],
        "rmse_px_raw": calib["rmse_px_raw"],
        "dx_px_per_50mm": calib["dx_px_per_50mm"],
        "dy_px_per_50mm": calib["dy_px_per_50mm"],
        "anisotropy_pct": calib["anisotropy_pct"],
        "raw_segments_total": len(finished),
    }
    return finished, clip_meta, qa_bgr, calib


def build_nanquan_feature_tables(segments: List[Dict], square_mm: float = 50.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute primary (ds=0.15 BL) rectified (mm) & unrectified (px) features, plus ds=0.25 BL sensitivity."""
    rows_p, rows_s = [], []
    for seg in segments:
        frames = np.array(seg["frames"], dtype=int)
        if len(frames) < MIN_TRACK_FRAMES:
            continue
        xy_mm = np.array(seg["xy_mm"], dtype=float)
        xy_px = np.array(seg["xy_px"], dtype=float)
        L_mm = float(np.median(seg["diag_mm"]))
        L_px = float(np.median(seg["diag_px"]))
        eff_fps = float(seg.get("eff_fps", 15.0))
        if L_mm <= 5.0 or L_px <= 5.0:
            continue

        f_rect = l2.extract_track_features(
            xy_mm, frames, L_mm, step_bl=0.15, min_path_bl=MIN_PATH_BL, min_res_steps=MIN_RESAMPLED_STEPS
        )
        f_unrect = l2.extract_track_features(
            xy_px, frames, L_px, step_bl=0.15, min_path_bl=MIN_PATH_BL, min_res_steps=MIN_RESAMPLED_STEPS
        )
        if f_rect.get("valid", False) and f_unrect.get("valid", False):
            row = dict(f_rect)
            duration_s = float(max(1e-6, (frames[-1] - frames[0]) / eff_fps))
            total_path_mm = float(f_rect["total_path_bl"] * L_mm)
            net_disp_mm = float(f_rect["net_disp_bl"] * L_mm)
            mean_speed_mm_s = total_path_mm / duration_s

            raw_steps_mm = np.linalg.norm(np.diff(xy_mm, axis=0), axis=1)
            df_fr = np.maximum(1, np.diff(frames))
            speeds_bl_fr = (raw_steps_mm / L_mm) / df_fr
            speeds_mm_s = raw_steps_mm / (df_fr / eff_fps)
            mov_mask = speeds_bl_fr >= 0.05
            med_mov_mm_s = float(np.median(speeds_mm_s[mov_mask])) if np.any(mov_mask) else mean_speed_mm_s

            row["track_id"] = seg["track_id"]
            row["clip_name"] = seg["clip_name"]
            row["clip_idx"] = seg["clip_idx"]
            row["L_body_mm"] = L_mm
            row["L_body_sq"] = L_mm / square_mm
            row["L_body_px"] = L_px
            row["total_path_mm"] = total_path_mm
            row["net_disp_mm"] = net_disp_mm
            row["duration_s"] = duration_s
            row["mean_speed_mm_s"] = mean_speed_mm_s
            row["median_moving_speed_mm_s"] = med_mov_mm_s
            for col in [
                "straightness_index", "mean_abs_turn_deg", "turn_autocorr_lag1",
                "pause_fraction", "directional_persistence", "total_path_bl", "frac_sharp_60",
            ]:
                row[f"unrect_{col}"] = float(f_unrect[col])
            rows_p.append(row)

        f_s25 = l2.extract_track_features(
            xy_mm, frames, L_mm, step_bl=0.25, min_path_bl=MIN_PATH_BL, min_res_steps=6
        )
        if f_s25.get("valid", False):
            rs = dict(f_s25)
            rs["track_id"] = seg["track_id"]
            rs["clip_idx"] = seg["clip_idx"]
            rows_s.append(rs)

    return pd.DataFrame(rows_p), pd.DataFrame(rows_s)


def compute_perspective_audit(df: pd.DataFrame) -> List[Dict]:
    """Paired Wilcoxon and Spearman consistency comparing rectified (mm) vs unrectified (px) features."""
    cols = [
        "straightness_index", "mean_abs_turn_deg", "turn_autocorr_lag1",
        "pause_fraction", "directional_persistence",
    ]
    out = []
    pvals = []
    for c in cols:
        r_v = df[c].values
        u_v = df[f"unrect_{c}"].values
        diff = r_v - u_v
        rel_pct = np.abs(diff) / np.maximum(1e-6, np.abs(r_v)) * 100.0
        _, pval = wilcoxon(r_v, u_v)
        rho, _ = spearmanr(r_v, u_v)
        out.append({
            "feature": c,
            "rectified_median": float(np.median(r_v)),
            "unrectified_median": float(np.median(u_v)),
            "median_diff": float(np.median(diff)),
            "median_abs_pct_shift": float(np.median(rel_pct)),
            "spearman_rho": float(rho),
            "wilcoxon_p": float(pval),
        })
        pvals.append(float(pval))
    for item, q in zip(out, l2.bh_fdr(pvals)):
        item["fdr_bh"] = q
    return out


def youden_threshold_from_oof(y_true: np.ndarray, prob_pos: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y_true, prob_pos)
    idx = int(np.argmax(tpr - fpr))
    return float(thr[idx])


def evaluate_zero_shot_transfer(df_brack: pd.DataFrame, df_nq: pd.DataFrame) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Train on Brackish (Arthropoda=1 vs Teleost=0), evaluate zero-shot P(Teleost) on Nanquan fish."""
    sub = df_brack[df_brack["tag"].isin(["crab", "shrimp", "fish", "small_fish"])].copy()
    sub["y"] = sub["tag"].isin(["crab", "shrimp"]).astype(int)
    groups = sub["clip_id"].values
    sgkf = StratifiedGroupKFold(n_splits=5)

    models = {
        "full_rf": (FULL_FEATS, lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1
        )),
        "full_lr": (FULL_FEATS, lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ])),
        "spatial_rf": (SPATIAL_FEATS, lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1
        )),
        "spatial_lr": (SPATIAL_FEATS, lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ])),
    }

    results: Dict = {}
    nq_probs: Dict[str, np.ndarray] = {}
    y_train = sub["y"].values

    for mname, (feats, mk_fn) in models.items():
        X_tr = sub[feats].values
        X_nq = df_nq[feats].values

        oof_p_arthro = np.zeros(len(y_train), dtype=float)
        for tr_i, te_i in sgkf.split(X_tr, y_train, groups):
            clf_cv = mk_fn()
            clf_cv.fit(X_tr[tr_i], y_train[tr_i])
            oof_p_arthro[te_i] = clf_cv.predict_proba(X_tr[te_i])[:, 1]
        oof_p_tel = 1.0 - oof_p_arthro
        y_tel = 1 - y_train
        thr_youden = youden_threshold_from_oof(y_tel, oof_p_tel)

        clf = mk_fn()
        clf.fit(X_tr, y_train)
        p_tel_nq = 1.0 - clf.predict_proba(X_nq)[:, 1]
        nq_probs[mname] = p_tel_nq

        results[mname] = {
            "n_nanquan_tracks": int(len(p_tel_nq)),
            "p_teleost_median": float(np.median(p_tel_nq)),
            "p_teleost_iqr": float(np.percentile(p_tel_nq, 75) - np.percentile(p_tel_nq, 25)),
            "recall_at_0_5": float(np.mean(p_tel_nq >= 0.5)),
            "youden_thr_from_brackish_oof": thr_youden,
            "recall_at_youden_thr": float(np.mean(p_tel_nq >= thr_youden)),
        }

    comp_feats = ["mean_abs_turn_deg", "straightness_index", "turn_autocorr_lag1", "pause_fraction", "directional_persistence"]
    comparisons: Dict = {}
    for target_tag in ["crab", "small_fish", "fish"]:
        grp_b = df_brack[df_brack["tag"] == target_tag]
        rows = []
        pvals = []
        for col in comp_feats:
            xn = df_nq[col].dropna().values
            xb = grp_b[col].dropna().values
            _, pval = mannwhitneyu(xn, xb, alternative="two-sided")
            cd = l2.cliffs_delta(xn, xb)
            rows.append({
                "feature": col,
                "nanquan_median": float(np.median(xn)),
                f"brackish_{target_tag}_median": float(np.median(xb)),
                "cliffs_delta": cd,
                "p": float(pval),
            })
            pvals.append(float(pval))
        for r, q in zip(rows, l2.bh_fdr(pvals)):
            r["fdr_bh"] = q
        comparisons[f"nanquan_vs_{target_tag}"] = rows

    results["domain_feature_comparisons"] = comparisons
    return results, nq_probs


def make_fig4(
    qa_bgr: np.ndarray,
    qa_calib: Dict,
    valid_segments_px: List[np.ndarray],
    df_nq: pd.DataFrame,
    df_brack: pd.DataFrame,
    audit: List[Dict],
    transfer_res: Dict,
    nq_probs: Dict[str, np.ndarray],
) -> None:
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "font.size": 9.2,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.6), dpi=220)
    plt.subplots_adjust(hspace=0.33, wspace=0.25)

    # Panel A: Underwater checkerboard QA + tracked fish paths
    ax = axes[0, 0]
    qa_rgb = cv2.cvtColor(qa_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(qa_rgb)
    corners = qa_calib["corners_px"]
    ax.scatter(corners[:, 0], corners[:, 1], color="#ff2a00", s=24, marker="+", linewidths=1.2, label="9x4 inner corners (50 mm grid)")
    cmap_tr = matplotlib.colormaps["turbo"].resampled(max(2, min(25, len(valid_segments_px))))
    for i, pts in enumerate(valid_segments_px[:25]):
        ax.plot(pts[:, 0], pts[:, 1], color=cmap_tr(i), linewidth=1.6, alpha=0.9)
        ax.scatter([pts[-1, 0]], [pts[-1, 1]], color=cmap_tr(i), s=18, edgecolors="white", linewidths=0.5, zorder=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"A. Underwater Calib (RMSE={qa_calib['rmse_px']:.2f} px / {qa_calib['rmse_mm']:.2f} mm) & {min(25, len(valid_segments_px))} Paths",
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel B: Underwater Lens + Homography Distortion Audit (mm vs px)
    ax = axes[0, 1]
    audit_feats = ["straightness_index", "mean_abs_turn_deg", "turn_autocorr_lag1", "pause_fraction"]
    labels_short = ["Straightness", "Mean |Turn|", "Turn Lag-1", "Pause Frac"]
    au_map = {a["feature"]: a for a in audit}
    pct_shifts = [au_map[f]["median_abs_pct_shift"] for f in audit_feats]
    rhos = [au_map[f]["spearman_rho"] for f in audit_feats]
    x_pos = np.arange(len(audit_feats))
    bars = ax.bar(x_pos, rhos, color="#386cb0", alpha=0.82, width=0.55)
    ax.set_ylim(0.55, 1.09)
    for b, sh, r in zip(bars, pct_shifts, rhos):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            r + 0.004,
            f"rho={r:.3f}\n(|d|={sh:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_short, fontsize=8.6)
    ax.set_ylabel("Spearman Correlation (Rectified vs Unrectified)")
    ax.set_title("B. Underwater Lens+Homography Audit (mm vs px)", fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel C: Cross-domain geometric features
    ax = axes[1, 0]
    plot_feats = [
        ("straightness_index", "Straightness Index"),
        ("pause_fraction", "Pause Fraction"),
        ("turn_autocorr_lag1", "Lag-1 Turn Autocorr"),
    ]
    groups_info = [
        ("Brackish crab", df_brack[df_brack["tag"] == "crab"], "#d95f02"),
        ("Brackish small_fish", df_brack[df_brack["tag"] == "small_fish"], "#66a61e"),
        ("Brackish fish", df_brack[df_brack["tag"] == "fish"], "#1f78b4"),
        ("Nanquan fish (50 mm cal)", df_nq, "#e7298a"),
    ]
    width = 0.19
    x0 = np.arange(len(plot_feats))
    for gi, (gname, gdf, col) in enumerate(groups_info):
        meds = [float(np.median(gdf[f].dropna())) for f, _ in plot_feats]
        q25 = [float(np.percentile(gdf[f].dropna(), 25)) for f, _ in plot_feats]
        q75 = [float(np.percentile(gdf[f].dropna(), 75)) for f, _ in plot_feats]
        offs = x0 + (gi - 1.5) * width
        yerr_lo = [m - lo for m, lo in zip(meds, q25)]
        yerr_hi = [hi - m for m, hi in zip(meds, q75)]
        ax.bar(offs, meds, width=width * 0.9, color=col, alpha=0.82, label=f"{gname} (n={len(gdf)})")
        ax.errorbar(offs, meds, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_xticks(x0)
    ax.set_xticklabels([lbl for _, lbl in plot_feats], fontsize=8.6)
    ax.set_ylabel("Median & IQR across Tracks (ds=0.15 BL)")
    ax.set_title("C. Cross-Domain Feature Profile: Brackish vs Nanquan Fish", fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Panel D: Zero-shot P(Teleost) distribution
    ax = axes[1, 1]
    m_order = [
        ("full_rf", "Full RF\n(with pause)", "#d95f02"),
        ("full_lr", "Full LR\n(with pause)", "#e7298a"),
        ("spatial_rf", "Spatial RF\n(no pause)", "#1b9e77"),
        ("spatial_lr", "Spatial LR\n(no pause)", "#386cb0"),
    ]
    data_p = [nq_probs[k] for k, _, _ in m_order]
    bp = ax.boxplot(data_p, patch_artist=True, widths=0.52, showfliers=False)
    for patch, (_, _, col) in zip(bp["boxes"], m_order):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for idx, probs in enumerate(data_p, start=1):
        jit = np.random.default_rng(SEED + 20 + idx).uniform(-0.14, 0.14, size=len(probs))
        ax.scatter(np.full(len(probs), idx) + jit, probs, color="#222222", s=11, alpha=0.45, zorder=3)
    ax.axhline(0.5, color="#aa0000", linestyle="--", linewidth=1.2, label="Decision threshold (0.50)")
    ax.set_xticks(range(1, len(m_order) + 1))
    ax.set_xticklabels(
        [f"{lbl}\n(Rec={transfer_res[k]['recall_at_0_5']:.1%})" for k, lbl, _ in m_order],
        fontsize=8.0,
    )
    ax.set_ylim(-0.04, 1.06)
    ax.set_ylabel("Zero-Shot Predicted P(Teleost)")
    ax.set_title(f"D. Zero-Shot Brackish -> Nanquan Teleost Transfer (n={len(df_nq)})", fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Benchmark II: Underwater 50 mm Calibration, Optical Distortion Audit, and Zero-Shot Aquaculture Transfer",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )
    out_fig = FIG_DIR / "fig4_nanquan_calibrated_and_crossdomain.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_fig}")


def main() -> None:
    intrinsics = load_underwater_intrinsics(KIRO_CALIB_YAML)
    square_mm = intrinsics["square_mm"]
    mp4s = sorted(NANQUAN_DIR.glob("*.mp4"))[:N_CLIPS]
    if not mp4s:
        raise RuntimeError(f"No .mp4 clips found in {NANQUAN_DIR}")

    all_segments: List[Dict] = []
    clip_metas: List[Dict] = []
    fallback_calib: Optional[Dict] = None
    qa_bgr: Optional[np.ndarray] = None
    qa_calib: Optional[Dict] = None

    for cidx, mp4_path in enumerate(mp4s):
        print(f"[{cidx + 1}/{len(mp4s)}] Processing sequentially at ~15 fps: {mp4_path.name}")
        segs, meta, c_bgr, c_calib = track_clip_sequential(mp4_path, cidx, intrinsics, fallback_calib)
        if c_calib is not None and c_calib.get("ok") and c_calib is not fallback_calib and meta["h_source"] == "self":
            if fallback_calib is None:
                fallback_calib = c_calib
        if qa_bgr is None and c_calib is not None and c_calib.get("ok"):
            qa_bgr = c_bgr
            qa_calib = c_calib
        all_segments.extend(segs)
        clip_metas.append(meta)
        print(
            f"    -> decoded={meta['n_decoded_15fps']} frames | H={meta['h_source']} "
            f"(undist rmse={meta['rmse_px']:.2f} px / {meta['rmse_mm']:.3f} mm [{meta['rmse_sq']:.4f} sq]; raw={meta['rmse_px_raw']:.2f} px) | raw_segs={len(segs)}"
        )

    df_nq, df_nq_s25 = build_nanquan_feature_tables(all_segments, square_mm=square_mm)
    print(f"\nValid Nanquan fish tracks: ds=0.15 BL n={len(df_nq)} | ds=0.25 BL n={len(df_nq_s25)}")
    if len(df_nq) < 10:
        raise RuntimeError(f"Too few valid Nanquan tracks: {len(df_nq)}")

    df_nq.to_csv(DERIVED_DIR / "phase2b_nanquan_tracks.csv", index=False)
    df_brack = pd.read_csv(DERIVED_DIR / "layer2_brackish_track_features.csv")

    audit = compute_perspective_audit(df_nq)
    transfer_res, nq_probs = evaluate_zero_shot_transfer(df_brack, df_nq)

    df_brack_s25 = pd.read_csv(DERIVED_DIR / "layer2_brackish_track_features_ds25_m6.csv")
    transfer_s25, _ = evaluate_zero_shot_transfer(df_brack_s25, df_nq_s25) if len(df_nq_s25) >= 10 else ({}, {})

    valid_ids = set(df_nq["track_id"].tolist())
    qa_paths = [
        np.array(seg["xy_px"], dtype=float)
        for seg in all_segments
        if seg["track_id"] in valid_ids and seg["clip_idx"] == 0
    ]
    if len(qa_paths) < 15:
        qa_paths = [np.array(seg["xy_px"], dtype=float) for seg in all_segments if seg["track_id"] in valid_ids]

    make_fig4(qa_bgr, qa_calib, qa_paths, df_nq, df_brack, audit, transfer_res, nq_probs)

    summary = {
        "seed": SEED,
        "source_dir": str(NANQUAN_DIR),
        "n_clips_processed": len(mp4s),
        "calibration_provenance": {
            "source_yaml": intrinsics["source_yaml"],
            "square_mm": intrinsics["square_mm"],
            "camera_distance_mm": intrinsics["camera_distance_mm"],
            "kiro_top_rms_px": intrinsics["kiro_top_rms_px"],
            "K_fixed": intrinsics["K_fixed"].tolist(),
            "dist_fixed": intrinsics["dist_fixed"].ravel().tolist(),
            "scale_per_height_px_per_m": intrinsics["scale_per_height_px_per_m"],
            "depth_parallax_note": (
                "Physical mm dimensions and speeds are projected onto the tank bottom plane (h=0 mm). "
                "Because the overhead camera sits 445.3 mm above bottom (scale(h) ~ fx / (445.3 - h)), "
                "bottom-plane mm sizes represent upper bounds when juvenile fish swim above h=0, whereas "
                "BL-normalized dimensionless trajectory geometry (turning angles, straightness, pause_fraction) is strictly scale-invariant."
            ),
        },
        "clip_calibration_and_counts": clip_metas,
        "filter_primary": {"min_frames": MIN_TRACK_FRAMES, "min_path_bl": MIN_PATH_BL, "step_bl": 0.15, "min_res_steps": MIN_RESAMPLED_STEPS},
        "n_valid_tracks_ds015": int(len(df_nq)),
        "n_valid_tracks_ds025": int(len(df_nq_s25)),
        "nanquan_medians_ds015": {
            c: float(df_nq[c].median())
            for c in [
                "n_frames", "duration_s", "L_body_mm", "L_body_sq", "L_body_px",
                "total_path_mm", "net_disp_mm", "mean_speed_mm_s", "median_moving_speed_mm_s",
                "total_path_bl", "mean_abs_turn_deg", "straightness_index",
                "turn_autocorr_lag1", "pause_fraction", "directional_persistence",
            ]
        },
        "perspective_audit_mm_vs_px": audit,
        "zero_shot_brackish_to_nanquan_ds015": transfer_res,
        "zero_shot_brackish_to_nanquan_ds025_sens": {
            k: transfer_s25[k] for k in ["full_rf", "full_lr", "spatial_rf", "spatial_lr"] if k in transfer_s25
        },
    }

    out_json = DERIVED_DIR / "phase2b_nanquan_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Saved summary ->", out_json)

    print("\n=== NANQUAN PHYSICAL MEDIANS (h=0 bottom plane, 50 mm square) ===")
    for c in ["L_body_mm", "L_body_sq", "total_path_mm", "duration_s", "mean_speed_mm_s", "median_moving_speed_mm_s"]:
        print(f"  {c:26s}: {summary['nanquan_medians_ds015'][c]:.3f}")
    print("\n=== PERSPECTIVE AUDIT (mm vs px) ===")
    for a in audit:
        print(f"  {a['feature']:24s}: rect={a['rectified_median']:+.4f}, unrect={a['unrectified_median']:+.4f}, |d|%={a['median_abs_pct_shift']:.2f}%, rho={a['spearman_rho']:.4f}, fdr={a['fdr_bh']:.3e}")
    print("\n=== ZERO-SHOT BRACKISH -> NANQUAN P(Teleost) ===")
    for k in ["full_rf", "full_lr", "spatial_rf", "spatial_lr"]:
        r = transfer_res[k]
        print(f"  {k:12s}: n={r['n_nanquan_tracks']} | med P(Tel)={r['p_teleost_median']:.3f} | rec@0.5={r['recall_at_0_5']:.3f} | rec@Youden({r['youden_thr_from_brackish_oof']:.2f})={r['recall_at_youden_thr']:.3f}")


if __name__ == "__main__":
    main()
