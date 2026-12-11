#!/usr/bin/env python3
"""Layer-2 Cross-Phyla Dynamic Trajectory Geometry Benchmark on Brackish dataset."""

import csv
import json
import os
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, kurtosis, mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
DERIVED_DIR = BASE_DIR / "data" / "derived"
FIG_DIR = BASE_DIR / "figures"
BRACKISH_AAU_DIR = Path(
    os.environ.get("AQUAGEOM_BRACKISH_AAU", BASE_DIR / "data/raw/brackish/annotations/annotations_AAU")
)

SEED = 20261202


def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    arr = np.array(pvals, dtype=float)
    valid = ~np.isnan(arr)
    out = np.full(m, np.nan)
    if np.sum(valid) == 0:
        return out.tolist()
    pv = arr[valid]
    k = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(k)
    min_so_far = 1.0
    for i in range(k - 1, -1, -1):
        val = ranked[i] * k / (i + 1)
        min_so_far = min(min_so_far, val)
        adj[i] = min_so_far
    res = np.empty(k)
    res[order] = np.clip(adj, 0.0, 1.0)
    out[valid] = res
    return out.tolist()


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
    return float((2.0 * u_stat) / (nx * ny) - 1.0)


def load_brackish_tracks() -> List[Dict]:
    raw_groups: Dict[Tuple[str, str, str], Dict[int, Tuple[float, float, float]]] = defaultdict(dict)
    for split in ["train", "valid", "test"]:
        fpath = BRACKISH_AAU_DIR / f"{split}.csv"
        with fpath.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                fn = row["Filename"]
                m = re.match(r"(.+)-(\d+)\.png$", fn)
                if not m:
                    continue
                clip_id = m.group(1)
                frame = int(m.group(2))
                oid = row["Object ID"].strip()
                tag = row["Annotation tag"].strip()
                x1 = float(row["Upper left corner X"])
                y1 = float(row["Upper left corner Y"])
                x2 = float(row["Lower right corner X"])
                y2 = float(row["Lower right corner Y"])
                xc = 0.5 * (x1 + x2)
                yc = 0.5 * (y1 + y2)
                diag = math.hypot(x2 - x1, y2 - y1)
                key = (clip_id, oid, tag)
                if frame not in raw_groups[key]:
                    raw_groups[key][frame] = (xc, yc, diag)

    segments: List[Dict] = []
    for (clip_id, oid, tag), frame_map in raw_groups.items():
        frames_sorted = sorted(frame_map.keys())
        cur_frames = [frames_sorted[0]]
        for fr in frames_sorted[1:]:
            if fr - cur_frames[-1] > 2:
                segments.append({
                    "clip_id": clip_id, "oid": oid, "tag": tag,
                    "frames": cur_frames, "data": [frame_map[k] for k in cur_frames]
                })
                cur_frames = [fr]
            else:
                cur_frames.append(fr)
        if cur_frames:
            segments.append({
                "clip_id": clip_id, "oid": oid, "tag": tag,
                "frames": cur_frames, "data": [frame_map[k] for k in cur_frames]
            })

    for idx, seg in enumerate(segments):
        arr = np.array(seg["data"], dtype=float)
        seg["track_id"] = f"{seg['clip_id']}__id{seg['oid']}__{seg['tag']}__seg{idx}"
        seg["xy"] = arr[:, :2]
        seg["diags"] = arr[:, 2]
        seg["L_body"] = float(np.median(arr[:, 2]))
        seg["frames_arr"] = np.array(seg["frames"], dtype=int)
    return segments


def resample_arc_length(xy_norm: np.ndarray, step_bl: float) -> np.ndarray:
    diffs = np.diff(xy_norm, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], ds > 1e-12])
    xy_clean = xy_norm[keep]
    if len(xy_clean) < 2:
        return xy_clean
    diffs = np.diff(xy_clean, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    total_s = s[-1]
    if total_s < step_bl:
        return xy_clean[:1]
    s_grid = np.arange(0.0, total_s + 1e-12, step_bl)
    x_new = np.interp(s_grid, s, xy_clean[:, 0])
    y_new = np.interp(s_grid, s, xy_clean[:, 1])
    return np.column_stack([x_new, y_new])


def compute_turning_angles(pts: np.ndarray) -> np.ndarray:
    vecs = np.diff(pts, axis=0)
    norms = np.linalg.norm(vecs, axis=1)
    vecs = vecs[norms > 1e-12]
    if len(vecs) < 2:
        return np.array([])
    v1 = vecs[:-1]
    v2 = vecs[1:]
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    return np.arctan2(cross, dot)


def extract_track_features(
    xy_px: np.ndarray,
    frames: np.ndarray,
    L_body: float,
    step_bl: float = 0.15,
    min_path_bl: float = 1.0,
    min_res_steps: int = 6,
) -> Dict:
    if L_body <= 1.0 or len(xy_px) < 20:
        return {"valid": False}

    xy_norm = xy_px / L_body
    raw_diffs = np.diff(xy_norm, axis=0)
    raw_steps = np.linalg.norm(raw_diffs, axis=1)
    total_path_bl = float(np.sum(raw_steps))
    net_disp_bl = float(np.linalg.norm(xy_norm[-1] - xy_norm[0]))
    if total_path_bl < min_path_bl:
        return {"valid": False}

    res = resample_arc_length(xy_norm, step_bl=step_bl)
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
    turn_kurt = float(kurtosis(turns_deg, fisher=True, bias=False)) if np.std(turns_deg) > 1e-6 and len(turns_deg) >= 4 else 0.0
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
    run_lengths_bl = []
    cur_run = 0
    for fl in straight_flags:
        if fl:
            cur_run += 1
        elif cur_run > 0:
            run_lengths_bl.append((cur_run + 1) * step_bl)
            cur_run = 0
    if cur_run > 0:
        run_lengths_bl.append((cur_run + 1) * step_bl)
    mean_straight_run_bl = float(np.mean(run_lengths_bl)) if run_lengths_bl else float(step_bl)

    if len(turns_rad) >= 4 and np.std(turns_rad[:-1]) > 1e-7 and np.std(turns_rad[1:]) > 1e-7:
        turn_autocorr_lag1 = float(np.corrcoef(turns_rad[:-1], turns_rad[1:])[0, 1])
    else:
        turn_autocorr_lag1 = 0.0

    if len(abs_turns_deg) >= 4 and np.std(abs_turns_deg[:-1]) > 1e-7 and np.std(abs_turns_deg[1:]) > 1e-7:
        abs_turn_autocorr_lag1 = float(np.corrcoef(abs_turns_deg[:-1], abs_turns_deg[1:])[0, 1])
    else:
        abs_turn_autocorr_lag1 = 0.0

    df_frames = np.maximum(1, np.diff(frames))
    speeds_bl_per_frame = raw_steps / df_frames
    is_pause = speeds_bl_per_frame < 0.05
    pause_fraction = float(np.mean(is_pause))

    post_pause_turns = []
    n_p = len(is_pause)
    i = 0
    while i < n_p:
        if is_pause[i]:
            start_i = i
            while i < n_p and is_pause[i]:
                i += 1
            end_i = i
            j_in = start_i - 1
            while j_in >= 0 and np.linalg.norm(xy_norm[start_i] - xy_norm[j_in]) < 0.20:
                j_in -= 1
            j_out = end_i + 1
            while j_out < len(xy_norm) and np.linalg.norm(xy_norm[j_out] - xy_norm[end_i]) < 0.20:
                j_out += 1
            if j_in >= 0 and j_out < len(xy_norm):
                v_in = xy_norm[start_i] - xy_norm[j_in]
                v_out = xy_norm[j_out] - xy_norm[end_i]
                ang = abs(math.degrees(math.atan2(v_in[0] * v_out[1] - v_in[1] * v_out[0], v_in[0] * v_out[0] + v_in[1] * v_out[1])))
                post_pause_turns.append(ang)
        else:
            i += 1

    post_pause_turn_deg = float(np.mean(post_pause_turns)) if post_pause_turns else float("nan")
    moving_turn_deg = float(np.mean(abs_turns_deg))

    return {
        "valid": True,
        "n_frames": int(len(xy_px)),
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
        "post_pause_turn_deg": post_pause_turn_deg,
        "moving_turn_deg": moving_turn_deg,
    }


def crw_pixel_quantization_control(rng: np.random.Generator, step_bl: float, n_tracks: int = 100) -> Dict:
    """Verify spatial arc-length resampling at step_bl defeats integer-pixel 0/45/90 quantization."""
    raw_zero_frac_px, res_zero_frac_px = [], []
    raw_sharp90_cont, raw_sharp90_px = [], []
    res_sharp90_cont, res_sharp90_px = [], []

    L_body = 49.5  # empirical median crab bbox diagonal in Brackish
    step_px = 1.6  # slow benthic crawler speed
    for _ in range(n_tracks):
        n_fr = 80
        turns = rng.normal(0.0, math.radians(15.0), size=n_fr - 1)
        angles = np.cumsum(np.concatenate([[rng.uniform(0, 2 * math.pi)], turns]))
        steps = np.column_stack([np.cos(angles), np.sin(angles)]) * step_px
        xy_cont = np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])
        xy_px = np.round(xy_cont)

        t_raw_c = np.degrees(np.abs(compute_turning_angles(xy_cont)))
        t_raw_p = np.degrees(np.abs(compute_turning_angles(xy_px)))
        if len(t_raw_c) > 0:
            raw_sharp90_cont.append(float(np.mean(t_raw_c > 90.0)))
        if len(t_raw_p) > 0:
            raw_sharp90_px.append(float(np.mean(t_raw_p > 90.0)))
            raw_zero_frac_px.append(float(np.mean(
                np.isclose(t_raw_p, 0.0, atol=1e-6)
                | np.isclose(t_raw_p, 45.0, atol=1e-6)
                | np.isclose(t_raw_p, 90.0, atol=1e-6)
            )))

        r_c = resample_arc_length(xy_cont / L_body, step_bl)
        r_p = resample_arc_length(xy_px / L_body, step_bl)
        t_res_c = np.degrees(np.abs(compute_turning_angles(r_c)))
        t_res_p = np.degrees(np.abs(compute_turning_angles(r_p)))
        if len(t_res_c) > 0:
            res_sharp90_cont.append(float(np.mean(t_res_c > 90.0)))
        if len(t_res_p) > 0:
            res_sharp90_px.append(float(np.mean(t_res_p > 90.0)))
            res_zero_frac_px.append(float(np.mean(
                np.isclose(t_res_p, 0.0, atol=1e-6)
                | np.isclose(t_res_p, 45.0, atol=1e-6)
                | np.isclose(t_res_p, 90.0, atol=1e-6)
            )))

    return {
        "step_bl": step_bl,
        "step_px_at_crab_median": round(step_bl * L_body, 2),
        "n_tracks": n_tracks,
        "raw_grid_angle_0_45_90_fraction_px": float(np.mean(raw_zero_frac_px)),
        "resampled_grid_angle_0_45_90_fraction_px": float(np.mean(res_zero_frac_px)),
        "raw_sharp90_cont": float(np.mean(raw_sharp90_cont)),
        "raw_sharp90_px": float(np.mean(raw_sharp90_px)),
        "resampled_sharp90_cont": float(np.mean(res_sharp90_cont)),
        "resampled_sharp90_px": float(np.mean(res_sharp90_px)),
    }


def build_feature_table(
    segments: List[Dict],
    step_bl: float = 0.15,
    min_path_bl: float = 1.0,
    min_res_steps: int = 6,
    drop_prob: float = 0.0,
    rng: np.random.Generator = None,
) -> pd.DataFrame:
    rows = []
    for seg in segments:
        xy = seg["xy"]
        frames = seg["frames_arr"]
        L_body = seg["L_body"]
        if drop_prob > 0.0 and rng is not None:
            keep = rng.random(len(frames)) >= drop_prob
            if np.sum(keep) < 20:
                continue
            xy = xy[keep]
            frames = frames[keep]
        feats = extract_track_features(
            xy, frames, L_body, step_bl=step_bl, min_path_bl=min_path_bl, min_res_steps=min_res_steps
        )
        if not feats.get("valid", False):
            continue
        feats.update({
            "track_id": seg["track_id"],
            "clip_id": seg["clip_id"],
            "tag": seg["tag"],
            "L_body_px": L_body,
        })
        rows.append(feats)
    return pd.DataFrame(rows)


def run_cv_classification(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_perm_lr: int = 200,
    n_perm_rf: int = 0,
    rng: np.random.Generator = None,
) -> Dict:
    sub = df[df["tag"].isin(["crab", "shrimp", "fish", "small_fish"])].copy()
    sub["y"] = sub["tag"].isin(["crab", "shrimp"]).astype(int)
    X = sub[feature_cols].values
    y = sub["y"].values
    groups = sub["clip_id"].values

    n_splits = min(5, len(np.unique(groups)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    def eval_model(model_fn, y_vec):
        oof_prob = np.zeros(len(y_vec), dtype=float)
        oof_pred = np.zeros(len(y_vec), dtype=int)
        for tr_idx, te_idx in sgkf.split(X, y_vec, groups):
            assert len(set(groups[tr_idx]).intersection(set(groups[te_idx]))) == 0
            clf = model_fn()
            clf.fit(X[tr_idx], y_vec[tr_idx])
            oof_prob[te_idx] = clf.predict_proba(X[te_idx])[:, 1]
            oof_pred[te_idx] = clf.predict(X[te_idx])
        auc = float(roc_auc_score(y_vec, oof_prob))
        bacc = float(balanced_accuracy_score(y_vec, oof_pred))
        f1m = float(f1_score(y_vec, oof_pred, average="macro"))
        return auc, bacc, f1m, oof_prob

    lr_fn = lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
    ])
    rf_fn = lambda: RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=SEED
    )
    rf_fast_fn = lambda: RandomForestClassifier(
        n_estimators=100, max_depth=6, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=SEED
    )

    auc_lr, bacc_lr, f1_lr, prob_lr = eval_model(lr_fn, y)
    auc_rf, bacc_rf, f1_rf, prob_rf = eval_model(rf_fn, y)

    perm_aucs_lr = []
    if n_perm_lr > 0 and rng is not None:
        for _ in range(n_perm_lr):
            y_perm = rng.permutation(y)
            try:
                p_auc, _, _, _ = eval_model(lr_fn, y_perm)
                perm_aucs_lr.append(p_auc)
            except ValueError:
                pass
    p_lr = float((np.sum(np.array(perm_aucs_lr) >= auc_lr) + 1) / (len(perm_aucs_lr) + 1)) if perm_aucs_lr else float("nan")

    perm_aucs_rf = []
    if n_perm_rf > 0 and rng is not None:
        for _ in range(n_perm_rf):
            y_perm = rng.permutation(y)
            try:
                p_auc, _, _, _ = eval_model(rf_fast_fn, y_perm)
                perm_aucs_rf.append(p_auc)
            except ValueError:
                pass
    p_rf = float((np.sum(np.array(perm_aucs_rf) >= auc_rf) + 1) / (len(perm_aucs_rf) + 1)) if perm_aucs_rf else float("nan")

    fpr_lr, tpr_lr, _ = roc_curve(y, prob_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y, prob_rf)

    return {
        "n_tracks": int(len(sub)),
        "n_arthropoda": int(np.sum(y == 1)),
        "n_crab": int(np.sum(sub["tag"] == "crab")),
        "n_shrimp": int(np.sum(sub["tag"] == "shrimp")),
        "n_teleost": int(np.sum(y == 0)),
        "n_clips": int(len(np.unique(groups))),
        "logistic_regression": {
            "roc_auc": auc_lr,
            "balanced_acc": bacc_lr,
            "macro_f1": f1_lr,
            "perm_p": p_lr,
            "n_perm": len(perm_aucs_lr),
            "fpr": fpr_lr.tolist(),
            "tpr": tpr_lr.tolist(),
        },
        "random_forest": {
            "roc_auc": auc_rf,
            "balanced_acc": bacc_rf,
            "macro_f1": f1_rf,
            "perm_p": p_rf,
            "n_perm": len(perm_aucs_rf),
            "fpr": fpr_rf.tolist(),
            "tpr": tpr_rf.tolist(),
        },
    }


def run_stats_comparisons(df: pd.DataFrame, feature_cols: List[str]) -> Dict:
    classes = sorted(df["tag"].unique().tolist())
    kw_results = []
    for col in feature_cols:
        groups_data = [df.loc[df["tag"] == c, col].dropna().values for c in classes]
        groups_data = [g for g in groups_data if len(g) >= 3]
        if len(groups_data) >= 2:
            stat, pval = kruskal(*groups_data)
            kw_results.append({"feature": col, "H": float(stat), "p": float(pval)})

    arthro = df[df["tag"].isin(["crab", "shrimp"])]
    teleost = df[df["tag"].isin(["fish", "small_fish"])]
    crab_only = df[df["tag"] == "crab"]

    def pair_table(g1: pd.DataFrame, g2: pd.DataFrame, name1: str, name2: str) -> List[Dict]:
        rows = []
        pvals = []
        for col in feature_cols:
            x = g1[col].dropna().values
            y = g2[col].dropna().values
            if len(x) >= 3 and len(y) >= 3:
                _, pval = mannwhitneyu(x, y, alternative="two-sided")
                cd = cliffs_delta(x, y)
                rows.append({
                    "feature": col,
                    f"{name1}_n": int(len(x)),
                    f"{name1}_median": float(np.median(x)),
                    f"{name1}_iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
                    f"{name2}_n": int(len(y)),
                    f"{name2}_median": float(np.median(y)),
                    f"{name2}_iqr": float(np.percentile(y, 75) - np.percentile(y, 25)),
                    "cliffs_delta": cd,
                    "p": float(pval),
                })
                pvals.append(float(pval))
        for r, q in zip(rows, bh_fdr(pvals)):
            r["fdr_bh"] = q
        return rows

    return {
        "kruskal_wallis": kw_results,
        "arthropoda_vs_teleost": pair_table(arthro, teleost, "arthropoda", "teleost"),
        "crab_vs_teleost": pair_table(crab_only, teleost, "crab", "teleost"),
    }


def make_figure(
    df_primary: pd.DataFrame,
    cv_full: Dict,
    cv_spatial: Dict,
    cv_crw: Dict,
    dropout_results: List[Dict],
) -> None:
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), dpi=220)
    plt.subplots_adjust(hspace=0.33, wspace=0.25)

    # Panel A
    ax = axes[0, 0]
    order = [c for c in ["crab", "shrimp", "small_fish", "fish", "jellyfish"] if c in df_primary["tag"].values]
    colors = {
        "crab": "#d95f02",
        "shrimp": "#e6ab02",
        "small_fish": "#386cb0",
        "fish": "#1f78b4",
        "jellyfish": "#1b9e77",
    }
    data_list = [df_primary.loc[df_primary["tag"] == c, "mean_abs_turn_deg"].values for c in order]
    bp = ax.boxplot(data_list, patch_artist=True, widths=0.55, showfliers=False)
    for patch, c in zip(bp["boxes"], order):
        patch.set_facecolor(colors[c])
        patch.set_alpha(0.75)
    for idx, vals in enumerate(data_list, start=1):
        jitter = np.random.default_rng(SEED + idx).uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color="#222222", s=12, alpha=0.45, zorder=3)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([f"{c}\n(n={len(v)})" for c, v in zip(order, data_list)], fontsize=8.5)
    ax.set_ylabel("Mean |Turning Angle| at ds=0.15 BL (deg)")
    ax.set_title("A. Spatial-Resampled Turning Angles Across Taxa", fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B
    ax = axes[0, 1]
    sub_b = df_primary[df_primary["tag"].isin(["crab", "shrimp", "fish", "small_fish"])].copy()
    for grp_lbl, tags, col, mk in [
        ("Teleost Fish (fish + small_fish)", ["fish", "small_fish"], "#386cb0", "o"),
        ("Arthropoda (crab + shrimp)", ["crab", "shrimp"], "#d95f02", "^"),
    ]:
        s = sub_b[sub_b["tag"].isin(tags)]
        ax.scatter(
            s["straightness_index"],
            s["turn_autocorr_lag1"],
            color=col,
            marker=mk,
            s=36,
            alpha=0.72,
            edgecolors="white",
            linewidth=0.4,
            label=f"{grp_lbl} (n={len(s)})",
        )
    ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Path Straightness Index (Net / Path)")
    ax.set_ylabel("Lag-1 Heading-Error Autocorrelation")
    ax.set_title("B. Path Straightness vs Local Heading-Error Reversal", fontweight="bold", loc="left")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    # Panel C
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1.0, label="Chance (AUC = 0.500)")
    for label, res_dict, col, ls in [
        ("Full Geometry RF", cv_full["random_forest"], "#d95f02", "-"),
        ("Full Geometry LR", cv_full["logistic_regression"], "#e7298a", "--"),
        ("Pure Spatial-Path RF (no pause)", cv_spatial["random_forest"], "#1b9e77", "-"),
        ("Pure Spatial-Path LR (no pause)", cv_spatial["logistic_regression"], "#386cb0", "--"),
        ("CRW Null Baseline LR", cv_crw["logistic_regression"], "#666666", ":"),
    ]:
        ax.plot(
            res_dict["fpr"],
            res_dict["tpr"],
            color=col,
            linestyle=ls,
            linewidth=1.9,
            label=f"{label} (AUC={res_dict['roc_auc']:.3f})",
        )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("C. Clip-Grouped ROC: Arthropoda vs Teleost (ds=0.15 BL)", fontweight="bold", loc="left")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel D
    ax = axes[1, 1]
    drops = [d["drop_prob"] * 100 for d in dropout_results]
    ax.plot(drops, [d["full_rf_auc"] for d in dropout_results], "-o", color="#d95f02", linewidth=2.0, label="Full Geometry RF")
    ax.plot(drops, [d["full_lr_auc"] for d in dropout_results], "--s", color="#e7298a", linewidth=1.7, label="Full Geometry LR")
    ax.plot(drops, [d["spatial_rf_auc"] for d in dropout_results], "-^", color="#1b9e77", linewidth=2.0, label="Pure Spatial RF")
    ax.plot(drops, [d["spatial_lr_auc"] for d in dropout_results], "--d", color="#386cb0", linewidth=1.7, label="Pure Spatial LR")
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(drops)
    ax.set_xticklabels([f"{int(x)}%" for x in drops])
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("Simulated Turbidity Detection Dropout Rate")
    ax.set_ylabel("5-Fold Clip-Grouped ROC-AUC")
    ax.set_title("D. Identifiability Under Simulated Turbidity Dropout", fontweight="bold", loc="left")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Benchmark I: Discretization Control, Pause-Rhythm Rescue, and Dropout Robustness in Turbid Estuarine Video",
        fontsize=11.6,
        fontweight="bold",
        y=0.96,
    )
    out_path = FIG_DIR / "fig2_layer2_brackish_geometry.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def compact_cv(cv_d: Dict) -> Dict:
    out = {k: v for k, v in cv_d.items() if k not in {"logistic_regression", "random_forest"}}
    for m in ["logistic_regression", "random_forest"]:
        out[m] = {k: v for k, v in cv_d[m].items() if k not in {"fpr", "tpr"}}
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    print("Loading Brackish AAU annotations...")
    segments = load_brackish_tracks()
    print(f"Total continuous segments (gap<=2): {len(segments)}")

    spatial_features = [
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
    full_features = spatial_features + ["pause_fraction"]

    # Primary scale: ds = 0.15 BL, path >= 1.0 BL, min_res_steps = 6
    df_primary = build_feature_table(segments, step_bl=0.15, min_path_bl=1.0, min_res_steps=6)
    # Multi-scale sensitivity checks at ds = 0.25 BL
    df_ds25_m6 = build_feature_table(segments, step_bl=0.25, min_path_bl=1.5, min_res_steps=6)
    df_ds25_m8 = build_feature_table(segments, step_bl=0.25, min_path_bl=1.5, min_res_steps=8)

    print("Primary (ds=0.15, path>=1.0, steps>=6):\n", df_primary["tag"].value_counts().to_string())
    print("Sensitivity (ds=0.25, path>=1.5, steps>=6):\n", df_ds25_m6["tag"].value_counts().to_string())
    print("Sensitivity (ds=0.25, path>=1.5, steps>=8):\n", df_ds25_m8["tag"].value_counts().to_string())

    crw_quant_015 = crw_pixel_quantization_control(rng, step_bl=0.15, n_tracks=100)
    crw_quant_025 = crw_pixel_quantization_control(rng, step_bl=0.25, n_tracks=100)
    print("CRW Pixel-Quantization Control (ds=0.15):", crw_quant_015)
    print("CRW Pixel-Quantization Control (ds=0.25):", crw_quant_025)

    stats_primary = run_stats_comparisons(df_primary, full_features)
    stats_ds25_m6 = run_stats_comparisons(df_ds25_m6, full_features)

    # CV & permutations (fast parallel RF on primary; 200 LR permutations across all)
    cv_full = run_cv_classification(df_primary, full_features, n_perm_lr=200, n_perm_rf=100, rng=rng)
    cv_spatial = run_cv_classification(df_primary, spatial_features, n_perm_lr=200, n_perm_rf=100, rng=rng)
    cv_ds25_m6_full = run_cv_classification(df_ds25_m6, full_features, n_perm_lr=200, n_perm_rf=0, rng=rng)
    cv_ds25_m6_spat = run_cv_classification(df_ds25_m6, spatial_features, n_perm_lr=200, n_perm_rf=0, rng=rng)
    cv_ds25_m8_full = run_cv_classification(df_ds25_m8, full_features, n_perm_lr=200, n_perm_rf=0, rng=rng)
    cv_ds25_m8_spat = run_cv_classification(df_ds25_m8, spatial_features, n_perm_lr=200, n_perm_rf=0, rng=rng)

    # CRW Null matched baseline
    sub_at = df_primary[df_primary["tag"].isin(["crab", "shrimp", "fish", "small_fish"])].copy()
    mean_pers = float(np.clip(df_primary["directional_persistence"].mean(), 0.2, 0.95))
    turn_sd = math.sqrt(max(0.02, -2.0 * math.log(mean_pers)))
    crw_rows = []
    for _, row in sub_at.iterrows():
        n_fr = int(row["n_frames"])
        L_b = 49.5
        turns = rng.normal(0.0, turn_sd, size=n_fr - 1)
        angs = np.cumsum(np.concatenate([[rng.uniform(0, 2 * math.pi)], turns]))
        steps = np.column_stack([np.cos(angs), np.sin(angs)]) * 4.0
        xy = np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])
        f = extract_track_features(xy, np.arange(len(xy)), L_b, step_bl=0.15, min_path_bl=1.0, min_res_steps=6)
        if not f.get("valid", False):
            f = {k: float(row[k]) for k in full_features}
        f["clip_id"] = row["clip_id"]
        f["tag"] = row["tag"]
        crw_rows.append(f)
    cv_crw = run_cv_classification(pd.DataFrame(crw_rows), spatial_features, n_perm_lr=0, n_perm_rf=0, rng=rng)

    # Turbidity dropout stress test at primary scale (0%, 20%, 40%)
    dropout_results = []
    for p_drop in [0.0, 0.20, 0.40]:
        df_d = (
            df_primary
            if p_drop == 0.0
            else build_feature_table(segments, step_bl=0.15, min_path_bl=1.0, min_res_steps=6, drop_prob=p_drop, rng=rng)
        )
        cv_d_full = run_cv_classification(df_d, full_features, n_perm_lr=0, n_perm_rf=0, rng=rng)
        cv_d_spat = run_cv_classification(df_d, spatial_features, n_perm_lr=0, n_perm_rf=0, rng=rng)
        merged = pd.merge(
            df_primary[["track_id"] + full_features],
            df_d[["track_id"] + full_features],
            on="track_id",
            suffixes=("_0", "_d"),
        )
        spearman_rhos = {}
        for col in ["mean_abs_turn_deg", "straightness_index", "turn_autocorr_lag1", "pause_fraction"]:
            if len(merged) >= 10:
                rho, _ = spearmanr(merged[f"{col}_0"], merged[f"{col}_d"])
                spearman_rhos[col] = float(rho)
        dropout_results.append({
            "drop_prob": p_drop,
            "n_active_total": int(len(df_d)),
            "n_arthropoda": cv_d_full["n_arthropoda"],
            "n_crab": cv_d_full["n_crab"],
            "n_teleost": cv_d_full["n_teleost"],
            "full_rf_auc": cv_d_full["random_forest"]["roc_auc"],
            "full_lr_auc": cv_d_full["logistic_regression"]["roc_auc"],
            "spatial_rf_auc": cv_d_spat["random_forest"]["roc_auc"],
            "spatial_lr_auc": cv_d_spat["logistic_regression"]["roc_auc"],
            "spearman_retention": spearman_rhos,
        })

    class_summary = (
        df_primary.groupby("tag")
        .agg(
            n_tracks=("track_id", "count"),
            n_clips=("clip_id", "nunique"),
            n_frames_median=("n_frames", "median"),
            L_body_px_median=("L_body_px", "median"),
            path_bl_median=("total_path_bl", "median"),
            mean_abs_turn_median=("mean_abs_turn_deg", "median"),
            frac_sharp60_median=("frac_sharp_60", "median"),
            straightness_median=("straightness_index", "median"),
            turn_autocorr_median=("turn_autocorr_lag1", "median"),
            pause_fraction_median=("pause_fraction", "median"),
            post_pause_turn_median=("post_pause_turn_deg", "median"),
            moving_turn_median=("moving_turn_deg", "median"),
        )
        .reset_index()
    )

    df_primary.to_csv(DERIVED_DIR / "layer2_brackish_track_features.csv", index=False)
    df_ds25_m6.to_csv(DERIVED_DIR / "layer2_brackish_track_features_ds25_m6.csv", index=False)

    summary_json = {
        "seed": SEED,
        "total_segments_gap_le_2": len(segments),
        "primary_filter": {"step_bl": 0.15, "min_path_bl": 1.0, "min_res_steps": 6},
        "class_summary_ds015": class_summary.to_dict(orient="records"),
        "crw_pixel_quantization_control": {"ds_015": crw_quant_015, "ds_025": crw_quant_025},
        "stats_ds015": stats_primary,
        "stats_ds025_m6": stats_ds25_m6,
        "cv_ds015_full": compact_cv(cv_full),
        "cv_ds015_pure_spatial": compact_cv(cv_spatial),
        "cv_ds025_m6_full": compact_cv(cv_ds25_m6_full),
        "cv_ds025_m6_pure_spatial": compact_cv(cv_ds25_m6_spat),
        "cv_ds025_m8_full": compact_cv(cv_ds25_m8_full),
        "cv_ds025_m8_pure_spatial": compact_cv(cv_ds25_m8_spat),
        "cv_crw_null": compact_cv(cv_crw),
        "turbidity_dropout": dropout_results,
    }
    with (DERIVED_DIR / "layer2_brackish_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    make_figure(df_primary, cv_full, cv_spatial, cv_crw, dropout_results)

    print("\n=== CLASS SUMMARY (ds=0.15 BL) ===")
    print(class_summary.to_string(index=False))
    print("\n=== CV IDENTIFIABILITY ===")
    for lbl, c in [
        ("ds015_full", cv_full),
        ("ds015_pure_spatial", cv_spatial),
        ("ds025_m6_full", cv_ds25_m6_full),
        ("ds025_m6_spatial", cv_ds25_m6_spat),
        ("ds025_m8_full", cv_ds25_m8_full),
        ("ds025_m8_spatial", cv_ds25_m8_spat),
        ("crw_null", cv_crw),
    ]:
        cc = compact_cv(c)
        print(f"  {lbl:18s}: n={cc['n_tracks']} (arthro={cc['n_arthropoda']}, crab={cc['n_crab']}, tel={cc['n_teleost']}) | "
              f"LR AUC={cc['logistic_regression']['roc_auc']:.3f} (p={cc['logistic_regression']['perm_p']:.4f}) | "
              f"RF AUC={cc['random_forest']['roc_auc']:.3f} (p={cc['random_forest']['perm_p']})")
    print("\n=== TURBIDITY DROPOUT ===")
    for d in dropout_results:
        print(d)


if __name__ == "__main__":
    main()
