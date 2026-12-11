#!/usr/bin/env python3
"""
Render the main publication figures (Fig1-Fig5) in the house style used for the
GigaScience submission (pure white canvas, restrained palette, lowercase bold
panel letters, no suptitles, real imagery plus charts), exporting .png (300 DPI),
editable .svg and vector .pdf into manuscript/figures/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pub_style as ps
import layer1_static_null_models as l1
import layer2_brackish_trajectories as l2
import phase2c_burrow_stress_plasticity as p2c

BASE_DIR = Path(__file__).resolve().parents[1]
DERIVED_DIR = BASE_DIR / "data" / "derived"
FIG_DIR = BASE_DIR / "manuscript" / "figures"
SEED = 20261202


def draw_raincloud(
    ax: plt.Axes,
    groups_vals: List[np.ndarray],
    positions: np.ndarray,
    colors: List[str],
    width: float = 0.34,
    rng_seed: int = SEED,
    side: str = "right",
    dot_size: float = 13.0,
) -> None:
    """Draw half-violin density + jittered raw points + median/IQR whisker."""
    rng = np.random.default_rng(rng_seed)
    sign = 1.0 if side == "right" else -1.0
    for pos, vals, col in zip(positions, groups_vals, colors):
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) < 3:
            continue
        lo, hi = float(np.min(v)), float(np.max(v))
        if hi - lo > 1e-6:
            kde = gaussian_kde(v)
            grid = np.linspace(lo, hi, 120)
            dens = kde(grid)
            dens = dens / max(1e-9, float(np.max(dens))) * width
            x_poly = pos + sign * dens
            poly_pts = np.vstack([
                np.column_stack([np.full_like(grid, pos), grid]),
                np.column_stack([x_poly[::-1], grid[::-1]]),
            ])
            ax.add_patch(Polygon(poly_pts, facecolor=col, edgecolor=col, alpha=0.28, linewidth=0.9, zorder=2))

        jit = rng.uniform(-0.11, -0.02, size=len(v)) if side == "right" else rng.uniform(0.02, 0.11, size=len(v))
        ax.scatter(pos + jit, v, color=col, s=dot_size, alpha=0.55, edgecolors="none", zorder=3)

        q25, med, q75 = np.percentile(v, [25, 50, 75])
        ax.plot([pos, pos], [q25, q75], color=ps.INK, linewidth=2.4, zorder=5)
        ax.scatter([pos], [med], facecolor="#FFFFFF", edgecolor=ps.INK, s=34, linewidth=1.3, zorder=6)


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 1: Benchmark I — Turbid Estuarine Tracking
# ──────────────────────────────────────────────────────────────────────────────
def render_fig1_brackish(cache, meta, l2_sum: Dict, df_brack: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(11.2, 8.2), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.33, wspace=0.25)

    # a: Authentic Brackish turbid frame + tracked paths + zoom inset showing BL quantization fix
    ax_a = fig.add_subplot(gs[0, 0])
    br_rgb = cache["brackish_rgb"]
    crab_xy = cache["brackish_crab_raw_xy"]
    crab_res = cache["brackish_crab_res_xy"]
    fish_xy = cache["brackish_fish_raw_xy"]
    ax_a.imshow(br_rgb, aspect="auto")
    ax_a.set_xlim(140, 1750)
    ax_a.set_ylim(1040, 75)
    ax_a.plot(crab_xy[:, 0], crab_xy[:, 1], color="#FF7A45", linewidth=2.2, label="Crab path (pause 0.83)", zorder=4)
    ax_a.scatter([crab_xy[-1, 0]], [crab_xy[-1, 1]], color="#FF7A45", s=34, edgecolors="white", linewidths=0.8, zorder=5)
    ax_a.plot(fish_xy[:, 0], fish_xy[:, 1], color="#67E8F9", linewidth=2.2, label="Fish path (pause 0.12)", zorder=4)
    ax_a.scatter([fish_xy[-1, 0]], [fish_xy[-1, 1]], color="#67E8F9", s=34, edgecolors="white", linewidths=0.8, zorder=5)
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ps.clean_axes(ax_a, grid_axis="none", box=True)
    ps.panel_label(ax_a, "a", "Turbid estuarine tracking & pixel-alias zoom", x=-0.02, y=1.04)

    # Clean inset showing raw discrete pixel steps vs smooth 0.15 BL resampled polyline on crab segment
    ax_ins = ax_a.inset_axes([0.52, 0.50, 0.45, 0.45], facecolor="#FFFFFF")
    cx0, cy0 = np.min(crab_xy[:, 0]) - 6, np.min(crab_xy[:, 1]) - 6
    cx1, cy1 = np.max(crab_xy[:, 0]) + 6, np.max(crab_xy[:, 1]) + 6
    ax_ins.plot(crab_xy[:, 0], crab_xy[:, 1], "-o", color=ps.SLATE, linewidth=0.9, markersize=2.0, alpha=0.55, label="Raw px (56.7% 0/45/90\u00b0)")
    ax_ins.plot(crab_res[:, 0], crab_res[:, 1], "-s", color=ps.TERRACOTTA, linewidth=1.8, markersize=3.2, label="0.15 BL (1.25% alias)")
    ax_ins.set_xlim(cx0, cx1); ax_ins.set_ylim(cy1, cy0)
    ax_ins.set_xticks([]); ax_ins.set_yticks([])
    for s in ax_ins.spines.values():
        s.set_color(ps.INK); s.set_linewidth(0.9)
    ax_ins.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.85, fontsize=7.2, borderpad=0.25)

    # Path annotations directly over dark regions
    ax_a.annotate("Crab", xy=(crab_xy[-1, 0], crab_xy[-1, 1]), xytext=(crab_xy[-1, 0] - 190, crab_xy[-1, 1] + 95),
                  fontsize=8.6, fontweight="bold", color="#FF9666", zorder=8,
                  arrowprops=dict(arrowstyle="-", color="#FF9666", lw=1.2))
    ax_a.annotate("Fish", xy=(fish_xy[len(fish_xy)//2, 0], fish_xy[len(fish_xy)//2, 1]),
                  xytext=(fish_xy[len(fish_xy)//2, 0] + 50, fish_xy[len(fish_xy)//2, 1] + 130),
                  fontsize=8.6, fontweight="bold", color="#67E8F9", zorder=8,
                  arrowprops=dict(arrowstyle="-", color="#67E8F9", lw=1.2))
    ax_a.text(
        0.03, 0.05,
        f"AAU Brackish ({meta['brackish_clip'][:10]})  \u00b7  CRW alias 56.65% \u2192 1.25%",
        transform=ax_a.transAxes, fontsize=7.9, color="#FFFFFF",
        va="bottom", bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor="none", alpha=0.80),
    )

    # b: Split sub-panel Rainclouds: Spatial Convergence (Mean |Turn|) vs Decisive Pause Fraction
    gs_b = gs[0, 1].subgridspec(1, 2, wspace=0.34)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    order = [c for c in ["crab", "shrimp", "small_fish", "fish", "jellyfish"] if c in df_brack["tag"].values]
    short_lbl = {"crab": "Crab\n(34)", "shrimp": "Shr.\n(8)", "small_fish": "Sm.F\n(125)", "fish": "Fish\n(30)", "jellyfish": "Jel.\n(12)"}
    col_map = {"crab": ps.TERRACOTTA, "shrimp": ps.OCHRE, "small_fish": ps.TEAL, "fish": ps.STEEL_BLUE, "jellyfish": ps.SAGE}
    cols_b = [col_map[c] for c in order]
    pos_b = np.arange(len(order))

    turn_vals = [df_brack.loc[df_brack["tag"] == c, "mean_abs_turn_deg"].values for c in order]
    draw_raincloud(ax_b1, turn_vals, pos_b, cols_b, width=0.34, rng_seed=SEED + 1, dot_size=9.5)
    ax_b1.set_xticks(pos_b)
    ax_b1.set_xticklabels([short_lbl[c] for c in order], fontsize=7.2)
    ax_b1.set_ylabel("Mean |turn| at 0.15 BL (\u00b0)")
    ax_b1.set_ylim(0, 86)
    ax_b1.text(0.5, 0.96, "Spatial shape converges\n" + r"Crab vs Tel: $q=0.979$ (NS)",
               transform=ax_b1.transAxes, ha="center", va="top", fontsize=7.4, color=ps.MUTED)
    ps.clean_axes(ax_b1, grid_axis="y")
    ps.panel_label(ax_b1, "b", "Shape overlap vs. pause rhythm separation", x=-0.24, y=1.04)

    pause_vals = [df_brack.loc[df_brack["tag"] == c, "pause_fraction"].values for c in order]
    draw_raincloud(ax_b2, pause_vals, pos_b, cols_b, width=0.34, rng_seed=SEED + 2, dot_size=9.5)
    ax_b2.set_xticks(pos_b)
    ax_b2.set_xticklabels([short_lbl[c] for c in order], fontsize=7.2)
    ax_b2.set_ylabel("Pause fraction")
    ax_b2.set_ylim(-0.05, 1.24)
    ax_b2.text(0.5, 0.96, "Pause rescues taxa\n" + r"$\delta=+0.630,\ q=1.2\times10^{-7}$",
               transform=ax_b2.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color=ps.TERRACOTTA)
    ps.clean_axes(ax_b2, grid_axis="y")

    # c: Clip-Grouped 5-Fold ROC Curves (recomputing OOF FPR/TPR deterministically from df_brack)
    ax_c = fig.add_subplot(gs[1, 0])
    sp_feats = [
        "mean_abs_turn_deg", "median_abs_turn_deg", "turn_iqr_deg", "turn_kurtosis",
        "frac_sharp_60", "frac_sharp_90", "directional_persistence", "straightness_index",
        "local_straightness_w5", "mean_straight_run_bl", "turn_autocorr_lag1", "abs_turn_autocorr_lag1",
    ]
    full_feats = sp_feats + ["pause_fraction"]
    cv_full = l2.run_cv_classification(df_brack, full_feats, n_perm_lr=0, n_perm_rf=0)
    cv_sp = l2.run_cv_classification(df_brack, sp_feats, n_perm_lr=0, n_perm_rf=0)
    crw_summary_auc = l2_sum["cv_crw_null"]["logistic_regression"]["roc_auc"]

    # Fill gain between Spatial RF and Full RF onto shared FPR grid
    g_fpr = np.linspace(0.0, 1.0, 200)
    t_full = np.interp(g_fpr, cv_full["random_forest"]["fpr"], cv_full["random_forest"]["tpr"])
    t_sp = np.interp(g_fpr, cv_sp["random_forest"]["fpr"], cv_sp["random_forest"]["tpr"])
    ax_c.fill_between(g_fpr, t_sp, t_full, color=ps.TEAL, alpha=0.10, zorder=1)

    ax_c.plot([0, 1], [0, 1], color=ps.SLATE, linestyle=":", linewidth=1.2,
              label=f"Chance / CRW baseline (AUC {crw_summary_auc:.3f})", zorder=2)
    for lbl, rdict, col, ls, lw in [
        ("Full Geometry RF (+pause)", cv_full["random_forest"], ps.TEAL, "-", 2.3),
        ("Full Geometry LR (+pause)", cv_full["logistic_regression"], ps.OCHRE, "--", 1.7),
        ("Pure Spatial RF (no pause)", cv_sp["random_forest"], ps.STEEL_BLUE, "-", 2.0),
        ("Pure Spatial LR (no pause)", cv_sp["logistic_regression"], ps.STEEL_BLUE, ":", 1.6),
    ]:
        ax_c.plot(rdict["fpr"], rdict["tpr"], color=col, linestyle=ls, linewidth=lw,
                  label=f"{lbl} (AUC {rdict['roc_auc']:.3f})", zorder=4)
    ax_c.annotate("+0.164 AUC\n(p = 0.0099)", xy=(0.24, 0.72), xytext=(0.03, 0.86),
                  fontsize=8.1, fontweight="bold", color=ps.TEAL,
                  arrowprops=dict(arrowstyle="->", color=ps.TEAL, lw=1.2))
    ax_c.set_xlabel("False positive rate")
    ax_c.set_ylabel("True positive rate")
    ax_c.set_xlim(-0.02, 1.02); ax_c.set_ylim(-0.02, 1.02)
    ax_c.legend(loc="lower right", frameon=False, fontsize=7.9)
    ps.clean_axes(ax_c, grid_axis="both")
    ps.panel_label(ax_c, "c", "Clip-grouped 5-fold ROC (Arthropoda vs. Teleostei)", x=-0.10, y=1.05)

    # d: Turbidity Frame-Dropout Stability (direct right-end labels without redundant bottom legend overlap)
    ax_d = fig.add_subplot(gs[1, 1])
    dr_list = l2_sum["turbidity_dropout"]
    drops = [d["drop_prob"] * 100.0 for d in dr_list]
    series_d = [
        ("Straightness \u03c1", [d["spearman_retention"]["straightness_index"] for d in dr_list], ps.TEAL, "-", "o", 2.1),
        ("Pause \u03c1", [d["spearman_retention"]["pause_fraction"] for d in dr_list], ps.SAGE, "--", "s", 1.9),
        ("Mean |turn| \u03c1", [d["spearman_retention"]["mean_abs_turn_deg"] for d in dr_list], ps.OCHRE, "-.", "^", 1.8),
        ("Full RF AUC", [d["full_rf_auc"] for d in dr_list], ps.STEEL_BLUE, "-", "D", 2.3),
        ("Spatial RF AUC", [d["spatial_rf_auc"] for d in dr_list], ps.SLATE, ":", "v", 1.8),
        ("Lag-1 turn \u03c1", [d["spearman_retention"]["turn_autocorr_lag1"] for d in dr_list], ps.TERRACOTTA, "--", "X", 2.0),
    ]
    for lbl, yv, col, ls, mk, lw in series_d:
        ax_d.plot(drops, yv, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=5.5, zorder=4)
        offset_y = 0.0
        if "Pause" in lbl:
            offset_y = -0.014
        elif "Straightness" in lbl:
            offset_y = +0.013
        ax_d.text(41.4, yv[-1] + offset_y, f"{lbl} = {yv[-1]:.3f}", fontsize=7.7, color=col, va="center",
                  fontweight="bold" if col in (ps.STEEL_BLUE, ps.TERRACOTTA, ps.TEAL) else "normal")

    ax_d.axhline(0.50, color=ps.RULE, linestyle=":", linewidth=1.0)
    ax_d.set_xticks(drops)
    ax_d.set_xticklabels([f"{int(x)}%" for x in drops])
    ax_d.set_xlim(-2.5, 67.0)
    ax_d.set_ylim(0.55, 1.06)
    ax_d.set_xlabel("Simulated turbidity detection dropout (%)")
    ax_d.set_ylabel("ROC-AUC / Spearman \u03c1 vs. 0% dropout")
    ps.clean_axes(ax_d, grid_axis="y")
    ps.panel_label(ax_d, "d", "Stability under synthetic 20\u201340% frame dropout", x=-0.10, y=1.05)

    ps.save_pub_figure(fig, FIG_DIR / "Fig2_benchmark1_brackish_trajectories")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 2: Benchmark II — Underwater 50 mm Calibration & Zero-Shot Transfer
# ──────────────────────────────────────────────────────────────────────────────
def compute_nanquan_probs(df_brack: pd.DataFrame, df_nq: pd.DataFrame) -> Dict[str, np.ndarray]:
    spatial_feats = [
        "mean_abs_turn_deg", "median_abs_turn_deg", "turn_iqr_deg", "turn_kurtosis",
        "frac_sharp_60", "frac_sharp_90", "directional_persistence", "straightness_index",
        "local_straightness_w5", "mean_straight_run_bl", "turn_autocorr_lag1", "abs_turn_autocorr_lag1",
    ]
    full_feats = spatial_feats + ["pause_fraction"]
    sub = df_brack[df_brack["tag"].isin(["crab", "shrimp", "fish", "small_fish"])].copy()
    sub["y"] = sub["tag"].isin(["crab", "shrimp"]).astype(int)
    y_tr = sub["y"].values

    models = {
        "full_rf": (full_feats, RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1)),
        "full_lr": (full_feats, Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))])),
        "spatial_rf": (spatial_feats, RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1)),
        "spatial_lr": (spatial_feats, Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))])),
    }
    probs = {}
    for k, (feats, clf) in models.items():
        clf.fit(sub[feats].values, y_tr)
        probs[k] = 1.0 - clf.predict_proba(df_nq[feats].values)[:, 1]
    return probs


def render_fig2_nanquan(cache, meta, p2b_sum: Dict, df_brack: pd.DataFrame, df_nq: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(11.4, 8.3), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.48)

    # a: OSD-cropped real Nanquan 50 mm underwater calibration frame + rectified tracks + scalebar
    ax_a = fig.add_subplot(gs[0, 0])
    nq_rgb = cache["nanquan_rgb"]
    corners = cache["nanquan_corners_px"]
    paths = cache["nanquan_paths_px"]
    h_nq, w_nq = nq_rgb.shape[:2]
    ax_a.imshow(nq_rgb, aspect="auto")
    ax_a.set_xlim(12, w_nq - 55)
    ax_a.set_ylim(h_nq - 12, 14)
    ax_a.scatter(corners[:, 0], corners[:, 1], color="#EF4444", s=26, marker="+", linewidths=1.3, zorder=4)
    path_cols = ["#38BDF8", "#F59E0B", "#34D399", "#FB7185"]
    for i, pts in enumerate(list(paths)[:25]):
        col = path_cols[i % len(path_cols)]
        ax_a.plot(pts[:, 0], pts[:, 1], color=col, linewidth=1.7, alpha=0.92, zorder=5)
        ax_a.scatter([pts[-1, 0]], [pts[-1, 1]], color=col, s=20, edgecolors="white", linewidths=0.5, zorder=6)
    px50 = float(meta["nanquan_px_per_50mm"])
    ax_a.plot([65, 65 + px50], [h_nq - 75, h_nq - 75], color="#FFFFFF", linewidth=3.0, zorder=10)
    ax_a.text(65 + px50 * 0.5, h_nq - 100, "50 mm", color="#FFFFFF", fontsize=8.4, fontweight="bold", ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="#0F172A", edgecolor="none", alpha=0.80), zorder=11)
    ax_a.text(
        0.03, 0.94,
        f"Planar RMSE: {meta['nanquan_rmse_px_raw']:.1f} \u2192 {meta['nanquan_rmse_px']:.2f} px ({meta['nanquan_rmse_mm']:.2f} mm)",
        transform=ax_a.transAxes, fontsize=8.0, fontweight="bold", color="#FFFFFF",
        va="top", bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor="none", alpha=0.82),
    )
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ps.clean_axes(ax_a, grid_axis="none", box=True)
    ps.panel_label(ax_a, "a", "50 mm underwater calibration & fry tracks", x=-0.02, y=1.04)

    # b: Horizontal Optical Distortion Cliff Lollipop (mm vs px across all 5 audited features)
    ax_b = fig.add_subplot(gs[0, 1])
    audit = p2b_sum["perspective_audit_mm_vs_px"]
    au_map = {a["feature"]: a for a in audit}
    feats_b = [
        ("turn_autocorr_lag1", "Lag-1 turn"),
        ("mean_abs_turn_deg", "Mean |turn|"),
        ("directional_persistence", "Dir. persist."),
        ("pause_fraction", "Pause frac."),
        ("straightness_index", "Straightness"),
    ]
    y_b = np.arange(len(feats_b))
    rhos = [au_map[f]["spearman_rho"] for f, _ in feats_b]
    shifts = [au_map[f]["median_abs_pct_shift"] for f, _ in feats_b]
    cols_b = [ps.TERRACOTTA if r < 0.85 else ps.STEEL_BLUE for r in rhos]

    ax_b.hlines(y_b, 0.60, rhos, color=cols_b, linewidth=2.6, zorder=3)
    ax_b.scatter(rhos, y_b, color=cols_b, s=62, zorder=4)
    for yp, r, sh, c in zip(y_b, rhos, shifts, cols_b):
        txt = f"\u03c1 = {r:.3f}  (|d| = {sh:.2f}%)" if yp == 0 else f"\u03c1 = {r:.3f}  ({sh:.2f}%)"
        ax_b.text(r + 0.015, yp, txt, va="center", ha="left", fontsize=8.1,
                  fontweight="bold" if yp == 0 else "normal", color=c)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl in feats_b], fontsize=8.5)
    ax_b.set_xlim(0.60, 1.20)
    ax_b.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b.set_xlabel("Spearman correlation (rectified mm vs. unrectified px)")
    ps.clean_axes(ax_b, grid_axis="x")
    ps.panel_label(ax_b, "b", "Radial-distortion sensitivity (n = 406)", x=-0.26, y=1.04)

    # c: Horizontal Dot+IQR Cross-Ecosystem Alignment (Nanquan fry vs Brackish classes)
    ax_c = fig.add_subplot(gs[1, 0])
    feats_c = [
        ("turn_autocorr_lag1", "Lag-1 turn"),
        ("pause_fraction", "Pause frac."),
        ("straightness_index", "Straightness"),
    ]
    grp_specs = [
        ("Nanquan fry (n=406)", df_nq, ps.TERRACOTTA, "D", +0.24),
        ("Brackish small_fish (n=125)", df_brack[df_brack["tag"] == "small_fish"], ps.TEAL, "o", +0.08),
        ("Brackish fish (n=30)", df_brack[df_brack["tag"] == "fish"], ps.STEEL_BLUE, "s", -0.08),
        ("Brackish crab (n=34)", df_brack[df_brack["tag"] == "crab"], ps.SLATE, "^", -0.24),
    ]
    yc = np.arange(len(feats_c))
    ax_c.axvline(0.0, color=ps.RULE, linestyle=":", linewidth=1.0, zorder=1)
    for gname, gdf, col, mk, off in grp_specs:
        meds = [float(np.median(gdf[f].dropna())) for f, _ in feats_c]
        q25 = [float(np.percentile(gdf[f].dropna(), 25)) for f, _ in feats_c]
        q75 = [float(np.percentile(gdf[f].dropna(), 75)) for f, _ in feats_c]
        ypos = yc + off
        ax_c.hlines(ypos, q25, q75, color=col, linewidth=2.0, alpha=0.85, zorder=3)
        ax_c.scatter(meds, ypos, color=col, marker=mk, s=46, edgecolors="#FFFFFF", linewidths=0.5, label=gname, zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for _, lbl in feats_c], fontsize=8.6)
    ax_c.set_xlim(-0.56, 1.05)
    ax_c.set_ylim(-0.48, 3.00)
    ax_c.set_xlabel("Median & IQR across tracks (ds = 0.15 BL)")
    ax_c.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2, bbox_to_anchor=(-0.02, 1.02), columnspacing=0.9, handletextpad=0.35)
    ps.clean_axes(ax_c, grid_axis="x")
    ps.panel_label(ax_c, "c", "Developmental convergence: Nanquan fry vs. small_fish", x=-0.22, y=1.05)

    # d: Raincloud Zero-Shot Brackish -> Nanquan Teleost Transfer (406 tracks)
    ax_d = fig.add_subplot(gs[1, 1])
    nq_probs = compute_nanquan_probs(df_brack, df_nq)
    m_order = [
        ("full_rf", "Full RF", ps.TEAL),
        ("full_lr", "Full LR", ps.OCHRE),
        ("spatial_rf", "Spatial RF", ps.STEEL_BLUE),
        ("spatial_lr", "Spatial LR", ps.SLATE),
    ]
    z_res = p2b_sum["zero_shot_brackish_to_nanquan_ds015"]
    vals_d = [nq_probs[k] for k, _, _ in m_order]
    cols_d = [c for _, _, c in m_order]
    pos_d = np.arange(len(m_order))
    ax_d.axhspan(0.50, 1.05, facecolor=ps.TEAL, alpha=0.05, zorder=0)
    ax_d.axhline(0.50, color=ps.TERRACOTTA, linestyle="--", linewidth=1.2, label="Teleost decision cutoff (0.50)", zorder=2)
    draw_raincloud(ax_d, vals_d, pos_d, cols_d, width=0.34, rng_seed=SEED + 20, dot_size=8.0)

    x_lbls = []
    for k, lbl, _ in m_order:
        rec = z_res[k]["recall_at_0_5"] * 100.0
        med = z_res[k]["p_teleost_median"]
        x_lbls.append(f"{lbl}\nRec {rec:.1f}%\n(med {med:.2f})")
    ax_d.set_xticks(pos_d)
    ax_d.set_xticklabels(x_lbls, fontsize=8.1)
    ax_d.set_ylim(-0.04, 1.06)
    ax_d.set_ylabel("Zero-shot predicted P(Teleost)")
    ax_d.legend(loc="lower left", frameon=False, fontsize=7.9)
    ps.clean_axes(ax_d, grid_axis="y")
    ps.panel_label(ax_d, "d", "Zero-shot estuarine \u2192 hatchery fry transfer (n = 406)", x=-0.11, y=1.05)

    ps.save_pub_figure(fig, FIG_DIR / "Fig3_benchmark2_calibrated_tank_transfer")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 3: Benchmark III — Benthic Climate Stress & Crayfish Decoupling
# ──────────────────────────────────────────────────────────────────────────────
def render_fig3_benthic(p2c_sum: Dict, panel: pd.DataFrame) -> None:
    # Recompute lightweight day trajectories & crayfish scatter points cleanly from derived/raw tables (~0.3s)
    poly_df, _ = p2c.load_olmo_datasets()
    _, cray_df = p2c.analyze_crayfish()
    clf_all = p2c_sum["taxonomic_identifiability_all_amphipod"]
    clf_adult = p2c_sum["taxonomic_identifiability_adult_only_sens"]

    fig = plt.figure(figsize=(11.4, 8.6), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.38)

    exp_cols = {"Combined": ps.TERRACOTTA, "Hypoxia": ps.STEEL_BLUE, "MHW": ps.OCHRE}

    # a: Day 0..11 Longitudinal Horizontalization
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axvspan(2.5, 8.5, color=ps.OCHRE, alpha=0.14, label="Stress window (d 3\u20138)", zorder=0)
    pch = poly_df[poly_df["taxon_group"] == "Polychaeta"].copy()
    pch["is_h"] = (pch["orientation"] == "horizontal").astype(float)
    day_c = pch.groupby(["experiment", "day", "container"])["is_h"].mean().reset_index()
    for exp_name, col in exp_cols.items():
        s = day_c[day_c["experiment"] == exp_name]
        st = s.groupby("day")["is_h"].agg(["median", lambda v: np.percentile(v, 25), lambda v: np.percentile(v, 75)])
        st.columns = ["med", "q25", "q75"]
        days = st.index.values
        ax_a.plot(days, st["med"] * 100.0, "-o", color=col, linewidth=1.9, markersize=4.2, label=f"{exp_name} (n=10)", zorder=4)
        ax_a.fill_between(days, st["q25"] * 100.0, st["q75"] * 100.0, color=col, alpha=0.14, zorder=2)
    ax_a.set_xticks(range(0, 12))
    ax_a.set_ylim(-2, 49)
    ax_a.set_xlabel("Experimental day")
    ax_a.set_ylabel("Polychaete horizontal burrows (%)")
    ax_a.legend(loc="lower right", frameon=False, fontsize=7.8, ncol=2, columnspacing=0.9)
    ps.clean_axes(ax_a, grid_axis="y")
    ps.panel_label(ax_a, "a", "Longitudinal burrow orientation re-architecture", x=-0.11, y=1.05)

    # b: Split sub-panel: 30-Container Matched Mixed-Layer Slopegraph + Sediment-Profile Morph Diagram
    gs_b = gs[0, 1].subgridspec(1, 2, width_ratios=[1.25, 0.95], wspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    phases = ["Baseline", "Stress", "Recovery"]
    px = np.array([0, 1, 2])
    piv_all = panel.pivot(index="container_uid", columns="phase", values="mixed_layer_mm")[phases].dropna()
    for _, row in piv_all.iterrows():
        exp_n = str(row.name).split("_")[0]
        ax_b1.plot(px, row.values, "-o", color=exp_cols.get(exp_n, ps.SLATE), linewidth=0.9, markersize=2.8, alpha=0.45, zorder=2)
    meds_b = [float(piv_all[p].median()) for p in phases]
    ax_b1.plot(px, meds_b, "-D", color=ps.INK, linewidth=2.6, markersize=6.2, zorder=5, label="Pooled median")
    for xi, mv in zip(px, meds_b):
        ax_b1.text(xi, mv + 0.35, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=ps.INK, zorder=6)
    ax_b1.text(0.05, 0.93, "30/30 aquaria \u2191\n" + r"$p = 2.46\times10^{-13}$", transform=ax_b1.transAxes,
               fontsize=7.7, fontweight="bold", color=ps.TERRACOTTA, va="top")
    ax_b1.set_xticks(px)
    ax_b1.set_xticklabels(["Base\n(d 0\u20132)", "Stress\n(d 3\u20138)", "Recov\n(d 9\u201311)"], fontsize=8.0)
    ax_b1.set_ylabel("Mixed-layer depth (mm)")
    ax_b1.set_ylim(0.8, 7.2)
    ps.clean_axes(ax_b1, grid_axis="y")
    ps.panel_label(ax_b1, "b", "Matched mixed-layer doubling & morph shift", x=-0.20, y=1.05)

    # Compact scaled sediment-profile schematic beside slopegraph (y-axis cleanly on RIGHT side!)
    ax_b2.set_xlim(0, 100); ax_b2.set_ylim(56, -7)
    ax_b2.axhspan(-7, 0, facecolor="#EAF4FA", zorder=0)
    ax_b2.axhspan(0, 56, facecolor="#F5EFE6", zorder=0)
    ax_b2.add_patch(Rectangle((0, 0), 48, 2.26, facecolor=ps.TEAL, alpha=0.45, zorder=2))
    ax_b2.add_patch(Rectangle((50, 0), 50, 4.57, facecolor=ps.TERRACOTTA, alpha=0.45, zorder=2))
    ax_b2.axhline(0.0, color=ps.INK, linewidth=0.9, zorder=3)
    ax_b2.axvline(49.0, color=ps.SLATE, linestyle=":", linewidth=0.9, zorder=3)
    ax_b2.plot([12, 12, 17, 17], [1, 29, 29, 1], color=ps.TEAL, linewidth=2.1, zorder=4)
    ax_b2.add_patch(Polygon([[26, 1.5], [26, 12.5], [33, 16.0], [40, 12.5], [40, 1.5]], closed=False, fill=False, edgecolor=ps.STEEL_BLUE, linewidth=2.1, zorder=4))
    ax_b2.plot([56, 56, 76, 76], [2.5, 11.5, 11.5, 2.5], color=ps.TERRACOTTA, linewidth=2.1, zorder=4)
    ax_b2.plot([58, 74], [17.0, 17.0], color=ps.TERRACOTTA, linewidth=2.1, zorder=4)
    ax_b2.add_patch(Polygon([[81, 2.0], [81, 9.8], [86, 12.2], [91, 9.8], [91, 2.0]], closed=False, fill=False, edgecolor=ps.STEEL_BLUE, linewidth=1.9, zorder=4))
    ax_b2.text(24, -3.5, "Baseline", fontsize=7.6, fontweight="bold", color=ps.TEAL, ha="center", va="center")
    ax_b2.text(74, -3.5, "MHW/Rec", fontsize=7.6, fontweight="bold", color=ps.TERRACOTTA, ha="center", va="center")
    ax_b2.text(24, 34, "H/W\n1.37", fontsize=7.2, color=ps.INK, ha="center")
    ax_b2.text(74, 24, "H/W\n\u21921.00", fontsize=7.2, fontweight="bold", color=ps.TERRACOTTA, ha="center")
    ax_b2.text(50, 48, "Eunicida ~50 mm", fontsize=7.0, color=ps.MUTED, ha="center")
    ax_b2.yaxis.tick_right()
    ax_b2.yaxis.set_label_position("right")
    ax_b2.set_yticks([0, 20, 40]); ax_b2.set_xticks([])
    ax_b2.set_ylabel("Depth (mm)", fontsize=8.0, labelpad=3)
    ps.clean_axes(ax_b2, grid_axis="none", box=True)

    # c: Horizontal Paired Dumbbell Rescue Plot (Shape-Only -> Full Metric)
    ax_c = fig.add_subplot(gs[1, 0])
    rows_c = [
        ("MHW LOEO (Adult)", clf_adult["scale_free_shape_only"]["cross_stressor_loeo"]["test_MHW"]["random_forest"]["roc_auc"],
         clf_adult["full_polygon_geometry"]["cross_stressor_loeo"]["test_MHW"]["random_forest"]["roc_auc"]),
        ("MHW LOEO (All)", clf_all["scale_free_shape_only"]["cross_stressor_loeo"]["test_MHW"]["random_forest"]["roc_auc"],
         clf_all["full_polygon_geometry"]["cross_stressor_loeo"]["test_MHW"]["random_forest"]["roc_auc"]),
        ("Hypoxia LOEO (Adult)", clf_adult["scale_free_shape_only"]["cross_stressor_loeo"]["test_Hypoxia"]["random_forest"]["roc_auc"],
         clf_adult["full_polygon_geometry"]["cross_stressor_loeo"]["test_Hypoxia"]["random_forest"]["roc_auc"]),
        ("Combined LOEO (Adult)", clf_adult["scale_free_shape_only"]["cross_stressor_loeo"]["test_Combined"]["random_forest"]["roc_auc"],
         clf_adult["full_polygon_geometry"]["cross_stressor_loeo"]["test_Combined"]["random_forest"]["roc_auc"]),
        ("Base \u2192 Recov (Adult)", clf_adult["scale_free_shape_only"]["phase_shift_transfer"]["baseline_to_recovery"]["random_forest"]["roc_auc"],
         clf_adult["full_polygon_geometry"]["phase_shift_transfer"]["baseline_to_recovery"]["random_forest"]["roc_auc"]),
        ("5-Fold CV (Adult)", clf_adult["scale_free_shape_only"]["container_grouped_5fold_cv"]["random_forest"]["roc_auc"],
         clf_adult["full_polygon_geometry"]["container_grouped_5fold_cv"]["random_forest"]["roc_auc"]),
    ]
    yc = np.arange(len(rows_c))
    ax_c.axvline(0.50, color=ps.RULE, linestyle=":", linewidth=1.0, zorder=1)
    for yp, (lbl, s_auc, f_auc) in enumerate(rows_c):
        ax_c.plot([s_auc, f_auc], [yp, yp], color=ps.STEEL_BLUE, linewidth=2.4, zorder=3)
        ax_c.scatter([s_auc], [yp], facecolor="#FFFFFF", edgecolor=ps.TERRACOTTA, s=58, linewidth=2.0, zorder=4,
                     label="Scale-free shape only (H/W, compact.)" if yp == 0 else "")
        ax_c.scatter([f_auc], [yp], facecolor=ps.STEEL_BLUE, edgecolor=ps.STEEL_BLUE, s=58, zorder=5,
                     label="Full metric geometry (+mm, mm\u00b2)" if yp == 0 else "")
        ax_c.text(s_auc - 0.015, yp, f"{s_auc:.3f}", ha="right", va="center", fontsize=7.8,
                  fontweight="bold" if yp == 0 else "normal", color=ps.TERRACOTTA)
        ax_c.text(f_auc + 0.015, yp, f"{f_auc:.3f}", ha="left", va="center", fontsize=7.8,
                  fontweight="bold" if yp == 0 else "normal", color=ps.STEEL_BLUE)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in rows_c], fontsize=8.3)
    ax_c.set_xlim(0.47, 1.09)
    ax_c.set_ylim(-0.6, 6.25)
    ax_c.set_xlabel("Random Forest ROC-AUC (Amphipoda vs. Polychaeta)")
    ax_c.legend(loc="upper left", frameon=False, fontsize=7.6, bbox_to_anchor=(-0.02, 1.02), ncol=1)
    ps.clean_axes(ax_c, grid_axis="x")
    ps.panel_label(ax_c, "c", "Heatwave shape collapse vs. metric rescue", x=-0.28, y=1.05)

    # d: Crayfish Water-Table Surface Trade-off
    ax_d = fig.add_subplot(gs[1, 1])
    for sp_name, col, mk in [
        ("Procambarus holifieldi", ps.TERRACOTTA, "o"),
        ("Lacunicambarus erythrodactylus", ps.TEAL, "^"),
    ]:
        s = cray_df[cray_df["species"] == sp_name].dropna(subset=["chimney_share_of_active"])
        ax_d.scatter(
            s["water_depth_all_med"], s["chimney_share_of_active"] * 100.0,
            color=col, marker=mk, s=52, alpha=0.82, edgecolors="#FFFFFF", linewidths=0.6,
            label=f"{sp_name} (n={len(s)})", zorder=4,
        )
    ax_d.text(
        0.18, 0.24,
        "Groundwater \u03b4=+1.000 (p=6.5e\u221213)\nChimney share \u03b4=+0.799 (p=5.1e\u22129)\nPaired L. erythr. emergence:\n59.5 vs 45.3 cm; 20.9 vs 16.3\u00b0C",
        transform=ax_d.transAxes, ha="left", va="bottom", fontsize=7.5, color=ps.INK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=ps.TINT, edgecolor=ps.RULE, linewidth=0.7),
    )
    ax_d.set_xlabel("Burrow median groundwater depth (cm)")
    ax_d.set_ylabel("Chimney share of active events (%)")
    ax_d.set_ylim(-5, 105)
    ax_d.legend(loc="upper left", frameon=False, fontsize=7.8)
    ps.clean_axes(ax_d, grid_axis="both")
    ps.panel_label(ax_d, "d", "Freshwater crayfish groundwater decoupling", x=-0.11, y=1.05)

    ps.save_pub_figure(fig, FIG_DIR / "Fig4_benchmark3_benthic_stress_plasticity")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 4: Benchmark IVa — Static Cellular Null Equifinality
# ──────────────────────────────────────────────────────────────────────────────
def _sample_patches():
    rng = np.random.default_rng(l1.SEED + 7)
    n_vor, box = 360, 1.0
    def filter_int(pts):
        cells, _ = l1.reflected_voronoi_cells(pts, box_size=box)
        out = []
        for p in cells:
            if len(p) >= 3:
                _, cent = l1.polygon_area_and_centroid(p)
                if 0.15 <= cent[0] <= 0.85 and 0.15 <= cent[1] <= 0.85 and np.all((p >= 0.02) & (p <= 0.98)):
                    out.append(p)
        return out
    ex = {}
    ex["c"] = ("Poisson CSR", filter_int(rng.uniform(0.0, box, size=(n_vor, 2))))
    ex["d"] = ("Lloyd CVT (k=20, 8.78\u00b0)", filter_int(l1.run_lloyd_iterations(rng.uniform(0.0, box, size=(n_vor, 2)), 20, box=box)))
    verts0, cells_v, _, _, int_hex = l1.build_hex_sheet_vertices(nx=15, ny=15, L=1.0)
    v_jit = verts0 + rng.normal(0.0, 0.08, size=verts0.shape)
    ex["e"] = ("Local jitter hex (0.08L)", [v_jit[vids] for i, vids in enumerate(cells_v) if int_hex[i]])
    v_dr, cells_vd, _, _, int_hd = l1.generate_cumulative_drift_hex_vertices(nx=15, ny=15, L=1.0, sigma_theta_deg=6.0, rng=rng)
    ex["f"] = ("Cumulative-drift hex (6\u00b0)", [v_dr[vids] for i, vids in enumerate(cells_vd) if int_hd[i]])
    return ex


def render_fig4_static_nulls(l1_sum: pd.DataFrame) -> None:
    examples = _sample_patches()
    fig = plt.figure(figsize=(11.4, 8.2), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 0.92], hspace=0.38, wspace=0.30)

    palette = {
        "M1_Poisson_CSR": (ps.SLATE, "o", "Poisson Voronoi (CSR)"),
        "M2_HardCore_Voronoi": (ps.OCHRE, "s", "Hard-Core Voronoi"),
        "M3_Lloyd_CVT": (ps.TEAL, "^", "Lloyd Relaxation (CVT)"),
        "M3b_Lloyd50_Jitter": (ps.SAGE, "D", "Converged CVT + Jitter"),
        "M4_Perturbed_Hex": (ps.STEEL_BLUE, "P", "Local Perturbed Hex"),
        "M5_Cumulative_Drift_Hex": (ps.TERRACOTTA, "X", "Cumulative-Drift Hex"),
    }

    # a: Edge CV vs Mean |theta - 120| + r_vtx inset placed cleanly in empty upper-right corner
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_a.axhspan(7.0, 10.0, color=ps.OCHRE, alpha=0.16, zorder=0)
    ax_a.axhline(8.5, color=ps.OCHRE, linestyle="--", linewidth=1.3, label="Baucon et al. (2026) norm (8.5\u00b0)", zorder=1)
    ann_a = {
        ("M3_Lloyd_CVT", "k=20"): (5, -12),
        ("M3_Lloyd_CVT", "k=50"): (-26, -13),
        ("M4_Perturbed_Hex", "sigma=0.08L"): (-55, 8),
        ("M5_Cumulative_Drift_Hex", "sigma=3deg"): (-44, 5),
        ("M5_Cumulative_Drift_Hex", "sigma=6deg"): (-48, 4),
        ("M5_Cumulative_Drift_Hex", "sigma=9deg"): (6, -3),
    }
    for mkey, (col, mk, lbl) in palette.items():
        sub = l1_sum[l1_sum["model"] == mkey]
        ax_a.plot(sub["edge_cv_mean"], sub["ang_dev_mean"], color=col, linewidth=1.3, alpha=0.75)
        ax_a.errorbar(sub["edge_cv_mean"], sub["ang_dev_mean"], yerr=sub["ang_dev_sd"], fmt=mk, color=col, markersize=6.2, capsize=2.2, label=lbl, zorder=4)
        for _, row in sub.iterrows():
            kp = (row["model"], row["param"])
            if kp in ann_a:
                dx, dy = ann_a[kp]
                ax_a.annotate(row["param"], (row["edge_cv_mean"], row["ang_dev_mean"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.3, color=col)
    ax_a.set_xlim(0.0, 0.46); ax_a.set_ylim(0.0, 29.5)
    ax_a.set_xlabel("Within-cell side-length CV")
    ax_a.set_ylabel("Mean |\u03b8 \u2212 120\u00b0| (deg)")
    ax_a.legend(loc="upper left", frameon=False, fontsize=7.3, ncol=1)
    ps.clean_axes(ax_a, grid_axis="both")
    ps.panel_label(ax_a, "a", "Angle\u2013length equifinality & planar vertex tautology", x=-0.12, y=1.05)

    # Embedded compact inset placed in empty upper-right sky [CV=0.31..0.46, y=17..29]
    ax_ins = ax_a.inset_axes([0.58, 0.62, 0.40, 0.30], facecolor=ps.TINT)
    for idx, (mkey, (col, mk, _)) in enumerate(palette.items()):
        sub = l1_sum[l1_sum["model"] == mkey]
        ax_ins.scatter(np.full(len(sub), idx), sub["vertex_adj_corr_mean"], color=col, marker=mk, s=26, zorder=4)
    ax_ins.axhline(-0.50, color=ps.INK, linestyle="--", linewidth=0.9)
    ax_ins.set_ylim(-0.56, -0.44); ax_ins.set_yticks([-0.50]); ax_ins.set_xticks(range(6))
    ax_ins.set_xticklabels(["M1", "M2", "M3", "M3b", "M4", "M5"], fontsize=6.8)
    ax_ins.set_title(r"$r_{\mathrm{vtx}} \approx -0.50$ (trivial)", fontsize=7.3, pad=2)
    ps.clean_axes(ax_ins, grid_axis="y")

    # b: Spatial Error Propagation Plane
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_b.axvline(0.0, color=ps.SLATE, linestyle=":", linewidth=1.0)
    ax_b.axhline(0.0, color=ps.SLATE, linestyle=":", linewidth=1.0)
    ax_b.axvspan(-0.26, 0.0, facecolor=ps.STEEL_BLUE, alpha=0.06, zorder=0)
    for mkey, (col, mk, _) in palette.items():
        sub = l1_sum[l1_sum["model"] == mkey]
        ax_b.scatter(sub["morans_i_area_mean"], sub["hop_drift_slope_mean"], color=col, marker=mk, s=56, zorder=4)
        for _, row in sub.iterrows():
            if (row["model"], row["param"]) in {("M4_Perturbed_Hex", "sigma=0.08L"), ("M3_Lloyd_CVT", "k=50"), ("M3_Lloyd_CVT", "k=20"), ("M5_Cumulative_Drift_Hex", "sigma=3deg"), ("M5_Cumulative_Drift_Hex", "sigma=6deg"), ("M5_Cumulative_Drift_Hex", "sigma=9deg")}:
                if row["model"] == "M5_Cumulative_Drift_Hex":
                    dx, dy = -40, 5
                elif row["param"] == "k=50":
                    dx, dy = -8, -13
                else:
                    dx, dy = 6, 5
                ax_b.annotate(row["param"], (row["morans_i_area_mean"], row["hop_drift_slope_mean"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.3, color=col)
    ax_b.text(-0.24, 0.56, "Bounded local correction\n(I_area < 0, slope \u2248 0)", fontsize=7.8, fontweight="bold", color=ps.STEEL_BLUE, va="top")
    ax_b.text(0.42, 0.43, "Open-loop\ncumulative drift", fontsize=7.8, fontweight="bold", color=ps.TERRACOTTA, ha="center")
    ax_b.set_xlim(-0.26, 0.88); ax_b.set_ylim(-0.04, 0.63)
    ax_b.set_xlabel("Cell-area spatial autocorrelation (Moran's I)")
    ax_b.set_ylabel("Hop-distance lattice drift slope (RMSD/a\u2080)")
    ps.clean_axes(ax_b, grid_axis="both")
    ps.panel_label(ax_b, "b", "Error propagation separates drift from local correction", x=-0.12, y=1.05)

    # c-f: 4 Cellular Patch Realizations with crisp gap=0.095 so panel letter never touches subtitle
    norm = Normalize(vmin=0.0, vmax=22.0)
    cmap_v = plt.colormaps["viridis"]
    keys_p = ["c", "d", "e", "f"]
    for idx, k in enumerate(keys_p):
        ax_p = fig.add_subplot(gs[1, idx])
        title, polys = examples[k]
        devs = [l1.polygon_geometry(p)["mean_abs_ang_dev"] for p in polys if l1.polygon_geometry(p) is not None]
        vp = [p for p in polys if l1.polygon_geometry(p) is not None]
        pc = PolyCollection(vp, array=np.array(devs), cmap=cmap_v, norm=norm, edgecolors="#111827", linewidths=0.55)
        ax_p.add_collection(pc)
        all_xy = np.vstack(vp)
        pad = 0.05 * max(all_xy[:, 0].max() - all_xy[:, 0].min(), all_xy[:, 1].max() - all_xy[:, 1].min())
        ax_p.set_xlim(all_xy[:, 0].min() - pad, all_xy[:, 0].max() + pad)
        ax_p.set_ylim(all_xy[:, 1].min() - pad, all_xy[:, 1].max() + pad)
        ax_p.set_aspect("equal"); ax_p.set_xticks([]); ax_p.set_yticks([])
        ps.clean_axes(ax_p, grid_axis="none", box=True)
        ps.panel_label(ax_p, k, title, x=-0.02, y=1.05, pt=10.0, gap=0.095)
        if idx == 3:
            cax = ax_p.inset_axes([1.04, 0.05, 0.05, 0.90])
            cb = fig.colorbar(pc, cax=cax)
            cb.set_label("Cell |\u03b8 \u2212 120\u00b0| (\u00b0)", fontsize=8.0)

    ps.save_pub_figure(fig, FIG_DIR / "Fig5_benchmark4a_static_lattice_equifinality")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 5: Benchmark IVb — Pure-3D Paleodictyon Verification
# ──────────────────────────────────────────────────────────────────────────────
def render_fig5_paleo3d(cache, meta, p2a_sum: Dict, l1_sum: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(11.2, 8.2), dpi=150, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.33, wspace=0.25)

    p_rgb = cache["paleo_rgb"]
    p_rz = cache["paleo_rz"]
    vor_polys = list(cache["paleo_vor_polys"])
    ws_polys = list(cache["paleo_ws_polys"])
    vor_cents = cache["paleo_vor_cents"]
    vor_m = p2a_sum["voronoi_dual"]
    ws_m = p2a_sum["direct_watershed"]

    # a: Tightly cropped 3D Orthophoto + Voronoi Dual
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(p_rgb, aspect="auto")
    ax_a.add_collection(PolyCollection(vor_polys, facecolors="none", edgecolors="#22D3EE", linewidths=1.9, alpha=0.95, zorder=5))
    ax_a.scatter(vor_cents[:, 0], vor_cents[:, 1], color="#FACC15", s=24, edgecolors="#111827", linewidths=0.6, zorder=6)
    # 100 px spatial scale (~2*edge)
    h_p, w_p = p_rgb.shape[:2]
    ax_a.plot([40, 40 + 2 * meta["paleo_med_edge_px"]], [h_p - 45, h_p - 45], color="#FFFFFF", linewidth=2.8, zorder=10)
    ax_a.text(40 + meta["paleo_med_edge_px"], h_p - 62, "2\u00d7 med. cell edge", color="#FFFFFF", fontsize=7.6, fontweight="bold", ha="center",
              bbox=dict(boxstyle="round,pad=0.16", facecolor="#0F172A", edgecolor="none", alpha=0.78))
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ps.clean_axes(ax_a, grid_axis="none", box=True)
    ps.panel_label(ax_a, "a", f"3D Paleodictyon ortho + Voronoi dual (n={vor_m['n_interior_cells']}, hex={vor_m['hex_fraction']:.2f})", x=-0.02, y=1.04)

    # b: Pure-3D Hessian Ridges + Watershed vs Voronoi + Colorbar
    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(p_rz, cmap="magma", vmin=0.0, vmax=1.25, aspect="auto")
    ax_b.add_collection(PolyCollection(ws_polys, facecolors="none", edgecolors="#FFFFFF", linewidths=1.2, linestyles="--", alpha=0.82, zorder=5))
    ax_b.add_collection(PolyCollection(vor_polys, facecolors="none", edgecolors="#22D3EE", linewidths=1.7, alpha=0.95, zorder=6))
    ax_b.text(
        0.03, 0.94, "RGB staining vs. 3D relief: r = +0.019 (decoupled)",
        transform=ax_b.transAxes, fontsize=7.8, fontweight="bold", color="#FFFFFF", va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor="none", alpha=0.80),
    )
    cax_b = ax_b.inset_axes([1.02, 0.05, 0.035, 0.90])
    cb = fig.colorbar(im_b, cax=cax_b)
    cb.set_label(r"Normalized Hessian $R_z$", fontsize=8.0)
    ax_b.set_xticks([]); ax_b.set_yticks([])
    ps.clean_axes(ax_b, grid_axis="none", box=True)
    ps.panel_label(ax_b, "b", f"Pure-3D Hessian ridges (Voronoi cyan vs. Watershed dashed, n={ws_m['n_interior_cells']})", x=-0.02, y=1.04)

    # c & d: Real Specimen Placement vs Null Ensemble
    palette = {
        "M1_Poisson_CSR": (ps.LIGHT_GREY, "o", "Poisson CSR"),
        "M2_HardCore_Voronoi": (ps.OCHRE, "s", "Hard-Core"),
        "M3_Lloyd_CVT": (ps.TEAL, "^", "Lloyd CVT"),
        "M4_Perturbed_Hex": (ps.STEEL_BLUE, "P", "Local Hex"),
        "M5_Cumulative_Drift_Hex": (ps.TERRACOTTA, "X", "Drift Hex"),
    }

    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axhspan(7.0, 10.0, color=ps.OCHRE, alpha=0.14, zorder=0)
    ax_c.axhline(8.5, color=ps.OCHRE, linestyle="--", linewidth=1.2, label="Baucon et al. (2026) 8.5\u00b0", zorder=1)
    for mkey, (col, mk, lbl) in palette.items():
        sub = l1_sum[l1_sum["model"] == mkey]
        ax_c.plot(sub["edge_cv_mean"], sub["ang_dev_mean"], color=col, linewidth=1.1, alpha=0.7)
        ax_c.scatter(sub["edge_cv_mean"], sub["ang_dev_mean"], color=col, marker=mk, s=44, alpha=0.78, label=lbl, zorder=3)
    ax_c.scatter([vor_m["within_cell_edge_cv"]], [vor_m["mean_abs_ang_dev_deg"]], facecolor=ps.STEEL_BLUE, edgecolor=ps.INK, marker="*", s=260, linewidth=1.1, zorder=10, label=f"3D Voronoi Dual (n={vor_m['n_interior_cells']})")
    ax_c.scatter([ws_m["within_cell_edge_cv"]], [ws_m["mean_abs_ang_dev_deg"]], facecolor=ps.TERRACOTTA, edgecolor=ps.INK, marker="D", s=105, linewidth=1.0, zorder=10, label=f"3D Watershed (n={ws_m['n_interior_cells']})")
    ax_c.set_xlim(0.0, 0.52); ax_c.set_ylim(0.0, 34.0)
    ax_c.set_xlabel("Within-cell side-length CV")
    ax_c.set_ylabel("Mean |\u03b8 \u2212 120\u00b0| (deg)")
    ax_c.legend(loc="upper left", frameon=False, fontsize=7.3, ncol=2, columnspacing=0.8)
    ps.clean_axes(ax_c, grid_axis="both")
    ps.panel_label(ax_c, "c", "3D specimen vs. null ensemble (angle\u2013length plane)", x=-0.11, y=1.05)

    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axhspan(-0.28, 0.0, facecolor=ps.STEEL_BLUE, alpha=0.06, zorder=0)
    ax_d.axhline(0.0, color=ps.SLATE, linestyle=":", linewidth=1.0)
    ax_d.axvline(0.0, color=ps.SLATE, linestyle=":", linewidth=1.0)
    for mkey, (col, mk, _) in palette.items():
        sub = l1_sum[l1_sum["model"] == mkey]
        ax_d.scatter(sub["morans_i_area_mean"], sub["morans_i_ang_mean"], color=col, marker=mk, s=46, alpha=0.78, zorder=3)
    ax_d.scatter([vor_m["morans_i_area"]], [vor_m["morans_i_ang_dev"]], facecolor=ps.STEEL_BLUE, edgecolor=ps.INK, marker="*", s=260, linewidth=1.1, zorder=10)
    ax_d.scatter([ws_m["morans_i_area"]], [ws_m["morans_i_ang_dev"]], facecolor=ps.TERRACOTTA, edgecolor=ps.INK, marker="D", s=105, linewidth=1.0, zorder=10)
    ax_d.annotate(f"Voronoi Dual\n$I_{{\\mathrm{{ang}}}} = {vor_m['morans_i_ang_dev']:+.3f}$", xy=(vor_m["morans_i_area"], vor_m["morans_i_ang_dev"]),
                  xytext=(-0.19, 0.25), fontsize=8.0, fontweight="bold", color=ps.STEEL_BLUE,
                  arrowprops=dict(arrowstyle="->", color=ps.STEEL_BLUE, lw=1.2))
    ax_d.annotate(f"Watershed\n$I_{{\\mathrm{{ang}}}} = {ws_m['morans_i_ang_dev']:+.3f}$", xy=(ws_m["morans_i_area"], ws_m["morans_i_ang_dev"]),
                  xytext=(0.18, -0.23), fontsize=8.0, fontweight="bold", color=ps.TERRACOTTA,
                  arrowprops=dict(arrowstyle="->", color=ps.TERRACOTTA, lw=1.2))
    ax_d.text(0.38, 0.56, "Open-loop\ncumulative drift", fontsize=8.0, fontweight="bold", color=ps.TERRACOTTA, ha="center")
    ax_d.set_xlim(-0.24, 0.85); ax_d.set_ylim(-0.27, 0.76)
    ax_d.set_xlabel("Cell-area Moran's I")
    ax_d.set_ylabel("Angle-deviation Moran's I")
    ps.clean_axes(ax_d, grid_axis="both")
    ps.panel_label(ax_d, "d", "Bounded non-propagating correction on natural relief", x=-0.11, y=1.05)

    ps.save_pub_figure(fig, FIG_DIR / "Fig6_benchmark4b_paleodictyon_3d_verification")
    plt.close(fig)


def main() -> None:
    ps.apply_pub_style(base_pt=9.6)
    cache = np.load(DERIVED_DIR / "visual_assets_cache.npz", allow_pickle=True)
    meta = json.loads((DERIVED_DIR / "visual_assets_meta.json").read_text(encoding="utf-8"))
    l2_sum = json.loads((DERIVED_DIR / "layer2_brackish_summary.json").read_text(encoding="utf-8"))
    p2b_sum = json.loads((DERIVED_DIR / "phase2b_nanquan_summary.json").read_text(encoding="utf-8"))
    p2c_sum = json.loads((DERIVED_DIR / "phase2c_burrow_longitudinal_summary.json").read_text(encoding="utf-8"))
    p2a_sum = json.loads((DERIVED_DIR / "phase2a_paleodictyon_3d_metrics.json").read_text(encoding="utf-8"))

    df_brack = pd.read_csv(DERIVED_DIR / "layer2_brackish_track_features.csv")
    df_nq = pd.read_csv(DERIVED_DIR / "phase2b_nanquan_tracks.csv")
    panel = pd.read_csv(DERIVED_DIR / "phase2c_container_phase_table.csv")
    l1_sum = pd.read_csv(DERIVED_DIR / "layer1_null_model_summary.csv")

    render_fig1_brackish(cache, meta, l2_sum, df_brack)
    render_fig2_nanquan(cache, meta, p2b_sum, df_brack, df_nq)
    render_fig3_benthic(p2c_sum, panel)
    render_fig4_static_nulls(l1_sum)
    render_fig5_paleo3d(cache, meta, p2a_sum, l1_sum)
    print("All 5 publication figures exported cleanly.")


if __name__ == "__main__":
    main()
