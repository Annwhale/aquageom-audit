#!/usr/bin/env python3
"""
Render the left-to-right Graphical Abstract (Graphical_Abstract.tiff/.png @
4800x1920 px, 300 DPI + editable .svg + .pdf): minimal text, real imagery,
clear contrast, no dense tables or pill-box clutter.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pub_style as ps

BASE_DIR = Path(__file__).resolve().parents[1]
DERIVED_DIR = BASE_DIR / "data" / "derived"
FIG_DIR = BASE_DIR / "manuscript" / "figures"

SOFT_TINT = {
    ps.TEAL: "#EEF6F5",
    ps.STEEL_BLUE: "#EEF4F9",
    ps.TERRACOTTA: "#FAF1EC",
    ps.SLATE: "#F2F4F7",
}


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#64748B", lw: float = 1.6) -> None:
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=8,
    )
    ax.add_patch(arr)


def make_graphical_abstract() -> None:
    ps.apply_pub_style(base_pt=9.5)

    cache = np.load(DERIVED_DIR / "visual_assets_cache.npz", allow_pickle=True)
    meta = json.loads((DERIVED_DIR / "visual_assets_meta.json").read_text(encoding="utf-8"))

    # Fixed 16.0 x 6.4 in canvas -> exact 4800 x 1920 px @ 300 DPI (2.50:1)
    fig = plt.figure(figsize=(16.0, 6.4), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none", zorder=0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ── Top Editorial Header ─────────────────────────────────────────────────
    ax.text(
        0.022, 0.946,
        "AquaGeom-Audit",
        fontsize=14.8, fontweight="bold", color=ps.STEEL_BLUE, ha="left", va="center",
    )
    ax.text(
        0.158, 0.946,
        "When does non-visual aquatic geometry identify its biological maker?",
        fontsize=13.0, fontweight="bold", color=ps.INK, ha="left", va="center",
    )
    ax.text(
        0.978, 0.946,
        "Four Benchmarks  |  Four Software Tiers",
        fontsize=9.6, color=ps.MUTED, ha="right", va="center",
    )
    ax.plot([0.022, 0.978], [0.905, 0.905], color=ps.INK, linewidth=1.15)

    # Column geometry (3 story-flow stages left -> center -> right)
    x_c1, w_c1 = 0.024, 0.258   # 1. Degraded Observations (authentic visuals)
    x_c2, w_c2 = 0.326, 0.348   # 2. Four-Stage Geometric Audit (visual mechanism + rule)
    x_c3, w_c3 = 0.718, 0.258   # 3. Validated Identifiability Tiers (visual delta + bold headline)

    hdr_y = 0.870
    ax.text(x_c1 + w_c1 * 0.5, hdr_y, "1. Degraded Observations", fontsize=10.8, fontweight="bold", color=ps.INK, ha="center", va="center")
    ax.text(x_c2 + w_c2 * 0.5, hdr_y, "2. Four-Stage Geometric Audit", fontsize=10.8, fontweight="bold", color=ps.INK, ha="center", va="center")
    ax.text(x_c3 + w_c3 * 0.5, hdr_y, "3. Validated Identifiability Bounds", fontsize=10.8, fontweight="bold", color=ps.INK, ha="center", va="center")
    _arrow(ax, x_c1 + w_c1 + 0.008, hdr_y, x_c2 - 0.008, hdr_y, color=ps.MUTED, lw=1.4)
    _arrow(ax, x_c2 + w_c2 + 0.008, hdr_y, x_c3 - 0.008, hdr_y, color=ps.MUTED, lw=1.4)

    # 4 equal horizontal rows across y = 0.036 .. 0.835
    y_top, y_bot, rgap = 0.835, 0.036, 0.026
    rh = (y_top - y_bot - 3.0 * rgap) / 4.0  # 0.18025
    row_bots = [y_top - (r + 1) * rh - r * rgap for r in range(4)]

    tier_defs = [
        ("Tier 1 · Scale-Invariant", ps.TEAL, "Arc-length & pause audit",
         r"Continuous $\Delta s = 0.15\;\mathrm{BL}$ + temporal pause rhythm",
         "0.64 → 0.80", "AUC (+0.16 pause rescue)", "40% drop: ρ ≥ 0.95", (0.640, 0.804)),
        ("Tier 2 · Calibration-Sensitive", ps.STEEL_BLUE, "Optical (K, d) + 50 mm H",
         "Planar floor homography suppresses radial warp",
         "43.8%", "lag-1 turn warp", "93.8% zero-shot fry recall", (0.729, 0.996)),
        ("Tier 3 · Metric-Required", ps.TERRACOTTA, "Metric scale + mixed layer",
         "Physical mm dimensions prevent shape overlap",
         "0.62 → 0.92", "MHW adult AUC rescue", "30/30 mixed layer ×2", (0.619, 0.915)),
        ("Tier 4 · Multi-Metric Static", ps.SLATE, "Pure-3D Hessian + Moran's I",
         "Decouple 3D relief & planar 360° vertex identity",
         r"$I_{\mathrm{ang}} = -0.125$", "bounded local control", r"$r_{\mathrm{vtx}} \approx -0.50$ trivial", (0.35, 0.88)),
    ]

    br_rgb = cache["brackish_rgb"]
    crab_xy = cache["brackish_crab_raw_xy"]
    fish_xy = cache["brackish_fish_raw_xy"]
    nq_rgb = cache["nanquan_rgb"]
    nq_corners = cache["nanquan_corners_px"]
    nq_paths = cache["nanquan_paths_px"]
    h_nq, w_nq = nq_rgb.shape[:2]
    p_rz = cache["paleo_rz"]
    p_vor = cache["paleo_vor_polys"]

    for r, (tier_lbl, col, audit_title, audit_sub, big_num, big_sub, foot_txt, (v_lo, v_hi)) in enumerate(tier_defs):
        yb = row_bots[r]
        yc = yb + rh * 0.5

        # Arrows between columns
        _arrow(ax, x_c1 + w_c1 + 0.005, yc, x_c2 - 0.005, yc, color=col, lw=1.8)
        _arrow(ax, x_c2 + w_c2 + 0.005, yc, x_c3 - 0.005, yc, color=col, lw=1.8)

        # ── COL 1: Authentic Empirical Thumbnail ─────────────────────────────
        ax_img = fig.add_axes([x_c1, yb, w_c1, rh])
        if r == 0:
            ax_img.imshow(br_rgb, aspect="auto")
            ax_img.set_xlim(180, 1740)
            ax_img.set_ylim(1020, 95)
            ax_img.plot(crab_xy[:, 0], crab_xy[:, 1], color="#FF7A45", linewidth=2.2, zorder=5)
            ax_img.scatter([crab_xy[-1, 0]], [crab_xy[-1, 1]], color="#FF7A45", s=26, edgecolors="#FFFFFF", linewidths=0.8, zorder=6)
            ax_img.plot(fish_xy[:, 0], fish_xy[:, 1], color="#67E8F9", linewidth=2.2, zorder=5)
            ax_img.scatter([fish_xy[-1, 0]], [fish_xy[-1, 1]], color="#67E8F9", s=26, edgecolors="#FFFFFF", linewidths=0.8, zorder=6)
            badge = "Turbid estuary (n = 197)"
        elif r == 1:
            ax_img.imshow(nq_rgb, aspect="auto")
            ax_img.set_xlim(14, w_nq - 60)
            ax_img.set_ylim(h_nq - 14, 16)
            ax_img.scatter(nq_corners[:, 0], nq_corners[:, 1], color="#EF4444", s=14, marker="+", linewidths=1.0, zorder=4)
            for k, pts in enumerate(list(nq_paths)[:16]):
                c_tr = "#F59E0B" if k % 3 == 0 else ("#38BDF8" if k % 3 == 1 else "#34D399")
                ax_img.plot(pts[:, 0], pts[:, 1], color=c_tr, linewidth=1.4, alpha=0.92, zorder=5)
            px50 = float(meta["nanquan_px_per_50mm"])
            ax_img.plot([w_nq - 120 - px50, w_nq - 120], [h_nq - 75, h_nq - 75], color="#FFFFFF", linewidth=2.6, zorder=10)
            ax_img.text(w_nq - 120 - px50 * 0.5, h_nq - 110, "50 mm", color="#FFFFFF", fontsize=7.6, fontweight="bold",
                        ha="center", va="bottom", zorder=12,
                        bbox=dict(boxstyle="square,pad=0.16", facecolor="#0F172A", edgecolor="none", alpha=0.90))
            badge = "Calibrated tank (n = 406)"
        elif r == 2:
            ax_img.set_xlim(0.0, 100.0)
            ax_img.set_ylim(54.0, -7.0)
            ax_img.axhspan(-7.0, 0.0, facecolor="#EAF4FA", zorder=0)
            ax_img.axhspan(0.0, 54.0, facecolor="#F5EFE6", zorder=0)
            ax_img.add_patch(Rectangle((0, 0), 49, 2.26, facecolor=ps.TEAL, alpha=0.48, zorder=2))
            ax_img.add_patch(Rectangle((51, 0), 49, 4.57, facecolor=ps.TERRACOTTA, alpha=0.48, zorder=2))
            ax_img.axhline(0.0, color=ps.INK, linewidth=0.95, zorder=3)
            ax_img.axvline(50.0, color=ps.SLATE, linestyle=":", linewidth=0.9, zorder=3)
            ax_img.plot([13, 13, 18, 18], [1.2, 27.0, 27.0, 1.2], color=ps.TEAL, linewidth=2.0, zorder=4)
            ax_img.add_patch(Polygon([[27, 1.5], [27, 12.0], [34, 15.5], [41, 12.0], [41, 1.5]], closed=False, fill=False, edgecolor=ps.STEEL_BLUE, linewidth=2.0, zorder=4))
            ax_img.plot([57, 57, 77, 77], [2.5, 11.5, 11.5, 2.5], color=ps.TERRACOTTA, linewidth=2.0, zorder=4)
            ax_img.add_patch(Polygon([[83, 2.0], [83, 10.0], [89, 12.2], [95, 10.0], [95, 2.0]], closed=False, fill=False, edgecolor=ps.STEEL_BLUE, linewidth=1.9, zorder=4))
            ax_img.text(24.5, -3.5, "Baseline (H/W 1.37)", fontsize=7.6, fontweight="bold", color=ps.TEAL, ha="center", va="center")
            ax_img.text(75.5, -3.5, "Heatwave (H/W→1.00)", fontsize=7.6, fontweight="bold", color=ps.TERRACOTTA, ha="center", va="center")
            ax_img.text(24.5, 36.5, "2.26 mm mix", fontsize=7.6, fontweight="bold", color=ps.TEAL, ha="center")
            ax_img.text(75.5, 36.5, "4.57 mm mix", fontsize=7.6, fontweight="bold", color=ps.TERRACOTTA, ha="center")
            badge = None
        else:
            ax_img.imshow(p_rz, cmap="magma", vmin=0.0, vmax=1.25, aspect="auto")
            ax_img.add_collection(PolyCollection(list(p_vor), facecolors="none", edgecolors="#22D3EE", linewidths=1.5, alpha=0.95, zorder=5))
            badge = "3D Paleodictyon relief"

        ax_img.set_xticks([]); ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_color(col)
            sp.set_linewidth(1.1)
        if badge:
            ax_img.text(
                0.03, 0.07, badge, transform=ax_img.transAxes,
                fontsize=7.9, fontweight="bold", color="#FFFFFF", va="bottom", ha="left",
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#0F172A", edgecolor="none", alpha=0.84),
            )

        # ── COL 2: Clean Audit Card (Vector Diagram + Title) ─────────────────
        card2 = FancyBboxPatch(
            (x_c2, yb), w_c2, rh,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor="#FFFFFF", edgecolor=ps.RULE, linewidth=1.0, zorder=2,
        )
        ax.add_patch(card2)
        ax.add_patch(Rectangle((x_c2, yb), 0.006, rh, facecolor=col, edgecolor="none", zorder=3))

        # Mini pure-vector glyph on left side of Col 2
        ax_m = fig.add_axes([x_c2 + 0.015, yb + 0.018, 0.095, rh - 0.036], facecolor=SOFT_TINT[col])
        ax_m.set_xlim(0.0, 1.0); ax_m.set_ylim(0.0, 1.0)
        if r == 0:
            # Discrete zig-zag vs smooth curve + pause nodes
            ax_m.plot([0.12, 0.28, 0.28, 0.45, 0.45, 0.68, 0.68, 0.88], [0.22, 0.22, 0.44, 0.44, 0.64, 0.64, 0.78, 0.78],
                      color=ps.SLATE, linestyle=":", linewidth=1.3)
            tx = np.linspace(0.12, 0.88, 40)
            ty = 0.20 + 0.60 * ((tx - 0.12) / 0.76) ** 0.85 + 0.06 * np.sin((tx - 0.12) * 14)
            ax_m.plot(tx, ty, color=ps.TEAL, linewidth=2.2)
            ax_m.scatter([0.28, 0.56, 0.80], [0.35, 0.64, 0.78], color=ps.TERRACOTTA, s=28, zorder=5)
        elif r == 1:
            # Warped lens grid vs rectified square
            for g in [0.22, 0.50, 0.78]:
                xs_w = np.linspace(0.14, 0.86, 25)
                arc = 0.07 * np.sin(np.pi * (xs_w - 0.14) / 0.72) * (1 if g > 0.5 else (-1 if g < 0.5 else 0))
                ax_m.plot(xs_w, g + arc, color=ps.TERRACOTTA, linestyle="--", linewidth=1.1, alpha=0.85)
                ax_m.plot([g, g], [0.16, 0.84], color=ps.STEEL_BLUE, linewidth=1.3)
            for g in [0.22, 0.50, 0.78]:
                ax_m.plot([0.16, 0.84], [g, g], color=ps.STEEL_BLUE, linewidth=1.3)
        elif r == 2:
            # Flattened dimensionless H/W vs metric mm caliper
            ax_m.add_patch(Rectangle((0.14, 0.52), 0.24, 0.28, facecolor=ps.TERRACOTTA, alpha=0.30, edgecolor=ps.TERRACOTTA, linewidth=1.4))
            ax_m.add_patch(Rectangle((0.56, 0.56), 0.30, 0.20, facecolor=ps.TERRACOTTA, alpha=0.55, edgecolor=ps.TERRACOTTA, linewidth=1.4))
            ax_m.plot([0.14, 0.86], [0.26, 0.26], color=ps.STEEL_BLUE, linewidth=2.2)
            ax_m.plot([0.14, 0.14], [0.18, 0.34], color=ps.STEEL_BLUE, linewidth=1.6)
            ax_m.plot([0.86, 0.86], [0.18, 0.34], color=ps.STEEL_BLUE, linewidth=1.6)
            ax_m.text(0.50, 0.31, "mm scale", fontsize=7.0, fontweight="bold", color=ps.STEEL_BLUE, ha="center", va="bottom")
        else:
            # Trivalent 120-deg Y-vertex + clean hex
            cx, cy = 0.50, 0.57
            for ang in [90, 210, 330]:
                rad = np.deg2rad(ang)
                ax_m.plot([cx, cx + 0.29 * np.cos(rad)], [cy, cy + 0.29 * np.sin(rad)], color=ps.INK, linewidth=1.8)
            th = np.linspace(0, 2 * np.pi, 7) + np.pi / 6
            ax_m.plot(cx + 0.34 * np.cos(th), cy + 0.34 * np.sin(th), color=ps.STEEL_BLUE, linewidth=1.3, linestyle="--")
            ax_m.text(0.50, 0.11, "360° vertex", fontsize=6.9, color=ps.MUTED, ha="center", va="center")
        ax_m.set_xticks([]); ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_color(ps.RULE); sp.set_linewidth(0.75)

        ax.text(x_c2 + 0.124, yb + rh * 0.67, audit_title, fontsize=10.6, fontweight="bold", color=ps.INK, ha="left", va="center")
        ax.text(x_c2 + 0.124, yb + rh * 0.34, audit_sub, fontsize=8.8, color=ps.MUTED, ha="left", va="center")

        # ── COL 3: High-Impact Validated Tier Strip ──────────────────────────
        card3 = FancyBboxPatch(
            (x_c3, yb), w_c3, rh,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=SOFT_TINT[col], edgecolor=col, linewidth=1.05, zorder=2,
        )
        ax.add_patch(card3)
        ax.text(x_c3 + 0.015, yb + rh * 0.81, tier_lbl, fontsize=9.2, fontweight="bold", color=col, ha="left", va="center")
        ax.text(x_c3 + 0.015, yb + rh * 0.51, big_num, fontsize=14.0, fontweight="bold", color=ps.INK, ha="left", va="center")
        ax.text(x_c3 + 0.145, yb + rh * 0.51, big_sub, fontsize=8.3, color=ps.MUTED, ha="left", va="center")

        # Minimal visual bar indicator at bottom of Col 3
        bx0 = x_c3 + 0.015
        bw = w_c3 - 0.030
        by = yb + rh * 0.25
        ax.plot([bx0, bx0 + bw], [by, by], color="#DCE3EA", linewidth=4.2, solid_capstyle="round", zorder=3)
        if r in (0, 2):
            p1, p2 = bx0 + bw * v_lo, bx0 + bw * v_hi
            ax.plot([p1, p2], [by, by], color=col, linewidth=4.2, solid_capstyle="round", zorder=4)
            ax.scatter([p1], [by], facecolor="#FFFFFF", edgecolor=ps.TERRACOTTA, s=36, linewidth=1.6, zorder=5)
            ax.scatter([p2], [by], facecolor=col, edgecolor=col, s=42, zorder=5)
        elif r == 1:
            p1, p2 = bx0 + bw * v_lo, bx0 + bw * v_hi
            ax.plot([p1, p2], [by, by], color=col, linewidth=4.2, solid_capstyle="round", zorder=4)
            ax.scatter([p1], [by], facecolor=ps.TERRACOTTA, edgecolor="#FFFFFF", s=44, zorder=5)
            ax.scatter([p2], [by], facecolor=col, edgecolor="#FFFFFF", s=38, zorder=5)
        else:
            p_zero = bx0 + bw * 0.50
            p_neg = bx0 + bw * 0.28
            ax.plot([p_neg, p_zero], [by, by], color=ps.STEEL_BLUE, linewidth=4.2, solid_capstyle="butt", zorder=4)
            ax.plot([p_zero, p_zero], [by - 0.012, by + 0.012], color=ps.INK, linewidth=1.2, zorder=5)
            ax.scatter([p_neg], [by], facecolor=ps.STEEL_BLUE, edgecolor="#FFFFFF", s=42, zorder=6)

        ax.text(x_c3 + 0.015, yb + rh * 0.11, foot_txt, fontsize=8.0, color=ps.INK, ha="left", va="center")

    ps.save_pub_figure(fig, FIG_DIR / "Graphical_Abstract", save_tiff=True, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    make_graphical_abstract()
