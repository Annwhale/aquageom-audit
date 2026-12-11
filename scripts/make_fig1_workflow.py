#!/usr/bin/env python3
"""
Create Fig. 1 (Fig1_aquageom_framework_workflow.png/.svg/.pdf @ 300 DPI):
Overview methodological and operational decision workflow of AquaGeom-Audit,
modeled after the user's verified COMPAG Fig. 1 v6 style (clean white canvas,
4 progressive audit columns above 4 empirical/benchmark thumbnails, bottom rules).
Zero figure-internal abbreviation footnotes (expanded cleanly in caption).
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

HEADER_TINT = {
    ps.TEAL: "#E6F3F1",
    ps.STEEL_BLUE: "#E8F0F7",
    ps.TERRACOTTA: "#F9EBE4",
    ps.SLATE: "#ECEFF3",
}


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#475569", lw: float = 1.5) -> None:
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.3",
        color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=10,
    )
    ax.add_patch(arr)


def make_fig1() -> None:
    ps.apply_pub_style(base_pt=9.4)
    cache = np.load(DERIVED_DIR / "visual_assets_cache.npz", allow_pickle=True)
    meta = json.loads((DERIVED_DIR / "visual_assets_meta.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(13.2, 7.2), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none", zorder=0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ── 4 Sequential Audit Stage Columns (y = 0.365 .. 0.960) ─────────────────
    x0_start = 0.024
    col_gap = 0.032
    cw = (1.0 - 2 * x0_start - 3 * col_gap) / 4.0  # 0.214
    xs = [x0_start + i * (cw + col_gap) for i in range(4)]

    y_card_bot = 0.365
    y_card_top = 0.960
    ch = y_card_top - y_card_bot  # 0.595
    hdr_h = 0.068

    stages = [
        ("Stage 1 · Discretization & Pause", ps.TEAL,
         ["Alias: 56.65% → 1.25% (0.15 BL)", "RF AUC: 0.640 → 0.804 (+pause)", "40% drop: straightness ρ = 0.992"],
         "AAU Brackish (197 tracks · 72 clips)"),
        ("Stage 2 · Optical Rectification", ps.STEEL_BLUE,
         ["RMSE: 20.3 → 1.61 px (0.35 mm)", "Lag-1 shift: 43.77% (ρ = 0.729)", "Zero-shot fry recall: 93.8%"],
         "Nanquan tank (406 fry · 50 mm grid)"),
        ("Stage 3 · Stress & Metric Rescue", ps.TERRACOTTA,
         ["Mixed layer: 2.26 → 4.57 mm (30/30)", "Heatwave AUC: 0.619 → 0.915", "Crayfish chimney share δ = +0.799"],
         "Mesocosms (30 tanks) & 70 crayfish"),
        ("Stage 4 · Static 3D Null Hierarchy", ps.SLATE,
         ["CVT k=20: 8.78° vs 8.5° norm", "3D relief vs RGB: r = +0.019", r"Paleodictyon $I_{\mathrm{ang}} = -0.125$"],
         "Zumaya 3D slab (351k verts) & 5 nulls"),
    ]

    for i, (title, col, metrics, src_cap) in enumerate(stages):
        xi = xs[i]
        # Card frame
        box = FancyBboxPatch(
            (xi, y_card_bot), cw, ch,
            boxstyle="round,pad=0.0,rounding_size=0.009",
            facecolor="#FFFFFF", edgecolor=col, linewidth=1.15, zorder=2,
        )
        ax.add_patch(box)
        # Soft tinted header inside top of box
        hdr = FancyBboxPatch(
            (xi, y_card_top - hdr_h), cw, hdr_h,
            boxstyle="round,pad=0.0,rounding_size=0.009",
            facecolor=HEADER_TINT[col], edgecolor=col, linewidth=1.0, zorder=3,
        )
        ax.add_patch(hdr)
        ax.plot([xi + 0.002, xi + cw - 0.002], [y_card_top - hdr_h, y_card_top - hdr_h], color=col, linewidth=1.0, zorder=4)
        ax.text(xi + cw * 0.5, y_card_top - hdr_h * 0.5, title, fontsize=9.4, fontweight="bold", color=ps.INK, ha="center", va="center", zorder=5)

        # Horizontal stage arrow to next column
        if i < 3:
            _arrow(ax, xi + cw + 0.005, y_card_bot + ch * 0.55, xs[i + 1] - 0.005, y_card_bot + ch * 0.55, color=ps.MUTED, lw=1.6)

        # Crisp vector schematic inside upper body (y = 0.530 .. 0.875)
        ax_s = fig.add_axes([xi + 0.012, 0.532, cw - 0.024, 0.342], facecolor="#FFFFFF", zorder=4)
        ax_s.set_xlim(0.0, 1.0)
        ax_s.set_ylim(0.0, 1.0)
        if i == 0:
            # Pixel-lattice aliasing vs 0.15 BL smooth arc + pause circles
            px = [0.12, 0.25, 0.25, 0.42, 0.42, 0.62, 0.62, 0.80, 0.88]
            py = [0.24, 0.24, 0.44, 0.44, 0.60, 0.60, 0.76, 0.76, 0.82]
            ax_s.plot(px, py, color=ps.SLATE, linestyle="--", linewidth=1.3, label="Raw integer px")
            tx = np.linspace(0.12, 0.88, 60)
            ty = 0.20 + 0.62 * ((tx - 0.12) / 0.76) ** 0.9 + 0.05 * np.sin((tx - 0.12) * 12)
            ax_s.plot(tx, ty, color=ps.TEAL, linewidth=2.2, label="0.15 BL arc")
            ax_s.scatter([0.28, 0.56], [0.40, 0.65], color=ps.TERRACOTTA, s=46, zorder=6)
            ax_s.text(0.28, 0.27, "Pause (crab\n0.97 vs fish 0.47)", fontsize=7.6, color=ps.TERRACOTTA, ha="left", fontweight="bold")
            ax_s.legend(loc="upper left", frameon=False, fontsize=7.5)
        elif i == 1:
            # Optical ray geometry + height h = 0 mm + warped vs rectified grid
            ax_s.add_patch(Rectangle((0.30, 0.81), 0.40, 0.11, facecolor=ps.TINT, edgecolor=ps.INK, linewidth=1.0))
            ax_s.text(0.50, 0.865, "Camera (K, d)", fontsize=7.6, fontweight="bold", color=ps.INK, ha="center", va="center")
            ax_s.plot([0.50, 0.14], [0.81, 0.40], color=ps.STEEL_BLUE, linewidth=1.2)
            ax_s.plot([0.50, 0.86], [0.81, 0.40], color=ps.STEEL_BLUE, linewidth=1.2)
            ax_s.plot([0.50, 0.50], [0.81, 0.40], color=ps.SLATE, linestyle=":", linewidth=1.0)
            ax_s.text(0.53, 0.62, "D = 445.3 mm", fontsize=7.4, color=ps.MUTED, ha="left")
            # Warped dashed vs flat 50 mm square floor with crisp vertical separation
            ax_s.plot([0.12, 0.88], [0.40, 0.40], color=ps.INK, linewidth=1.4)
            xw = np.linspace(0.15, 0.85, 30)
            ax_s.plot(xw, 0.38 - 0.08 * np.sin(np.pi * (xw - 0.15) / 0.70), color=ps.TERRACOTTA, linestyle="--", linewidth=1.5)
            ax_s.plot([0.18, 0.82], [0.22, 0.22], color=ps.STEEL_BLUE, linewidth=2.3)
            ax_s.text(0.50, 0.27, "Raw warp (dashed) → 50 mm h=0 (blue)", fontsize=6.9, color=ps.INK, ha="center", va="center")
            ax_s.text(0.50, 0.09, "Bias isolated to lag-1 turning memory", fontsize=7.3, color=ps.TERRACOTTA, fontweight="bold", ha="center")
        elif i == 2:
            # Sediment flattening: Baseline vertical H/W 1.37 vs Heatwave H/W -> 1.00
            ax_s.axhspan(0.78, 0.96, facecolor="#EAF4FA")
            ax_s.axhspan(0.14, 0.78, facecolor="#F5EFE6")
            ax_s.add_patch(Rectangle((0.06, 0.70), 0.42, 0.08, facecolor=ps.TEAL, alpha=0.45))
            ax_s.add_patch(Rectangle((0.52, 0.60), 0.42, 0.18, facecolor=ps.TERRACOTTA, alpha=0.45))
            ax_s.axhline(0.78, color=ps.INK, linewidth=1.0)
            ax_s.axvline(0.50, color=ps.SLATE, linestyle=":", linewidth=0.9)
            ax_s.plot([0.18, 0.18, 0.25, 0.25], [0.76, 0.34, 0.34, 0.76], color=ps.TEAL, linewidth=2.2)
            ax_s.plot([0.62, 0.62, 0.84, 0.84], [0.76, 0.56, 0.56, 0.76], color=ps.TERRACOTTA, linewidth=2.2)
            ax_s.text(0.27, 0.87, "Baseline", fontsize=7.9, fontweight="bold", color=ps.TEAL, ha="center", va="center")
            ax_s.text(0.73, 0.87, "Heatwave", fontsize=7.9, fontweight="bold", color=ps.TERRACOTTA, ha="center", va="center")
            ax_s.text(0.27, 0.21, "H/W = 1.37", fontsize=7.7, color=ps.TEAL, fontweight="bold", ha="center")
            ax_s.text(0.73, 0.43, "H/W → 1.00\n(Retain mm)", fontsize=7.6, color=ps.TERRACOTTA, fontweight="bold", ha="center", va="top")
            ax_s.text(0.50, 0.04, "Mixed layer ×2 + chimney decouple", fontsize=7.3, color=ps.INK, ha="center")
        else:
            # Static 360-deg vertex tautology vs local correction I_ang < 0
            cx, cy = 0.25, 0.61
            for ang in [90, 210, 330]:
                rad = np.deg2rad(ang)
                ax_s.plot([cx, cx + 0.18 * np.cos(rad)], [cy, cy + 0.18 * np.sin(rad)], color=ps.INK, linewidth=1.7)
            th = np.linspace(0, 2 * np.pi, 7) + np.pi / 6
            ax_s.plot(cx + 0.21 * np.cos(th), cy + 0.21 * np.sin(th), color=ps.SLATE, linestyle="--", linewidth=1.0)
            ax_s.text(0.25, 0.24, "$\\Sigma\\theta = 360^\\circ$\n$r_{\\mathrm{vtx}} = -0.50$\n(trivial)", fontsize=7.2, color=ps.MUTED, ha="center", va="center")
            # Mini Moran quadrant on right half
            ax_s.axvline(0.73, ymin=0.18, ymax=0.88, color=ps.SLATE, linestyle=":", linewidth=0.9)
            ax_s.axhline(0.52, xmin=0.52, xmax=0.96, color=ps.SLATE, linestyle=":", linewidth=0.9)
            ax_s.scatter([0.62], [0.35], color=ps.STEEL_BLUE, marker="*", s=120, zorder=6)
            ax_s.scatter([0.87], [0.78], color=ps.TERRACOTTA, marker="X", s=65, zorder=6)
            ax_s.text(0.62, 0.15, "Local 3D\n($I_{\\mathrm{ang}} < 0$)", fontsize=7.2, fontweight="bold", color=ps.STEEL_BLUE, ha="center")
            ax_s.text(0.84, 0.85, "Drift M5", fontsize=7.2, fontweight="bold", color=ps.TERRACOTTA, ha="center")
        ax_s.set_xticks([]); ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_visible(False)

        # Lower verified metric strip inside box (y = 0.376 .. 0.515)
        ax.plot([xi + 0.012, xi + cw - 0.012], [0.520, 0.520], color=ps.RULE, linewidth=0.8, zorder=4)
        for mi, mtxt in enumerate(metrics):
            ax.text(
                xi + 0.014, 0.490 - mi * 0.044, mtxt,
                fontsize=8.2, fontweight="bold" if mi == 1 else "normal",
                color=col if mi == 1 else ps.INK, ha="left", va="center", zorder=5,
            )

        # ── Empirical Thumbnail Below Column + Upward Arrow ───────────────────
        y_th_b, th_h = 0.145, 0.165
        _arrow(ax, xi + cw * 0.5, y_th_b + th_h + 0.004, xi + cw * 0.5, y_card_bot - 0.004, color=col, lw=1.6)

        ax_t = fig.add_axes([xi, y_th_b, cw, th_h])
        if i == 0:
            br_rgb = cache["brackish_rgb"]
            cxy = cache["brackish_crab_raw_xy"]
            fxy = cache["brackish_fish_raw_xy"]
            ax_t.imshow(br_rgb, aspect="auto")
            ax_t.set_xlim(180, 1740); ax_t.set_ylim(1020, 95)
            ax_t.plot(cxy[:, 0], cxy[:, 1], color="#FF7A45", linewidth=2.0)
            ax_t.plot(fxy[:, 0], fxy[:, 1], color="#67E8F9", linewidth=2.0)
        elif i == 1:
            nq_rgb = cache["nanquan_rgb"]
            h_nq, w_nq = nq_rgb.shape[:2]
            ax_t.imshow(nq_rgb, aspect="auto")
            ax_t.set_xlim(14, w_nq - 60); ax_t.set_ylim(h_nq - 14, 16)
            nqc = cache["nanquan_corners_px"]
            ax_t.scatter(nqc[:, 0], nqc[:, 1], color="#EF4444", s=11, marker="+", linewidths=0.9)
            for k, pts in enumerate(list(cache["nanquan_paths_px"])[:14]):
                ax_t.plot(pts[:, 0], pts[:, 1], color="#38BDF8" if k % 2 else "#F59E0B", linewidth=1.3)
        elif i == 2:
            # Paired mesocosm + crayfish telemetry empirical data panel
            ax_t.set_xlim(0, 100); ax_t.set_ylim(0, 100)
            ax_t.set_facecolor("#F9F7F4")
            ax_t.add_patch(Rectangle((6, 56), 88, 34, facecolor="#FFFFFF", edgecolor=ps.TEAL, linewidth=0.9))
            ax_t.text(50, 77, "Marine Mesocosms (3 trials)", fontsize=8.0, fontweight="bold", color=ps.TEAL, ha="center", va="center")
            ax_t.text(50, 64, "30 aquaria · 16,750 burrow polygons", fontsize=7.3, color=ps.INK, ha="center", va="center")
            ax_t.add_patch(Rectangle((6, 10), 88, 34, facecolor="#FFFFFF", edgecolor=ps.TERRACOTTA, linewidth=0.9))
            ax_t.text(50, 31, "Field Crayfish Telemetry", fontsize=8.0, fontweight="bold", color=ps.TERRACOTTA, ha="center", va="center")
            ax_t.text(50, 18, "70 burrows · 44,457 laser triggers", fontsize=7.3, color=ps.INK, ha="center", va="center")
        else:
            # Split ortho RGB + 3D Hessian Rz side-by-side cleanly
            p_rgb = cache["paleo_rgb"]
            p_rz = cache["paleo_rz"]
            h_p, w_p = p_rgb.shape[:2]
            half_w = w_p // 2
            cmap_mag = plt.get_cmap("magma")
            rz_norm = np.clip(p_rz[:, half_w:] / 1.25, 0.0, 1.0)
            rz_rgb = (cmap_mag(rz_norm)[..., :3] * 255).astype(np.uint8)
            combo = np.hstack([p_rgb[:, :half_w], rz_rgb])
            ax_t.imshow(combo, aspect="auto")
            ax_t.axvline(half_w, color="#FFFFFF", linewidth=1.2)
            ax_t.add_collection(PolyCollection(list(cache["paleo_vor_polys"]), facecolors="none", edgecolors="#22D3EE", linewidths=1.2, alpha=0.9))

        ax_t.set_xticks([]); ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_color(col); sp.set_linewidth(1.0)
        ax.text(xi + cw * 0.5, y_th_b - 0.017, src_cap, fontsize=8.0, fontweight="bold", color=ps.MUTED, ha="center", va="center")

    # ── Bottom Unified Synthesis Strip (y = 0.014 .. 0.112) ───────────────────
    bot_box = FancyBboxPatch(
        (x0_start, 0.014), 1.0 - 2 * x0_start, 0.098,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=ps.TINT, edgecolor=ps.RULE, linewidth=1.0, zorder=2,
    )
    ax.add_patch(bot_box)
    ax.plot([0.555, 0.555], [0.022, 0.104], color=ps.RULE, linewidth=0.9, zorder=3)

    ax.text(
        x0_start + 0.012, 0.091,
        "Operational Decision Rules Across Aquatic Monitoring Tiers 1–4",
        fontsize=8.6, fontweight="bold", color=ps.INK, ha="left", va="center", zorder=4,
    )
    ax.text(
        x0_start + 0.012, 0.059,
        "• Tier 1: Enforce Δs ≥ 0.15 BL resampling & retain pause timing under turbidity.",
        fontsize=7.6, color=ps.INK, ha="left", va="center", zorder=4,
    )
    ax.text(
        x0_start + 0.012, 0.031,
        "• Tiers 2–4: Rectify (K, d) + 50 mm plane for lag-1; retain mm scale; pair 3D Hessian + Moran's I.",
        fontsize=7.6, color=ps.INK, ha="left", va="center", zorder=4,
    )

    ax.text(
        0.568, 0.091,
        "Leakage-Free Audit Scope (aquageom-audit v1.0.0)",
        fontsize=8.6, fontweight="bold", color=ps.STEEL_BLUE, ha="left", va="center", zorder=4,
    )
    ax.text(
        0.568, 0.059,
        "• Independent units: 72 clips · 5 tank runs · 30 aquaria · 70 burrows · 5×30 nulls.",
        fontsize=7.6, color=ps.INK, ha="left", va="center", zorder=4,
    )
    ax.text(
        0.568, 0.031,
        "• Floor bound h = 0 mm (D = 445.3 mm) · BH FDR control · 7/7 deterministic checks.",
        fontsize=7.6, color=ps.INK, ha="left", va="center", zorder=4,
    )

    ps.save_pub_figure(fig, FIG_DIR / "Fig1_aquageom_framework_workflow", bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
