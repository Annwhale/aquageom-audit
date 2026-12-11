"""
Unified publication style module for AquaGeom-Audit (GigaScience submission).
Pure white canvas, restrained academic semantic palette, TrueType vector fonts (Type 42),
bold lowercase panel letters, clean two-spine axes, and synchronized .png (300 DPI) + .svg + .pdf export.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy
from PIL import Image

# Restrained, colorblind-safe semantic palette shared across ALL 6 figures
STEEL_BLUE = "#1F5A8A"   # Teleost / Calibrated metric rescue / Local bounded correction
TEAL       = "#2A7F7B"   # Scale-invariant Tier 1 / Juvenile small_fish / Baseline
TERRACOTTA = "#C45B2C"   # Arthropoda crab / Heatwave shape breakdown / 43.8% bias / Drift M5
SAGE       = "#4E7A5B"   # Recovery / Natural 3D relief
OCHRE      = "#C88A2E"   # Secondary contrast (shrimp / norm band)
SLATE      = "#5B6573"   # Muted reference / Null baselines
LIGHT_GREY = "#DCE3EA"   # Passive grid / unrectified background
INK        = "#1B2430"   # Deep charcoal primary ink
MUTED      = "#475569"   # Secondary text
RULE       = "#CBD5E1"   # Hairline dividers
TINT       = "#F6F8FA"   # Subtle header/footer tint


def apply_pub_style(base_pt: float = 9.0) -> None:
    """Apply unified clean academic typography and editable vector settings."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": base_pt,
        "axes.titlesize": base_pt,
        "axes.labelsize": base_pt - 0.3,
        "xtick.labelsize": base_pt - 0.8,
        "ytick.labelsize": base_pt - 0.8,
        "legend.fontsize": base_pt - 0.9,
        "axes.edgecolor": INK,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 1.4,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
    })


def clean_axes(ax: plt.Axes, grid_axis: str = "y", box: bool = False) -> plt.Axes:
    """Open two-spine frame (unless box=True for spatial 2D fields)."""
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(INK)
        ax.spines["bottom"].set_color(INK)
    else:
        for s in ax.spines.values():
            s.set_color(INK)
            s.set_linewidth(0.75)

    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.65, zorder=0)
    ax.set_axisbelow(True)
    return ax


def panel_label(
    ax: plt.Axes,
    letter: str,
    subtitle: str = "",
    x: float = -0.10,
    y: float = 1.07,
    pt: float = 11.0,
    gap: float = 0.060,
) -> None:
    """Place bold lowercase panel identifier ('a', 'b', ...) and clean concise variable subtitle."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=pt, fontweight="bold", color=INK,
        va="bottom", ha="left",
    )
    if subtitle:
        sub_tf = offset_copy(ax.transAxes, fig=ax.figure, x=14.5, y=0.0, units="points")
        ax.text(
            x,
            y,
            subtitle,
            transform=sub_tf,
            fontsize=pt - 1.6, fontweight="bold", color=INK,
            va="bottom", ha="left",
        )


def add_scalebar(
    ax: plt.Axes,
    x0: float,
    y0: float,
    length_data: float,
    label: str,
    color: str = "#FFFFFF",
    bg_color: str | None = "#0F172A",
    lw: float = 3.0,
    fontsize: float = 8.0,
    above: bool = True,
) -> None:
    """Draw a sharp physical scale bar on image/spatial panels."""
    ax.plot([x0, x0 + length_data], [y0, y0], color=color, linewidth=lw, solid_capstyle="butt", zorder=12)
    dy = -max(8.0, abs(ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.025) if (above and ax.yaxis_inverted()) else max(8.0, abs(ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.025)
    bbox = dict(boxstyle="round,pad=0.18", facecolor=bg_color, edgecolor="none", alpha=0.72) if bg_color else None
    ax.text(
        x0 + length_data * 0.5,
        y0 + dy,
        label,
        color=color,
        fontsize=fontsize,
        fontweight="bold",
        ha="center",
        va="bottom" if not ax.yaxis_inverted() else "bottom",
        bbox=bbox,
        zorder=13,
    )


def save_pub_figure(
    fig: plt.Figure,
    stem: Path,
    pad_inches: float = 0.06,
    save_tiff: bool = False,
    bbox_inches: str | None = "tight",
) -> Tuple[Path, Path, Path]:
    """Export 300 DPI PNG (+ verified DPI metadata), editable SVG, vector PDF, and optional LZW TIFF."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")
    pdf_path = stem.with_suffix(".pdf")

    save_kw = {"facecolor": "#FFFFFF"}
    if bbox_inches is not None:
        save_kw["bbox_inches"] = bbox_inches
        save_kw["pad_inches"] = pad_inches

    fig.savefig(png_path, dpi=300, **save_kw)
    fig.savefig(svg_path, **save_kw)
    fig.savefig(pdf_path, **save_kw)

    with Image.open(png_path) as im:
        w, h = im.size
        im.save(png_path, format="PNG", dpi=(300, 300))
        if save_tiff:
            tiff_path = stem.with_suffix(".tiff")
            im.convert("RGB").save(tiff_path, format="TIFF", dpi=(300, 300), compression="tiff_lzw")
    print(f"Exported {stem.name}: PNG ({w}x{h} px @ 300 DPI) + SVG + PDF" + (" + TIFF" if save_tiff else ""))
    return png_path, svg_path, pdf_path
