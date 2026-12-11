#!/usr/bin/env python3
"""Phase 2a: Pure-3D Hessian ridge & Voronoi dual extraction on Eocene Paleodictyon (Zenodo 10389172)."""

from collections import deque
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.spatial import Voronoi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer1_static_null_models as l1

BASE_DIR = Path(__file__).resolve().parents[1]
DERIVED_DIR = BASE_DIR / "data" / "derived"
FIG_DIR = BASE_DIR / "figures"


def scalar_watershed(elev_u8: np.ndarray, seeds: List[Tuple[int, int]], roi_mask: np.ndarray) -> np.ndarray:
    """Exact 256-level Meyer watershed on scalar ridge elevation (floods from basins, dams on ridges)."""
    H, W = elev_u8.shape
    labels = np.zeros((H, W), dtype=np.int32)
    labels[~roi_mask] = 1  # exterior boundary label

    buckets = [deque() for _ in range(256)]
    for bid, (sy, sx) in enumerate(seeds, start=2):
        labels[sy, sx] = bid
        buckets[int(elev_u8[sy, sx])].append((sy, sx))

    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for lvl in range(256):
        q = buckets[lvl]
        while q:
            y, x = q.popleft()
            lbl = labels[y, x]
            for dy, dx in nbrs:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and labels[ny, nx] == 0:
                    labels[ny, nx] = lbl
                    el = int(elev_u8[ny, nx])
                    buckets[el if el >= lvl else lvl].append((ny, nx))
    return labels


def hessian_ridge(img: np.ndarray, slab: np.ndarray, sig: float) -> np.ndarray:
    """Normalized Hessian ridge response max(0, -lambda_min) * sigma^2 computed cleanly inside slab."""
    w = slab.astype(np.float64)
    im0 = np.where(slab, img.astype(np.float64), 0.0)
    sm = gaussian_filter(im0, sig) / np.maximum(gaussian_filter(w, sig), 1e-6)
    gxx = gaussian_filter(sm, 1.0, order=(0, 2))
    gyy = gaussian_filter(sm, 1.0, order=(2, 0))
    gxy = gaussian_filter(sm, 1.0, order=(1, 1))
    tr = gxx + gyy
    det_term = np.sqrt(np.maximum(0.0, (gxx - gyy) ** 2 + 4.0 * gxy ** 2))
    lam_min = 0.5 * (tr - det_term)
    return np.maximum(0.0, -lam_min) * (sig ** 2)


def compute_autocorr_peaks(arr: np.ndarray, r_min: float = 50.0, r_max: float = 140.0) -> List[Dict]:
    """Find dominant 2D autocorrelation lattice peaks in pixel lags."""
    a = arr - np.mean(arr)
    f = np.fft.fft2(a)
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(f) ** 2).real)
    ac /= ac[ac.shape[0] // 2, ac.shape[1] // 2] + 1e-12
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
    yy, xx = np.indices(ac.shape)
    rr = np.hypot(yy - cy, xx - cx)
    lm = (ac == maximum_filter(ac, size=25)) & (rr >= r_min) & (rr <= r_max) & (ac > 0.08)
    py, px = np.where(lm)
    peaks = sorted(
        [(float(ac[y, x]), float(rr[y, x]), int(x - cx), int(y - cy)) for y, x in zip(py, px)],
        reverse=True,
    )[:6]
    return [{"corr": round(v, 4), "lag_px": round(r, 2), "dx_px": dx, "dy_px": dy} for v, r, dx, dy in peaks]


def package_mesh_metrics(
    polys: List[np.ndarray],
    adj_pairs: List[Tuple[int, int]],
    scale: float,
) -> Dict:
    """Evaluate Layer-1 metrics plus side-count histogram and pixel/PCA edge scales."""
    int_mask = np.ones(len(polys), dtype=bool)
    m = l1.evaluate_mesh(polys, adj_pairs, int_mask, ideal_coords_all=None, tol=1e-2)
    sides: Dict[str, int] = {}
    all_edges_px: List[float] = []
    for p in polys:
        sides[str(len(p))] = sides.get(str(len(p)), 0) + 1
        g = l1.polygon_geometry(p)
        if g is not None:
            all_edges_px.extend(g["lengths"].tolist())
    med_edge_px = float(np.median(all_edges_px)) if all_edges_px else float("nan")
    m["n_adj_edges"] = len(adj_pairs)
    m["side_counts"] = dict(sorted(sides.items(), key=lambda kv: int(kv[0])))
    m["median_edge_px"] = med_edge_px
    m["median_edge_pca_units"] = med_edge_px / scale if not math.isnan(med_edge_px) else float("nan")
    return m


def run_hessian_extraction(
    z_map: np.ndarray,
    slab: np.ndarray,
    patch_roi: np.ndarray,
    scale: float,
    sig: float = 7.5,
    min_d: int = 52,
) -> Dict:
    """Extract both Voronoi-dual and Direct-watershed meshes from pure-3D Hessian ridge curvature."""
    r_z = hessian_ridge(z_map, slab, sig)
    p95 = float(np.percentile(r_z[patch_roi], 95)) + 1e-9
    rz_n = np.clip(r_z / p95, 0.0, 2.0)

    rs = gaussian_filter(rz_n, 10.0)
    thresh = float(np.percentile(rs[patch_roi], 68))
    is_min = (rs == minimum_filter(rs, size=min_d)) & patch_roi & (rs < thresh)
    ys, xs = np.where(is_min)
    cand = sorted([(float(rs[y, x]), int(y), int(x)) for y, x in zip(ys, xs)])
    seeds: List[Tuple[int, int]] = []
    for _, y, x in cand:
        if all((y - sy) ** 2 + (x - sx) ** 2 >= min_d ** 2 for sy, sx in seeds):
            seeds.append((y, x))

    rw = gaussian_filter(rz_n, 2.5)
    lo, hi = np.percentile(rw[patch_roi], [2, 98])
    u8 = np.clip((rw - lo) / max(1e-6, hi - lo) * 255.0, 0, 255).astype(np.uint8)
    ws = scalar_watershed(u8, seeds, patch_roi)

    # Identify all basins within target honeycomb area range + clean interior basins
    centroids: Dict[int, np.ndarray] = {}
    inner_bids: List[int] = []
    for bid in range(2, len(seeds) + 2):
        mb = ws == bid
        area_px = int(np.sum(mb))
        if area_px < 2000 or area_px > 13000:
            continue
        yb, xb = np.where(mb)
        centroids[bid] = np.array([float(np.mean(xb)), float(np.mean(yb))])

        dil = cv2.dilate(mb.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        nbrs = set(int(v) for v in np.unique(ws[dil]) if v >= 1 and v != bid)
        if 1 in nbrs or len(nbrs) < 4:
            continue
        wall = dil & (~mb)
        if float(np.mean(rw[wall]) - np.mean(rw[mb])) < 0.15:
            continue
        cnts, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull_area = float(cv2.contourArea(cv2.convexHull(cnts[0])))
        if area_px / max(1.0, hull_area) < 0.80:
            continue
        inner_bids.append(bid)

    # 1) Voronoi dual tessellation on verified basin centroids
    all_bids = sorted(centroids.keys())
    pts_c = np.array([centroids[b] for b in all_bids], dtype=float)
    vor = Voronoi(pts_c)
    b_to_v = {b: i for i, b in enumerate(all_bids)}
    vor_polys: List[np.ndarray] = []
    vor_bids: List[int] = []
    for b in inner_bids:
        reg = vor.regions[vor.point_region[b_to_v[b]]]
        if not reg or -1 in reg:
            continue
        va = vor.vertices[reg]
        if np.max(np.linalg.norm(va - centroids[b], axis=1)) > 95.0:
            continue
        va = va[np.argsort(np.arctan2(va[:, 1] - centroids[b][1], va[:, 0] - centroids[b][0]))]
        if l1.polygon_geometry(va) is not None:
            vor_polys.append(va)
            vor_bids.append(b)

    vb2i = {b: i for i, b in enumerate(vor_bids)}
    vor_adj: List[Tuple[int, int]] = []
    for p1, p2 in vor.ridge_points:
        b1, b2 = all_bids[p1], all_bids[p2]
        if b1 in vb2i and b2 in vb2i:
            i1, i2 = vb2i[b1], vb2i[b2]
            if i1 < i2:
                vor_adj.append((i1, i2))

    # 2) Direct 2x2 watershed triple junctions merged within 15.0 px
    blk = np.stack([ws[:-1, :-1], ws[:-1, 1:], ws[1:, :-1], ws[1:, 1:]], axis=-1)
    s = np.sort(blk, axis=-1)
    nu = 1 + np.sum(s[:, :, 1:] != s[:, :, :-1], axis=-1)
    jy, jx = np.where(nu >= 3)
    jgrp: Dict[Tuple[int, ...], List[Tuple[float, float]]] = {}
    for y, x in zip(jy, jx):
        lbs = tuple(sorted(set(int(v) for v in blk[y, x] if v >= 1)))
        if len(lbs) >= 3:
            jgrp.setdefault(lbs, []).append((float(x) + 0.5, float(y) + 0.5))

    raw_nodes = [(np.mean(pts, axis=0), set(k)) for k, pts in jgrp.items()]
    merged_nodes: List[Tuple[np.ndarray, set]] = []
    used = [False] * len(raw_nodes)
    for i in range(len(raw_nodes)):
        if used[i]:
            continue
        pts_g = [raw_nodes[i][0]]
        lbl_g = set(raw_nodes[i][1])
        used[i] = True
        for j in range(i + 1, len(raw_nodes)):
            if not used[j] and np.linalg.norm(raw_nodes[j][0] - raw_nodes[i][0]) <= 15.0:
                pts_g.append(raw_nodes[j][0])
                lbl_g |= raw_nodes[j][1]
                used[j] = True
        merged_nodes.append((np.mean(pts_g, axis=0), lbl_g))

    ws_polys: List[np.ndarray] = []
    ws_bids: List[int] = []
    for bid in inner_bids:
        vtx = [pt for pt, lbls in merged_nodes if bid in lbls]
        if len(vtx) < 4 or len(vtx) > 8:
            continue
        va = np.array(vtx, dtype=float)
        cent = centroids[bid]
        va = va[np.argsort(np.arctan2(va[:, 1] - cent[1], va[:, 0] - cent[0]))]
        if l1.polygon_geometry(va) is not None:
            ws_polys.append(va)
            ws_bids.append(bid)

    wb2i = {b: i for i, b in enumerate(ws_bids)}
    ws_adj: List[Tuple[int, int]] = []
    for i, b in enumerate(ws_bids):
        mb = ws == b
        dil = cv2.dilate(mb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for nb in set(int(v) for v in np.unique(ws[dil]) if v in wb2i and v != b):
            j = wb2i[nb]
            if i < j:
                ws_adj.append((i, j))

    vor_metrics = package_mesh_metrics(vor_polys, vor_adj, scale)
    ws_metrics = package_mesh_metrics(ws_polys, ws_adj, scale)
    vor_cents = np.array([centroids[b] for b in vor_bids], dtype=float)

    return {
        "params": {"sig": sig, "min_d_px": min_d, "n_seeds": len(seeds), "n_area_basins": len(all_bids), "n_inner_basins": len(inner_bids)},
        "voronoi_dual": vor_metrics,
        "direct_watershed": ws_metrics,
        "rz_n": rz_n,
        "vor_polys": vor_polys,
        "vor_cents": vor_cents,
        "ws_polys": ws_polys,
    }


def make_fig3(
    color_rgb: np.ndarray,
    slab: np.ndarray,
    primary: Dict,
) -> None:
    l1_sum = pd.read_csv(DERIVED_DIR / "layer1_null_model_summary.csv")
    vor_m = primary["voronoi_dual"]
    ws_m = primary["direct_watershed"]
    vor_polys = primary["vor_polys"]
    vor_cents = primary["vor_cents"]
    ws_polys = primary["ws_polys"]
    rz_n = primary["rz_n"]

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "font.size": 9.5,
    })

    fig = plt.figure(figsize=(15.6, 9.6), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.32, wspace=0.22)

    # Panel A: Orthographic Color Slab + Voronoi Dual Polygons
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(color_rgb)
    if vor_polys:
        pc_v = PolyCollection(vor_polys, facecolors="none", edgecolors="#00ffcc", linewidths=1.8, alpha=0.95)
        ax_a.add_collection(pc_v)
        ax_a.scatter(vor_cents[:, 0], vor_cents[:, 1], color="#ffea00", s=26, edgecolors="#111111", linewidths=0.6, zorder=6)
    ax_a.set_xlim(600, 1490)
    ax_a.set_ylim(890, 40)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title(
        f"A. 3D Paleodictyon Orthophoto + Voronoi Dual (n={vor_m['n_interior_cells']}, hex={vor_m['hex_fraction']:.2f})",
        fontweight="bold",
        loc="left",
    )

    # Panel B: Pure 3D Hessian Ridge Response + Watershed & Voronoi Overlays
    ax_b = fig.add_subplot(gs[0, 1])
    interior = cv2.erode(slab.astype(np.uint8), np.ones((65, 65), np.uint8)) > 0
    rz_vis = np.where(interior, rz_n, 0.0)
    ax_b.imshow(rz_vis, cmap="inferno", vmin=0.0, vmax=1.25)
    if ws_polys:
        pc_w = PolyCollection(ws_polys, facecolors="none", edgecolors="#ffffff", linewidths=1.1, linestyles="--", alpha=0.75)
        ax_b.add_collection(pc_w)
    if vor_polys:
        pc_v2 = PolyCollection(vor_polys, facecolors="none", edgecolors="#00e5ff", linewidths=1.5, alpha=0.9)
        ax_b.add_collection(pc_v2)
    ax_b.set_xlim(600, 1490)
    ax_b.set_ylim(890, 40)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.set_title(
        f"B. Pure 3D Hessian Ridges (Voronoi cyan vs Watershed dashed, n={ws_m['n_interior_cells']})",
        fontweight="bold",
        loc="left",
    )

    # Panel C: Angle Dev vs Edge CV
    ax_c = fig.add_subplot(gs[1, 0])
    palette = {
        "M1_Poisson_CSR": ("#7f7f7f", "o", "Poisson Voronoi (CSR)"),
        "M2_HardCore_Voronoi": ("#d95f02", "s", "Hard-Core Inhibition"),
        "M3_Lloyd_CVT": ("#1b9e77", "^", "Lloyd Relaxation (CVT)"),
        "M4_Perturbed_Hex": ("#386cb0", "P", "Noisy Hex Lattice"),
        "M5_Cumulative_Drift_Hex": ("#e7298a", "X", "Cumulative-Drift Hex"),
    }
    ax_c.axhspan(l1.BAUCON_ANG_DEV_DEG - 1.5, l1.BAUCON_ANG_DEV_DEG + 1.5, color="#ffd92f", alpha=0.25)
    ax_c.axhline(l1.BAUCON_ANG_DEV_DEG, color="#b38600", linestyle="--", linewidth=1.3, label="Baucon et al. (2026) (8.5°)")
    for mkey, (col, mk, lbl) in palette.items():
        sub = l1_sum[l1_sum["model"] == mkey]
        ax_c.plot(sub["edge_cv_mean"], sub["ang_dev_mean"], color=col, linewidth=1.3, alpha=0.8)
        ax_c.scatter(sub["edge_cv_mean"], sub["ang_dev_mean"], color=col, marker=mk, s=48, label=lbl)

    ax_c.scatter(
        [vor_m["within_cell_edge_cv"]],
        [vor_m["mean_abs_ang_dev_deg"]],
        color="#ff0000",
        marker="*",
        s=290,
        edgecolors="black",
        linewidth=1.0,
        zorder=10,
        label=f"Zenodo 10389172 Voronoi Dual (n={vor_m['n_interior_cells']})",
    )
    ax_c.scatter(
        [ws_m["within_cell_edge_cv"]],
        [ws_m["mean_abs_ang_dev_deg"]],
        color="#ff9900",
        marker="D",
        s=115,
        edgecolors="black",
        linewidth=1.0,
        zorder=10,
        label=f"Zenodo 10389172 Direct Watershed (n={ws_m['n_interior_cells']})",
    )
    ax_c.set_xlabel("Within-cell side-length CV")
    ax_c.set_ylabel("Mean |Interior Angle - 120°| (deg)")
    ax_c.set_title("C. Real 3D Paleodictyon vs Null Models (Angle-Length Plane)", fontweight="bold", loc="left")
    ax_c.set_xlim(0.0, 0.52)
    ax_c.set_ylim(0, 29)
    ax_c.grid(alpha=0.22, linestyle=":")
    ax_c.legend(loc="lower right", fontsize=6.6, frameon=True, ncol=2)

    # Panel D: Error Propagation
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax_d.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    for mkey, (col, mk, lbl) in palette.items():
        sub = l1_sum[l1_sum["model"] == mkey]
        ax_d.scatter(sub["morans_i_area_mean"], sub["morans_i_ang_mean"], color=col, marker=mk, s=52, label=lbl)
    if not math.isnan(vor_m["morans_i_area"]) and not math.isnan(vor_m["morans_i_ang_dev"]):
        ax_d.scatter(
            [vor_m["morans_i_area"]],
            [vor_m["morans_i_ang_dev"]],
            color="#ff0000",
            marker="*",
            s=290,
            edgecolors="black",
            linewidth=1.0,
            zorder=10,
            label="3D Voronoi Dual",
        )
    if not math.isnan(ws_m["morans_i_area"]) and not math.isnan(ws_m["morans_i_ang_dev"]):
        ax_d.scatter(
            [ws_m["morans_i_area"]],
            [ws_m["morans_i_ang_dev"]],
            color="#ff9900",
            marker="D",
            s=115,
            edgecolors="black",
            linewidth=1.0,
            zorder=10,
            label="3D Direct Watershed",
        )
    ax_d.set_xlabel("Cell Area Spatial Autocorrelation (Moran's I)")
    ax_d.set_ylabel("Angle-Deviation Spatial Autocorrelation (Moran's I)")
    ax_d.set_title("D. Real Specimen vs Cumulative Drift (Moran's I Plane)", fontweight="bold", loc="left")
    ax_d.grid(alpha=0.22, linestyle=":")
    ax_d.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.suptitle(
        "Benchmark IVb: Pure-3D Hessian Relief Extraction and Spatial Autocorrelation Verification on Eocene Paleodictyon",
        fontsize=11.4,
        fontweight="bold",
        y=0.97,
    )
    out_fig = FIG_DIR / "fig3_paleodictyon_3d_extraction.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_fig}")


def main() -> None:
    arr_path = DERIVED_DIR / "paleodictyon_ortho_arrays.npz"
    data = np.load(arr_path)
    color_rgb = data["color_rgb"]
    z_map = data["z_map"].astype(np.float64)
    slab_bool = data["slab_mask"] > 0
    scale = float(data["scale_px_per_unit"][0])
    H, W = z_map.shape

    interior = cv2.erode(slab_bool.astype(np.uint8), np.ones((65, 65), np.uint8)) > 0
    roi_up = np.zeros((H, W), dtype=bool)
    roi_up[50:420, 800:1470] = True
    roi_up &= interior
    roi_lo = np.zeros((H, W), dtype=bool)
    roi_lo[490:880, 620:1300] = True
    roi_lo &= interior
    patch_roi = roi_up | roi_lo

    # Log 3D Hessian vs RGB texture ridge correlation & 2D autocorrelation lattice peaks
    gray = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    r_z75 = hessian_ridge(z_map, slab_bool, sig=7.5)
    r_g75 = hessian_ridge(-gray, slab_bool, sig=7.5)
    rz_vs_rg_corr = {
        "roi_up": float(np.corrcoef(r_z75[roi_up], r_g75[roi_up])[0, 1]),
        "roi_lo": float(np.corrcoef(r_z75[roi_lo], r_g75[roi_lo])[0, 1]),
        "patch_roi": float(np.corrcoef(r_z75[patch_roi], r_g75[patch_roi])[0, 1]),
    }
    autocorr_peaks = {
        "r_z_sig7.5_up": compute_autocorr_peaks(r_z75[80:360, 840:1380]),
        "r_z_sig7.5_lo": compute_autocorr_peaks(r_z75[530:840, 660:1220]),
        "r_g_sig7.5_up": compute_autocorr_peaks(r_g75[80:360, 840:1380]),
        "r_g_sig7.5_lo": compute_autocorr_peaks(r_g75[530:840, 660:1220]),
    }

    primary = run_hessian_extraction(z_map, slab_bool, patch_roi, scale, sig=7.5, min_d=52)
    sens = run_hessian_extraction(z_map, slab_bool, patch_roi, scale, sig=6.5, min_d=48)

    out_payload = {
        "specimen": "Zenodo 10389172 Eocene Zumaya Paleodictyon isp. (slab 2 mm tunnel width)",
        "primary_params": primary["params"],
        "voronoi_dual": primary["voronoi_dual"],
        "direct_watershed": primary["direct_watershed"],
        "sensitivity_sig65_d48": {
            "params": sens["params"],
            "voronoi_dual": sens["voronoi_dual"],
            "direct_watershed": sens["direct_watershed"],
        },
        "r_z_vs_r_g_corr": rz_vs_rg_corr,
        "autocorr_peaks": autocorr_peaks,
    }

    out_json = DERIVED_DIR / "phase2a_paleodictyon_3d_metrics.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2, ensure_ascii=False)
    print("Saved metrics ->", out_json)

    for tag, sub in [("voronoi_dual", primary["voronoi_dual"]), ("direct_watershed", primary["direct_watershed"]), ("sens_voronoi_65_48", sens["voronoi_dual"])]:
        print(f"=== {tag} ===")
        for k in [
            "n_interior_cells", "n_adj_edges", "hex_fraction", "mean_abs_ang_dev_deg",
            "sd_abs_ang_dev_deg", "hex_mean_abs_ang_dev_deg", "within_cell_edge_cv",
            "morans_i_area", "morans_i_ang_dev", "vertex_adj_angle_corr",
            "hop_drift_slope", "side_counts", "median_edge_px",
        ]:
            print(f"  {k:26s}: {sub.get(k)}")

    make_fig3(color_rgb, slab_bool, primary)


if __name__ == "__main__":
    main()
