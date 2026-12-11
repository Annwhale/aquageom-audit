"""
Benchmark IV module: zero-kinematics static cellular lattice null models (M1-M5),
multi-metric spatial autocorrelation / trivalent vertex diagnostics, and pure-3D
Hessian ridge curvature decoupled from surface staining.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import Voronoi


def _polygon_area_and_centroid(poly: np.ndarray) -> Tuple[float, np.ndarray]:
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = 0.5 * float(np.sum(cross))
    if abs(area) < 1e-14:
        return 0.0, poly.mean(axis=0)
    cx = float(np.sum((x + x2) * cross) / (6.0 * area))
    cy = float(np.sum((y + y2) * cross) / (6.0 * area))
    return abs(area), np.array([cx, cy], dtype=float)


def _clean_polygon_vertices(poly: np.ndarray, min_edge: float = 1e-7) -> np.ndarray:
    if len(poly) < 3:
        return poly
    keep = [poly[0]]
    for pt in poly[1:]:
        if np.linalg.norm(pt - keep[-1]) > min_edge:
            keep.append(pt)
    if len(keep) > 2 and np.linalg.norm(keep[0] - keep[-1]) <= min_edge:
        keep.pop()
    return np.asarray(keep, dtype=float)


def polygon_geometry(poly: np.ndarray) -> Optional[Dict]:
    """Compute side count, area, interior angles, mean |theta-120|, and edge CV."""
    poly = _clean_polygon_vertices(np.asarray(poly, dtype=float))
    n = len(poly)
    if n < 3:
        return None
    x, y = poly[:, 0], poly[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0:
        poly = poly[::-1]
    if abs(signed_area) < 1e-12:
        return None

    edges = np.roll(poly, -1, axis=0) - poly
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1e-9):
        return None

    angles = []
    for k in range(n):
        v_prev = poly[k - 1] - poly[k]
        v_next = poly[(k + 1) % n] - poly[k]
        n1, n2 = np.linalg.norm(v_prev), np.linalg.norm(v_next)
        cos_t = np.clip(float(np.dot(v_prev, v_next)) / (n1 * n2), -1.0, 1.0)
        angles.append(math.degrees(math.acos(cos_t)))
    angles_arr = np.asarray(angles, dtype=float)
    abs_dev = np.abs(angles_arr - 120.0)
    mean_len = float(np.mean(lengths))
    edge_cv = float(np.std(lengths, ddof=1) / mean_len) if n > 1 and mean_len > 0 else 0.0
    area, centroid = _polygon_area_and_centroid(poly)

    return {
        "n_sides": n,
        "area": float(area),
        "centroid": centroid,
        "lengths": lengths,
        "angles": angles_arr,
        "mean_edge": mean_len,
        "edge_cv": edge_cv,
        "mean_abs_ang_dev": float(np.mean(abs_dev)),
        "vertices": poly,
    }


def morans_i(values: np.ndarray, adj_pairs: List[Tuple[int, int]]) -> float:
    """Compute binary-weighted global Moran's I across an undirected cell adjacency graph."""
    n = len(values)
    if n < 5 or len(adj_pairs) == 0:
        return float("nan")
    z = np.asarray(values, dtype=float) - float(np.mean(values))
    denom = float(np.sum(z ** 2))
    if denom < 1e-18:
        return 0.0
    num = 0.0
    w_sum = 0.0
    for u, v in adj_pairs:
        num += 2.0 * float(z[u] * z[v])
        w_sum += 2.0
    return float((n / w_sum) * (num / denom)) if w_sum > 0 else float("nan")


def _reflected_voronoi_cells(points: np.ndarray, box_size: float = 1.0) -> Tuple[List[np.ndarray], List[Tuple[int, int]], np.ndarray]:
    n = len(points)
    margin = 0.35 * box_size
    all_pts = [points]
    left = points[:, 0] < margin
    right = points[:, 0] > (box_size - margin)
    bot = points[:, 1] < margin
    top = points[:, 1] > (box_size - margin)

    def _add(mask: np.ndarray, fx, fy) -> None:
        if np.any(mask):
            p = points[mask].copy()
            p[:, 0] = fx(p[:, 0])
            p[:, 1] = fy(p[:, 1])
            all_pts.append(p)

    _add(left, lambda x: -x, lambda y: y)
    _add(right, lambda x: 2 * box_size - x, lambda y: y)
    _add(bot, lambda x: x, lambda y: -y)
    _add(top, lambda x: x, lambda y: 2 * box_size - y)
    _add(left & bot, lambda x: -x, lambda y: -y)
    _add(left & top, lambda x: -x, lambda y: 2 * box_size - y)
    _add(right & bot, lambda x: 2 * box_size - x, lambda y: -y)
    _add(right & top, lambda x: 2 * box_size - x, lambda y: 2 * box_size - y)

    vor = Voronoi(np.vstack(all_pts))
    cells: List[np.ndarray] = []
    int_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or len(reg) < 3:
            cells.append(np.empty((0, 2)))
            continue
        poly = vor.vertices[reg]
        c = poly.mean(axis=0)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))]
        poly = np.clip(poly, 0.0, box_size)
        cells.append(poly)
        _, cent = _polygon_area_and_centroid(poly)
        if (
            0.15 * box_size <= cent[0] <= 0.85 * box_size
            and 0.15 * box_size <= cent[1] <= 0.85 * box_size
            and np.all((poly[:, 0] >= 0.02 * box_size) & (poly[:, 0] <= 0.98 * box_size) & (poly[:, 1] >= 0.02 * box_size) & (poly[:, 1] <= 0.98 * box_size))
        ):
            int_mask[i] = True

    edges = [(int(p1), int(p2)) for p1, p2 in vor.ridge_points if p1 < n and p2 < n]
    return cells, edges, int_mask


def _build_hex_sheet(nx: int = 16, ny: int = 16, L: float = 1.0):
    sqrt3 = math.sqrt(3.0)
    v_dict: Dict[Tuple[int, int], int] = {}
    verts: List[np.ndarray] = []
    cells_v: List[List[int]] = []
    cell_grid: List[Tuple[int, int]] = []

    def get_v(pt: np.ndarray) -> int:
        key = (int(round(pt[0] * 1e5)), int(round(pt[1] * 1e5)))
        if key not in v_dict:
            v_dict[key] = len(verts)
            verts.append(pt.copy())
        return v_dict[key]

    offs = np.array([[L * math.cos(math.radians(30 + 60 * k)), L * math.sin(math.radians(30 + 60 * k))] for k in range(6)])
    for r in range(ny):
        for c in range(nx):
            cx = (c + 0.5 * (r % 2)) * sqrt3 * L
            cy = r * 1.5 * L
            center = np.array([cx, cy])
            cells_v.append([get_v(center + offs[k]) for k in range(6)])
            cell_grid.append((r, c))

    edge_to_cells: Dict[Tuple[int, int], List[int]] = {}
    for cid, vids in enumerate(cells_v):
        for k in range(6):
            a, b = vids[k], vids[(k + 1) % 6]
            edge_to_cells.setdefault((min(a, b), max(a, b)), []).append(cid)
    adj_pairs = [(cl[0], cl[1]) for cl in edge_to_cells.values() if len(cl) == 2]
    interior_mask = np.array([(1 <= r <= ny - 2) and (1 <= c <= nx - 2) for r, c in cell_grid])
    return np.asarray(verts, dtype=float), cells_v, adj_pairs, interior_mask


def _filter_interior(polys: List[np.ndarray], adj_all: List[Tuple[int, int]], interior_mask: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    idx_map: Dict[int, int] = {}
    int_polys: List[np.ndarray] = []
    for orig_i, ok in enumerate(interior_mask):
        if ok and len(polys[orig_i]) >= 3:
            idx_map[orig_i] = len(int_polys)
            int_polys.append(polys[orig_i])
    adj_int = []
    seen = set()
    for u, v in adj_all:
        if u in idx_map and v in idx_map:
            iu, iv = idx_map[u], idx_map[v]
            if iu != iv:
                pair = (min(iu, iv), max(iu, iv))
                if pair not in seen:
                    seen.add(pair)
                    adj_int.append(pair)
    return int_polys, adj_int


def generate_static_lattice(
    model_name: str,
    param: float = 0.0,
    n_sites: int = 300,
    seed: int = 20261202,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """Generate interior polygons and adjacency pairs for static null models M1-M5."""
    rng = np.random.default_rng(seed)
    box = 1.0

    if model_name == "M1_Poisson_CSR":
        pts = rng.uniform(0.0, box, size=(n_sites, 2))
        cells, adj, int_mask = _reflected_voronoi_cells(pts, box_size=box)
        return _filter_interior(cells, adj, int_mask)

    if model_name == "M2_HardCore_Voronoi":
        phi = float(param) if param > 0 else 0.50
        r_min = math.sqrt((4.0 * phi * (box ** 2)) / (math.pi * n_sites))
        pts = rng.uniform(0.0, box, size=(n_sites, 2))
        for step in range(300):
            r_cur = r_min * min(1.0, (step + 20) / 180.0)
            diff = pts[:, None, :] - pts[None, :, :]
            dist2 = np.sum(diff ** 2, axis=2) + np.eye(n_sites) * 10.0
            if np.any(dist2 < r_cur ** 2):
                ii, jj = np.where(np.triu(dist2 < r_cur ** 2, 1))
                for i, j in zip(ii, jj):
                    v = pts[i] - pts[j]
                    d = float(np.linalg.norm(v))
                    if d < 1e-12:
                        v = rng.normal(size=2)
                        d = float(np.linalg.norm(v))
                    push = 0.55 * (r_cur - d) * (v / d)
                    pts[i] += push
                    pts[j] -= push
            pts = np.clip(pts, 0.01 * box, 0.99 * box)
        cells, adj, int_mask = _reflected_voronoi_cells(pts, box_size=box)
        return _filter_interior(cells, adj, int_mask)

    if model_name == "M3_Lloyd_CVT":
        n_iters = max(1, int(round(param))) if param > 0 else 20
        pts = rng.uniform(0.0, box, size=(n_sites, 2))
        for _ in range(n_iters):
            cells, _, _ = _reflected_voronoi_cells(pts, box_size=box)
            new_pts = pts.copy()
            for i, poly in enumerate(cells):
                if len(poly) >= 3:
                    _, cent = _polygon_area_and_centroid(poly)
                    new_pts[i] = np.clip(cent, 1e-4, box - 1e-4)
            pts = new_pts
        cells, adj, int_mask = _reflected_voronoi_cells(pts, box_size=box)
        return _filter_interior(cells, adj, int_mask)

    side = max(10, int(round(math.sqrt(n_sites))))
    L = 1.0
    if model_name == "M4_Perturbed_Hex":
        sigma_rel = float(param) if param > 0 else 0.08
        verts, cells_v, adj_pairs, int_mask = _build_hex_sheet(nx=side, ny=side, L=L)
        verts_p = verts + rng.normal(0.0, sigma_rel * L, size=verts.shape)
        polys = [verts_p[vids] for vids in cells_v]
        return _filter_interior(polys, adj_pairs, int_mask)

    if model_name == "M5_Cumulative_Drift":
        sigma_deg = float(param) if param > 0 else 6.0
        verts_ideal, cells_v, adj_pairs, int_mask = _build_hex_sheet(nx=side, ny=side, L=L)
        sigma_rad = math.radians(sigma_deg)
        sqrt3 = math.sqrt(3.0)
        dx_step, dy_step = 0.5 * sqrt3 * L, 0.5 * L
        ix_arr = np.round(verts_ideal[:, 0] / dx_step).astype(int)
        iy_arr = np.round(verts_ideal[:, 1] / dy_step).astype(int)
        ix_min, iy_min = int(ix_arr.min()), int(iy_arr.min())
        nx_g = int(ix_arr.max()) - ix_min + 1
        ny_g = int(iy_arr.max()) - iy_min + 1
        step_sig_theta = sigma_rad / math.sqrt(2.5)
        step_sig_logL = 0.65 * step_sig_theta

        theta_field = np.zeros((ny_g, nx_g))
        shear_field = np.zeros((ny_g, nx_g))
        logL_field = np.zeros((ny_g, nx_g))
        for j in range(nx_g):
            for i in range(ny_g):
                if i == 0 and j == 0:
                    continue
                pt, ps, pl = [], [], []
                if i > 0:
                    pt.append(theta_field[i - 1, j])
                    ps.append(shear_field[i - 1, j])
                    pl.append(logL_field[i - 1, j])
                if j > 0:
                    pt.append(theta_field[i, j - 1])
                    ps.append(shear_field[i, j - 1])
                    pl.append(logL_field[i, j - 1])
                div = 1.0 if len(pt) == 1 else 1.0 / math.sqrt(2.0)
                theta_field[i, j] = float(np.mean(pt)) + float(rng.normal(0.0, step_sig_theta * div))
                shear_field[i, j] = float(np.mean(ps)) + float(rng.normal(0.0, 0.7 * step_sig_theta * div))
                logL_field[i, j] = float(np.clip(np.mean(pl) + rng.normal(0.0, step_sig_logL * div), -0.45, 0.45))

        pos_grid = np.zeros((ny_g, nx_g, 2))
        for i in range(ny_g):
            for j in range(nx_g):
                if i == 0 and j == 0:
                    continue
                cands = []
                if j > 0:
                    t = theta_field[i, j]
                    sc = math.exp(logL_field[i, j])
                    cands.append(pos_grid[i, j - 1] + sc * dx_step * np.array([math.cos(t), math.sin(t)]))
                if i > 0:
                    t = theta_field[i, j] + shear_field[i, j]
                    sc = math.exp(logL_field[i, j])
                    cands.append(pos_grid[i - 1, j] + sc * dy_step * np.array([-math.sin(t), math.cos(t)]))
                pos_grid[i, j] = np.mean(cands, axis=0) + rng.normal(0.0, 0.015 * L, size=2)

        verts_d = np.array([pos_grid[iy - iy_min, ix - ix_min] for ix, iy in zip(ix_arr, iy_arr)])
        polys = [verts_d[vids] for vids in cells_v]
        return _filter_interior(polys, adj_pairs, int_mask)

    raise ValueError(f"Unknown static lattice model: {model_name}")


def compute_lattice_diagnostics(
    polygons: List[np.ndarray],
    adjacency: List[Tuple[int, int]],
    vertex_tol: float = 1e-4,
) -> Dict:
    """Evaluate hexagonal purity, |theta-120|, edge CV, Moran's I, and shared-vertex r_vtx."""
    geoms = []
    idx_map: Dict[int, int] = {}
    for idx, poly in enumerate(polygons):
        g = polygon_geometry(poly)
        if g is not None:
            idx_map[idx] = len(geoms)
            geoms.append(g)

    adj_mapped = [(idx_map[u], idx_map[v]) for u, v in adjacency if u in idx_map and v in idx_map and idx_map[u] != idx_map[v]]
    all_ang_devs = np.concatenate([np.abs(g["angles"] - 120.0) for g in geoms])
    all_edge_cvs = np.array([g["edge_cv"] for g in geoms], dtype=float)
    hex_frac = sum(1 for g in geoms if g["n_sides"] == 6) / max(1, len(geoms))

    areas = np.array([g["area"] for g in geoms], dtype=float)
    cell_ang = np.array([g["mean_abs_ang_dev"] for g in geoms], dtype=float)
    mi_area = morans_i(areas, adj_mapped)
    mi_ang = morans_i(cell_ang, adj_mapped)

    # Trivalent vertex angle correlation
    v_map: Dict[Tuple[int, int], List[float]] = {}
    scale = 1.0 / vertex_tol
    for g in geoms:
        for pt, ang in zip(g["vertices"], g["angles"]):
            key = (int(round(pt[0] * scale)), int(round(pt[1] * scale)))
            v_map.setdefault(key, []).append(float(ang))

    a1, a2 = [], []
    for angs in v_map.values():
        if len(angs) == 3:
            for i in range(3):
                for j in range(i + 1, 3):
                    a1.append(angs[i])
                    a2.append(angs[j])
    r_vtx = float(np.corrcoef(a1, a2)[0, 1]) if len(a1) >= 10 and np.std(a1) > 1e-9 else float("nan")

    return {
        "n_cells": int(len(geoms)),
        "hex_fraction": float(hex_frac),
        "mean_abs_angle_dev_deg": float(np.mean(all_ang_devs)),
        "edge_cv_mean": float(np.mean(all_edge_cvs)),
        "morans_i_area": mi_area,
        "morans_i_ang": mi_ang,
        "shared_vertex_r_vtx": r_vtx,
    }


def compute_hessian_ridge_response(
    z_grid: np.ndarray,
    sigma: float = 7.5,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute pure-3D second-derivative Hessian ridge curvature response on scalar relief."""
    arr = np.asarray(z_grid, dtype=np.float64)
    if valid_mask is None:
        valid_mask = np.isfinite(arr)
    filled = arr.copy()
    # Subtract valid-domain mean datum so discrete Gaussian derivative kernels
    # remain strictly invariant to arbitrary vertical coordinate offsets.
    mean_datum = float(np.nanmean(arr[valid_mask])) if np.any(valid_mask) else 0.0
    filled[valid_mask] = filled[valid_mask] - mean_datum
    filled[~valid_mask] = 0.0

    sm = gaussian_filter(filled, sigma)
    gxx = gaussian_filter(sm, 1.0, order=(0, 2))
    gyy = gaussian_filter(sm, 1.0, order=(2, 0))
    gxy = gaussian_filter(sm, 1.0, order=(1, 1))
    tr = gxx + gyy
    det_term = np.sqrt(np.maximum(0.0, (gxx - gyy) ** 2 + 4.0 * (gxy ** 2)))
    lam_min = 0.5 * (tr - det_term)
    resp = np.maximum(0.0, -lam_min) * (sigma ** 2)
    resp[~valid_mask] = 0.0
    return resp
