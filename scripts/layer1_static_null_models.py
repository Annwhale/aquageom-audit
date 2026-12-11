#!/usr/bin/env python3
"""Layer-1 Static Network Null-Model Benchmark vs Baucon et al. (2026) Paleodictyon metrics."""

import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi

BASE_DIR = Path(__file__).resolve().parents[1]
DERIVED_DIR = BASE_DIR / "data" / "derived"
FIG_DIR = BASE_DIR / "figures"
GLB_PATH = BASE_DIR / "data" / "raw" / "zenodo_10389172_paleodictyon" / "8edbb01205df4853be7c48432012b714.glb"

SEED = 20261202
N_REP = 30
BAUCON_ANG_DEV_DEG = 8.5  # Baucon et al. (2026), Earth-Science Reviews 281:105639


def inspect_glb_mesh(path: Path) -> Dict:
    """Parse glTF binary (.glb) JSON chunk without external 3D libraries."""
    if not path.exists():
        return {"exists": False}
    with path.open("rb") as f:
        header = f.read(12)
        magic, version, total_len = struct.unpack("<4sII", header)
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        json_bytes = f.read(chunk_len)
    gltf = json.loads(json_bytes.decode("utf-8"))
    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    total_vertices = 0
    total_triangles = 0
    pos_bounds = []
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" in attrs:
                acc = accessors[attrs["POSITION"]]
                total_vertices += int(acc.get("count", 0))
                if "min" in acc and "max" in acc:
                    pos_bounds.append({"min": acc["min"], "max": acc["max"]})
            if "indices" in prim:
                idx_acc = accessors[prim["indices"]]
                total_triangles += int(idx_acc.get("count", 0)) // 3
    return {
        "exists": True,
        "magic": magic.decode("ascii", errors="replace"),
        "version": version,
        "file_size_bytes": total_len,
        "n_meshes": len(meshes),
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "position_bounds": pos_bounds,
    }


def reflected_voronoi_cells(points: np.ndarray, box_size: float = 1.0) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """Compute exact bounded Voronoi cells inside [0, box_size]^2 via boundary mirror reflection."""
    n = len(points)
    margin = 0.35 * box_size
    all_pts = [points]
    all_orig_idx = [np.arange(n)]

    # Mirror across 4 sides and 4 corners for points near boundary
    shifts = []
    left = points[:, 0] < margin
    right = points[:, 0] > (box_size - margin)
    bot = points[:, 1] < margin
    top = points[:, 1] > (box_size - margin)

    def add_mirror(mask: np.ndarray, fx, fy):
        if np.any(mask):
            p = points[mask].copy()
            p[:, 0] = fx(p[:, 0])
            p[:, 1] = fy(p[:, 1])
            all_pts.append(p)
            all_orig_idx.append(np.full(len(p), -1))

    add_mirror(left, lambda x: -x, lambda y: y)
    add_mirror(right, lambda x: 2 * box_size - x, lambda y: y)
    add_mirror(bot, lambda x: x, lambda y: -y)
    add_mirror(top, lambda x: x, lambda y: 2 * box_size - y)
    add_mirror(left & bot, lambda x: -x, lambda y: -y)
    add_mirror(left & top, lambda x: -x, lambda y: 2 * box_size - y)
    add_mirror(right & bot, lambda x: 2 * box_size - x, lambda y: -y)
    add_mirror(right & top, lambda x: 2 * box_size - x, lambda y: 2 * box_size - y)

    pts_ext = np.vstack(all_pts)
    vor = Voronoi(pts_ext)

    cells: List[np.ndarray] = []
    for i in range(n):
        reg_idx = vor.point_region[i]
        reg = vor.regions[reg_idx]
        if -1 in reg or len(reg) < 3:
            cells.append(np.empty((0, 2)))
            continue
        poly = vor.vertices[reg]
        # Sort vertices CCW around centroid
        c = poly.mean(axis=0)
        ang = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
        poly = poly[np.argsort(ang)]
        # Clip small numerical overshoot to [0, box_size]
        poly = np.clip(poly, 0.0, box_size)
        cells.append(poly)

    # Extract interior ridge neighbor pairs (only original points)
    edges = []
    for p1, p2 in vor.ridge_points:
        if p1 < n and p2 < n:
            edges.append((int(p1), int(p2)))
    return cells, edges


def polygon_area_and_centroid(poly: np.ndarray) -> Tuple[float, np.ndarray]:
    x = poly[:, 0]
    y = poly[:, 1]
    x2 = np.roll(x, -1)
    y2 = np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = 0.5 * np.sum(cross)
    if abs(area) < 1e-14:
        return 0.0, poly.mean(axis=0)
    cx = np.sum((x + x2) * cross) / (6.0 * area)
    cy = np.sum((y + y2) * cross) / (6.0 * area)
    return abs(area), np.array([cx, cy])


def clean_polygon_vertices(poly: np.ndarray, min_edge: float = 1e-7) -> np.ndarray:
    """Remove duplicate/zero-length consecutive vertices while preserving polygon shape."""
    if len(poly) < 3:
        return poly
    keep = [poly[0]]
    for pt in poly[1:]:
        if np.linalg.norm(pt - keep[-1]) > min_edge:
            keep.append(pt)
    if len(keep) > 2 and np.linalg.norm(keep[0] - keep[-1]) <= min_edge:
        keep.pop()
    return np.array(keep)


def polygon_geometry(poly: np.ndarray) -> Optional[Dict]:
    poly = clean_polygon_vertices(poly)
    n = len(poly)
    if n < 3:
        return None
    # Ensure CCW orientation
    x, y = poly[:, 0], poly[:, 1]
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if signed_area < 0:
        poly = poly[::-1]
    area = abs(signed_area)
    if area < 1e-12:
        return None

    edges = np.roll(poly, -1, axis=0) - poly
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1e-9):
        return None

    angles = []
    for k in range(n):
        v_prev = poly[k - 1] - poly[k]
        v_next = poly[(k + 1) % n] - poly[k]
        n1 = np.linalg.norm(v_prev)
        n2 = np.linalg.norm(v_next)
        cos_t = np.clip(np.dot(v_prev, v_next) / (n1 * n2), -1.0, 1.0)
        angles.append(math.degrees(math.acos(cos_t)))
    angles_arr = np.array(angles)
    abs_dev = np.abs(angles_arr - 120.0)
    mean_len = float(np.mean(lengths))
    edge_cv = float(np.std(lengths, ddof=1) / mean_len) if n > 1 and mean_len > 0 else 0.0
    _, centroid = polygon_area_and_centroid(poly)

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
    """Compute binary-weighted global Moran's I on an undirected cell adjacency graph."""
    n = len(values)
    if n < 5 or len(adj_pairs) == 0:
        return float("nan")
    z = values - np.mean(values)
    denom = float(np.sum(z ** 2))
    if denom < 1e-18:
        return 0.0
    num = 0.0
    W = 0.0
    for u, v in adj_pairs:
        num += 2.0 * z[u] * z[v]
        W += 2.0
    if W == 0:
        return float("nan")
    return float((n / W) * (num / denom))


def compute_shared_vertex_and_neighbor_metrics(
    cell_geoms: List[Dict], adj_pairs: List[Tuple[int, int]], tol: float = 1e-5
) -> Tuple[float, float]:
    """Compute (1) adjacent-angle Pearson correlation at trivalent vertices, (2) neighbor-cell |dev| correlation."""
    # Group vertex angles by quantized vertex coordinate
    v_map: Dict[Tuple[int, int], List[float]] = {}
    scale = 1.0 / tol
    for g in cell_geoms:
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
    if len(a1) >= 10 and np.std(a1) > 1e-9 and np.std(a2) > 1e-9:
        r_vtx = float(np.corrcoef(a1, a2)[0, 1])
    else:
        r_vtx = float("nan")

    if len(adj_pairs) >= 10:
        d1 = np.array([cell_geoms[u]["mean_abs_ang_dev"] for u, v in adj_pairs])
        d2 = np.array([cell_geoms[v]["mean_abs_ang_dev"] for u, v in adj_pairs])
        if np.std(d1) > 1e-9 and np.std(d2) > 1e-9:
            r_cell = float(np.corrcoef(d1, d2)[0, 1])
        else:
            r_cell = 0.0
    else:
        r_cell = float("nan")
    return r_vtx, r_cell


def rigid_align_2d(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Find optimal rotation+translation+uniform-scale mapping src -> dst via Kabsch."""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    s0 = src - src_c
    d0 = dst - dst_c
    norm_s = np.sum(s0 ** 2)
    if norm_s < 1e-18:
        return np.eye(2), dst_c - src_c, 1.0
    H = s0.T @ d0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    scale = float(np.sum(S) / norm_s)
    return R, dst_c, scale


def hop_distance_lattice_drift(
    centroids: np.ndarray,
    ideal_coords: np.ndarray,
    adj_list: List[List[int]],
    anchor_idx: int,
    max_hop: int = 5,
) -> Dict[int, float]:
    """Align ideal hex lattice on h<=1 patch around anchor_idx, then evaluate RMSD(h)/a_0 for h=1..5."""
    n = len(centroids)
    dists = np.full(n, -1, dtype=int)
    dists[anchor_idx] = 0
    q = [anchor_idx]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        if dists[u] >= max_hop:
            continue
        for v in adj_list[u]:
            if dists[v] == -1:
                dists[v] = dists[u] + 1
                q.append(v)

    patch_mask = (dists >= 0) & (dists <= 1)
    if np.sum(patch_mask) < 4:
        return {h: float("nan") for h in range(1, max_hop + 1)}

    src = ideal_coords[patch_mask]
    dst = centroids[patch_mask]
    src_c = src.mean(axis=0)
    R, dst_c, scale = rigid_align_2d(src, dst)
    pred_all = scale * ((ideal_coords - src_c) @ R.T) + dst_c

    # Local unit lattice spacing from h=1 neighbors
    h1_mask = dists == 1
    a0 = float(np.mean(np.linalg.norm(centroids[h1_mask] - centroids[anchor_idx], axis=1)))
    if a0 < 1e-12:
        return {h: float("nan") for h in range(1, max_hop + 1)}

    out = {}
    for h in range(1, max_hop + 1):
        m = dists == h
        if np.sum(m) == 0:
            out[h] = float("nan")
        else:
            rmsd = float(np.sqrt(np.mean(np.sum((centroids[m] - pred_all[m]) ** 2, axis=1))))
            out[h] = rmsd / a0
    return out


def bfs_hex_ideal_coords(
    polys: List[np.ndarray],
    centroids: np.ndarray,
    adj_list: List[List[int]],
    anchor_idx: int,
) -> Optional[np.ndarray]:
    """Assign ideal axial hex coordinates (q, r) to a connected 6-sided patch via BFS for Voronoi models."""
    n = len(centroids)
    # Unit directions in ideal hex dual (spaced by 60 deg)
    dirs = np.array([[math.cos(k * math.pi / 3.0), math.sin(k * math.pi / 3.0)] for k in range(6)])
    assigned = np.full(n, False)
    ideal = np.zeros((n, 2), dtype=float)

    # Anchor cell must have 6 neighbors
    if len(polys[anchor_idx]) != 6 or len(adj_list[anchor_idx]) != 6:
        return None

    # Order anchor neighbors by angle around anchor_idx
    vecs = centroids[adj_list[anchor_idx]] - centroids[anchor_idx]
    angs = np.arctan2(vecs[:, 1], vecs[:, 0])
    order = np.argsort(angs)
    # Align dir 0 with first neighbor
    base_angle = angs[order[0]]
    ideal[anchor_idx] = np.array([0.0, 0.0])
    assigned[anchor_idx] = True

    queue = [anchor_idx]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj_list[u]:
            if assigned[v] or len(polys[v]) != 6:
                continue
            dv = centroids[v] - centroids[u]
            ang = math.atan2(dv[1], dv[0]) - base_angle
            k_best = int(round(ang / (math.pi / 3.0))) % 6
            cand = ideal[u] + dirs[k_best]
            # Check consistency if neighbor already placed
            ideal[v] = cand
            assigned[v] = True
            queue.append(v)

    # Mask unassigned cells to NaN
    ideal[~assigned] = np.nan
    return ideal


def evaluate_mesh(
    polys: List[np.ndarray],
    adj_pairs_all: List[Tuple[int, int]],
    interior_mask: np.ndarray,
    ideal_coords_all: Optional[np.ndarray] = None,
    tol: float = 1e-5,
) -> Dict:
    """Evaluate all Layer-1 metrics on interior cells only."""
    idx_map = {}
    cell_geoms = []
    for orig_i, ok in enumerate(interior_mask):
        if not ok:
            continue
        g = polygon_geometry(polys[orig_i])
        if g is not None:
            idx_map[orig_i] = len(cell_geoms)
            cell_geoms.append(g)

    n_int = len(cell_geoms)
    adj_int = []
    seen = set()
    for u, v in adj_pairs_all:
        if u in idx_map and v in idx_map:
            iu, iv = idx_map[u], idx_map[v]
            if iu != iv:
                pair = (min(iu, iv), max(iu, iv))
                if pair not in seen:
                    seen.add(pair)
                    adj_int.append(pair)

    adj_list: List[List[int]] = [[] for _ in range(n_int)]
    for u, v in adj_int:
        adj_list[u].append(v)
        adj_list[v].append(u)

    all_ang_devs = np.concatenate([np.abs(g["angles"] - 120.0) for g in cell_geoms])
    all_edge_cvs = np.array([g["edge_cv"] for g in cell_geoms])
    hex_geoms = [g for g in cell_geoms if g["n_sides"] == 6]
    hex_frac = len(hex_geoms) / max(1, n_int)

    hex_ang_devs = (
        np.concatenate([np.abs(g["angles"] - 120.0) for g in hex_geoms]) if hex_geoms else np.array([np.nan])
    )
    hex_edge_cvs = np.array([g["edge_cv"] for g in hex_geoms]) if hex_geoms else np.array([np.nan])

    areas = np.array([g["area"] for g in cell_geoms])
    mean_edges = np.array([g["mean_edge"] for g in cell_geoms])
    cell_ang_devs = np.array([g["mean_abs_ang_dev"] for g in cell_geoms])

    mi_area = morans_i(areas, adj_int)
    mi_edge = morans_i(mean_edges, adj_int)
    mi_ang = morans_i(cell_ang_devs, adj_int)

    r_vtx, r_cell = compute_shared_vertex_and_neighbor_metrics(cell_geoms, adj_int, tol=tol)

    # Hop-distance lattice drift around 5 well-centered interior anchors
    centroids = np.array([g["centroid"] for g in cell_geoms])
    center_xy = centroids.mean(axis=0)
    dist_center = np.linalg.norm(centroids - center_xy, axis=1)
    anchor_cands = np.argsort(dist_center)[:10]

    hop_vals = {h: [] for h in range(1, 6)}
    if ideal_coords_all is not None:
        ideal_int = np.array([ideal_coords_all[orig_i] for orig_i, ok in enumerate(interior_mask) if orig_i in idx_map])
        for anc in anchor_cands[:5]:
            hd = hop_distance_lattice_drift(centroids, ideal_int, adj_list, int(anc), max_hop=5)
            for h in range(1, 6):
                if not math.isnan(hd[h]):
                    hop_vals[h].append(hd[h])
    else:
        for anc in anchor_cands:
            if cell_geoms[anc]["n_sides"] != 6 or len(adj_list[anc]) != 6:
                continue
            ideal_bfs = bfs_hex_ideal_coords([g["vertices"] for g in cell_geoms], centroids, adj_list, int(anc))
            if ideal_bfs is None:
                continue
            # Restrict adj_list to assigned 6-sided cells
            valid_adj = [
                [v for v in adj_list[u] if not np.any(np.isnan(ideal_bfs[v]))] if not np.any(np.isnan(ideal_bfs[u])) else []
                for u in range(n_int)
            ]
            hd = hop_distance_lattice_drift(centroids, ideal_bfs, valid_adj, int(anc), max_hop=5)
            for h in range(1, 6):
                if not math.isnan(hd[h]):
                    hop_vals[h].append(hd[h])
            if len(hop_vals[5]) >= 3:
                break

    hop_mean = {h: float(np.mean(hop_vals[h])) if hop_vals[h] else float("nan") for h in range(1, 6)}
    if not math.isnan(hop_mean[1]) and not math.isnan(hop_mean[5]):
        hs = np.array([h for h in range(1, 6) if not math.isnan(hop_mean[h])], dtype=float)
        ys = np.array([hop_mean[int(h)] for h in hs], dtype=float)
        drift_slope = float(np.polyfit(hs, ys, 1)[0]) if len(hs) >= 3 else float("nan")
    else:
        drift_slope = float("nan")

    cv_all = float(np.mean(all_edge_cvs))
    return {
        "n_interior_cells": n_int,
        "hex_fraction": float(hex_frac),
        "mean_abs_ang_dev_deg": float(np.mean(all_ang_devs)),
        "sd_abs_ang_dev_deg": float(np.std(all_ang_devs, ddof=1)),
        "hex_mean_abs_ang_dev_deg": float(np.nanmean(hex_ang_devs)),
        "within_cell_edge_cv": cv_all,
        "hex_within_cell_edge_cv": float(np.nanmean(hex_edge_cvs)),
        "edge_sd_at_L5_mm": 5.0 * cv_all,
        "edge_sd_at_L10_mm": 10.0 * cv_all,
        "morans_i_area": mi_area,
        "morans_i_mean_edge": mi_edge,
        "morans_i_ang_dev": mi_ang,
        "vertex_adj_angle_corr": r_vtx,
        "neighbor_cell_ang_dev_corr": r_cell,
        "hop1_rmsd": hop_mean[1],
        "hop2_rmsd": hop_mean[2],
        "hop3_rmsd": hop_mean[3],
        "hop4_rmsd": hop_mean[4],
        "hop5_rmsd": hop_mean[5],
        "hop_drift_slope": drift_slope,
    }


def generate_hardcore_points(n: int, phi: float, rng: np.random.Generator, box: float = 1.0) -> np.ndarray:
    """Generate hard-core non-overlapping points in [0, box]^2 at disk packing fraction phi."""
    r_min = math.sqrt((4.0 * phi * (box ** 2)) / (math.pi * n))
    if phi <= 0.50:
        # Pure Random Sequential Inhibition (RSA)
        pts = []
        attempts = 0
        max_attempts = n * 2000
        while len(pts) < n and attempts < max_attempts:
            attempts += 1
            cand = rng.uniform(0.0, box, size=2)
            if not pts:
                pts.append(cand)
            else:
                arr = np.array(pts)
                if np.min(np.sum((arr - cand) ** 2, axis=1)) >= (r_min ** 2):
                    pts.append(cand)
        if len(pts) == n:
            return np.array(pts)

    # For dense hard-core fluid (phi = 0.65 > RSA jamming 0.547), equilibrate via collision push-off + thermal jitter
    pts = rng.uniform(0.0, box, size=(n, 2))
    for step in range(400):
        # Gradual disk inflation schedule up to target r_min
        frac = min(1.0, (step + 20) / 220.0)
        r_cur = r_min * frac
        diff = pts[:, None, :] - pts[None, :, :]
        dist2 = np.sum(diff ** 2, axis=2) + np.eye(n) * 10.0
        too_close = dist2 < (r_cur ** 2)
        if np.any(too_close):
            ii, jj = np.where(np.triu(too_close, 1))
            for i, j in zip(ii, jj):
                v = pts[i] - pts[j]
                d = float(np.linalg.norm(v))
                if d < 1e-12:
                    v = rng.normal(size=2)
                    d = float(np.linalg.norm(v))
                push = 0.55 * (r_cur - d) * (v / d)
                pts[i] += push
                pts[j] -= push
        if step < 250:
            pts += rng.normal(0.0, 0.08 * r_min * (1.0 - step / 300.0), size=pts.shape)
        pts = np.clip(pts, 0.01 * box, 0.99 * box)
    return pts


def run_lloyd_iterations(points: np.ndarray, n_iters: int, box: float = 1.0) -> np.ndarray:
    pts = points.copy()
    for _ in range(n_iters):
        cells, _ = reflected_voronoi_cells(pts, box_size=box)
        new_pts = pts.copy()
        for i, poly in enumerate(cells):
            if len(poly) >= 3:
                _, cent = polygon_area_and_centroid(poly)
                new_pts[i] = np.clip(cent, 1e-4, box - 1e-4)
        pts = new_pts
    return pts


def build_hex_sheet_vertices(nx: int = 16, ny: int = 16, L: float = 1.0) -> Tuple[np.ndarray, List[List[int]], np.ndarray, np.ndarray]:
    """Build regular pointy-top hexagonal lattice of nx x ny cells.

    Returns vertex array (V, 2), cell vertex index lists, cell axial/grid ideal centroids, and adjacency list.
    """
    sqrt3 = math.sqrt(3.0)
    # Pointy-top hex center for (row=r, col=c)
    # Center spacing: dx = sqrt3 * L, dy = 1.5 * L, odd rows shifted by +0.5*sqrt3*L
    v_dict: Dict[Tuple[int, int], int] = {}
    verts: List[np.ndarray] = []
    cells_v: List[List[int]] = []
    cell_centers: List[np.ndarray] = []
    cell_grid: List[Tuple[int, int]] = []

    def get_v(pt: np.ndarray) -> int:
        key = (int(round(pt[0] * 1e5)), int(round(pt[1] * 1e5)))
        if key not in v_dict:
            v_dict[key] = len(verts)
            verts.append(pt.copy())
        return v_dict[key]

    # Pointy-top vertices around center: angles 30, 90, 150, 210, 270, 330 deg
    offs = np.array([
        [L * math.cos(math.radians(30 + 60 * k)), L * math.sin(math.radians(30 + 60 * k))]
        for k in range(6)
    ])
    for r in range(ny):
        for c in range(nx):
            cx = (c + 0.5 * (r % 2)) * sqrt3 * L
            cy = r * 1.5 * L
            center = np.array([cx, cy])
            vids = [get_v(center + offs[k]) for k in range(6)]
            cells_v.append(vids)
            cell_centers.append(center)
            cell_grid.append((r, c))

    # Build adjacency from shared edges
    edge_to_cells: Dict[Tuple[int, int], List[int]] = {}
    for cid, vids in enumerate(cells_v):
        for k in range(6):
            a, b = vids[k], vids[(k + 1) % 6]
            e = (min(a, b), max(a, b))
            edge_to_cells.setdefault(e, []).append(cid)
    adj_pairs = []
    for clist in edge_to_cells.values():
        if len(clist) == 2:
            adj_pairs.append((clist[0], clist[1]))

    interior_mask = np.array([(1 <= r <= ny - 2) and (1 <= c <= nx - 2) for r, c in cell_grid])
    return np.array(verts), cells_v, np.array(cell_centers), adj_pairs, interior_mask


def generate_cumulative_drift_hex_vertices(
    nx: int, ny: int, L: float, sigma_theta_deg: float, rng: np.random.Generator
) -> Tuple[np.ndarray, List[List[int]], np.ndarray, List[Tuple[int, int]], np.ndarray]:
    """Model 5: Positive control where local basis vectors accumulate heading/shear/scale drift sequentially across the sheet."""
    verts_ideal, cells_v, centers_ideal, adj_pairs, interior_mask = build_hex_sheet_vertices(nx=nx, ny=ny, L=L)
    sigma_rad = math.radians(sigma_theta_deg)
    # Build a 2D regular triangular grid over bounding box of vertices and propagate metric/basis cumulatively
    # Every vertex in ideal hex sheet lies on integer/half-integer basis of e1=(sqrt3/2, 0.5)*L, e2=(0, 1)*L
    # Even cleaner: assign each vertex its (ix, iy) index in the brick/triangular coordinates:
    # x = ix * (sqrt3/2 * L), y_ideal = iy * (0.5 * L)
    sqrt3 = math.sqrt(3.0)
    dx_step = 0.5 * sqrt3 * L
    dy_step = 0.5 * L
    ix_arr = np.round(verts_ideal[:, 0] / dx_step).astype(int)
    iy_arr = np.round(verts_ideal[:, 1] / dy_step).astype(int)
    ix_min, ix_max = int(ix_arr.min()), int(ix_arr.max())
    iy_min, iy_max = int(iy_arr.min()), int(iy_arr.max())
    nx_g = ix_max - ix_min + 1
    ny_g = iy_max - iy_min + 1

    # Cumulative orientation, shear, and log-scale fields integrated sequentially across grid steps
    # Step scale calibrated per hex cell (2 grid columns, 3 grid rows per cell)
    step_sig_theta = sigma_rad / math.sqrt(2.5)
    step_sig_logL = 0.65 * step_sig_theta

    theta_field = np.zeros((ny_g, nx_g))
    shear_field = np.zeros((ny_g, nx_g))
    logL_field = np.zeros((ny_g, nx_g))

    for j in range(nx_g):
        for i in range(ny_g):
            if i == 0 and j == 0:
                continue
            parents_t, parents_s, parents_l = [], [], []
            if i > 0:
                parents_t.append(theta_field[i - 1, j])
                parents_s.append(shear_field[i - 1, j])
                parents_l.append(logL_field[i - 1, j])
            if j > 0:
                parents_t.append(theta_field[i, j - 1])
                parents_s.append(shear_field[i, j - 1])
                parents_l.append(logL_field[i, j - 1])
            scale_div = 1.0 if len(parents_t) == 1 else 1.0 / math.sqrt(2.0)
            theta_field[i, j] = np.mean(parents_t) + rng.normal(0.0, step_sig_theta * scale_div)
            shear_field[i, j] = np.mean(parents_s) + rng.normal(0.0, 0.7 * step_sig_theta * scale_div)
            logL_field[i, j] = np.clip(
                np.mean(parents_l) + rng.normal(0.0, step_sig_logL * scale_div), -0.45, 0.45
            )

    # Integrate drifted position field sequentially across the grid
    pos_grid = np.zeros((ny_g, nx_g, 2))
    for i in range(ny_g):
        for j in range(nx_g):
            if i == 0 and j == 0:
                continue
            cands = []
            if j > 0:
                t = theta_field[i, j]
                sc = math.exp(logL_field[i, j])
                step_x = sc * dx_step * np.array([math.cos(t), math.sin(t)])
                cands.append(pos_grid[i, j - 1] + step_x)
            if i > 0:
                t = theta_field[i, j] + shear_field[i, j]
                sc = math.exp(logL_field[i, j])
                step_y = sc * dy_step * np.array([-math.sin(t), math.cos(t)])
                cands.append(pos_grid[i - 1, j] + step_y)
            pos_grid[i, j] = np.mean(cands, axis=0) + rng.normal(0.0, 0.015 * L, size=2)

    verts_drifted = np.array([pos_grid[iy - iy_min, ix - ix_min] for ix, iy in zip(ix_arr, iy_arr)])
    return verts_drifted, cells_v, centers_ideal, adj_pairs, interior_mask


def run_benchmark() -> Tuple[pd.DataFrame, Dict]:
    rng = np.random.default_rng(SEED)
    n_voronoi = 360
    box = 1.0
    records = []
    sample_examples = {}

    def record_voronoi(model_name: str, param_label: str, pts_fn, save_sample: bool = False):
        for rep in range(N_REP):
            pts = pts_fn(rep)
            cells, adj_pairs = reflected_voronoi_cells(pts, box_size=box)
            # Interior mask: centroid inside [0.15, 0.85]^2 and all vertices inside [0.02, 0.98]^2
            int_mask = np.zeros(len(cells), dtype=bool)
            for i, p in enumerate(cells):
                if len(p) >= 3:
                    _, cent = polygon_area_and_centroid(p)
                    if (
                        0.15 <= cent[0] <= 0.85
                        and 0.15 <= cent[1] <= 0.85
                        and np.all((p[:, 0] >= 0.02) & (p[:, 0] <= 0.98) & (p[:, 1] >= 0.02) & (p[:, 1] <= 0.98))
                    ):
                        int_mask[i] = True
            res = evaluate_mesh(cells, adj_pairs, int_mask, ideal_coords_all=None, tol=1e-5)
            res.update({"model": model_name, "param": param_label, "rep": rep})
            records.append(res)
            if save_sample and rep == 0:
                sample_examples[f"{model_name} ({param_label})"] = [cells[i] for i in range(len(cells)) if int_mask[i]]

    print("Running Model 1: Poisson Voronoi (CSR)...")
    record_voronoi("M1_Poisson_CSR", "CSR", lambda r: rng.uniform(0.0, box, size=(n_voronoi, 2)), save_sample=True)

    print("Running Model 2: Hard-Core Inhibition Voronoi...")
    for phi in [0.35, 0.50, 0.65]:
        record_voronoi(
            "M2_HardCore_Voronoi",
            f"phi={phi:.2f}",
            lambda r, ph=phi: generate_hardcore_points(n_voronoi, ph, rng, box=box),
            save_sample=(phi == 0.50),
        )

    print("Running Model 3: Lloyd Relaxation (CVT)...")
    for k in [1, 2, 5, 10, 20, 50]:
        record_voronoi(
            "M3_Lloyd_CVT",
            f"k={k}",
            lambda r, kk=k: run_lloyd_iterations(rng.uniform(0.0, box, size=(n_voronoi, 2)), kk, box=box),
            save_sample=(k == 5),
        )

    print("Running Model 3b: Converged Lloyd (k=50) + Seed Jitter...")
    d_bar = 1.0 / math.sqrt(n_voronoi)
    for sig in [0.02, 0.05, 0.08]:
        record_voronoi(
            "M3b_Lloyd50_Jitter",
            f"sigma={sig:.2f}d",
            lambda r, s=sig: np.clip(
                run_lloyd_iterations(rng.uniform(0.0, box, size=(n_voronoi, 2)), 50, box=box)
                + rng.normal(0.0, s * d_bar, size=(n_voronoi, 2)),
                1e-4,
                box - 1e-4,
            ),
            save_sample=(sig == 0.05),
        )

    print("Running Model 4: Locally Perturbed Hex Lattice...")
    verts0, cells_v, centers0, adj_hex, int_hex = build_hex_sheet_vertices(nx=15, ny=15, L=1.0)
    for sig in [0.02, 0.05, 0.08, 0.10, 0.12, 0.15]:
        for rep in range(N_REP):
            v_jit = verts0 + rng.normal(0.0, sig, size=verts0.shape)
            polys = [v_jit[vids] for vids in cells_v]
            res = evaluate_mesh(polys, adj_hex, int_hex, ideal_coords_all=centers0, tol=1e-4)
            res.update({"model": "M4_Perturbed_Hex", "param": f"sigma={sig:.2f}L", "rep": rep})
            records.append(res)
            if sig == 0.08 and rep == 0:
                sample_examples["M4_Perturbed_Hex (sigma=0.08L)"] = [polys[i] for i in range(len(polys)) if int_hex[i]]

    print("Running Model 5: Sequential Cumulative-Drift Hex Walker...")
    for sig_deg in [3.0, 6.0, 9.0]:
        for rep in range(N_REP):
            v_drift, cells_v, centers0, adj_hex, int_hex = generate_cumulative_drift_hex_vertices(
                nx=15, ny=15, L=1.0, sigma_theta_deg=sig_deg, rng=rng
            )
            polys = [v_drift[vids] for vids in cells_v]
            res = evaluate_mesh(polys, adj_hex, int_hex, ideal_coords_all=centers0, tol=1e-4)
            res.update({"model": "M5_Cumulative_Drift_Hex", "param": f"sigma={sig_deg:.0f}deg", "rep": rep})
            records.append(res)
            if sig_deg == 6.0 and rep == 0:
                sample_examples["M5_Cumulative_Drift_Hex (sigma=6deg)"] = [polys[i] for i in range(len(polys)) if int_hex[i]]

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["model", "param"], sort=False)
        .agg(
            n_reps=("rep", "count"),
            n_interior_mean=("n_interior_cells", "mean"),
            hex_fraction_mean=("hex_fraction", "mean"),
            hex_fraction_sd=("hex_fraction", "std"),
            ang_dev_mean=("mean_abs_ang_dev_deg", "mean"),
            ang_dev_sd=("mean_abs_ang_dev_deg", "std"),
            hex_ang_dev_mean=("hex_mean_abs_ang_dev_deg", "mean"),
            edge_cv_mean=("within_cell_edge_cv", "mean"),
            edge_cv_sd=("within_cell_edge_cv", "std"),
            edge_sd_L5mm=("edge_sd_at_L5_mm", "mean"),
            edge_sd_L10mm=("edge_sd_at_L10_mm", "mean"),
            morans_i_area_mean=("morans_i_area", "mean"),
            morans_i_edge_mean=("morans_i_mean_edge", "mean"),
            morans_i_ang_mean=("morans_i_ang_dev", "mean"),
            vertex_adj_corr_mean=("vertex_adj_angle_corr", "mean"),
            neighbor_cell_ang_corr_mean=("neighbor_cell_ang_dev_corr", "mean"),
            hop1_rmsd_mean=("hop1_rmsd", "mean"),
            hop3_rmsd_mean=("hop3_rmsd", "mean"),
            hop5_rmsd_mean=("hop5_rmsd", "mean"),
            hop_drift_slope_mean=("hop_drift_slope", "mean"),
            hop_drift_slope_sd=("hop_drift_slope", "std"),
        )
        .reset_index()
    )

    glb_info = inspect_glb_mesh(GLB_PATH)

    df.to_csv(DERIVED_DIR / "layer1_null_model_raw_runs.csv", index=False)
    summary.to_csv(DERIVED_DIR / "layer1_null_model_summary.csv", index=False)

    payload = {
        "seed": SEED,
        "n_rep": N_REP,
        "baucon_2026_benchmark": {
            "source": "Baucon et al. (2026) Earth-Science Reviews 281:105639",
            "n_landmarks": 1314,
            "mean_abs_angle_deviation_from_120_deg": BAUCON_ANG_DEV_DEG,
            "within_cell_side_variation_mm": 0.5,
            "error_propagation_claim": "Local error correction without inter-cell propagation",
        },
        "paleodictyon_glb_probe": glb_info,
        "summary_rows": summary.to_dict(orient="records"),
    }
    with (DERIVED_DIR / "layer1_null_model_results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    make_figure(summary, sample_examples)
    return summary, payload


def make_figure(summary: pd.DataFrame, sample_examples: Dict[str, List[np.ndarray]]) -> None:
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "font.size": 9.5,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=220)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 0.95], hspace=0.34, wspace=0.28)

    # Panel A: Angle deviation vs Within-cell Edge CV
    ax_a = fig.add_subplot(gs[0, 0:2])
    palette = {
        "M1_Poisson_CSR": ("#7f7f7f", "o", "Poisson Voronoi (CSR)"),
        "M2_HardCore_Voronoi": ("#d95f02", "s", "Hard-Core Inhibition Voronoi"),
        "M3_Lloyd_CVT": ("#1b9e77", "^", "Lloyd Relaxation (No-Brain CVT)"),
        "M3b_Lloyd50_Jitter": ("#66a61e", "D", "Converged Lloyd + Seed Noise"),
        "M4_Perturbed_Hex": ("#386cb0", "P", "Noisy Hex Lattice (Local Jitter)"),
        "M5_Cumulative_Drift_Hex": ("#e7298a", "X", "Cumulative-Drift Hex (Error Prop.)"),
    }

    ax_a.axhspan(BAUCON_ANG_DEV_DEG - 1.5, BAUCON_ANG_DEV_DEG + 1.5, color="#ffd92f", alpha=0.28, zorder=0)
    ax_a.axhline(BAUCON_ANG_DEV_DEG, color="#b38600", linestyle="--", linewidth=1.4, label="Baucon et al. (2026) Paleodictyon (8.5°)")

    for mkey, (col, mk, lbl) in palette.items():
        sub = summary[summary["model"] == mkey]
        ax_a.plot(sub["edge_cv_mean"], sub["ang_dev_mean"], color=col, linewidth=1.3, alpha=0.75)
        ax_a.errorbar(
            sub["edge_cv_mean"],
            sub["ang_dev_mean"],
            yerr=sub["ang_dev_sd"],
            fmt=mk,
            color=col,
            markersize=7.0,
            capsize=2.5,
            label=lbl,
        )
        # Annotate selected checkpoints
        for _, row in sub.iterrows():
            if row["param"] in {"k=2", "k=5", "k=50", "phi=0.50", "sigma=0.05d", "sigma=0.08L", "sigma=6deg"}:
                ax_a.annotate(
                    row["param"],
                    (row["edge_cv_mean"], row["ang_dev_mean"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                    color=col,
                )

    ax_a.set_xlabel("Within-cell side-length CV (dimensionless)")
    ax_a.set_ylabel("Mean |Interior Angle - 120°| (deg)")
    ax_a.set_title("A. Static Angle-Length Geometry Is Not Exclusive to Cognition", fontweight="bold", loc="left")
    ax_a.set_xlim(-0.01, 0.44)
    ax_a.set_ylim(0, 29)
    ax_a.grid(alpha=0.22, linestyle=":")
    ax_a.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)

    # Panel B: Spatial Error Propagation Diagnostics (Moran's I vs Hop Drift Slope)
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_b.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    ax_b.axvline(0.0, color="#555555", linestyle=":", linewidth=1.0)

    sub_b = summary.dropna(subset=["hop_drift_slope_mean", "morans_i_area_mean"])
    for mkey, (col, mk, lbl) in palette.items():
        s = sub_b[sub_b["model"] == mkey]
        if len(s) == 0:
            continue
        ax_b.scatter(
            s["morans_i_area_mean"],
            s["hop_drift_slope_mean"],
            color=col,
            marker=mk,
            s=65,
            label=lbl,
            zorder=3,
        )
        for _, row in s.iterrows():
            if row["param"] in {"k=5", "k=50", "sigma=0.05d", "sigma=0.08L", "sigma=0.15L", "sigma=3deg", "sigma=6deg", "sigma=9deg"}:
                ax_b.annotate(
                    row["param"],
                    (row["morans_i_area_mean"], row["hop_drift_slope_mean"]),
                    textcoords="offset points",
                    xytext=(5, 3),
                    fontsize=7.5,
                    color=col,
                )

    ax_b.set_xlabel("Cell Area Spatial Autocorrelation (Moran's I)")
    ax_b.set_ylabel("Lattice Phase Drift Slope (RMSD / a0 per hop)")
    ax_b.set_title("B. Error Propagation Separates Drift from Local Relaxation", fontweight="bold", loc="left")
    ax_b.grid(alpha=0.22, linestyle=":")
    ax_b.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9)

    # Panel C (Bottom row): 4 representative realizations
    show_keys = [
        ("M1_Poisson_CSR (CSR)", "C1. Poisson CSR (No rules)"),
        ("M3_Lloyd_CVT (k=5)", "C2. Lloyd CVT k=5 (~8.5° dev)"),
        ("M4_Perturbed_Hex (sigma=0.08L)", "C3. Local Jitter Hex (Bounded)"),
        ("M5_Cumulative_Drift_Hex (sigma=6deg)", "C4. Cumulative-Drift Hex (Propagated)"),
    ]
    for idx, (kname, title) in enumerate(show_keys):
        ax_c = fig.add_subplot(gs[1, idx])
        polys = sample_examples.get(kname, [])
        if polys:
            devs = []
            for p in polys:
                g = polygon_geometry(p)
                devs.append(g["mean_abs_ang_dev"] if g else 0.0)
            pc = PolyCollection(polys, array=np.array(devs), cmap="viridis", edgecolor="#222222", linewidth=0.55, clim=(0, 22))
            ax_c.add_collection(pc)
            all_xy = np.vstack(polys)
            pad = 0.05 * (all_xy[:, 0].max() - all_xy[:, 0].min())
            ax_c.set_xlim(all_xy[:, 0].min() - pad, all_xy[:, 0].max() + pad)
            ax_c.set_ylim(all_xy[:, 1].min() - pad, all_xy[:, 1].max() + pad)
            if idx == 3:
                cbar = fig.colorbar(pc, ax=ax_c, fraction=0.046, pad=0.04)
                cbar.set_label("Cell |Angle-120°|", fontsize=8)
        ax_c.set_aspect("equal")
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        ax_c.set_title(title, fontsize=9, fontweight="bold")

    fig.suptitle(
        "Benchmark IVa: Static Cellular Network Equifinality and Multi-Metric Error-Propagation Hierarchy",
        fontsize=12.0,
        fontweight="bold",
        y=0.975,
    )
    out_path = FIG_DIR / "fig1_layer1_diagnostic_hierarchy.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


if __name__ == "__main__":
    summary, payload = run_benchmark()
    print("\n=== LAYER 1 SUMMARY ===")
    cols = [
        "model", "param", "hex_fraction_mean", "ang_dev_mean", "edge_cv_mean",
        "morans_i_area_mean", "morans_i_ang_mean", "vertex_adj_corr_mean", "hop_drift_slope_mean"
    ]
    print(summary[cols].to_string(index=False))
    print("\nGLB probe:", payload["paleodictyon_glb_probe"])
