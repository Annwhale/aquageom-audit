#!/usr/bin/env python3
"""
Extract authentic empirical image frames, OSD-cropped underwater checkerboard paths,
and tightly cropped 3D Paleodictyon relief/polygons into a lightweight derived cache
for fast publication figure generation without re-decoding full video corpora.
"""
from __future__ import annotations

import csv
import json
import os
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
cv2.ocl.setUseOpenCL(False)
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer2_brackish_trajectories as l2
import phase2a_paleodictyon_3d_extract as p2a
import phase2b_nanquan_calibrated_fish as p2b

BASE_DIR = Path(__file__).resolve().parents[1]
DERIVED_DIR = BASE_DIR / "data" / "derived"
OUT_CACHE = DERIVED_DIR / "visual_assets_cache.npz"
OUT_META = DERIVED_DIR / "visual_assets_meta.json"

BRACKISH_AAU_DIR = Path(
    os.environ.get("AQUAGEOM_BRACKISH_AAU", BASE_DIR / "data/raw/brackish/annotations/annotations_AAU")
)
BRACKISH_FRAMES_DIR = Path(os.environ.get("AQUAGEOM_BRACKISH_FRAMES", BASE_DIR / "data/raw/brackish/frames"))
NANQUAN_CLIP0 = Path(
    os.environ.get("AQUAGEOM_NANQUAN_DIR", str(BASE_DIR / "data/raw/nanquan"))
) / "体检仓-上_11_20260521142348_20260521142624_730418.mp4"
CALIB_YAML = Path(os.environ.get("AQUAGEOM_CALIB_YAML", BASE_DIR / "data/raw/nanquan/calibration_params.yaml"))


def extract_brackish_sample():
    """Find a turbid Brackish frame showcasing both crab and fish tracks clearly on the seabed."""
    segments = l2.load_brackish_tracks()
    valid_segs = []
    by_clip = defaultdict(list)
    for seg in segments:
        feats = l2.extract_track_features(seg["xy"], seg["frames_arr"], seg["L_body"], step_bl=0.15)
        if not feats.get("valid", False):
            continue
        if seg["tag"] in ("crab", "fish", "small_fish"):
            seg_copy = dict(seg)
            seg_copy["pause_fraction"] = feats["pause_fraction"]
            seg_copy["straightness"] = feats["straightness_index"]
            res_xy = l2.resample_arc_length(seg["xy"] / seg["L_body"], 0.15) * seg["L_body"]
            seg_copy["res_xy"] = res_xy
            valid_segs.append(seg_copy)
            by_clip[seg["clip_id"]].append(seg_copy)

    # Prefer clips having an actively moving crab (>= 1.5 BL) AND an active swimming fish/small_fish
    best_clip = None
    best_score = -1.0
    for cid, segs in by_clip.items():
        crabs = [s for s in segs if s["tag"] == "crab" and len(s["xy"]) >= 35]
        fishes = [s for s in segs if s["tag"] in ("fish", "small_fish") and len(s["xy"]) >= 25]
        if not crabs or not fishes:
            continue
        c_best = max(crabs, key=lambda c: float(np.sum(np.linalg.norm(np.diff(c["xy"] / c["L_body"], axis=0), axis=1))))
        f_best = max(fishes, key=lambda f: float(np.sum(np.linalg.norm(np.diff(f["xy"] / f["L_body"], axis=0), axis=1))) * (1.1 - f["pause_fraction"]))
        c_path_bl = float(np.sum(np.linalg.norm(np.diff(c_best["xy"] / c_best["L_body"], axis=0), axis=1)))
        f_path_bl = float(np.sum(np.linalg.norm(np.diff(f_best["xy"] / f_best["L_body"], axis=0), axis=1)))
        # Ensure at least one overlapping active frame image exists on disk
        overlap_frs = sorted(set(int(x) for x in c_best["frames_arr"]).intersection(set(int(x) for x in f_best["frames_arr"])))
        if not overlap_frs:
            overlap_frs = sorted(int(x) for x in c_best["frames_arr"])
        mid_fr = overlap_frs[len(overlap_frs) // 2]
        if not (BRACKISH_FRAMES_DIR / f"{cid}-{mid_fr:04d}.png").exists():
            continue
        score = min(c_path_bl, 4.0) * 40.0 + min(f_path_bl, 8.0) * 15.0 + (1.0 - f_best["pause_fraction"]) * 50.0
        if score > best_score:
            best_score = score
            best_clip = cid

    assert best_clip is not None, "Could not find a Brackish clip with both crab and fish tracks on disk!"
    segs = by_clip[best_clip]
    crabs = sorted([s for s in segs if s["tag"] == "crab"], key=lambda s: float(np.sum(np.linalg.norm(np.diff(s["xy"], axis=0), axis=1))), reverse=True)
    fishes = sorted([s for s in segs if s["tag"] in ("fish", "small_fish")], key=lambda s: float(np.sum(np.linalg.norm(np.diff(s["xy"], axis=0), axis=1))) * (1.1 - s["pause_fraction"]), reverse=True)
    c_main = crabs[0]
    f_main = fishes[0]
    overlap_frs = sorted(set(int(x) for x in c_main["frames_arr"]).intersection(set(int(x) for x in f_main["frames_arr"])))
    cand_frs = overlap_frs if overlap_frs else sorted(int(x) for x in c_main["frames_arr"])
    chosen_fr = cand_frs[len(cand_frs) // 2]
    img_path = BRACKISH_FRAMES_DIR / f"{best_clip}-{chosen_fr:04d}.png"
    assert img_path.exists(), f"Frame not found: {img_path}"
    bgr = cv2.imread(str(img_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Load boxes on chosen_fr for annotation context
    boxes = []
    for split in ["train", "valid", "test"]:
        with (BRACKISH_AAU_DIR / f"{split}.csv").open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter=";"):
                if row["Filename"] == img_path.name:
                    boxes.append({
                        "tag": row["Annotation tag"].strip(),
                        "oid": row["Object ID"].strip(),
                        "bbox": [
                            float(row["Upper left corner X"]),
                            float(row["Upper left corner Y"]),
                            float(row["Lower right corner X"]),
                            float(row["Lower right corner Y"]),
                        ],
                    })

    print(
        f"Brackish clip={best_clip}, frame={img_path.name}, shape={rgb.shape}, "
        f"crab len={len(c_main['xy'])} (pause={c_main['pause_fraction']:.2f}), "
        f"fish={f_main['tag']} len={len(f_main['xy'])} (pause={f_main['pause_fraction']:.2f})"
    )
    return {
        "brackish_rgb": rgb,
        "brackish_clip": best_clip,
        "brackish_frame_file": img_path.name,
        "brackish_crab_raw_xy": c_main["xy"],
        "brackish_crab_res_xy": c_main["res_xy"],
        "brackish_crab_L": c_main["L_body"],
        "brackish_crab_pause": c_main["pause_fraction"],
        "brackish_fish_raw_xy": f_main["xy"],
        "brackish_fish_res_xy": f_main["res_xy"],
        "brackish_fish_tag": f_main["tag"],
        "brackish_fish_L": f_main["L_body"],
        "brackish_fish_pause": f_main["pause_fraction"],
        "brackish_all_fish_xy": np.array([s["xy"] for s in fishes[:4]], dtype=object),
        "brackish_boxes_json": json.dumps(boxes),
    }


def extract_nanquan_sample():
    """Run clip 0 tracker & crop out top/bottom camera OSD banners cleanly."""
    assert NANQUAN_CLIP0.exists(), f"Missing {NANQUAN_CLIP0}"
    intrinsics = p2b.load_underwater_intrinsics(CALIB_YAML)
    raw_segs, clip_info, qa_bgr, calib = p2b.track_clip_sequential(NANQUAN_CLIP0, 0, intrinsics, None)

    valid_paths_px = []
    for seg in raw_segs:
        xy_mm = np.asarray(seg["xy_mm"], dtype=float)
        frames = np.asarray(seg["frames"], dtype=int)
        if len(xy_mm) < p2b.MIN_TRACK_FRAMES:
            continue
        L_mm = float(np.median(seg["diag_mm"]))
        feats = l2.extract_track_features(
            xy_mm, frames, L_mm,
            step_bl=0.15,
            min_path_bl=p2b.MIN_PATH_BL,
            min_res_steps=p2b.MIN_RESAMPLED_STEPS,
        )
        if feats.get("valid", False):
            valid_paths_px.append(np.asarray(seg["xy_px"], dtype=float))

    # Strict interior crop removing ALL surveillance OSD bars (top y<95, bottom y>=1005, left x<45, right x>=1875)
    y0, y1 = 96, 1002
    x0, x1 = 48, 1872
    qa_rgb = cv2.cvtColor(qa_bgr, cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
    corners_crop = calib["corners_px"] - np.array([x0, y0], dtype=float)
    paths_crop = [p - np.array([x0, y0], dtype=float) for p in valid_paths_px[:25]]

    # Grid px-per-50mm in cropped image for exact 50 mm scalebar
    px_per_50mm = 0.5 * (calib["dx_px_per_50mm"] + calib["dy_px_per_50mm"])
    print(
        f"Nanquan crop={qa_rgb.shape}, RMSE={calib['rmse_px']:.2f} px ({calib['rmse_mm']:.2f} mm), "
        f"px/50mm={px_per_50mm:.2f}, valid paths cached={len(paths_crop)}"
    )
    return {
        "nanquan_rgb": qa_rgb,
        "nanquan_corners_px": corners_crop,
        "nanquan_paths_px": np.array(paths_crop, dtype=object),
        "nanquan_px_per_50mm": float(px_per_50mm),
        "nanquan_rmse_px": float(calib["rmse_px"]),
        "nanquan_rmse_mm": float(calib["rmse_mm"]),
        "nanquan_rmse_px_raw": float(calib["rmse_px_raw"]),
        "nanquan_rmse_mm_raw": float(calib["rmse_mm_raw"]),
    }


def extract_paleodictyon_sample():
    """Extract tightly cropped real 3D Paleodictyon orthophoto, Hessian R_z, and polygons (zero huge black voids)."""
    arr_data = np.load(DERIVED_DIR / "paleodictyon_ortho_arrays.npz")
    color_rgb = arr_data["color_rgb"]
    z_map = arr_data["z_map"].astype(np.float64)
    slab = arr_data["slab_mask"] > 0
    scale = float(arr_data["scale_px_per_unit"][0])
    H, W = z_map.shape

    interior = cv2.erode(slab.astype(np.uint8), np.ones((65, 65), np.uint8)) > 0
    roi_up = np.zeros((H, W), dtype=bool)
    roi_up[50:420, 800:1470] = True
    roi_up &= interior
    roi_lo = np.zeros((H, W), dtype=bool)
    roi_lo[490:880, 620:1300] = True
    roi_lo &= interior
    patch_roi = roi_up | roi_lo

    res = p2a.run_hessian_extraction(z_map, slab, patch_roi, scale, sig=7.5, min_d=52)
    rz_n = res["rz_n"]
    vor_polys = res["vor_polys"]
    vor_cents = res["vor_cents"]
    ws_polys = res["ws_polys"]

    # Tight bounding box around the patterned specimen patch + surrounding rock context
    all_pts = np.vstack(vor_polys + ws_polys)
    pad_x, pad_y = 95, 55
    x0 = max(620, int(np.floor(all_pts[:, 0].min())) - pad_x)
    x1 = min(1450, int(np.ceil(all_pts[:, 0].max())) + pad_x)
    y0 = max(45, int(np.floor(all_pts[:, 1].min())) - pad_y)
    y1 = min(870, int(np.ceil(all_pts[:, 1].max())) + pad_y)

    color_crop = color_rgb[y0:y1, x0:x1]
    rz_crop = rz_n[y0:y1, x0:x1]
    slab_crop = slab[y0:y1, x0:x1]
    off = np.array([x0, y0], dtype=float)
    vor_polys_c = [p - off for p in vor_polys]
    ws_polys_c = [p - off for p in ws_polys]
    vor_cents_c = vor_cents - off

    # 2 mm tunnel pitch scale reference: median polygon center-to-center / edge px from derived JSON
    m_json = json.loads((DERIVED_DIR / "phase2a_paleodictyon_3d_metrics.json").read_text())
    med_edge_px = float(m_json["voronoi_dual"]["median_edge_px"])
    print(f"Paleodictyon tight crop={color_crop.shape}, box=[x:{x0}:{x1}, y:{y0}:{y1}], med_edge_px={med_edge_px:.1f}")
    return {
        "paleo_rgb": color_crop,
        "paleo_rz": rz_crop,
        "paleo_slab": slab_crop,
        "paleo_vor_polys": np.array(vor_polys_c, dtype=object),
        "paleo_ws_polys": np.array(ws_polys_c, dtype=object),
        "paleo_vor_cents": vor_cents_c,
        "paleo_med_edge_px": med_edge_px,
    }


def main():
    b_res = extract_brackish_sample()
    n_res = extract_nanquan_sample()
    p_res = extract_paleodictyon_sample()

    np.savez_compressed(
        OUT_CACHE,
        brackish_rgb=b_res["brackish_rgb"],
        brackish_crab_raw_xy=b_res["brackish_crab_raw_xy"],
        brackish_crab_res_xy=b_res["brackish_crab_res_xy"],
        brackish_fish_raw_xy=b_res["brackish_fish_raw_xy"],
        brackish_fish_res_xy=b_res["brackish_fish_res_xy"],
        brackish_all_fish_xy=b_res["brackish_all_fish_xy"],
        nanquan_rgb=n_res["nanquan_rgb"],
        nanquan_corners_px=n_res["nanquan_corners_px"],
        nanquan_paths_px=n_res["nanquan_paths_px"],
        paleo_rgb=p_res["paleo_rgb"],
        paleo_rz=p_res["paleo_rz"],
        paleo_slab=p_res["paleo_slab"],
        paleo_vor_polys=p_res["paleo_vor_polys"],
        paleo_ws_polys=p_res["paleo_ws_polys"],
        paleo_vor_cents=p_res["paleo_vor_cents"],
    )
    meta = {
        "brackish_clip": b_res["brackish_clip"],
        "brackish_frame_file": b_res["brackish_frame_file"],
        "brackish_crab_L": b_res["brackish_crab_L"],
        "brackish_crab_pause": b_res["brackish_crab_pause"],
        "brackish_fish_tag": b_res["brackish_fish_tag"],
        "brackish_fish_L": b_res["brackish_fish_L"],
        "brackish_fish_pause": b_res["brackish_fish_pause"],
        "brackish_boxes": json.loads(b_res["brackish_boxes_json"]),
        "nanquan_px_per_50mm": n_res["nanquan_px_per_50mm"],
        "nanquan_rmse_px": n_res["nanquan_rmse_px"],
        "nanquan_rmse_mm": n_res["nanquan_rmse_mm"],
        "nanquan_rmse_px_raw": n_res["nanquan_rmse_px_raw"],
        "nanquan_rmse_mm_raw": n_res["nanquan_rmse_mm_raw"],
        "paleo_med_edge_px": p_res["paleo_med_edge_px"],
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved visual cache -> {OUT_CACHE} ({OUT_CACHE.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
