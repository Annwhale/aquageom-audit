#!/usr/bin/env python3
"""Layer-1b Audit: Real mesocosm burrow geometry of Marine Amphipods vs Polychaete Worms (Zenodo Olmo et al.)."""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
DERIVED_DIR = BASE_DIR / "data" / "derived"

DATASETS = [
    (
        "MHW_Hypoxia_20311830",
        RAW_DIR / "zenodo_20311830_burrow_mhw_hypoxia" / "Raw data_ burrow length and area_Low oxygen + MHW experiment_Zenodo_Olmo.xlsx",
    ),
    (
        "Hypoxia_20311790",
        RAW_DIR / "zenodo_20311790_burrow_hypoxia" / "Raw data_ burrow length and area_Low oxygen experiment_Zenodo_Olmo.xlsx",
    ),
    (
        "Heatwave_15625599",
        RAW_DIR / "zenodo_15625599_burrow_mhw" / "Raw data_burrow length and area_Heatwave_Zenodo_Olmo.xlsx",
    ),
]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
    return float((2.0 * u_stat) / (nx * ny) - 1.0)


def classify_label(label: str) -> Dict[str, str]:
    low = str(label).strip().lower()
    if any(k in low for k in ["observation area", "mixed layer", "tiering"]):
        return {"taxon_group": "exclude", "subtaxon": "non_burrow_or_tiering", "orientation": "na"}
    if "amphipod" in low:
        sub = "juvenile_amphipod" if "juvenile" in low else "adult_amphipod"
        return {"taxon_group": "Amphipoda", "subtaxon": sub, "orientation": "unspecified"}
    if "eunicida" in low or "nereidinae" in low:
        sub = "Eunicida" if "eunicida" in low else "Nereidinae"
        orient = "vertical" if "vertical" in low else ("horizontal" if "horizontal" in low else "unspecified")
        return {"taxon_group": "Polychaeta", "subtaxon": sub, "orientation": orient}
    return {"taxon_group": "other", "subtaxon": str(label), "orientation": "unspecified"}


def main() -> None:
    frames: List[pd.DataFrame] = []
    raw_totals = {}
    for exp_name, path in DATASETS:
        df = pd.read_excel(path)
        raw_totals[exp_name] = int(len(df))
        df["experiment"] = exp_name
        parsed = df["label_names"].apply(classify_label).apply(pd.Series)
        df = pd.concat([df, parsed], axis=1)
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    poly_df = all_df[(all_df["shape_name"] == "Polygon") & (all_df["taxon_group"].isin(["Amphipoda", "Polychaeta"]))].copy()
    poly_df["width_mm"] = pd.to_numeric(poly_df["annotation_width_m"], errors="coerce") * 1000.0
    poly_df["height_mm"] = pd.to_numeric(poly_df["annotation_height_m"], errors="coerce") * 1000.0
    poly_df["area_mm2"] = pd.to_numeric(poly_df["annotation_area_sqm"], errors="coerce") * 1e6
    poly_df = poly_df.dropna(subset=["width_mm", "height_mm", "area_mm2"]).copy()
    poly_df = poly_df[(poly_df["width_mm"] > 0) & (poly_df["height_mm"] > 0)].copy()
    poly_df["aspect_h_over_w"] = poly_df["height_mm"] / poly_df["width_mm"]
    poly_df["elongation_major_minor"] = np.maximum(poly_df["width_mm"], poly_df["height_mm"]) / np.minimum(
        poly_df["width_mm"], poly_df["height_mm"]
    )

    summary_rows = []
    for scope_name, sub in [("POOLED", poly_df)] + [(exp, poly_df[poly_df["experiment"] == exp]) for exp, _ in DATASETS]:
        for grp in ["Amphipoda", "Polychaeta"]:
            g = sub[sub["taxon_group"] == grp]
            if len(g) == 0:
                continue
            summary_rows.append({
                "scope": scope_name,
                "taxon_group": grp,
                "n_polygons": int(len(g)),
                "width_mm_median": float(g["width_mm"].median()),
                "width_mm_iqr": float(g["width_mm"].quantile(0.75) - g["width_mm"].quantile(0.25)),
                "height_mm_median": float(g["height_mm"].median()),
                "height_mm_iqr": float(g["height_mm"].quantile(0.75) - g["height_mm"].quantile(0.25)),
                "area_mm2_median": float(g["area_mm2"].median()),
                "area_mm2_iqr": float(g["area_mm2"].quantile(0.75) - g["area_mm2"].quantile(0.25)),
                "aspect_hw_median": float(g["aspect_h_over_w"].median()),
                "aspect_hw_iqr": float(g["aspect_h_over_w"].quantile(0.75) - g["aspect_h_over_w"].quantile(0.25)),
                "elongation_median": float(g["elongation_major_minor"].median()),
                "elongation_iqr": float(g["elongation_major_minor"].quantile(0.75) - g["elongation_major_minor"].quantile(0.25)),
            })

    # Also Polychaete orientation breakdown (vertical vs horizontal)
    orient_rows = []
    for orient in ["vertical", "horizontal"]:
        g = poly_df[(poly_df["taxon_group"] == "Polychaeta") & (poly_df["orientation"] == orient)]
        if len(g) > 0:
            orient_rows.append({
                "taxon_group": f"Polychaeta_{orient}",
                "n_polygons": int(len(g)),
                "aspect_hw_median": float(g["aspect_h_over_w"].median()),
                "aspect_hw_iqr": float(g["aspect_h_over_w"].quantile(0.75) - g["aspect_h_over_w"].quantile(0.25)),
                "elongation_median": float(g["elongation_major_minor"].median()),
                "area_mm2_median": float(g["area_mm2"].median()),
            })

    # Statistical contrasts: Amphipoda vs Polychaeta
    contrasts = []
    for scope_name, sub in [("POOLED", poly_df)] + [(exp, poly_df[poly_df["experiment"] == exp]) for exp, _ in DATASETS]:
        a = sub[sub["taxon_group"] == "Amphipoda"]
        p = sub[sub["taxon_group"] == "Polychaeta"]
        if len(a) >= 5 and len(p) >= 5:
            row_c = {"scope": scope_name, "n_amphipoda": int(len(a)), "n_polychaeta": int(len(p))}
            for metric in ["width_mm", "height_mm", "area_mm2", "aspect_h_over_w", "elongation_major_minor"]:
                u_stat, pval = mannwhitneyu(a[metric].values, p[metric].values, alternative="two-sided")
                cd = cliffs_delta(a[metric].values, p[metric].values)
                row_c[f"{metric}_cliffs_delta"] = cd
                row_c[f"{metric}_p"] = float(pval)
            contrasts.append(row_c)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(DERIVED_DIR / "layer1b_burrow_worm_vs_amphipod.csv", index=False)

    out_json = {
        "raw_row_counts_per_experiment": raw_totals,
        "total_raw_rows": int(sum(raw_totals.values())),
        "total_burrow_polygons_analyzed": int(len(poly_df)),
        "summary_by_scope_and_taxon": summary_rows,
        "polychaete_orientation_summary": orient_rows,
        "amphipod_vs_polychaete_contrasts": contrasts,
    }
    with (DERIVED_DIR / "layer1b_burrow_worm_vs_amphipod.json").open("w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    print(f"Total raw rows across 3 Zenodo files: {sum(raw_totals.values())}")
    print(f"Burrow Polygons analyzed (Amphipoda + Polychaeta): {len(poly_df)}")
    print("\n=== SUMMARY BY SCOPE & TAXON ===")
    print(summary_df.to_string(index=False))
    print("\n=== POLYCHAETE ORIENTATION ===")
    print(pd.DataFrame(orient_rows).to_string(index=False))
    print("\n=== AMPHIPOD VS POLYCHAETE CONTRASTS ===")
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__ == "__main__":
    main()
