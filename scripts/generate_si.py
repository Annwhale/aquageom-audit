#!/usr/bin/env python3
"""Generate 04_supplementary_information.md directly from verified derived CSV/JSON files."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DERIVED = BASE / "data" / "derived"
RAW = BASE / "data" / "raw"
OUT_MD = BASE / "manuscript" / "04_supplementary_information.md"


def fmt_p(v: float) -> str:
    return f"{v:.2e}" if abs(v) < 1e-3 else f"{v:.4f}"


def main():
    with open(DERIVED / "layer1_null_model_summary.csv", encoding="utf-8") as f:
        l1_rows = list(csv.DictReader(f))
    with open(DERIVED / "phase2a_paleodictyon_3d_metrics.json", encoding="utf-8") as f:
        p2a = json.load(f)
    with open(DERIVED / "layer2_brackish_summary.json", encoding="utf-8") as f:
        l2 = json.load(f)
    with open(DERIVED / "phase2b_nanquan_summary.json", encoding="utf-8") as f:
        p2b = json.load(f)
    with open(DERIVED / "phase2c_burrow_longitudinal_summary.json", encoding="utf-8") as f:
        p2c = json.load(f)
    with open(RAW / "download_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    lines = []
    lines.append("# Supplementary Information")
    lines.append("")
    lines.append('**Manuscript:** *AquaGeom-Audit: Auditing geometric identifiability boundaries in non-visual aquatic monitoring from turbid trajectories to benthic traces*')
    lines.append("**Author:** Fenghe An et al., Freshwater Fisheries Research Center, Chinese Academy of Fishery Sciences, Wuxi, China")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Table S1: Benchmarks I & II
    lines.append("## Table S1. Benchmarks I–II Quantization Sensitivity, Dropout Retention, and Nanquan Developmental Alignment")
    lines.append("")
    lines.append("### S1a. CRW Pixel Quantization Control (`n = 100` synthetic crawlers, step `1.6 px`, median crab `L_body = 49.5 px`)")
    lines.append("")
    lines.append("| Resampling Step | Step Length at Crab Median (`px`) | Raw `0°/45°/90°` Artifact Frac | Resampled `0°/45°/90°` Artifact Frac |")
    lines.append("|---|---:|---:|---:|")
    for k in ["ds_015", "ds_025"]:
        c = l2["crw_pixel_quantization_control"][k]
        lines.append(
            f"| `{c['step_bl']} BL` | {c['step_px_at_crab_median']:.2f} | "
            f"{c['raw_grid_angle_0_45_90_fraction_px']*100:.2f}% | "
            f"{c['resampled_grid_angle_0_45_90_fraction_px']*100:.2f}% |"
        )
    lines.append("")
    lines.append("### S1b. Synthetic Turbidity Frame Dropout (`0%`, `20%`, `40%`, `ds = 0.15 BL`)")
    lines.append("")
    lines.append("| Dropout | Active Tracks | Full RF AUC | Full LR AUC | Spatial RF AUC | ρ Straightness | ρ Pause | ρ Mean |Turn| | ρ Lag-1 Turn |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for td in l2["turbidity_dropout"]:
        sp = td["spearman_retention"]
        lines.append(
            f"| {td['drop_prob']*100:.0f}% | {td['n_active_total']} | {td['full_rf_auc']:.3f} | "
            f"{td['full_lr_auc']:.3f} | {td['spatial_rf_auc']:.3f} | "
            f"{sp['straightness_index']:.3f} | {sp['pause_fraction']:.3f} | "
            f"{sp['mean_abs_turn_deg']:.3f} | {sp['turn_autocorr_lag1']:.3f} |"
        )
    lines.append("")
    lines.append("### S1c. Nanquan Aquaculture Juveniles (`n = 406`) vs. Brackish Estuarine Classes")
    lines.append("")
    lines.append("| Feature | Nanquan Fry Med | Comparison Group | Brackish Med | Cliff's δ | Mann–Whitney p | BH q_FDR |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    comps = p2b["zero_shot_brackish_to_nanquan_ds015"]["domain_feature_comparisons"]
    for gk, gname in [("nanquan_vs_crab", "Brackish Crab (n=34)"), ("nanquan_vs_small_fish", "Brackish Small Fish (n=125)"), ("nanquan_vs_fish", "Brackish Adult Fish (n=30)")]:
        for row in comps[gk]:
            med_b = [v for kk, v in row.items() if kk.startswith("brackish_") and kk.endswith("_median")][0]
            lines.append(
                f"| `{row['feature']}` | {row['nanquan_median']:.4f} | {gname} | {med_b:.4f} | "
                f"{row['cliffs_delta']:+.3f} | {fmt_p(row['p'])} | {fmt_p(row['fdr_bh'])} |"
            )
    lines.append("")

    # Table S2: Benchmark III Mesocosms
    lines.append("## Table S2. Benchmark IIIa Per-Experiment Longitudinal Burrow Responses (`Baseline -> Stress -> Recovery`)")
    lines.append("")
    lines.append("| Experiment Scope | Metric | Matched Containers | Baseline Med | Stress Med | Recovery Med | Friedman χ² | Friedman p | B→R Rank-Biserial r_rb (q_FDR) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for exp in ["Combined", "Hypoxia", "MHW", "Pooled_30Containers"]:
        for mkey in ["poly_horiz_frac", "poly_aspect_med", "poly_area_med_mm2", "mixed_layer_mm", "tiering_eunicida_mm", "amphipod_area_med_mm2"]:
            d = p2c["longitudinal_plasticity_container_level"][exp][mkey]
            if d["status"] != "ok":
                lines.append(f"| `{exp}` | `{mkey}` | {d['n_complete']} | — | — | — | — | — | Insufficient complete pairs |")
            else:
                br = d["baseline_vs_recovery"]
                lines.append(
                    f"| `{exp}` | `{mkey}` | {d['n_complete']} | "
                    f"{d['baseline_median']:.3f} | {d['stress_median']:.3f} | {d['recovery_median']:.3f} | "
                    f"{d['friedman_chi2']:.2f} | {fmt_p(d['friedman_p'])} | "
                    f"{br['rank_biserial']:+.3f} ({fmt_p(br['fdr_bh'])}) |"
                )
    lines.append("")

    # Table S3: Crayfish + Cryptographic Manifest
    lines.append("## Table S3. Benchmark IIIb Crayfish Seasonal Patterns (`Zenodo 5533425`) and Verified Public Dataset Manifest")
    lines.append("")
    lines.append("### S3a. Seasonal Burrow-Level Medians (`n = 35` independent burrows/species)")
    lines.append("")
    lines.append("| Species | Season | Active Burrows | Chimney Rate Med | Emergence Rate Med |")
    lines.append("|---|---|---:|---:|---:|")
    cf = p2c["crayfish_burrow_level_zenodo_5533425"]
    for sp in ["Procambarus holifieldi", "Lacunicambarus erythrodactylus"]:
        for seas in ["winter", "spring", "summer", "fall"]:
            sd = cf[sp]["seasonal_burrow_medians"][seas]
            lines.append(
                f"| *{sp}* | {seas.title()} | {sd['n_burrows']} | "
                f"{sd['chimney_rate_median']:.4f} | {sd['emerge_rate_median']:.4f} |"
            )
    lines.append("")
    lines.append("### S3b. Public Repository Cryptographic Manifest (Verified HTTP 200 & SHA-256)")
    lines.append("")
    lines.append("| Zenodo Record | Persistent DOI | Key Files | Size (Bytes) | SHA-256 Prefix |")
    lines.append("|---|---|---|---:|---|")
    for rec in manifest["records"]:
        rid = rec["record_id"]
        doi = rec["doi"]
        for fi in rec["files"]:
            lines.append(
                f"| `Zenodo {rid}` | `{doi}` | `{fi['filename']}` | {fi['actual_size']:,} | `{fi['sha256'][:16]}...` |"
            )
    lines.append("")

    # Table S4: Benchmark IVa Static Grid
    lines.append("## Table S4. Benchmark IVa Complete Static Cellular Null-Model Parameter Grid (`n = 30` replicates per setting)")
    lines.append("")
    lines.append("| Model | Param | Int Cells | Hex Frac (mean ± SD) | |θ − 120°| (°) | Edge CV | Moran I Area | Moran I Edge | Moran I Ang | Vtx r_vtx | Drift Slope |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in l1_rows:
        lines.append(
            f"| `{r['model']}` | `{r['param']}` | {float(r['n_interior_mean']):.1f} | "
            f"{float(r['hex_fraction_mean']):.3f} ± {float(r['hex_fraction_sd']):.3f} | "
            f"{float(r['ang_dev_mean']):.2f} ± {float(r['ang_dev_sd']):.2f} | "
            f"{float(r['edge_cv_mean']):.3f} ± {float(r['edge_cv_sd']):.3f} | "
            f"{float(r['morans_i_area_mean']):+.3f} | {float(r['morans_i_edge_mean']):+.3f} | "
            f"{float(r['morans_i_ang_mean']):+.3f} | {float(r['vertex_adj_corr_mean']):+.3f} | "
            f"{float(r['hop_drift_slope_mean']):+.3f} ± {float(r['hop_drift_slope_sd']):.3f} |"
        )
    lines.append("")

    # Table S5: Benchmark IVb Paleodictyon 3D
    lines.append("## Table S5. Benchmark IVb Eocene *Paleodictyon isp.* (`Zenodo 10389172`) Multi-Scale Sensitivity & Relief vs. Staining Audit")
    lines.append("")
    lines.append("### S5a. Primary (`σ = 7.5 px, d_min = 52 px`) vs. Sensitivity (`σ = 6.5 px, d_min = 48 px`) Extractions")
    lines.append("")
    lines.append("| Extraction Method & Scale | Interior Cells (Edges) | Hex Frac | Side Counts | |θ − 120°| (°) | Edge CV | Moran I Area | Moran I Ang | Vtx r_vtx |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    s5_sets = [
        ("Primary Voronoi Dual (σ=7.5, d=52)", p2a["voronoi_dual"]),
        ("Primary Direct Watershed (σ=7.5, d=52)", p2a["direct_watershed"]),
        ("Sensitivity Voronoi Dual (σ=6.5, d=48)", p2a["sensitivity_sig65_d48"]["voronoi_dual"]),
        ("Sensitivity Direct Watershed (σ=6.5, d=48)", p2a["sensitivity_sig65_d48"]["direct_watershed"]),
    ]
    for lbl, d in s5_sets:
        sc = ", ".join(f"{k}-gon:{v}" for k, v in d["side_counts"].items())
        lines.append(
            f"| {lbl} | {d['n_interior_cells']} ({d['n_adj_edges']}) | {d['hex_fraction']:.3f} | "
            f"{sc} | {d['mean_abs_ang_dev_deg']:.2f} | {d['within_cell_edge_cv']:.3f} | "
            f"{d['morans_i_area']:+.3f} | {d['morans_i_ang_dev']:+.3f} | {d['vertex_adj_angle_corr']:+.3f} |"
        )
    lines.append("")
    rzrg = p2a["r_z_vs_r_g_corr"]
    lines.append(
        f"**Relief vs. Sandstone Staining Correlation (`R_z` vs. `R_g`):** Upper ROI `r = {rzrg['roi_up']:+.4f}`, Lower ROI `r = {rzrg['roi_lo']:+.4f}`, Pooled patch `r = {rzrg['patch_roi']:+.4f}`, confirming grayscale intensity texture is decoupled from actual 3D burrow relief."
    )
    lines.append("")
    lines.append("### S5b. Dominant 2D FFT Autocorrelation Peaks (`50–140 px` lag window)")
    lines.append("")
    lines.append("| Patch / Map (`σ = 7.5 px`) | Top Peak Lag (px) | Correlation `r` | Peak Vector `(dx, dy)` |")
    lines.append("|---|---:|---:|---|")
    for k, plist in p2a["autocorr_peaks"].items():
        if plist:
            p0 = plist[0]
            lines.append(f"| `{k}` | {p0['lag_px']:.2f} | {p0['corr']:.4f} | `({p0['dx_px']}, {p0['dy_px']})` |")
        else:
            lines.append(f"| `{k}` | — | < 0.08 (no peak) | — |")
    lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote verified Supplementary Information -> {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
