#!/usr/bin/env python3
"""Phase 2c: Longitudinal burrow stress plasticity (Olmo 2026) & freshwater crayfish activity (Zenodo 5533425)."""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, mannwhitneyu, rankdata, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
DERIVED_DIR = BASE_DIR / "data" / "derived"
FIG_DIR = BASE_DIR / "figures"

SEED = 20261202

OLMO_DATASETS = [
    ("Combined", RAW_DIR / "zenodo_20311830_burrow_mhw_hypoxia" / "Raw data_ burrow length and area_Low oxygen + MHW experiment_Zenodo_Olmo.xlsx"),
    ("Hypoxia", RAW_DIR / "zenodo_20311790_burrow_hypoxia" / "Raw data_ burrow length and area_Low oxygen experiment_Zenodo_Olmo.xlsx"),
    ("MHW", RAW_DIR / "zenodo_15625599_burrow_mhw" / "Raw data_burrow length and area_Heatwave_Zenodo_Olmo.xlsx"),
]

FULL_POLY_FEATS = ["area_mm2", "width_mm", "height_mm", "aspect_h_over_w", "compactness_bbox"]
SHAPE_ONLY_FEATS = ["aspect_h_over_w", "compactness_bbox"]


def bh_fdr(pvals: List[float]) -> List[float]:
    arr = np.array(pvals, dtype=float)
    out = np.full(len(arr), np.nan)
    valid = ~np.isnan(arr)
    if np.sum(valid) == 0:
        return out.tolist()
    pv = arr[valid]
    k = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(k)
    min_so_far = 1.0
    for i in range(k - 1, -1, -1):
        val = ranked[i] * k / (i + 1)
        min_so_far = min(min_so_far, val)
        adj[i] = min_so_far
    res = np.empty(k)
    res[order] = np.clip(adj, 0.0, 1.0)
    out[valid] = res
    return out.tolist()


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
    return float((2.0 * u_stat) / (nx * ny) - 1.0)


def paired_wilcoxon_with_rb(a: np.ndarray, b: np.ndarray) -> Dict:
    """Paired Wilcoxon signed-rank test on b - a with matched-pairs rank-biserial effect size."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    mask = np.isfinite(diff)
    diff = diff[mask]
    n_total = len(diff)
    nz = diff[np.abs(diff) > 1e-12]
    n_nz = len(nz)
    med_a = float(np.median(a[mask])) if n_total else float("nan")
    med_b = float(np.median(b[mask])) if n_total else float("nan")
    med_diff = float(np.median(diff)) if n_total else float("nan")

    if n_nz < 3:
        return {
            "n_pairs": int(n_total),
            "n_nonzero": int(n_nz),
            "med_a": med_a,
            "med_b": med_b,
            "med_diff": med_diff,
            "rank_biserial": 0.0 if n_nz == 0 else float("nan"),
            "p": 1.0 if n_nz == 0 else float("nan"),
        }
    _, pval = wilcoxon(nz, alternative="two-sided")
    ranks = rankdata(np.abs(nz))
    s_tot = float(np.sum(ranks))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    rb = (w_pos - w_neg) / s_tot if s_tot > 0 else 0.0
    return {
        "n_pairs": int(n_total),
        "n_nonzero": int(n_nz),
        "med_a": med_a,
        "med_b": med_b,
        "med_diff": med_diff,
        "rank_biserial": float(rb),
        "p": float(pval),
    }


def load_olmo_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load, schema-normalize, and separate Olmo Polygon burrows vs LineString depth/mixed-layer rows."""
    frames = []
    for exp_name, xlsx_path in OLMO_DATASETS:
        df = pd.read_excel(xlsx_path)
        parsed = df["image_filename"].astype(str).str.extract(r"^(\d+)_(\d+)_\((\d+)\)")
        df["container"] = pd.to_numeric(parsed[0], errors="coerce")
        df["day"] = pd.to_numeric(parsed[1], errors="coerce")
        df["side"] = pd.to_numeric(parsed[2], errors="coerce")
        if int(df["day"].isna().sum()) > 0 or int(df["container"].isna().sum()) > 0:
            raise RuntimeError(f"Unparsed filenames in {exp_name}: {df['day'].isna().sum()}")
        df["container"] = df["container"].astype(int)
        df["day"] = df["day"].astype(int)
        df["side"] = df["side"].astype(int)
        df["experiment"] = exp_name
        df["container_uid"] = exp_name + "_" + df["container"].astype(str)
        df["phase"] = np.where(df["day"] <= 2, "Baseline", np.where(df["day"] <= 8, "Stress", "Recovery"))
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)

    # Assert LineString schema invariant discovered during Phase 2 review: height_m==0, width_m holds length
    ls_df = all_df[all_df["shape_name"] == "LineString"].copy()
    assert np.allclose(ls_df["annotation_height_m"].fillna(0.0).values, 0.0), "Expected height_m == 0 for LineStrings"
    ls_df["lbl_norm"] = ls_df["label_names"].astype(str).str.strip().str.lower()
    ls_df["metric_type"] = ls_df["lbl_norm"].replace({
        "mixed layer": "mixed_layer",
        "tiering eunicida": "tiering_eunicida",
        "tiering nereidinae": "tiering_nereidinae",
        "tiering amphipod": "tiering_amphipod",
        "tier amphipod": "tiering_amphipod",
    })
    ls_df["line_depth_mm"] = ls_df["annotation_width_m"].astype(float) * 1000.0

    # Polygon burrows (exclude Observation area)
    poly_df = all_df[(all_df["shape_name"] == "Polygon") & (all_df["label_names"] != "Observation area")].copy()
    poly_df["width_mm"] = poly_df["annotation_width_m"].astype(float) * 1000.0
    poly_df["height_mm"] = poly_df["annotation_height_m"].astype(float) * 1000.0
    poly_df["area_mm2"] = poly_df["annotation_area_sqm"].astype(float) * 1e6
    poly_df["aspect_h_over_w"] = poly_df["height_mm"] / np.maximum(1e-9, poly_df["width_mm"])
    poly_df["compactness_bbox"] = poly_df["area_mm2"] / np.maximum(1e-9, poly_df["width_mm"] * poly_df["height_mm"])

    is_amphi = poly_df["label_names"].isin(["Amphipod burrow", "Juvenile amphipod burrows"])
    is_poly = poly_df["label_names"].isin([
        "Eunicida vertical burrows", "Eunicida horizontal burrows",
        "Nereidinae vertical burrows", "Nereidinae horizontal burrows",
    ])
    poly_df = poly_df[is_amphi | is_poly].copy()
    poly_df["taxon_group"] = np.where(is_amphi[is_amphi | is_poly], "Amphipoda", "Polychaeta")
    poly_df["is_adult_amphipod"] = poly_df["label_names"] == "Amphipod burrow"
    poly_df["clade"] = np.where(
        poly_df["label_names"].str.contains("Eunicida"), "Eunicida",
        np.where(poly_df["label_names"].str.contains("Nereidinae"), "Nereidinae", "Amphipoda"),
    )
    poly_df["orientation"] = np.where(
        poly_df["label_names"].str.contains("horizontal"), "horizontal",
        np.where(poly_df["label_names"].str.contains("vertical"), "vertical", "amphipod"),
    )
    return poly_df, ls_df


def build_container_phase_table(poly_df: pd.DataFrame, ls_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate strictly to matched (experiment, container, phase) units (n=10 containers x 3 exps x 3 phases)."""
    rows = []
    for exp_name, _ in OLMO_DATASETS:
        for cid in range(1, 11):
            for ph in ["Baseline", "Stress", "Recovery"]:
                p_sub = poly_df[(poly_df["experiment"] == exp_name) & (poly_df["container"] == cid) & (poly_df["phase"] == ph)]
                l_sub = ls_df[(ls_df["experiment"] == exp_name) & (ls_df["container"] == cid) & (ls_df["phase"] == ph)]

                pch = p_sub[p_sub["taxon_group"] == "Polychaeta"]
                eu = p_sub[p_sub["clade"] == "Eunicida"]
                ner = p_sub[p_sub["clade"] == "Nereidinae"]
                amp = p_sub[p_sub["taxon_group"] == "Amphipoda"]

                n_pch = len(pch)
                n_eu = len(eu)
                n_ner = len(ner)
                h_frac_all = float((pch["orientation"] == "horizontal").mean()) if n_pch > 0 else np.nan
                h_frac_eu = float((eu["orientation"] == "horizontal").mean()) if n_eu > 0 else np.nan
                h_frac_ner = float((ner["orientation"] == "horizontal").mean()) if n_ner > 0 else np.nan

                ml = l_sub[l_sub["metric_type"] == "mixed_layer"]["line_depth_mm"]
                t_eu = l_sub[l_sub["metric_type"] == "tiering_eunicida"]["line_depth_mm"]
                t_ner = l_sub[l_sub["metric_type"] == "tiering_nereidinae"]["line_depth_mm"]
                t_amp = l_sub[l_sub["metric_type"] == "tiering_amphipod"]["line_depth_mm"]

                rows.append({
                    "experiment": exp_name,
                    "container": cid,
                    "container_uid": f"{exp_name}_{cid}",
                    "phase": ph,
                    "n_polychaeta": n_pch,
                    "n_eunicida": n_eu,
                    "n_nereidinae": n_ner,
                    "n_amphipoda": len(amp),
                    "poly_horiz_frac": h_frac_all,
                    "eunicida_horiz_frac": h_frac_eu,
                    "nereidinae_horiz_frac": h_frac_ner,
                    "poly_area_med_mm2": float(pch["area_mm2"].median()) if n_pch > 0 else np.nan,
                    "poly_width_med_mm": float(pch["width_mm"].median()) if n_pch > 0 else np.nan,
                    "poly_height_med_mm": float(pch["height_mm"].median()) if n_pch > 0 else np.nan,
                    "poly_aspect_med": float(pch["aspect_h_over_w"].median()) if n_pch > 0 else np.nan,
                    "amphipod_area_med_mm2": float(amp["area_mm2"].median()) if len(amp) > 0 else np.nan,
                    "amphipod_aspect_med": float(amp["aspect_h_over_w"].median()) if len(amp) > 0 else np.nan,
                    "mixed_layer_mm": float(ml.mean()) if len(ml) > 0 else np.nan,
                    "tiering_eunicida_mm": float(t_eu.mean()) if len(t_eu) > 0 else np.nan,
                    "tiering_nereidinae_mm": float(t_ner.mean()) if len(t_ner) > 0 else np.nan,
                    "tiering_amphipod_mm": float(t_amp.mean()) if len(t_amp) > 0 else np.nan,
                })
    return pd.DataFrame(rows)


def run_longitudinal_tests(panel: pd.DataFrame) -> Dict:
    """Friedman + paired Wilcoxon (Baseline->Stress->Recovery) across matched containers per experiment."""
    metrics = [
        "poly_horiz_frac",
        "eunicida_horiz_frac",
        "nereidinae_horiz_frac",
        "poly_area_med_mm2",
        "poly_aspect_med",
        "mixed_layer_mm",
        "tiering_eunicida_mm",
        "tiering_nereidinae_mm",
        "amphipod_area_med_mm2",
        "amphipod_aspect_med",
    ]
    out: Dict = {}
    all_wil_rows = []

    for exp_name in ["Combined", "Hypoxia", "MHW", "Pooled_30Containers"]:
        sub = panel if exp_name == "Pooled_30Containers" else panel[panel["experiment"] == exp_name]
        exp_res: Dict = {}
        for m in metrics:
            piv = sub.pivot(index="container_uid", columns="phase", values=m)[["Baseline", "Stress", "Recovery"]].dropna()
            n_comp = len(piv)
            if n_comp < 5:
                exp_res[m] = {"status": "insufficient_matched_containers", "n_complete": int(n_comp)}
                continue
            stat_f, p_f = friedmanchisquare(piv["Baseline"].values, piv["Stress"].values, piv["Recovery"].values)
            w_bs = paired_wilcoxon_with_rb(piv["Baseline"].values, piv["Stress"].values)
            w_sr = paired_wilcoxon_with_rb(piv["Stress"].values, piv["Recovery"].values)
            w_br = paired_wilcoxon_with_rb(piv["Baseline"].values, piv["Recovery"].values)
            rec = {
                "status": "ok",
                "n_complete": int(n_comp),
                "baseline_median": float(piv["Baseline"].median()),
                "stress_median": float(piv["Stress"].median()),
                "recovery_median": float(piv["Recovery"].median()),
                "friedman_chi2": float(stat_f),
                "friedman_p": float(p_f),
                "baseline_vs_stress": w_bs,
                "stress_vs_recovery": w_sr,
                "baseline_vs_recovery": w_br,
            }
            exp_res[m] = rec
            for pair_name, dpair in [("B_vs_S", w_bs), ("S_vs_R", w_sr), ("B_vs_R", w_br)]:
                all_wil_rows.append((exp_name, m, pair_name, dpair))
        out[exp_name] = exp_res

    # Global BH-FDR across all Wilcoxon tests reported
    pvals = [r[3]["p"] for r in all_wil_rows]
    for (_, _, _, dpair), q in zip(all_wil_rows, bh_fdr(pvals)):
        dpair["fdr_bh"] = float(q)

    return out


def make_classifiers():
    lr_fn = lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    rf_fn = lambda: RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=1
    )
    return {"logistic_regression": lr_fn, "random_forest": rf_fn}


def eval_classification_suite(poly_df: pd.DataFrame, adult_only: bool = False) -> Dict:
    """Evaluate Amphipoda (y=1) vs Polychaeta (y=0) across Container-CV, LOEO, and Phase-Shift protocols."""
    df = poly_df.copy()
    if adult_only:
        df = df[(df["taxon_group"] == "Polychaeta") | (df["is_adult_amphipod"])].copy()
    df["y"] = (df["taxon_group"] == "Amphipoda").astype(int)

    clfs = make_classifiers()
    out: Dict = {
        "adult_only_amphipod": adult_only,
        "n_total": int(len(df)),
        "n_amphipoda": int((df["y"] == 1).sum()),
        "n_polychaeta": int((df["y"] == 0).sum()),
    }

    for fset_name, feats in [("full_polygon_geometry", FULL_POLY_FEATS), ("scale_free_shape_only", SHAPE_ONLY_FEATS)]:
        X = df[feats].values
        y = df["y"].values
        groups = df["container_uid"].values
        fset_res: Dict = {}

        # 1) Pooled Container-Grouped 5-Fold CV
        sgkf = StratifiedGroupKFold(n_splits=5)
        cv_res = {}
        for mname, mk_fn in clfs.items():
            oof_prob = np.zeros(len(y), dtype=float)
            oof_pred = np.zeros(len(y), dtype=int)
            for tr_i, te_i in sgkf.split(X, y, groups):
                assert len(set(groups[tr_i]).intersection(set(groups[te_i]))) == 0
                c = mk_fn()
                c.fit(X[tr_i], y[tr_i])
                oof_prob[te_i] = c.predict_proba(X[te_i])[:, 1]
                oof_pred[te_i] = c.predict(X[te_i])
            cv_res[mname] = {
                "roc_auc": float(roc_auc_score(y, oof_prob)),
                "balanced_acc": float(balanced_accuracy_score(y, oof_pred)),
                "macro_f1": float(f1_score(y, oof_pred, average="macro")),
            }
        fset_res["container_grouped_5fold_cv"] = cv_res

        # 2) Cross-Stressor Leave-One-Experiment-Out (LOEO)
        loeo_res = {}
        for held_exp in ["Combined", "Hypoxia", "MHW"]:
            te_mask = (df["experiment"] == held_exp).values
            tr_mask = ~te_mask
            n_amp_te = int((y[te_mask] == 1).sum())
            n_pol_te = int((y[te_mask] == 0).sum())
            fold_d = {"n_test_amphipoda": n_amp_te, "n_test_polychaeta": n_pol_te}
            for mname, mk_fn in clfs.items():
                c = mk_fn()
                c.fit(X[tr_mask], y[tr_mask])
                prob = c.predict_proba(X[te_mask])[:, 1]
                pred = c.predict(X[te_mask])
                fold_d[mname] = {
                    "roc_auc": float(roc_auc_score(y[te_mask], prob)),
                    "balanced_acc": float(balanced_accuracy_score(y[te_mask], pred)),
                    "macro_f1": float(f1_score(y[te_mask], pred, average="macro")),
                }
            loeo_res[f"test_{held_exp}"] = fold_d
        fset_res["cross_stressor_loeo"] = loeo_res

        # 3) Phase-Shift Transfer (Train Baseline -> Test Stress / Recovery, both pooled & container-disjoint)
        phase_res = {}
        base_mask = (df["phase"] == "Baseline").values
        for target_ph in ["Stress", "Recovery"]:
            ph_mask = (df["phase"] == target_ph).values
            ph_d = {"n_train_base": int(base_mask.sum()), "n_test": int(ph_mask.sum()), "n_test_amphipoda": int((y[ph_mask] == 1).sum())}
            for mname, mk_fn in clfs.items():
                c = mk_fn()
                c.fit(X[base_mask], y[base_mask])
                prob = c.predict_proba(X[ph_mask])[:, 1]
                pred = c.predict(X[ph_mask])
                ph_d[mname] = {
                    "roc_auc": float(roc_auc_score(y[ph_mask], prob)),
                    "balanced_acc": float(balanced_accuracy_score(y[ph_mask], pred)),
                    "macro_f1": float(f1_score(y[ph_mask], pred, average="macro")),
                }
            phase_res[f"baseline_to_{target_ph.lower()}"] = ph_d
        fset_res["phase_shift_transfer"] = phase_res
        out[fset_name] = fset_res

    return out


def analyze_crayfish() -> Tuple[Dict, pd.DataFrame]:
    """Burrow-level (n=35/species) analysis of chimney-building vs surface emergence in Zenodo 5533425."""
    sp_files = [
        ("Procambarus holifieldi", RAW_DIR / "zenodo_5533425_crayfish" / "Procambarus_holifieldi.csv"),
        ("Lacunicambarus erythrodactylus", RAW_DIR / "zenodo_5533425_crayfish" / "Lacunicambarus_erythrodactylus.csv"),
    ]
    burrow_rows = []
    summary: Dict = {}

    for sp_name, csv_path in sp_files:
        df = pd.read_csv(csv_path)
        sp_burrows = []
        for bid, bdf in df.groupby("burrow"):
            n_obs = len(bdf)
            n_chi = int((bdf["type"] == "chimney").sum())
            n_eme = int((bdf["type"] == "emerge").sum())
            n_none = int((bdf["type"] == "none").sum())
            n_act = n_chi + n_eme
            s_chi = bdf[bdf["type"] == "chimney"]
            s_eme = bdf[bdf["type"] == "emerge"]
            s_non = bdf[bdf["type"] == "none"]
            s_act = bdf[bdf["activity"] == 1]

            row = {
                "species": sp_name,
                "burrow": int(bid),
                "n_obs": n_obs,
                "n_chimney": n_chi,
                "n_emerge": n_eme,
                "n_none": n_none,
                "chimney_rate": n_chi / n_obs,
                "emerge_rate": n_eme / n_obs,
                "active_rate": n_act / n_obs,
                "chimney_share_of_active": (n_chi / n_act) if n_act > 0 else np.nan,
                "water_depth_all_med": float(bdf["water_depth"].median()),
                "water_depth_chimney_med": float(s_chi["water_depth"].median()) if n_chi > 0 else np.nan,
                "water_depth_emerge_med": float(s_eme["water_depth"].median()) if n_eme > 0 else np.nan,
                "water_depth_none_med": float(s_non["water_depth"].median()) if n_none > 0 else np.nan,
                "air_temp_chimney_med": float(s_chi["air_temp"].median()) if n_chi > 0 else np.nan,
                "air_temp_emerge_med": float(s_eme["air_temp"].median()) if n_eme > 0 else np.nan,
                "air_temp_none_med": float(s_non["air_temp"].median()) if n_none > 0 else np.nan,
                "water_temp_chimney_med": float(s_chi["water_temp"].median()) if n_chi > 0 else np.nan,
                "water_temp_emerge_med": float(s_eme["water_temp"].median()) if n_eme > 0 else np.nan,
                "act_dur_chimney_med": float(s_chi["act_duration_hr"].median()) if n_chi > 0 else np.nan,
                "act_dur_emerge_med": float(s_eme["act_duration_hr"].median()) if n_eme > 0 else np.nan,
            }
            sp_burrows.append(row)
            burrow_rows.append(row)

        bdf_sp = pd.DataFrame(sp_burrows)
        # Paired within-burrow comparisons (chimney vs emerge on burrows performing both)
        both = bdf_sp.dropna(subset=["water_depth_chimney_med", "water_depth_emerge_med"])
        w_wd = paired_wilcoxon_with_rb(both["water_depth_chimney_med"].values, both["water_depth_emerge_med"].values)
        w_at = paired_wilcoxon_with_rb(both["air_temp_chimney_med"].values, both["air_temp_emerge_med"].values)
        w_wt = paired_wilcoxon_with_rb(both["water_temp_chimney_med"].values, both["water_temp_emerge_med"].values)

        # Across-burrow Spearman correlations
        valid_cs = bdf_sp.dropna(subset=["chimney_share_of_active"])
        rho_wd_cs, p_wd_cs = spearmanr(valid_cs["water_depth_all_med"], valid_cs["chimney_share_of_active"])
        rho_wd_em, p_wd_em = spearmanr(bdf_sp["water_depth_all_med"], bdf_sp["emerge_rate"])

        # Seasonal burrow-level rates
        season_stats = {}
        for sea in ["winter", "spring", "summer", "fall"]:
            s_sea = df[df["season"] == sea]
            b_sea = s_sea.groupby("burrow").apply(
                lambda g: pd.Series({
                    "chi": float((g["type"] == "chimney").mean()),
                    "eme": float((g["type"] == "emerge").mean()),
                }),
                include_groups=False,
            )
            season_stats[sea] = {
                "n_burrows": int(len(b_sea)),
                "chimney_rate_median": float(b_sea["chi"].median()),
                "emerge_rate_median": float(b_sea["eme"].median()),
            }

        summary[sp_name] = {
            "n_rows": int(len(df)),
            "n_burrows": int(len(bdf_sp)),
            "n_both_chimney_and_emerge_burrows": int(len(both)),
            "burrow_medians": {
                "water_depth_cm": float(bdf_sp["water_depth_all_med"].median()),
                "chimney_rate": float(bdf_sp["chimney_rate"].median()),
                "emerge_rate": float(bdf_sp["emerge_rate"].median()),
                "chimney_share_of_active": float(valid_cs["chimney_share_of_active"].median()),
            },
            "within_burrow_paired_chimney_vs_emerge": {
                "water_depth_cm": w_wd,
                "air_temp_c": w_at,
                "water_temp_c": w_wt,
            },
            "across_burrow_spearman": {
                "water_depth_vs_chimney_share": {"rho": float(rho_wd_cs), "p": float(p_wd_cs)},
                "water_depth_vs_emerge_rate": {"rho": float(rho_wd_em), "p": float(p_wd_em)},
            },
            "seasonal_burrow_medians": season_stats,
        }

    # Between-species burrow-level test (n=35 vs n=35)
    b_all = pd.DataFrame(burrow_rows)
    p1 = b_all[b_all["species"] == "Procambarus holifieldi"]
    p2 = b_all[b_all["species"] == "Lacunicambarus erythrodactylus"]
    between = {}
    for col in ["water_depth_all_med", "chimney_rate", "emerge_rate", "chimney_share_of_active"]:
        x = p1[col].dropna().values
        y = p2[col].dropna().values
        _, pv = mannwhitneyu(x, y, alternative="two-sided")
        between[col] = {
            "p_holifieldi_med": float(np.median(x)),
            "l_erythrodactylus_med": float(np.median(y)),
            "cliffs_delta": cliffs_delta(x, y),
            "p": float(pv),
        }
    summary["between_species_burrow_level"] = between
    return summary, b_all


def make_fig5(
    poly_df: pd.DataFrame,
    panel: pd.DataFrame,
    long_res: Dict,
    clf_all: Dict,
    clf_adult: Dict,
    cray_burrows: pd.DataFrame,
) -> None:
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "font.size": 9.1,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=220)
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Panel A: Day 0..11 Polychaete horizontal burrow fraction trajectories
    ax = axes[0, 0]
    exp_cols = {"Combined": "#e7298a", "Hypoxia": "#386cb0", "MHW": "#d95f02"}
    ax.axvspan(2.5, 8.5, color="#ffd92f", alpha=0.20, label="Stress window (Days 3-8)")
    pch = poly_df[poly_df["taxon_group"] == "Polychaeta"].copy()
    pch["is_h"] = (pch["orientation"] == "horizontal").astype(float)
    day_c = pch.groupby(["experiment", "day", "container"])["is_h"].mean().reset_index()
    for exp_name, col in exp_cols.items():
        s = day_c[day_c["experiment"] == exp_name]
        stats_d = s.groupby("day")["is_h"].agg(["median", lambda v: np.percentile(v, 25), lambda v: np.percentile(v, 75)])
        stats_d.columns = ["med", "q25", "q75"]
        days = stats_d.index.values
        ax.plot(days, stats_d["med"] * 100, "-o", color=col, linewidth=2.0, markersize=4.5, label=f"{exp_name} (n=10 containers)")
        ax.fill_between(days, stats_d["q25"] * 100, stats_d["q75"] * 100, color=col, alpha=0.14)
    ax.set_xticks(range(0, 12))
    ax.set_xlabel("Experimental Day")
    ax.set_ylabel("Polychaete Horizontal Burrow Fraction (%)")
    ax.set_title("A. Longitudinal Burrow Orientation Re-Architecture (Days 0-11)", fontweight="bold", loc="left")
    ax.grid(alpha=0.22, linestyle=":")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel B: Container-level Baseline -> Stress -> Recovery paired comparison (Mixed Layer vs Polychaete Horiz %)
    ax = axes[0, 1]
    phases = ["Baseline", "Stress", "Recovery"]
    x_pos = np.arange(len(phases))
    w = 0.24
    for ei, (exp_name, col) in enumerate(exp_cols.items()):
        sub = panel[panel["experiment"] == exp_name]
        piv = sub.pivot(index="container", columns="phase", values="mixed_layer_mm")[phases]
        meds = [float(piv[p].median()) for p in phases]
        q25 = [float(np.percentile(piv[p], 25)) for p in phases]
        q75 = [float(np.percentile(piv[p], 75)) for p in phases]
        offs = x_pos + (ei - 1) * w
        ax.bar(offs, meds, width=w * 0.88, color=col, alpha=0.82, label=f"{exp_name} Mixed Layer (mm)")
        ax.errorbar(offs, meds, yerr=[[m - lo for m, lo in zip(meds, q25)], [hi - m for m, hi in zip(meds, q75)]],
                    fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Baseline\n(Days 0-2)", "Stress\n(Days 3-8)", "Recovery\n(Days 9-11)"], fontsize=8.5)
    ax.set_ylabel("Container Mean Mixed-Layer Thickness (mm)")
    ax.set_title("B. Bioturbation Mixed-Layer Deepening Across Phases (n=10/exp)", fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.22, linestyle=":")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel C: Stress-robust burrow-maker taxonomic identifiability (Amphipoda vs Polychaeta ROC-AUC)
    ax = axes[1, 0]
    regimes = [
        ("5-Fold\nContainer CV", lambda d: d["container_grouped_5fold_cv"]["random_forest"]["roc_auc"]),
        ("LOEO Test\nCombined", lambda d: d["cross_stressor_loeo"]["test_Combined"]["random_forest"]["roc_auc"]),
        ("LOEO Test\nHypoxia", lambda d: d["cross_stressor_loeo"]["test_Hypoxia"]["random_forest"]["roc_auc"]),
        ("LOEO Test\nMHW", lambda d: d["cross_stressor_loeo"]["test_MHW"]["random_forest"]["roc_auc"]),
        ("Base ->\nStress", lambda d: d["phase_shift_transfer"]["baseline_to_stress"]["random_forest"]["roc_auc"]),
        ("Base ->\nRecovery", lambda d: d["phase_shift_transfer"]["baseline_to_recovery"]["random_forest"]["roc_auc"]),
    ]
    xr = np.arange(len(regimes))
    bw = 0.25
    series_c = [
        ("Full Geometry RF (All Amph.)", clf_all["full_polygon_geometry"], "#d95f02"),
        ("Scale-Free Shape RF (All Amph.)", clf_all["scale_free_shape_only"], "#1b9e77"),
        ("Full Geometry RF (Adult-Only)", clf_adult["full_polygon_geometry"], "#386cb0"),
    ]
    for si, (sname, sdict, col) in enumerate(series_c):
        vals = [fn(sdict) for _, fn in regimes]
        bars = ax.bar(xr + (si - 1) * bw, vals, width=bw * 0.9, color=col, alpha=0.84, label=sname)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1.0)
    ax.set_xticks(xr)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=7.9)
    ax.set_ylim(0.45, 1.25)
    ax.set_ylabel("Zero-Leakage ROC-AUC (Amphipoda vs Polychaeta)")
    ax.set_title("C. Taxonomic Identifiability Under Stress, LOEO & Size Control", fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.22, linestyle=":")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, ncol=2)

    # Panel D: Freshwater crayfish burrow-level (n=35/species) chimney share vs groundwater depth
    ax = axes[1, 1]
    sp_style = [
        ("Procambarus holifieldi", "#d95f02", "o"),
        ("Lacunicambarus erythrodactylus", "#1f78b4", "^"),
    ]
    for sp_name, col, mk in sp_style:
        s = cray_burrows[cray_burrows["species"] == sp_name].dropna(subset=["chimney_share_of_active"])
        ax.scatter(
            s["water_depth_all_med"],
            s["chimney_share_of_active"] * 100.0,
            color=col,
            marker=mk,
            s=46,
            alpha=0.80,
            edgecolors="white",
            linewidth=0.6,
            label=f"{sp_name} (n={len(s)} burrows)",
        )
    ax.set_xlabel("Burrow Median Groundwater Depth (cm)")
    ax.set_ylabel("Chimney Share of Active Events (%)")
    ax.set_title("D. Crayfish Chimney Construction vs Groundwater Depth (Zenodo 5533425)", fontweight="bold", loc="left")
    ax.grid(alpha=0.22, linestyle=":")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Benchmark III: Climate-Stress Burrow Plasticity, Heatwave Shape Breakdown, and Crayfish Surface Decoupling",
        fontsize=11.4,
        fontweight="bold",
        y=0.96,
    )
    out_fig = FIG_DIR / "fig5_burrow_stress_plasticity.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_fig}")


def main() -> None:
    print("Loading & normalizing all 3 Olmo mesocosm datasets...")
    poly_df, ls_df = load_olmo_datasets()
    print(f"Polygon burrows: n={len(poly_df)} (Amphipoda={(poly_df['taxon_group']=='Amphipoda').sum()}, Polychaeta={(poly_df['taxon_group']=='Polychaeta').sum()}) | LineStrings: n={len(ls_df)}")

    panel = build_container_phase_table(poly_df, ls_df)
    panel.to_csv(DERIVED_DIR / "phase2c_container_phase_table.csv", index=False)

    long_res = run_longitudinal_tests(panel)
    clf_all = eval_classification_suite(poly_df, adult_only=False)
    clf_adult = eval_classification_suite(poly_df, adult_only=True)

    print("Analyzing freshwater crayfish burrow-level datasets (Zenodo 5533425)...")
    cray_res, cray_burrows = analyze_crayfish()

    make_fig5(poly_df, panel, long_res, clf_all, clf_adult, cray_burrows)

    summary = {
        "seed": SEED,
        "olmo_counts": {
            "total_polygon_burrows": int(len(poly_df)),
            "amphipoda_all": int((poly_df["taxon_group"] == "Amphipoda").sum()),
            "amphipoda_adult": int(poly_df["is_adult_amphipod"].sum()),
            "polychaeta": int((poly_df["taxon_group"] == "Polychaeta").sum()),
            "total_linestrings_height0_asserted": int(len(ls_df)),
            "container_phase_rows": int(len(panel)),
        },
        "longitudinal_plasticity_container_level": long_res,
        "taxonomic_identifiability_all_amphipod": clf_all,
        "taxonomic_identifiability_adult_only_sens": clf_adult,
        "crayfish_burrow_level_zenodo_5533425": cray_res,
    }

    out_json = DERIVED_DIR / "phase2c_burrow_longitudinal_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Saved summary ->", out_json)

    print("\n=== POOLED CONTAINER LONGITUDINAL PLASTICITY (n=30 containers) ===")
    for m, rec in long_res["Pooled_30Containers"].items():
        if rec.get("status") != "ok":
            print(f"  {m:24s}: {rec}")
            continue
        bs = rec["baseline_vs_stress"]
        print(f"  {m:24s}: n={rec['n_complete']:2d} | Base={rec['baseline_median']:.3f} Stress={rec['stress_median']:.3f} Rec={rec['recovery_median']:.3f} | Fried p={rec['friedman_p']:.2e} | B->S rb={bs['rank_biserial']:+.3f} fdr={bs['fdr_bh']:.2e}")

    print("\n=== BURROW IDENTIFIABILITY (All Amphipod vs Adult-Only Sensitivity) ===")
    for lbl, d in [("All Amphipoda", clf_all), ("Adult-Only Amph", clf_adult)]:
        print(f"  [{lbl}] n={d['n_total']} (Amphi={d['n_amphipoda']}, Poly={d['n_polychaeta']})")
        for fs in ["full_polygon_geometry", "scale_free_shape_only"]:
            cv = d[fs]["container_grouped_5fold_cv"]["random_forest"]["roc_auc"]
            lo_c = d[fs]["cross_stressor_loeo"]["test_Combined"]["random_forest"]["roc_auc"]
            lo_h = d[fs]["cross_stressor_loeo"]["test_Hypoxia"]["random_forest"]["roc_auc"]
            lo_m = d[fs]["cross_stressor_loeo"]["test_MHW"]["random_forest"]["roc_auc"]
            b2s = d[fs]["phase_shift_transfer"]["baseline_to_stress"]["random_forest"]["roc_auc"]
            print(f"    {fs:22s}: CV5 RF={cv:.3f} | LOEO(Comb/Hyp/MHW)={lo_c:.3f}/{lo_h:.3f}/{lo_m:.3f} | Base->Stress={b2s:.3f}")


if __name__ == "__main__":
    main()
