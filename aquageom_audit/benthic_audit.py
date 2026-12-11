"""
Benchmark III module: longitudinal benthic burrow plasticity (Friedman + paired
Wilcoxon with rank-biserial effect size and BH-FDR) and cross-stressor LOEO
generalization under container-grouped CV.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def bh_fdr(pvals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg step-up false discovery rate adjustment."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
        adj[i] = prev
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return [float(v) for v in out]


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute non-parametric Cliff's delta effect size."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) == 0 or len(ya) == 0:
        return float("nan")
    diffs = xa[:, None] - ya[None, :]
    return float((np.sum(diffs > 0) - np.sum(diffs < 0)) / (len(xa) * len(ya)))


def paired_wilcoxon_with_rb(x: Sequence[float], y: Sequence[float]) -> Dict:
    """Two-sided Wilcoxon signed-rank test (y vs x) plus matched-pairs rank-biserial r_rb."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    d = ya - xa
    nz = d != 0
    n_nz = int(np.sum(nz))
    if n_nz == 0:
        return {"n": int(len(xa)), "n_nonzero": 0, "p": 1.0, "rank_biserial_r": 0.0, "median_diff": 0.0}
    stat = wilcoxon(ya, xa, zero_method="wilcox")
    ranks = rankdata(np.abs(d[nz]))
    w_pos = float(np.sum(ranks[d[nz] > 0]))
    w_neg = float(np.sum(ranks[d[nz] < 0]))
    r_rb = (w_pos - w_neg) / max(1e-12, w_pos + w_neg)
    return {
        "n": int(len(xa)),
        "n_nonzero": n_nz,
        "p": float(stat.pvalue),
        "rank_biserial_r": float(r_rb),
        "median_diff": float(np.median(d)),
    }


def audit_longitudinal_plasticity(
    df_container_phase: pd.DataFrame,
    metric_cols: Sequence[str],
    id_col: str = "container_uid",
    phase_col: str = "phase",
    phases: Sequence[str] = ("Baseline", "Stress", "Recovery"),
) -> Dict:
    """Run matched Friedman and paired post-hoc Wilcoxon tests with global BH-FDR correction."""
    out: Dict = {}
    wilcoxon_records = []
    phase_list = list(phases)
    if len(phase_list) != 3:
        raise ValueError(f"Expected 3 longitudinal phases, got {phase_list}")

    for m in metric_cols:
        piv = df_container_phase.pivot(index=id_col, columns=phase_col, values=m)[phase_list].dropna()
        n_comp = len(piv)
        if n_comp < 5:
            out[m] = {"status": "insufficient_matched_units", "n_complete": int(n_comp)}
            continue

        arrays = [piv[p].to_numpy(dtype=float) for p in phase_list]
        stat_f, p_f = friedmanchisquare(*arrays)
        w01 = paired_wilcoxon_with_rb(arrays[0], arrays[1])
        w12 = paired_wilcoxon_with_rb(arrays[1], arrays[2])
        w02 = paired_wilcoxon_with_rb(arrays[0], arrays[2])

        out[m] = {
            "status": "ok",
            "n_complete": int(n_comp),
            "medians": {p: float(piv[p].median()) for p in phase_list},
            "friedman_chi2": float(stat_f),
            "friedman_p": float(p_f),
            f"{phase_list[0]}_vs_{phase_list[1]}": w01,
            f"{phase_list[1]}_vs_{phase_list[2]}": w12,
            f"{phase_list[0]}_vs_{phase_list[2]}": w02,
        }
        wilcoxon_records.extend([w01, w12, w02])

    if wilcoxon_records:
        qvals = bh_fdr([r["p"] for r in wilcoxon_records])
        for rec, q in zip(wilcoxon_records, qvals):
            rec["fdr_bh"] = float(q)

    return out


def audit_loeo_transfer(
    df_burrows: pd.DataFrame,
    full_features: Sequence[str],
    shape_features: Sequence[str],
    label_col: str,
    group_col: str,
    exp_col: str,
    n_splits: int = 5,
    seed: int = 20261202,
) -> Dict:
    """Compare full metric geometry vs scale-free shape under grouped CV and Leave-One-Experiment-Out."""
    y = df_burrows[label_col].to_numpy(dtype=int)
    groups = df_burrows[group_col].to_numpy()
    exps = sorted(df_burrows[exp_col].unique().tolist())

    clfs = {
        "logistic_regression": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=1
        ),
    }

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    cv_splits = list(sgkf.split(np.zeros(len(y)), y, groups))
    for tr_i, te_i in cv_splits:
        assert len(set(groups[tr_i]).intersection(set(groups[te_i]))) == 0

    out: Dict = {}
    for fset_name, feats in [("full_metric_geometry", full_features), ("scale_free_shape_only", shape_features)]:
        X = df_burrows[list(feats)].to_numpy(dtype=float)

        cv_res = {}
        for mname, maker in clfs.items():
            oof_p = np.zeros(len(y), dtype=float)
            oof_y = np.zeros(len(y), dtype=int)
            for tr_i, te_i in cv_splits:
                clf = maker()
                clf.fit(X[tr_i], y[tr_i])
                oof_p[te_i] = clf.predict_proba(X[te_i])[:, 1]
                oof_y[te_i] = clf.predict(X[te_i])
            cv_res[mname] = {
                "roc_auc": float(roc_auc_score(y, oof_p)),
                "balanced_accuracy": float(balanced_accuracy_score(y, oof_y)),
                "macro_f1": float(f1_score(y, oof_y, average="macro")),
            }

        loeo_res = {}
        for held in exps:
            te_mask = (df_burrows[exp_col] == held).to_numpy()
            tr_mask = ~te_mask
            fold_d = {}
            for mname, maker in clfs.items():
                clf = maker()
                clf.fit(X[tr_mask], y[tr_mask])
                prob = clf.predict_proba(X[te_mask])[:, 1]
                pred = clf.predict(X[te_mask])
                fold_d[mname] = {
                    "roc_auc": float(roc_auc_score(y[te_mask], prob)),
                    "balanced_accuracy": float(balanced_accuracy_score(y[te_mask], pred)),
                    "macro_f1": float(f1_score(y[te_mask], pred, average="macro")),
                }
            loeo_res[f"test_{held}"] = fold_d

        out[fset_name] = {
            "container_grouped_cv": cv_res,
            "leave_one_experiment_out": loeo_res,
        }
    return out
