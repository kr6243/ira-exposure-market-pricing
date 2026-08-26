"""
CLUSTERED STANDARD ERRORS -- All specifications
==================================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Runs classical vs 3-digit-NAICS-clustered standard errors across every
specification reported in the Results/Robustness sections:
  - Main: averaged score, 3-digit NAICS FE
  - Claude score alone, 3-digit NAICS FE
  - GPT-4o score alone, 3-digit NAICS FE
  - Averaged score, 2-digit NAICS FE  (clustered by 2-digit here)
  - Averaged score, alternative event windows: (0,+1), (-1,+3), (0,0)

INPUT: results/event_study_cars.csv
OUTPUT: prints a single side-by-side table for all specs; saves to
        results/clustered_all_specs_results.txt
"""

import os
import numpy as np
import pandas as pd

CARS_CSV = "results/event_study_cars.csv"
OUT_DIR = "results"
CONTROLS = ["log_assets", "leverage", "roa", "treatment_stratum"]


def _t_cdf(t, df):
    from math import erf, sqrt
    return 0.5 * (1 + erf(t / sqrt(2)))


def build_design(df, exposure_col, controls, industry_col):
    x_cols, x_labels = [], []
    x_cols.append(df[exposure_col].values); x_labels.append(exposure_col)
    for c in controls:
        if c in df.columns:
            x_cols.append(df[c].values); x_labels.append(c)
    dummies = pd.get_dummies(df[industry_col], prefix="ind", drop_first=True)
    for col in dummies.columns:
        x_cols.append(dummies[col].values.astype(float)); x_labels.append(col)
    x_cols.append(np.ones(len(df))); x_labels.append("const")
    X = np.column_stack(x_cols)
    return X, x_labels


def ols_fit(X, y):
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coeffs
    return coeffs, resid


def classical_se(X, resid):
    n, k = X.shape
    dof = n - k
    s2 = (resid ** 2).sum() / dof
    XtX_inv = np.linalg.inv(X.T @ X)
    return np.sqrt(np.diag(s2 * XtX_inv)), dof


def clustered_se(X, resid, cluster_ids):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    clusters = np.unique(cluster_ids)
    G = len(clusters)
    meat = np.zeros((k, k))
    for g in clusters:
        mask = cluster_ids == g
        Xg = X[mask]
        ug = resid[mask].reshape(-1, 1)
        score_g = Xg.T @ ug
        meat += score_g @ score_g.T
    correction = (n - 1) / (n - k) * G / (G - 1)
    cov_cluster = correction * XtX_inv @ meat @ XtX_inv
    return np.sqrt(np.diag(cov_cluster)), G - 1, G


def run_spec(df, car_col, exposure_col, industry_col, controls, label):
    reg_vars = [car_col, exposure_col, industry_col] + [c for c in controls if c in df.columns]
    d = df.dropna(subset=reg_vars).copy()
    if len(d) < 20:
        return None
    d["ind_str"] = d[industry_col].astype(str).str.replace(".0", "", regex=False)

    y = d[car_col].values
    X, labels = build_design(d, exposure_col, controls, "ind_str")
    coeffs, resid = ols_fit(X, y)

    se_c, dof_c = classical_se(X, resid)
    se_cl, dof_cl, G = clustered_se(X, resid, d["ind_str"].values)

    idx = labels.index(exposure_col)
    t_c = coeffs[idx] / se_c[idx]
    t_cl = coeffs[idx] / se_cl[idx]
    p_c = 2 * (1 - _t_cdf(abs(t_c), dof_c))
    p_cl = 2 * (1 - _t_cdf(abs(t_cl), dof_cl))

    return {
        "spec": label, "n": len(d), "n_clusters": G,
        "coef": coeffs[idx],
        "se_classical": se_c[idx], "t_classical": t_c, "p_classical": p_c,
        "se_cluster": se_cl[idx], "t_cluster": t_cl, "p_cluster": p_cl,
    }


def main():
    if not os.path.exists(CARS_CSV):
        print(f"ERROR: {CARS_CSV} not found."); return
    df = pd.read_csv(CARS_CSV)

    specs = []

    # Main: averaged score, primary window, 3-digit NAICS
    r = run_spec(df, "CAR_(-1,+1)", "avg_score", "naics", CONTROLS, "Main (avg score, 3-digit NAICS, (-1,+1))")
    if r: specs.append(r)

    # Claude alone
    if "claude_total" in df.columns:
        r = run_spec(df, "CAR_(-1,+1)", "claude_total", "naics", CONTROLS, "Claude score alone")
        if r: specs.append(r)

    # GPT alone
    if "gpt4o_total" in df.columns:
        r = run_spec(df, "CAR_(-1,+1)", "gpt4o_total", "naics", CONTROLS, "GPT-4o score alone")
        if r: specs.append(r)

    # 2-digit NAICS FE (and cluster at 2-digit too, matching the FE level)
    df["naics_2d"] = df["naics"].astype(str).str.replace(".0", "", regex=False).str[:2]
    r = run_spec(df, "CAR_(-1,+1)", "avg_score", "naics_2d", CONTROLS, "Avg score, 2-digit NAICS FE (clustered 2-digit)")
    if r: specs.append(r)

    # Alternative windows, 3-digit NAICS
    for wname, col in [("(0,+1)", "CAR_(0,+1)"), ("(-1,+3)", "CAR_(-1,+3)"), ("(0,0)", "CAR_(0,0)")]:
        if col in df.columns:
            r = run_spec(df, col, "avg_score", "naics", CONTROLS, f"Avg score, window {wname}")
            if r: specs.append(r)

    lines = []
    lines.append("=" * 110)
    lines.append("CLUSTERED (by industry) vs CLASSICAL STANDARD ERRORS -- ALL SPECIFICATIONS")
    lines.append("Reported coefficient/t/p is for the EXPOSURE variable in each spec.")
    lines.append("=" * 110)
    lines.append(f"{'Specification':<45} {'N':>5} {'Clus':>5} {'Coef':>9} | "
                 f"{'t (classical)':>13} {'p (classical)':>13} | {'t (clustered)':>13} {'p (clustered)':>13}")
    lines.append("-" * 130)
    for r in specs:
        lines.append(
            f"{r['spec']:<45} {r['n']:>5} {r['n_clusters']:>5} {r['coef']:>9.5f} | "
            f"{r['t_classical']:>13.3f} {r['p_classical']:>13.4f} | "
            f"{r['t_cluster']:>13.3f} {r['p_cluster']:>13.4f}"
        )
    lines.append("")
    lines.append("Significance under clustered SEs: p<0.05 unless noted otherwise.")

    output = "\n".join(lines)
    print(output)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "clustered_all_specs_results.txt"), "w") as f:
        f.write(output)
    print(f"\nSaved to {OUT_DIR}/clustered_all_specs_results.txt")


if __name__ == "__main__":
    main()
