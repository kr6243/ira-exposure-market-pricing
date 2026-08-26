"""
CLUSTERED STANDARD ERRORS -- Industry-clustered regression
=============================================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Re-runs the main cross-sectional CAR regression with standard errors
clustered by 3-digit NAICS industry, alongside the classical (unclustered)
SEs for direct comparison. Uses the cluster-robust ("sandwich") variance
estimator with the standard small-sample (CR1) correction:

    Var_cluster = (X'X)^-1 [ sum_g X_g' u_g u_g' X_g ] (X'X)^-1
    scaled by (N-1)/(N-K) * G/(G-1)

This is the same formula Stata's `, cluster()` option and R's sandwich
package implement, adapted here in numpy to match the existing manual-OLS
approach in event_study.py (no new heavy dependencies).

INPUT: results/event_study_cars.csv (produced by event_study.py)
OUTPUT: prints classical vs clustered SE/t-stat side by side; saves to
        results/clustered_regression_results.txt
"""

import os
import numpy as np
import pandas as pd

CARS_CSV = "results/event_study_cars.csv"
OUT_DIR = "results"
CAR_COL = "CAR_(-1,+1)"          # primary window; adjust if column name differs
EXPOSURE_COL = "avg_score"
INDUSTRY_COL = "naics"           # 3-digit NAICS cluster variable
CONTROLS = ["log_assets", "leverage", "roa", "treatment_stratum"]


def _t_cdf(t, df):
    from math import erf, sqrt
    return 0.5 * (1 + erf(t / sqrt(2)))


def build_design(df, exposure_col, controls, industry_col):
    """Build the X matrix: exposure + controls + industry dummies + const."""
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
    coeffs, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coeffs
    return coeffs, resid


def classical_se(X, resid):
    n, k = X.shape
    dof = n - k
    s2 = (resid ** 2).sum() / dof
    XtX_inv = np.linalg.inv(X.T @ X)
    cov = s2 * XtX_inv
    return np.sqrt(np.diag(cov)), dof


def clustered_se(X, resid, cluster_ids):
    """CR1 cluster-robust ('sandwich') standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    clusters = np.unique(cluster_ids)
    G = len(clusters)

    meat = np.zeros((k, k))
    for g in clusters:
        mask = cluster_ids == g
        Xg = X[mask]
        ug = resid[mask].reshape(-1, 1)
        score_g = Xg.T @ ug          # k x 1
        meat += score_g @ score_g.T  # k x k

    # small-sample correction (Stata CR1 default)
    correction = (n - 1) / (n - k) * G / (G - 1)
    cov_cluster = correction * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(cov_cluster))
    dof = G - 1   # conservative dof for cluster-robust t-test (G-1 clusters)
    return se, dof, G


def main():
    if not os.path.exists(CARS_CSV):
        print(f"ERROR: {CARS_CSV} not found. Run event_study.py first.")
        return

    df = pd.read_csv(CARS_CSV)
    needed = [CAR_COL, EXPOSURE_COL, INDUSTRY_COL] + CONTROLS
    needed = [c for c in needed if c in df.columns or c == CAR_COL]
    df = df.dropna(subset=[c for c in [CAR_COL, EXPOSURE_COL, INDUSTRY_COL] + CONTROLS if c in df.columns])

    if len(df) < 20:
        print(f"WARNING: only {len(df)} usable observations after dropping NAs — check column names.")

    df["naics_str"] = df[INDUSTRY_COL].astype(str).str.replace(".0", "", regex=False)
    df = df.dropna(subset=["naics_str"])

    y = df[CAR_COL].values
    X, labels = build_design(df, EXPOSURE_COL, CONTROLS, "naics_str")

    coeffs, resid = ols_fit(X, y)
    se_classical, dof_classical = classical_se(X, resid)
    se_cluster, dof_cluster, n_clusters = clustered_se(X, resid, df["naics_str"].values)

    t_classical = coeffs / se_classical
    t_cluster = coeffs / se_cluster
    p_classical = 2 * (1 - np.array([_t_cdf(abs(t), dof_classical) for t in t_classical]))
    p_cluster = 2 * (1 - np.array([_t_cdf(abs(t), dof_cluster) for t in t_cluster]))

    main_vars = [l for l in labels if not l.startswith("ind_")]

    lines = []
    lines.append("=" * 78)
    lines.append("CLASSICAL vs CLUSTERED (by 3-digit NAICS) STANDARD ERRORS")
    lines.append("=" * 78)
    lines.append(f"N = {len(df)}, industry clusters = {n_clusters}")
    lines.append("")
    lines.append(f"{'Variable':<20} {'Coef':>10} | {'SE (classical)':>15} {'t':>8} {'p':>8} | "
                 f"{'SE (clustered)':>15} {'t':>8} {'p':>8}")
    lines.append("-" * 100)
    for i, label in enumerate(labels):
        if label in main_vars:
            lines.append(
                f"{label:<20} {coeffs[i]:>10.5f} | "
                f"{se_classical[i]:>15.5f} {t_classical[i]:>8.3f} {p_classical[i]:>8.4f} | "
                f"{se_cluster[i]:>15.5f} {t_cluster[i]:>8.3f} {p_cluster[i]:>8.4f}"
            )
    lines.append("")
    lines.append("Industry fixed-effect coefficients suppressed for readability.")
    lines.append(f"Clustered dof = G-1 = {dof_cluster} (conservative, standard practice).")

    output = "\n".join(lines)
    print(output)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "clustered_regression_results.txt"), "w") as f:
        f.write(output)
    print(f"\nSaved to {OUT_DIR}/clustered_regression_results.txt")


if __name__ == "__main__":
    main()
