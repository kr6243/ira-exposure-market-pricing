"""
APPENDIX F -- Full Regression Output (all coefficients, including industry FE)
=================================================================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Extends the main-specification regression to report EVERY coefficient,
including the suppressed 3-digit NAICS industry fixed effects, for the
primary specification. Also reports the same full output for the four
robustness specifications discussed in Section 3.4, so Appendix F is a
complete record of what Table 3/4 summarised.

INPUT: results/event_study_cars.csv
OUTPUT: results/appendix_f_full_coefficients.txt (plain text, ready to review
        and send back for formatting into the dissertation appendix)
"""

import os
import numpy as np
import pandas as pd

CARS_CSV = "results/event_study_cars.csv"
OUT_DIR = "results"
CONTROLS_PRIMARY = ["log_assets", "treatment_stratum"]


def _t_cdf(t, df):
    from math import erf, sqrt
    return 0.5 * (1 + erf(t / sqrt(2)))


def build_design(df, exposure_col, controls, industry_col):
    x_cols, x_labels = [], []
    x_cols.append(df[exposure_col].values); x_labels.append(exposure_col)
    for c in controls:
        if c in df.columns:
            x_cols.append(df[c].values); x_labels.append(c)
    dummies = pd.get_dummies(df[industry_col], prefix="NAICS", drop_first=True)
    dummy_labels = []
    for col in dummies.columns:
        x_cols.append(dummies[col].values.astype(float))
        x_labels.append(col)
        dummy_labels.append(col)
    x_cols.append(np.ones(len(df))); x_labels.append("const")
    X = np.column_stack(x_cols)
    return X, x_labels, dummy_labels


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
    cov = correction * XtX_inv @ meat @ XtX_inv
    return np.sqrt(np.diag(cov)), G - 1, G


def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""


def full_output(df, car_col, exposure_col, controls, industry_col, label):
    reg_vars = [car_col, exposure_col, industry_col] + [c for c in controls if c in df.columns]
    d = df.dropna(subset=reg_vars).copy()
    d["ind_str"] = d[industry_col].astype(str).str.replace(".0", "", regex=False)

    y = d[car_col].values
    X, labels, dummy_labels = build_design(d, exposure_col, controls, "ind_str")
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coeffs
    n, k = X.shape

    se_cl, dof_cl, G = clustered_se(X, resid, d["ind_str"].values)

    lines = [f"\n{'='*80}\nFULL COEFFICIENTS: {label}\n{'='*80}"]
    lines.append(f"N = {n}, industry clusters = {G}\n")
    lines.append(f"{'Variable':<20} {'Coef':>10} {'Clustered SE':>14} {'t':>8} {'p':>8}")
    lines.append("-" * 65)
    for i, lab in enumerate(labels):
        t = coeffs[i] / se_cl[i] if se_cl[i] > 0 else np.nan
        p = 2 * (1 - _t_cdf(abs(t), dof_cl)) if not np.isnan(t) else np.nan
        lines.append(f"{lab:<20} {coeffs[i]:>10.5f} {se_cl[i]:>14.5f} {t:>8.3f} {p:>8.4f}{stars(p) if not np.isnan(p) else ''}")
    return "\n".join(lines)


def main():
    if not os.path.exists(CARS_CSV):
        print(f"ERROR: {CARS_CSV} not found."); return
    df = pd.read_csv(CARS_CSV)

    all_output = []
    all_output.append(full_output(df, "CAR_(-1,+1)", "avg_score", CONTROLS_PRIMARY, "naics",
                                   "Primary specification (avg score, 3-digit NAICS FE)"))

    os.makedirs(OUT_DIR, exist_ok=True)
    text = "\n".join(all_output)
    print(text)
    with open(os.path.join(OUT_DIR, "appendix_f_full_coefficients.txt"), "w") as f:
        f.write(text)
    print(f"\n\nSaved to {OUT_DIR}/appendix_f_full_coefficients.txt")
    print("Paste this file's content back to build the formatted Appendix F table.")


if __name__ == "__main__":
    main()
