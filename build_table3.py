"""
TABLE 3 -- Main Regression Table (publication-ready)
========================================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Builds the formatted main regression table: CAR(-1,+1) on averaged exposure
score, with 3-digit NAICS fixed effects, reporting BOTH classical and
clustered standard errors (clustered by 3-digit NAICS) so the reader can see
the effect of the correction directly -- this is the standard way applied
papers present a clustering robustness check within the main table itself.

INPUT: results/event_study_cars.csv
OUTPUT:
  results/table3_main_regression.txt   (plain text, for reading/checking)
  results/table3_main_regression.tex   (LaTeX, ready to paste into Overleaf)
"""

import os
import numpy as np
import pandas as pd

CARS_CSV = "results/event_study_cars.csv"
OUT_DIR = "results"
CAR_COL = "CAR_(-1,+1)"
EXPOSURE_COL = "avg_score"
INDUSTRY_COL = "naics"
CONTROLS = ["log_assets", "treatment_stratum"]
CONTROL_LABELS = {
    "log_assets": "Firm size (log assets)",
    "leverage": "Leverage",
    "roa": "Return on assets",
    "treatment_stratum": "Targeted stratum indicator",
}


def _t_cdf(t, df):
    from math import erf, sqrt
    return 0.5 * (1 + erf(t / sqrt(2)))


def build_design(df, exposure_col, controls, industry_col):
    x_cols, x_labels = [], []
    x_cols.append(df[exposure_col].values); x_labels.append(exposure_col)
    used_controls = []
    for c in controls:
        if c in df.columns:
            x_cols.append(df[c].values); x_labels.append(c); used_controls.append(c)
    dummies = pd.get_dummies(df[industry_col], prefix="ind", drop_first=True)
    for col in dummies.columns:
        x_cols.append(dummies[col].values.astype(float)); x_labels.append(col)
    x_cols.append(np.ones(len(df))); x_labels.append("const")
    X = np.column_stack(x_cols)
    return X, x_labels, used_controls, dummies.shape[1]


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


def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""


def main():
    if not os.path.exists(CARS_CSV):
        print(f"ERROR: {CARS_CSV} not found."); return

    df = pd.read_csv(CARS_CSV)
    reg_vars = [CAR_COL, EXPOSURE_COL, INDUSTRY_COL] + [c for c in CONTROLS if c in df.columns]
    df = df.dropna(subset=reg_vars).copy()
    df["ind_str"] = df[INDUSTRY_COL].astype(str).str.replace(".0", "", regex=False)

    y = df[CAR_COL].values
    X, labels, used_controls, n_industry_dummies = build_design(df, EXPOSURE_COL, CONTROLS, "ind_str")
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coeffs
    n, k = X.shape

    se_classical, dof_classical = classical_se(X, resid)
    se_cluster, dof_cluster, n_clusters = clustered_se(X, resid, df["ind_str"].values)

    y_hat = X @ coeffs
    r2 = 1 - (resid**2).sum() / ((y - y.mean())**2).sum()
    adj_r2 = 1 - (1 - r2) * (n - 1) / dof_classical

    main_vars = [EXPOSURE_COL] + used_controls

    # ---- Plain text version ----
    lines = []
    lines.append("=" * 90)
    lines.append("TABLE 3. Main cross-sectional regression: CAR(-1,+1) on IRA exposure")
    lines.append("=" * 90)
    lines.append(f"{'Variable':<28} {'Coef.':>10} {'SE (classical)':>16} {'SE (clustered)':>16} {'t (clustered)':>14}")
    lines.append("-" * 90)
    for i, label in enumerate(labels):
        if label in main_vars:
            display = "IRA exposure score" if label == EXPOSURE_COL else CONTROL_LABELS.get(label, label)
            t_cl = coeffs[i] / se_cluster[i]
            p_cl = 2 * (1 - _t_cdf(abs(t_cl), dof_cluster))
            lines.append(f"{display:<28} {coeffs[i]:>10.5f} {se_classical[i]:>16.5f} "
                         f"{se_cluster[i]:>16.5f} {t_cl:>10.3f}{stars(p_cl)}")
    lines.append("-" * 90)
    lines.append(f"Constant                    {coeffs[labels.index('const')]:>10.5f}")
    lines.append("")
    lines.append(f"3-digit NAICS fixed effects: Yes ({n_industry_dummies + 1} industry groups)")
    lines.append(f"Observations: {n}")
    lines.append(f"R-squared: {r2:.3f}    Adjusted R-squared: {adj_r2:.3f}")
    lines.append(f"Standard errors clustered by 3-digit NAICS industry ({n_clusters} clusters)")
    lines.append("Significance: *** p<0.01, ** p<0.05, * p<0.10 (based on clustered SEs)")

    txt_output = "\n".join(lines)
    print(txt_output)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "table3_main_regression.txt"), "w") as f:
        f.write(txt_output)

    # ---- LaTeX version ----
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\centering")
    tex.append(r"\caption{Main cross-sectional regression: CAR(-1,+1) on IRA exposure}")
    tex.append(r"\label{tab:main_regression}")
    tex.append(r"\begin{tabular}{lcc}")
    tex.append(r"\hline\hline")
    tex.append(r"Variable & Coefficient & Clustered SE \\")
    tex.append(r"\hline")
    for i, label in enumerate(labels):
        if label in main_vars:
            display = "IRA exposure score" if label == EXPOSURE_COL else CONTROL_LABELS.get(label, label)
            t_cl = coeffs[i] / se_cluster[i]
            p_cl = 2 * (1 - _t_cdf(abs(t_cl), dof_cluster))
            tex.append(f"{display} & {coeffs[i]:.5f}{stars(p_cl)} & ({se_cluster[i]:.5f}) \\\\")
    tex.append(r"\hline")
    tex.append(f"3-digit NAICS fixed effects & \\multicolumn{{2}}{{c}}{{Yes}} \\\\")
    tex.append(f"Observations & \\multicolumn{{2}}{{c}}{{{n}}} \\\\")
    tex.append(f"R-squared & \\multicolumn{{2}}{{c}}{{{r2:.3f}}} \\\\")
    tex.append(f"Adjusted R-squared & \\multicolumn{{2}}{{c}}{{{adj_r2:.3f}}} \\\\")
    tex.append(r"\hline\hline")
    tex.append(r"\multicolumn{3}{l}{\footnotesize Standard errors clustered by 3-digit NAICS industry ("
              + str(n_clusters) + r" clusters), in parentheses.} \\")
    tex.append(r"\multicolumn{3}{l}{\footnotesize *** p$<$0.01, ** p$<$0.05, * p$<$0.10.} \\")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    tex_output = "\n".join(tex)
    with open(os.path.join(OUT_DIR, "table3_main_regression.tex"), "w") as f:
        f.write(tex_output)

    print(f"\nSaved:")
    print(f"  {OUT_DIR}/table3_main_regression.txt")
    print(f"  {OUT_DIR}/table3_main_regression.tex")


if __name__ == "__main__":
    main()
