"""
TABLE 4 -- Robustness Checks (all specifications side by side)
==================================================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Builds the full robustness table combining every specification discussed in
the Results section: main (avg score), Claude-only, GPT-4o-only, 2-digit
NAICS, three alternative event windows, and the four-control check. Reports
the exposure coefficient, classical and clustered t-stats/p-values, N, and
number of clusters for each row.

INPUT: results/event_study_cars.csv
OUTPUT:
  results/table4_robustness.txt
  results/table4_robustness.tex
"""

import os
import numpy as np
import pandas as pd

CARS_CSV = "results/event_study_cars.csv"
OUT_DIR = "results"
FOUR_CONTROLS = ["log_assets", "leverage", "roa", "treatment_stratum"]
TWO_CONTROLS = ["log_assets", "treatment_stratum"]


def _t_cdf(t, df):
    from math import erf, sqrt
    return 0.5 * (1 + erf(t / sqrt(2)))


def build_design(df, exposure_col, controls, industry_col):
    x_cols, x_labels = [], []
    x_cols.append(df[exposure_col].values); x_labels.append(exposure_col)
    used = []
    for c in controls:
        if c in df.columns:
            x_cols.append(df[c].values); x_labels.append(c); used.append(c)
    dummies = pd.get_dummies(df[industry_col], prefix="ind", drop_first=True)
    for col in dummies.columns:
        x_cols.append(dummies[col].values.astype(float)); x_labels.append(col)
    x_cols.append(np.ones(len(df))); x_labels.append("const")
    X = np.column_stack(x_cols)
    return X, x_labels, used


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
    cov = correction * XtX_inv @ meat @ XtX_inv
    return np.sqrt(np.diag(cov)), G - 1, G


def run_spec(df, car_col, exposure_col, industry_col, controls, label):
    reg_vars = [car_col, exposure_col, industry_col] + [c for c in controls if c in df.columns]
    d = df.dropna(subset=reg_vars).copy()
    if len(d) < 20:
        return None
    d["ind_str"] = d[industry_col].astype(str).str.replace(".0", "", regex=False)

    y = d[car_col].values
    X, labels, used = build_design(d, exposure_col, controls, "ind_str")
    coeffs, resid = ols_fit(X, y)

    se_c, dof_c = classical_se(X, resid)
    se_cl, dof_cl, G = clustered_se(X, resid, d["ind_str"].values)

    idx = labels.index(exposure_col)
    t_c = coeffs[idx] / se_c[idx]
    t_cl = coeffs[idx] / se_cl[idx]
    p_cl = 2 * (1 - _t_cdf(abs(t_cl), dof_cl))

    return {"spec": label, "n": len(d), "n_clusters": G, "coef": coeffs[idx],
            "t_classical": t_c, "t_cluster": t_cl, "p_cluster": p_cl}


def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""


def main():
    if not os.path.exists(CARS_CSV):
        print(f"ERROR: {CARS_CSV} not found."); return
    df = pd.read_csv(CARS_CSV)

    specs = []
    r = run_spec(df, "CAR_(-1,+1)", "avg_score", "naics", TWO_CONTROLS, "Main (averaged score)")
    if r: specs.append(r)
    if "claude_total" in df.columns:
        r = run_spec(df, "CAR_(-1,+1)", "claude_total", "naics", TWO_CONTROLS, "Claude score alone")
        if r: specs.append(r)
    if "gpt4o_total" in df.columns:
        r = run_spec(df, "CAR_(-1,+1)", "gpt4o_total", "naics", TWO_CONTROLS, "GPT-4o score alone")
        if r: specs.append(r)
    df["naics_2d"] = df["naics"].astype(str).str.replace(".0", "", regex=False).str[:2]
    r = run_spec(df, "CAR_(-1,+1)", "avg_score", "naics_2d", TWO_CONTROLS, "2-digit NAICS FE")
    if r: specs.append(r)
    for wname, col in [("(0,+1)", "CAR_(0,+1)"), ("(-1,+3)", "CAR_(-1,+3)"), ("(0,0)", "CAR_(0,0)")]:
        if col in df.columns:
            r = run_spec(df, col, "avg_score", "naics", TWO_CONTROLS, f"Window {wname}")
            if r: specs.append(r)
    r = run_spec(df, "CAR_(-1,+1)", "avg_score", "naics", FOUR_CONTROLS, "Four controls (smaller N)")
    if r: specs.append(r)

    lines = []
    lines.append("=" * 105)
    lines.append("TABLE 4. Robustness checks -- exposure coefficient across specifications")
    lines.append("=" * 105)
    lines.append(f"{'Specification':<32} {'N':>5} {'Clusters':>9} {'Coef.':>9} {'t (clustered)':>14} {'p (clustered)':>14}")
    lines.append("-" * 105)
    for r in specs:
        lines.append(f"{r['spec']:<32} {r['n']:>5} {r['n_clusters']:>9} {r['coef']:>9.5f} "
                     f"{r['t_cluster']:>14.3f}{stars(r['p_cluster']):<3} {r['p_cluster']:>11.4f}")
    lines.append("-" * 105)
    lines.append("All standard errors clustered by industry (3-digit NAICS, except the 2-digit row).")
    lines.append("Significance: *** p<0.01, ** p<0.05, * p<0.10.")

    txt = "\n".join(lines)
    print(txt)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "table4_robustness.txt"), "w") as f:
        f.write(txt)

    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\centering")
    tex.append(r"\caption{Robustness checks: IRA exposure coefficient across specifications}")
    tex.append(r"\label{tab:robustness}")
    tex.append(r"\begin{tabular}{lcccc}")
    tex.append(r"\hline\hline")
    tex.append(r"Specification & $N$ & Coefficient & $t$ (clustered) & $p$ \\")
    tex.append(r"\hline")
    for r in specs:
        tex.append(f"{r['spec']} & {r['n']} & {r['coef']:.5f}{stars(r['p_cluster'])} & "
                   f"{r['t_cluster']:.3f} & {r['p_cluster']:.4f} \\\\")
    tex.append(r"\hline\hline")
    tex.append(r"\multicolumn{5}{l}{\footnotesize Standard errors clustered by industry (3-digit NAICS unless noted).} \\")
    tex.append(r"\multicolumn{5}{l}{\footnotesize *** p$<$0.01, ** p$<$0.05, * p$<$0.10.} \\")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    with open(os.path.join(OUT_DIR, "table4_robustness.tex"), "w") as f:
        f.write("\n".join(tex))

    print(f"\nSaved:\n  {OUT_DIR}/table4_robustness.txt\n  {OUT_DIR}/table4_robustness.tex")


if __name__ == "__main__":
    main()
