"""
TABLE 2 -- Descriptive CARs by Exposure Band
================================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Builds the descriptive statistics table for CAR(-1,+1) grouped by exposure
score band: n, mean, median, standard deviation, and a 95% confidence
interval around the mean (using the normal approximation, appropriate given
band sizes here).

INPUT: results/event_study_cars.csv
OUTPUT:
  results/table2_car_by_band.txt
  results/table2_car_by_band.tex
"""

import os
import numpy as np
import pandas as pd

CARS_CSV = "results/event_study_cars.csv"
OUT_DIR = "results"
CAR_COL = "CAR_(-1,+1)"
EXPOSURE_COL = "avg_score"

BANDS = [
    (-0.1, 0, "0 (no exposure)"),
    (0, 2, "1-2 (low)"),
    (2, 5, "3-5 (moderate)"),
    (5, 10, "6-10 (high)"),
]


def main():
    if not os.path.exists(CARS_CSV):
        print(f"ERROR: {CARS_CSV} not found."); return

    df = pd.read_csv(CARS_CSV)
    df = df.dropna(subset=[CAR_COL, EXPOSURE_COL])

    rows = []
    for lo, hi, label in BANDS:
        band = df[(df[EXPOSURE_COL] > lo) & (df[EXPOSURE_COL] <= hi)]
        n = len(band)
        if n == 0:
            continue
        mean = band[CAR_COL].mean()
        median = band[CAR_COL].median()
        sd = band[CAR_COL].std()
        se = sd / np.sqrt(n) if n > 1 else np.nan
        ci_low = mean - 1.96 * se
        ci_high = mean + 1.96 * se
        rows.append({
            "band": label, "n": n, "mean": mean, "median": median,
            "sd": sd, "ci_low": ci_low, "ci_high": ci_high
        })

    # Also full sample row
    n_all = len(df)
    mean_all = df[CAR_COL].mean()
    median_all = df[CAR_COL].median()
    sd_all = df[CAR_COL].std()
    se_all = sd_all / np.sqrt(n_all)
    rows.append({
        "band": "Full sample", "n": n_all, "mean": mean_all, "median": median_all,
        "sd": sd_all, "ci_low": mean_all - 1.96*se_all, "ci_high": mean_all + 1.96*se_all
    })

    # ---- Plain text ----
    lines = []
    lines.append("=" * 95)
    lines.append("TABLE 2. Cumulative abnormal returns (-1,+1) by exposure band")
    lines.append("=" * 95)
    lines.append(f"{'Exposure band':<20} {'n':>5} {'Mean CAR':>10} {'Median':>10} {'SD':>10} {'95% CI':>22}")
    lines.append("-" * 95)
    for r in rows:
        ci_str = f"[{r['ci_low']*100:.2f}%, {r['ci_high']*100:.2f}%]"
        lines.append(f"{r['band']:<20} {r['n']:>5} {r['mean']*100:>9.2f}% {r['median']*100:>9.2f}% "
                     f"{r['sd']*100:>9.2f}% {ci_str:>22}")
    lines.append("-" * 95)
    lines.append("CI = 95% confidence interval around the mean (normal approximation).")

    txt = "\n".join(lines)
    print(txt)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "table2_car_by_band.txt"), "w") as f:
        f.write(txt)

    # ---- LaTeX ----
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\centering")
    tex.append(r"\caption{Cumulative abnormal returns (day $-1$ to $+1$) by IRA exposure band}")
    tex.append(r"\label{tab:car_by_band}")
    tex.append(r"\begin{tabular}{lccccc}")
    tex.append(r"\hline\hline")
    tex.append(r"Exposure band & $n$ & Mean CAR & Median & SD & 95\% CI \\")
    tex.append(r"\hline")
    for r in rows:
        ci_str = f"[{r['ci_low']*100:.2f}\\%, {r['ci_high']*100:.2f}\\%]"
        tex.append(f"{r['band']} & {r['n']} & {r['mean']*100:.2f}\\% & {r['median']*100:.2f}\\% & "
                   f"{r['sd']*100:.2f}\\% & {ci_str} \\\\")
    tex.append(r"\hline\hline")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    tex_out = "\n".join(tex)
    with open(os.path.join(OUT_DIR, "table2_car_by_band.tex"), "w") as f:
        f.write(tex_out)

    print(f"\nSaved:\n  {OUT_DIR}/table2_car_by_band.txt\n  {OUT_DIR}/table2_car_by_band.tex")


if __name__ == "__main__":
    main()
