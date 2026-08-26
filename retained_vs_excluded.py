"""
RETAINED vs EXCLUDED COMPARISON
==================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Compares the 288 firms retained in the CAR estimation sample against the 19
excluded firms, on exposure score, stratum membership, and firm
characteristics. Supports the claim that exclusion is unrelated to exposure
(other than the single REGI case), so the estimated relationship applies to
firms that remained independently tradable rather than to a biased subset.

INPUT:
  results/combined_scores.csv   -- all 307 scored firms (has total_score, stratum)
  results/event_study_cars.csv  -- the 288 retained firms (has avg_score, controls)

OUTPUT:
  results/retained_vs_excluded.txt
"""

import pandas as pd
import numpy as np

scores = pd.read_csv("results/combined_scores.csv")
cars = pd.read_csv("results/event_study_cars.csv")

scores["tc"] = scores["ticker"].astype(str).str.split(".").str[0].str.upper()
cars["tc"] = cars["ticker"].astype(str).str.upper()

scores["retained"] = scores["tc"].isin(cars["tc"])

retained = scores[scores["retained"]]
excluded = scores[~scores["retained"]]

lines = []
lines.append("=" * 70)
lines.append("RETAINED (n={}) vs EXCLUDED (n={}) COMPARISON".format(len(retained), len(excluded)))
lines.append("=" * 70)

# Exposure score comparison
lines.append("\n-- Exposure score (total_score, 0-10) --")
lines.append(f"  Retained: mean={retained['total_score'].mean():.2f}, "
             f"median={retained['total_score'].median():.1f}, "
             f"n(score>=3)={int((retained['total_score']>=3).sum())}")
lines.append(f"  Excluded: mean={excluded['total_score'].mean():.2f}, "
             f"median={excluded['total_score'].median():.1f}, "
             f"n(score>=3)={int((excluded['total_score']>=3).sum())}")

# t-test on score difference (simple, no scipy dependency)
r_scores = retained["total_score"].dropna().values
e_scores = excluded["total_score"].dropna().values
mean_diff = r_scores.mean() - e_scores.mean()
se_diff = np.sqrt(r_scores.var(ddof=1)/len(r_scores) + e_scores.var(ddof=1)/len(e_scores))
t_stat = mean_diff / se_diff if se_diff > 0 else np.nan
lines.append(f"  Mean difference (retained - excluded): {mean_diff:.2f}, "
             f"approx t-stat: {t_stat:.2f}")

# Stratum membership
lines.append("\n-- Stratum membership --")
for grp, name in [(retained, "Retained"), (excluded, "Excluded")]:
    counts = grp["stratum"].value_counts()
    total = len(grp)
    parts = ", ".join(f"{k}={v} ({v/total:.0%})" for k, v in counts.items())
    lines.append(f"  {name}: {parts}")

# List excluded firms with scores, sorted by score descending, for the appendix
lines.append("\n-- Excluded firms, sorted by exposure score (highest first) --")
excl_sorted = excluded[["tc", "company_name", "total_score", "stratum"]].sort_values(
    "total_score", ascending=False)
for _, row in excl_sorted.iterrows():
    lines.append(f"  {row['tc']:<8} {row['company_name'][:35]:<35} "
                 f"score={row['total_score']:<4} stratum={row['stratum']}")

output = "\n".join(lines)
print(output)

with open("results/retained_vs_excluded.txt", "w") as f:
    f.write(output)
print("\nSaved to results/retained_vs_excluded.txt")
