"""
INDUSTRY GRANULARITY DIAGNOSTIC
=================================
MSc Dissertation — LSE Financial Economics 2025-2026

Helps choose the NAICS granularity for the industry fixed effects in the
within-industry identification strategy. Tabulates how firms distribute across
2-, 3-, and 4-digit NAICS groups, and reports how many firms would be LOST to
singleton groups (which contribute nothing to a within-industry estimate).

DECISION RULE (pre-committed, before looking at returns):
  Use the FINEST NAICS level at which the large majority of firms sit in
  industry groups with >= MIN_GROUP_SIZE firms. Finer = better confound
  control; but groups with 1 firm drop out of the fixed-effects estimate
  entirely, and groups with 2 contribute only one comparison.

USAGE:
  Point COMBINED_CSV at the combined control+treatment sample (with a naics
  column). Run: python choose_industry_granularity.py
"""
import pandas as pd

# Point this at the combined sample once treatment scoring is merged in.
# For now it can point at the original sample to preview the control stratum.
COMBINED_CSV = "./sample_200_firms.csv"
NAICS_COL = "naics"
MIN_GROUP_SIZE = 3   # groups need at least this many firms to be "usable"

df = pd.read_csv(COMBINED_CSV, dtype={NAICS_COL: str})
df = df[df[NAICS_COL].notna()].copy()
df["naics_str"] = df[NAICS_COL].astype(str).str.replace(".0", "", regex=False).str.strip()
n_total = len(df)
print(f"Total firms with NAICS: {n_total}\n")

for digits in [2, 3, 4]:
    col = f"naics_{digits}"
    df[col] = df["naics_str"].str[:digits]
    sizes = df.groupby(col).size()
    n_groups = len(sizes)
    singletons = sizes[sizes == 1]
    usable_groups = sizes[sizes >= MIN_GROUP_SIZE]
    firms_in_singletons = int(singletons.sum())
    firms_in_usable = int(usable_groups.sum())
    firms_in_2plus = int(sizes[sizes >= 2].sum())

    print(f"=== {digits}-digit NAICS ===")
    print(f"  Groups:                         {n_groups}")
    print(f"  Singleton groups (1 firm):      {len(singletons)}  "
          f"-> {firms_in_singletons} firms drop out of FE estimate")
    print(f"  Firms in groups with >=2:       {firms_in_2plus} / {n_total} "
          f"({firms_in_2plus/n_total:.0%})")
    print(f"  Firms in groups with >={MIN_GROUP_SIZE}:       {firms_in_usable} / {n_total} "
          f"({firms_in_usable/n_total:.0%})  <- identifying sample")
    # show the biggest groups at this level
    top = sizes.sort_values(ascending=False).head(6)
    print(f"  Largest groups: " + ", ".join(f"{k}(n={v})" for k, v in top.items()))
    print()

print("DECISION GUIDE:")
print("  Pick the FINEST level where 'firms in groups with >=3' is still a")
print("  large majority (say >=70-80%) of your firms. That maximises industry")
print("  control without discarding too many firms to singleton groups.")
print("  Report this table as the justification for the level you choose.")
