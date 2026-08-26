"""
STRATIFIED RANDOM SAMPLE DRAWING SCRIPT
==========================================
MSc Dissertation -- LSE Financial Economics 2025-2026

This script draws a stratified random sample of 200 firms from the
Compustat universe of US-listed firms with FY2021 revenue >= $500M.

Methodology:
  - Universe: US-listed firms (NYSE, AMEX, NASDAQ) with FY2021 revenue >= $500M
  - Three pre-specified revenue strata:
    * Large    (>= $10B)  -> 60 firms
    * Medium   ($1B-$10B) -> 80 firms
    * Small    ($500M-$1B) -> 60 firms
  - Sampling: stratified random within each band
  - Random seed: 2026 (fixed for reproducibility)

USAGE:
    1. Download Compustat Fundamentals Annual for FY2021 from WRDS as CSV
    2. Place the file in the same folder as this script (default name: WRDS.csv)
    3. Run: python draw_sample.py

OUTPUTS:
    - sample_200_firms.csv: the final sample with full metadata
    - companies_list_200.py: drop-in COMPANIES list for the scoring pipeline
"""

import pandas as pd
import numpy as np
import sys

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE  = "WRDS.csv"           # Compustat CSV downloaded from WRDS
OUTPUT_CSV  = "sample_200_firms.csv"
OUTPUT_PY   = "companies_list_200.py"

SAMPLE_TARGETS = {
    "Large":  60,    # revenue >= $10B
    "Medium": 80,    # revenue $1B - $10B
    "Small":  60,    # revenue $500M - $1B
}

REVENUE_THRESHOLD = 500            # millions; excludes micro-caps
EXCHANGES         = [11, 12, 14]   # NYSE, AMEX, NASDAQ
SEED              = 2026

# ============================================================
# LOAD AND FILTER UNIVERSE
# ============================================================

print(f"Loading {INPUT_FILE}...")
try:
    df = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print(f"ERROR: {INPUT_FILE} not found. Place the WRDS CSV in this folder.")
    sys.exit(1)

print(f"Initial rows: {len(df):,}")

# Filter: revenue >= $500M
df = df[df['revt'] >= REVENUE_THRESHOLD].copy()
print(f"After revenue filter (>=${REVENUE_THRESHOLD}M): {len(df):,}")

# Deduplicate by gvkey
df = df.drop_duplicates(subset='gvkey').copy()
print(f"After dedup by gvkey: {len(df):,}")

# Filter to major US exchanges
df = df[df['exchg'].isin(EXCHANGES)].copy()
print(f"After NYSE/AMEX/NASDAQ filter: {len(df):,}")

# Drop missing CIK
df = df[df['cik'].notna()].copy()
print(f"After dropping missing CIK: {len(df):,}")

# ============================================================
# STRATIFY
# ============================================================

def revenue_band(r):
    if r >= 10000:
        return "Large"
    elif r >= 1000:
        return "Medium"
    else:
        return "Small"

df['stratum'] = df['revt'].apply(revenue_band)

print(f"\nUniverse by stratum:")
for stratum in ["Large", "Medium", "Small"]:
    print(f"  {stratum:<8} {len(df[df['stratum']==stratum]):,} firms")

# ============================================================
# DRAW STRATIFIED RANDOM SAMPLE
# ============================================================

print(f"\nDrawing sample with seed = {SEED}...")
np.random.seed(SEED)

samples = []
for stratum, n_target in SAMPLE_TARGETS.items():
    stratum_df = df[df['stratum'] == stratum].copy()
    n_available = len(stratum_df)
    n_sample = min(n_target, n_available)
    sampled = stratum_df.sample(n=n_sample, random_state=SEED, replace=False)
    samples.append(sampled)
    print(f"  {stratum:<8} sampled {n_sample}/{n_available}")

sample_df = pd.concat(samples).reset_index(drop=True)
print(f"\nTotal sample size: {len(sample_df)} firms")

# ============================================================
# FORMAT OUTPUTS
# ============================================================

# Pad CIK to 10 digits for EDGAR
sample_df['cik_str'] = sample_df['cik'].astype(int).astype(str).str.zfill(10)

# Map exchange codes
exchg_map = {11: 'NYSE', 12: 'AMEX', 14: 'NASDAQ'}
sample_df['exchange'] = sample_df['exchg'].map(exchg_map)

# Save full sample CSV
final = sample_df[['tic', 'conm', 'cik_str', 'gvkey', 'revt', 'at',
                   'sic', 'naics', 'exchange', 'stratum']].copy()
final.columns = ['ticker', 'company_name', 'cik', 'gvkey', 'revenue_m',
                 'assets_m', 'sic', 'naics', 'exchange', 'stratum']
final.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved full sample: {OUTPUT_CSV}")

# Clean ticker symbols (remove .X suffixes from Compustat)
final['ticker_clean'] = final['ticker'].str.split('.').str[0]
final_sorted = final.sort_values('ticker_clean').reset_index(drop=True)

# Generate Python COMPANIES list
lines = ["COMPANIES = ["]
for _, row in final_sorted.iterrows():
    ticker = row['ticker_clean']
    name = row['company_name'].replace('"', "'")
    cik = row['cik']
    lines.append(f'    ("{ticker}",  "{name[:40]}",  "{cik}", "10-K", "EDGAR"),')
lines.append("]")

with open(OUTPUT_PY, 'w') as f:
    f.write('\n'.join(lines))

print(f"Saved pipeline list: {OUTPUT_PY}")

# Summary
print(f"\n{'='*60}")
print(f"SAMPLING COMPLETE")
print(f"{'='*60}")
print(f"Seed:        {SEED}")
print(f"Total:       {len(final_sorted)} firms")
print(f"By stratum:")
for stratum in ["Large", "Medium", "Small"]:
    print(f"  {stratum:<8} {len(final_sorted[final_sorted['stratum']==stratum])} firms")
