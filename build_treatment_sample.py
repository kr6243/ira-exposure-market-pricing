"""
BUILD TREATMENT CANDIDATE SAMPLE
==================================
MSc Dissertation — LSE Financial Economics 2025-2026

Takes the core IRA-industry candidates from WRDS.csv, removes any already
scored in the original random sample, and writes them in the pipeline's
expected format (ticker, company_name, cik, filing_type, source).

These are CANDIDATES, not confirmed treatment: the LLM scoring step determines
actual exposure. Industry membership is a candidate filter; the score defines
treatment.

Output: treatment_candidates.csv
"""
import pandas as pd
import ira_industry_mapping as m

WRDS_FILE   = "WRDS.csv"
EXISTING    = "sample_200_firms.csv"   # already-scored 195
OUT         = "treatment_candidates.csv"

df = pd.read_csv(WRDS_FILE)
# Same universe filters as the original draw
df = df[df['revt'] >= 500].copy()
df = df.drop_duplicates(subset='gvkey').copy()
df = df[df['exchg'].isin([11,12,14])].copy()
df = df[df['cik'].notna()].copy()

# Classify — CORE only (strict/medium)
rows = []
for _, r in df.iterrows():
    hit, code, system, prov = m.classify_firm(r.get('naics',''), r.get('sic',''), include_wide=False)
    if hit:
        rows.append({
            "ticker": str(r.get('tic','')).split('.')[0],
            "company_name": str(r.get('conm',''))[:60],
            "cik": str(int(r['cik'])).zfill(10),
            "gvkey": r.get('gvkey',''),
            "naics": r.get('naics',''),
            "sic": r.get('sic',''),
            "matched_code": code,
            "matched_system": system,
            "provision": prov,
            "filing_type": "10-K",
            "source": "EDGAR",
        })
cand = pd.DataFrame(rows)
print(f"Core candidates from industry filter: {len(cand)}")

# Remove any already in the existing scored sample (dedupe by cik)
existing = pd.read_csv(EXISTING, dtype={"cik": str})
existing_ciks = set(existing['cik'].astype(str).str.zfill(10))
before = len(cand)
cand['cik'] = cand['cik'].astype(str).str.zfill(10)
new_cand = cand[~cand['cik'].isin(existing_ciks)].copy()
overlap = before - len(new_cand)
print(f"Already in original sample (skip): {overlap}")
print(f"NEW candidates to score: {len(new_cand)}")

new_cand.to_csv(OUT, index=False)
print(f"\nWrote {OUT}")
print("\nFirst 15 new candidates:")
for _, r in new_cand.head(15).iterrows():
    print(f"  {r['ticker']:<7} {r['company_name'][:35]:<35} ({r['provision']})")
