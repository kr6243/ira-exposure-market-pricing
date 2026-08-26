"""
CIK PRE-VALIDATION
====================
MSc Dissertation — LSE Financial Economics 2025-2026

Checks every CIK in your 200-firm sample against SEC EDGAR BEFORE the full
scoring run, to catch the NEE-type problem: a CIK that is stale, wrong, or
belongs to a predecessor/related entity that did not file an FY2021 10-K.

WHY THIS MATTERS:
The NEE case (CIK 0001004440 in the sample mapped to an entity that stopped
filing 10-Ks in 2012; the correct FY2021 CIK is 0000753308) showed that
Compustat-derived CIKs can be stale or point to the wrong registrant after
corporate reorganisations. Without this check, such firms either fail
silently (shrinking the sample without notice) or — worse — could fetch a
different entity's filing. This script surfaces all such cases in one pass
so they can be corrected by hand before committing to the full run.

OUTPUT:
  results/cik_validation.csv  — one row per firm with status:
    OK            — FY2021 10-K found in window
    AGED_OUT_OK   — found, but only after searching archive pages
    NO_FY2021     — no 10-K in the FY2021 window (likely wrong/stale CIK)
    NO_10K_AT_ALL — no 10-K-type forms at all (very likely wrong CIK)
    FETCH_ERROR   — network / JSON error, retry

USAGE:
  1. Point COMPANIES_CSV at your 200-firm list (ticker, name, cik columns)
  2. python validate_ciks.py
  3. Inspect cik_validation.csv; manually correct any non-OK rows
"""

import os
import time
import logging
import requests
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
    handlers=[logging.FileHandler("cik_validation.log"), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

SEC_USER_AGENT = "LSE Dissertation Research youremail@lse.ac.uk"
FILING_TYPE = "10-K"
# Most recent 10-K filed on or before the event date (matches the pipeline's
# filing-selection rule). Handles all fiscal-year-ends without a rigid window.
EVENT_DATE = "2022-07-27"
EARLIEST_ACCEPTABLE_FILING = "2021-01-01"

# Point this at your 200-firm sample CSV. Must have columns that include
# ticker, company name, and CIK. Adjust the column names below if yours differ.
COMPANIES_CSV = "./treatment_candidates.csv"
TICKER_COL  = "ticker"
NAME_COL    = "company_name"
CIK_COL     = "cik"

OUTPUT_CSV = "./results/cik_validation.csv"


def _search_block(block):
    """Return (accession, primary_doc, filing_date) for the most recent 10-K
    filed on or before EVENT_DATE (and not older than EARLIEST_ACCEPTABLE_FILING),
    else (None, None, None)."""
    forms = block.get("form", [])
    best = (None, None, None)
    for i, form in enumerate(forms):
        if form == FILING_TYPE:
            fdate = block["filingDate"][i]
            if EARLIEST_ACCEPTABLE_FILING <= fdate <= EVENT_DATE:
                if best[2] is None or fdate > best[2]:
                    best = (block["accessionNumber"][i],
                            block.get("primaryDocument", [None]*len(forms))[i],
                            fdate)
    return best


def validate_one(ticker, cik):
    """Check a single CIK. Returns a dict with status and details."""
    headers = {"User-Agent": SEC_USER_AGENT}
    cik_padded = str(cik).zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"

    try:
        r = requests.get(url, headers=headers, timeout=30)
        time.sleep(0.15)
        if r.status_code != 200:
            return {"status": "FETCH_ERROR", "detail": f"HTTP {r.status_code}",
                    "found_date": "", "primary_doc": ""}
        data = r.json()
    except Exception as e:
        return {"status": "FETCH_ERROR", "detail": str(e)[:100],
                "found_date": "", "primary_doc": ""}

    entity_name = data.get("name", "")

    # Search recent block
    recent = data["filings"]["recent"]
    acc, pdoc, fdate = _search_block(recent)
    if acc:
        return {"status": "OK", "detail": f"EDGAR entity: {entity_name}",
                "found_date": fdate, "primary_doc": pdoc}

    # Search archive pages
    for fobj in data["filings"].get("files", []):
        page = fobj.get("name")
        if not page:
            continue
        try:
            pr = requests.get(f"https://data.sec.gov/submissions/{page}",
                              headers=headers, timeout=30)
            time.sleep(0.15)
            if pr.status_code == 200:
                acc, pdoc, fdate = _search_block(pr.json())
                if acc:
                    return {"status": "AGED_OUT_OK",
                            "detail": f"EDGAR entity: {entity_name}",
                            "found_date": fdate, "primary_doc": pdoc}
        except Exception:
            continue

    # Nothing found — diagnose
    forms = recent.get("form", [])
    tenk = [(recent["form"][i], recent["filingDate"][i])
            for i, f in enumerate(forms) if "10-K" in f][:5]
    if tenk:
        return {"status": "NO_FY2021",
                "detail": f"entity: {entity_name}; recent 10-Ks: {tenk}",
                "found_date": "", "primary_doc": ""}
    else:
        return {"status": "NO_10K_AT_ALL",
                "detail": f"entity: {entity_name}; no 10-K forms in recent block",
                "found_date": "", "primary_doc": ""}


def main():
    os.makedirs("./results", exist_ok=True)

    df = pd.read_csv(COMPANIES_CSV)
    log.info(f"Validating {len(df)} CIKs from {COMPANIES_CSV}")

    rows = []
    for _, row in df.iterrows():
        ticker = str(row[TICKER_COL])
        name   = str(row[NAME_COL])
        cik    = str(row[CIK_COL])

        result = validate_one(ticker, cik)
        rows.append({
            "ticker": ticker,
            "company_name": name,
            "cik": cik,
            "status": result["status"],
            "found_date": result["found_date"],
            "primary_doc": result["primary_doc"],
            "detail": result["detail"],
        })

        flag = "" if result["status"] in ("OK", "AGED_OUT_OK") else "  <-- NEEDS REVIEW"
        log.info(f"{ticker} ({cik}): {result['status']}{flag}")

        # save progressively
        pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_CSV, index=False)

    # Summary
    log.info("\n" + "=" * 50)
    log.info("VALIDATION SUMMARY")
    log.info("=" * 50)
    counts = out["status"].value_counts()
    for status, n in counts.items():
        log.info(f"  {status}: {n}")

    needs_review = out[~out["status"].isin(["OK", "AGED_OUT_OK"])]
    if len(needs_review):
        log.warning(f"\n{len(needs_review)} firms need manual CIK review:")
        for _, r in needs_review.iterrows():
            log.warning(f"  {r['ticker']} ({r['cik']}): {r['status']}")
        log.warning(f"\nFix these CIKs in your sample before the full run.")
    else:
        log.info("\nAll CIKs validated — sample is clean for the full run.")

    log.info(f"\nResults -> {OUTPUT_CSV}")


if __name__ == "__main__":
    print("=" * 50)
    print("CIK PRE-VALIDATION")
    print("=" * 50)
    main()