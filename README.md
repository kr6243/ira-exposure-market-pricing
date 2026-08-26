# Equity Market Pricing of Firm-Specific IRA Exposure

Code accompanying the MSc dissertation *"Equity Market Pricing of Firm-Specific IRA Exposure: A Disclosure-Based, LLM-Measured Event Study of the Manchin-Schumer Announcement"* (LSE, MSc Applied Social Data Science, 2025-2026).

This repository contains the analysis code only. It does not include the underlying data, which comes from licensed sources (Compustat, CRSP, WRDS) that cannot be redistributed. A researcher wishing to reproduce the analysis needs their own institutional access to WRDS.

## What this studies

Whether equity markets priced firms' pre-existing exposure to specific Inflation Reduction Act (IRA) tax-credit provisions when the Manchin-Schumer agreement made the legislation's passage newly credible on 27 July 2022. Exposure is measured from each firm's pre-event 10-K filing, scored by two independent LLMs (Claude and GPT-4o) against a 12-question rubric, and related to announcement-window abnormal returns via an event study.

## Data sources required (not included in this repository)

- **Compustat North America Fundamentals Annual** (FY2021), accessed via WRDS — firm identifiers, financials, industry codes
- **CRSP Daily Stock File**, accessed via WRDS — daily returns and the value-weighted market return
- **SEC EDGAR** — 10-K filings, retrieved via the public submissions API (`https://data.sec.gov`), no license required
- **Anthropic API** (Claude) and **OpenAI API** (GPT-4o) — for the LLM scoring pipeline

## Pipeline order

Run in this sequence. Each script reads the output of earlier steps.

1. **`draw_sample.py`** — draws the stratified random sample of 200 firms from the Compustat FY2021 universe (fixed seed: `2026`). Requires `WRDS.csv` (a Compustat pull with columns including `gvkey`, `tic`, `conm`, `cik`, `revt`, `at`, `naics`, `sic`, `exchg`). Outputs `sample_200_firms.csv`.

2. **`validate_ciks.py`** — validates every CIK against SEC EDGAR, confirming a 10-K exists on or before the event date (27 July 2022). Flags stale/incorrect CIKs and firms with no eligible pre-event filing. Run once on the random sample, and again on the treatment candidates (change `COMPANIES_CSV` at the top of the script).

3. **`ira_industry_mapping.py`** — defines the pre-specified NAICS/SIC-to-IRA-provision mapping used to build the treatment stratum. Provides the `classify_firm()` function used by the next script.

4. **`build_treatment_sample.py`** — applies the industry mapping to the full Compustat universe, deduplicates against the random sample, and outputs `treatment_candidates.csv`.

5. **`ira_scoring_pipeline.py`** — the core two-stage LLM pipeline. Stage 1 (Claude) extracts relevant passages from each firm's 10-K; Stage 2 (Claude and GPT-4o, independently) scores the extracted text against the 12-question rubric. Set `SAMPLE_FILE` to `sample_200_firms.csv` or `treatment_candidates.csv` and run once for each. Requires `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` environment variables. Outputs a scored CSV with per-model raw answers, total scores, and averaged exposure scores.

6. **Combine the two scored files** (random + treatment) into `combined_scores.csv`, deduplicated by ticker, with a `stratum` column marking each firm's origin.

7. **`agreement_analysis.py`** — computes two-model agreement statistics (exact/within-1/within-2 agreement, Pearson/Spearman correlation, Cohen's kappa, per-question and per-band disagreement) on the combined scored sample.

8. **`choose_industry_granularity.py`** — diagnostic comparing 2-, 3-, and 4-digit NAICS as the industry fixed-effect level, based on how many firms fall into industry groups of sufficient size.

9. **CRSP data pull** — daily returns and the value-weighted market return for all sample firms, covering July 2021 through August 2022 (see dissertation Section 2.2 for the exact WRDS query fields: `PERMNO`, `Ticker`, `DlyCalDt`, `DlyPrc`, `DlyRet`, `vwretd`).

10. **`event_study.py`** — the main event-study script. Matches tickers to CRSP PERMNOs, fits the market model over the pre-event estimation window, computes abnormal returns and CARs across four event windows, merges with exposure scores and firm controls, and runs the main cross-sectional regression plus robustness checks (single-model scores, 2-digit NAICS, alternative windows).

11. **`clustered_regression.py`** / **`clustered_all_specs.py`** — re-estimates the main and all robustness specifications with standard errors clustered by 3-digit NAICS industry (the primary inferential approach reported in the dissertation).

12. **`build_table2.py`**, **`build_table3.py`**, **`build_table4.py`**, **`build_appendix_f.py`** — generate the formatted tables reported in the dissertation (descriptive CARs by exposure band; main regression; robustness specifications; full-specification coefficients).

13. **`retained_vs_excluded.py`** — compares firms retained in the CAR sample against those excluded, on exposure score and stratum membership.

## Key parameters

- Random sample seed: `2026`
- Event date: 27 July 2022
- Estimation window: ~120 trading days, ending ~30 trading days before the event
- Primary event window: (-1, +1); alternative windows (0, +1), (-1, +3), (0, 0) also reported
- Primary industry fixed-effect level: 3-digit NAICS (2-digit reported as robustness)
- LLM models: `claude-sonnet-4-5`, `gpt-4o`

## Known limitations documented in the dissertation

- Cluster-robust standard errors for individual industry fixed-effect dummies exhibit a known small-sample degeneracy and are not reported individually (see dissertation Appendix F).
- Leverage and profitability controls are available only for a subset of firms (see `event_study.py`'s handling of missing Compustat fields); the primary specification uses firm size and stratum only, with the fuller control set reported as a robustness check.

## Citation

If referencing this work, please cite the dissertation directly: Katerina Roumbos, "Equity Market Pricing of Firm-Specific IRA Exposure," MSc dissertation, London School of Economics, 2026.
