"""
EVENT STUDY — IRA Market Pricing
==================================
MSc Dissertation — LSE Applied Social Data Science 2025-2026

Implements the four-step empirical approach:
  1. Merge exposure scores with daily returns
  2. Fit market model on estimation window
  3. Compute abnormal returns and CARs
  4. Cross-sectional regression of CARs on exposure with industry FE

INPUTS:
  results/combined_scores.csv    — 307 firms with exposure scores
  crsp_daily_returns.csv         — daily stock returns from CRSP
  WRDS.csv                       — firm characteristics (controls)

OUTPUTS:
  results/event_study_cars.csv   — CARs for each firm
  results/regression_results.txt — main regression output
  results/car_scatter.png        — CAR vs exposure scatter

USAGE:
  python event_study.py
"""

import os
import numpy as np
import pandas as pd
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s — %(levelname)s — %(message)s")
log = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================

EVENT_DATE = "2022-07-27"   # Manchin-Schumer announcement

# Estimation window: ~120 trading days ending 30 days before event
EST_WINDOW_END_OFFSET   = -31   # trading days before event
EST_WINDOW_LENGTH       = 120   # trading days

# Event windows to test (in trading days relative to event)
EVENT_WINDOWS = {
    "(-1,+1)": (-1, 1),
    "(0,+1)":  (0, 1),
    "(-1,+3)": (-1, 3),
    "(0,0)":   (0, 0),
}
PRIMARY_WINDOW = "(-1,+1)"

# Files
SCORES_CSV  = "results/combined_scores.csv"
RETURNS_CSV = "crsp_daily_returns.csv"
WRDS_CSV    = "WRDS.csv"
OUT_DIR     = "results"

# ============================================================
# STEP 0: LOAD AND MERGE DATA
# ============================================================

def load_data():
    """Load and merge scores, returns, and firm characteristics."""

    # Exposure scores
    scores = pd.read_csv(SCORES_CSV)
    log.info(f"Loaded {len(scores)} firms from {SCORES_CSV}")

    # Daily returns
    ret = pd.read_csv(RETURNS_CSV)
    ret["date"] = pd.to_datetime(ret["DlyCalDt"])
    ret = ret.rename(columns={
        "DlyRet": "ret",
        "DlyPrc": "prc",
        "Ticker": "ticker_crsp",
        "PERMNO": "permno",
    })
    # Clean returns: drop missing, convert to float
    ret["ret"] = pd.to_numeric(ret["ret"], errors="coerce")
    ret["vwretd"] = pd.to_numeric(ret["vwretd"], errors="coerce")
    ret = ret.dropna(subset=["ret", "vwretd"])
    log.info(f"Loaded {len(ret):,} return-days from {RETURNS_CSV}")

    # Firm characteristics (controls)
    wrds = pd.read_csv(WRDS_CSV)
    log.info(f"Loaded {len(wrds)} firms from {WRDS_CSV}")

    return scores, ret, wrds


# ============================================================
# STEP 1: MAP TICKERS TO PERMNOs
# ============================================================

def map_tickers(scores, ret):
    """Match scored firms to CRSP PERMNOs via ticker."""

    # Clean tickers for matching
    scores["ticker_clean"] = scores["ticker"].astype(str).str.split(".").str[0].str.upper().str.strip()

    # Get unique ticker-permno pairs from CRSP (take most recent mapping)
    ticker_map = ret.sort_values("date").drop_duplicates(
        subset=["ticker_crsp"], keep="last"
    )[["ticker_crsp", "permno"]].copy()
    ticker_map["ticker_clean"] = ticker_map["ticker_crsp"].str.upper().str.strip()

    merged = scores.merge(ticker_map[["ticker_clean", "permno"]],
                          on="ticker_clean", how="left")

    matched = merged["permno"].notna().sum()
    unmatched = merged["permno"].isna().sum()
    log.info(f"Ticker-PERMNO matching: {matched} matched, {unmatched} unmatched")

    if unmatched > 0:
        missing = merged[merged["permno"].isna()]["ticker_clean"].tolist()
        log.warning(f"Unmatched tickers: {missing[:20]}{'...' if len(missing)>20 else ''}")

    return merged


# ============================================================
# STEP 2: FIT MARKET MODEL AND COMPUTE ABNORMAL RETURNS
# ============================================================

def get_trading_days(ret):
    """Get sorted list of unique trading dates."""
    return sorted(ret["date"].unique())


def find_event_day_index(trading_days, event_date):
    """Find the index of the event date in the trading day array."""
    event_dt = pd.Timestamp(event_date)
    # Find exact match or next trading day
    for i, d in enumerate(trading_days):
        if d >= event_dt:
            return i
    raise ValueError(f"Event date {event_date} not found in trading days")


def compute_cars(scores_with_permno, ret, event_date=EVENT_DATE):
    """
    For each firm:
      1. Extract estimation-window returns
      2. Fit market model (OLS: r_i = alpha + beta * r_m)
      3. Compute abnormal returns in event window
      4. Cumulate to CAR for each event window specification
    """
    trading_days = get_trading_days(ret)
    event_idx = find_event_day_index(trading_days, event_date)
    log.info(f"Event date {event_date} maps to trading day index {event_idx}")
    log.info(f"Trading day range: {trading_days[0]} to {trading_days[-1]}")

    # Estimation window indices
    est_end_idx   = event_idx + EST_WINDOW_END_OFFSET
    est_start_idx = est_end_idx - EST_WINDOW_LENGTH + 1

    if est_start_idx < 0:
        log.warning("Estimation window extends before data start — truncating")
        est_start_idx = 0

    est_start_date = trading_days[est_start_idx]
    est_end_date   = trading_days[est_end_idx]
    log.info(f"Estimation window: {est_start_date} to {est_end_date} "
             f"({est_end_idx - est_start_idx + 1} trading days)")

    # Widest event window needed
    max_pre  = min(w[0] for w in EVENT_WINDOWS.values())
    max_post = max(w[1] for w in EVENT_WINDOWS.values())
    evt_start_date = trading_days[event_idx + max_pre]
    evt_end_date   = trading_days[event_idx + max_post]
    log.info(f"Event window range: {evt_start_date} to {evt_end_date}")

    results = []
    permno_list = scores_with_permno[scores_with_permno["permno"].notna()]["permno"].unique()

    for permno in permno_list:
        firm_ret = ret[ret["permno"] == permno].set_index("date").sort_index()

        if len(firm_ret) == 0:
            continue

        ticker = scores_with_permno[scores_with_permno["permno"] == permno]["ticker_clean"].iloc[0]

        # Estimation window returns
        est_mask = (firm_ret.index >= est_start_date) & (firm_ret.index <= est_end_date)
        est_data = firm_ret[est_mask][["ret", "vwretd"]].dropna()

        if len(est_data) < 30:
            log.warning(f"{ticker}: Only {len(est_data)} est-window obs (need 30+), skipping")
            continue

        # Fit market model: r_i = alpha + beta * r_m + epsilon
        y = est_data["ret"].values
        x = est_data["vwretd"].values
        X = np.column_stack([np.ones(len(x)), x])
        try:
            # OLS: (X'X)^-1 X'y
            coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
            alpha, beta = coeffs[0], coeffs[1]
        except Exception as e:
            log.warning(f"{ticker}: Market model fit failed — {e}")
            continue

        # Residual standard error (for t-stats later)
        y_hat = alpha + beta * x
        residuals = y - y_hat
        sigma = np.std(residuals, ddof=2)

        # Compute abnormal returns over the full event range
        evt_mask = (firm_ret.index >= evt_start_date) & (firm_ret.index <= evt_end_date)
        evt_data = firm_ret[evt_mask][["ret", "vwretd"]].dropna()

        if len(evt_data) == 0:
            log.warning(f"{ticker}: No event-window data, skipping")
            continue

        evt_data = evt_data.copy()
        evt_data["predicted"] = alpha + beta * evt_data["vwretd"]
        evt_data["ar"] = evt_data["ret"] - evt_data["predicted"]

        # Assign relative trading day indices
        evt_trading_days = sorted(evt_data.index)
        # Find event date in the event data
        event_dt = pd.Timestamp(event_date)
        # Map each date to relative day
        all_dates_in_range = [trading_days[event_idx + d]
                              for d in range(max_pre, max_post + 1)
                              if 0 <= event_idx + d < len(trading_days)]

        day_map = {}
        for d in range(max_pre, max_post + 1):
            idx = event_idx + d
            if 0 <= idx < len(trading_days):
                day_map[trading_days[idx]] = d

        evt_data["rel_day"] = evt_data.index.map(day_map)
        evt_data = evt_data.dropna(subset=["rel_day"])

        # Compute CARs for each window
        row = {
            "ticker": ticker,
            "permno": int(permno),
            "alpha": alpha,
            "beta_mkt": beta,
            "sigma_est": sigma,
            "n_est_days": len(est_data),
        }

        for wname, (w_start, w_end) in EVENT_WINDOWS.items():
            window_ar = evt_data[(evt_data["rel_day"] >= w_start) &
                                 (evt_data["rel_day"] <= w_end)]["ar"]
            car = window_ar.sum()
            n_days = len(window_ar)
            # Standardized CAR (t-stat under null of zero abnormal return)
            scar = car / (sigma * np.sqrt(n_days)) if sigma > 0 and n_days > 0 else np.nan
            row[f"CAR_{wname}"] = car
            row[f"SCAR_{wname}"] = scar
            row[f"n_days_{wname}"] = n_days

        # Also store day-0 abnormal return
        day0_ar = evt_data[evt_data["rel_day"] == 0]["ar"]
        row["AR_day0"] = day0_ar.iloc[0] if len(day0_ar) > 0 else np.nan

        results.append(row)

    car_df = pd.DataFrame(results)
    log.info(f"CARs computed for {len(car_df)} firms")
    return car_df


# ============================================================
# STEP 3: MERGE CARs WITH SCORES AND CONTROLS
# ============================================================

def build_regression_sample(car_df, scores, wrds):
    """Merge CARs with exposure scores and firm controls."""

    # Clean ticker for merge
    car_df["ticker_clean"] = car_df["ticker"].str.upper().str.strip()
    scores["ticker_clean"] = scores["ticker"].astype(str).str.split(".").str[0].str.upper().str.strip()

    # Merge CARs with scores
    merged = car_df.merge(
        scores[["ticker_clean", "total_score", "claude_total", "gpt4o_total",
                "stratum"]],
        on="ticker_clean", how="left"
    )

    # Compute averaged score (Claude + GPT, handling missing)
    merged["avg_score"] = merged[["claude_total", "gpt4o_total"]].mean(axis=1)

    # Merge firm controls from WRDS
    wrds["ticker_clean"] = wrds["tic"].astype(str).str.split(".").str[0].str.upper().str.strip()
    wrds_dedup = wrds.drop_duplicates(subset="ticker_clean", keep="first")

    # Controls: size (log assets), leverage (debt/assets), profitability (ROA)
    controls = wrds_dedup[["ticker_clean"]].copy()
    if "at" in wrds_dedup.columns:
        controls["log_assets"] = np.log(wrds_dedup["at"].clip(lower=1))
    if "lt" in wrds_dedup.columns and "at" in wrds_dedup.columns:
        controls["leverage"] = wrds_dedup["lt"] / wrds_dedup["at"].clip(lower=1)
    elif "dltt" in wrds_dedup.columns and "at" in wrds_dedup.columns:
        controls["leverage"] = wrds_dedup["dltt"] / wrds_dedup["at"].clip(lower=1)
    if "ni" in wrds_dedup.columns and "at" in wrds_dedup.columns:
        controls["roa"] = wrds_dedup["ni"] / wrds_dedup["at"].clip(lower=1)
    if "naics" in wrds_dedup.columns:
        controls["naics"] = wrds_dedup["naics"].astype(str).str[:3]

    merged = merged.merge(controls, on="ticker_clean", how="left")

    # Stratum indicator
    merged["treatment_stratum"] = (merged["stratum"] == "treatment").astype(int)

    log.info(f"Regression sample: {len(merged)} firms with CARs + scores + controls")
    log.info(f"  Missing avg_score: {merged['avg_score'].isna().sum()}")
    log.info(f"  Missing controls: log_assets={merged.get('log_assets', pd.Series()).isna().sum()}, "
             f"leverage={merged.get('leverage', pd.Series()).isna().sum()}, "
             f"roa={merged.get('roa', pd.Series()).isna().sum()}")

    return merged


# ============================================================
# STEP 4: CROSS-SECTIONAL REGRESSION
# ============================================================

def run_regression(df, car_col, exposure_col="avg_score", industry_col="naics"):
    """
    OLS regression: CAR = alpha_industry + beta*exposure + controls + error
    Implemented without statsmodels for portability.
    Returns coefficient estimates, standard errors, t-stats, R-squared.
    """

    # Drop rows with missing key variables
    reg_vars = [car_col, exposure_col, "log_assets", "leverage", "roa",
                "treatment_stratum", industry_col]
    reg_vars = [v for v in reg_vars if v in df.columns]
    reg_df = df.dropna(subset=reg_vars).copy()

    if len(reg_df) < 10:
        log.warning(f"Only {len(reg_df)} obs for regression — too few")
        return None

    y = reg_df[car_col].values

    # Build X matrix: exposure + controls + industry dummies
    x_cols = []
    x_labels = []

    # Exposure score
    x_cols.append(reg_df[exposure_col].values)
    x_labels.append(exposure_col)

    # Controls
    for ctrl in ["log_assets", "leverage", "roa", "treatment_stratum"]:
        if ctrl in reg_df.columns:
            x_cols.append(reg_df[ctrl].values)
            x_labels.append(ctrl)

    # Industry fixed effects (dummies)
    if industry_col in reg_df.columns:
        dummies = pd.get_dummies(reg_df[industry_col], prefix="ind", drop_first=True)
        for col in dummies.columns:
            x_cols.append(dummies[col].values.astype(float))
            x_labels.append(col)

    # Intercept
    x_cols.append(np.ones(len(y)))
    x_labels.append("const")

    X = np.column_stack(x_cols)

    # OLS
    try:
        coeffs, residuals_ss, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    except Exception as e:
        log.error(f"Regression failed: {e}")
        return None

    # Fitted values and residuals
    y_hat = X @ coeffs
    resid = y - y_hat
    n, k = X.shape
    dof = n - k

    if dof <= 0:
        log.warning("Degrees of freedom <= 0 — too many industry dummies relative to obs")
        return None

    # Residual variance and standard errors
    s2 = (resid ** 2).sum() / dof
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        log.warning("Could not invert X'X — multicollinearity")
        se = np.full(k, np.nan)

    t_stats = coeffs / se
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    adj_r2 = 1 - (1 - r2) * (n - 1) / dof

    # Package results (only report non-industry-FE coefficients)
    main_vars = [l for l in x_labels if not l.startswith("ind_")]
    result = {
        "n": n,
        "k": k,
        "n_industries": sum(1 for l in x_labels if l.startswith("ind_")) + 1,
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "residual_se": np.sqrt(s2),
        "coefficients": {},
    }

    for i, label in enumerate(x_labels):
        if label in main_vars:
            result["coefficients"][label] = {
                "coef": coeffs[i],
                "se": se[i],
                "t": t_stats[i],
                "p": 2 * (1 - _t_cdf(abs(t_stats[i]), dof)),  # two-tailed
            }

    return result


def _t_cdf(t, df):
    """Approximate t-distribution CDF using normal for large df."""
    # For df > 30, normal approximation is adequate
    from math import erf, sqrt
    return 0.5 * (1 + erf(t / sqrt(2)))


# ============================================================
# REPORTING
# ============================================================

def format_results(results, window_name, exposure_col):
    """Format regression results as readable text."""
    lines = []
    lines.append(f"{'='*65}")
    lines.append(f"CROSS-SECTIONAL REGRESSION: CAR{window_name} on {exposure_col}")
    lines.append(f"{'='*65}")
    lines.append(f"  Observations:       {results['n']}")
    lines.append(f"  Industry groups:    {results['n_industries']}")
    lines.append(f"  R-squared:          {results['r_squared']:.4f}")
    lines.append(f"  Adj R-squared:      {results['adj_r_squared']:.4f}")
    lines.append(f"  Residual SE:        {results['residual_se']:.6f}")
    lines.append(f"")
    lines.append(f"  {'Variable':<22} {'Coef':>10} {'SE':>10} {'t-stat':>10} {'p-value':>10}")
    lines.append(f"  {'-'*62}")

    for var, vals in results["coefficients"].items():
        sig = ""
        if vals["p"] < 0.01:
            sig = "***"
        elif vals["p"] < 0.05:
            sig = "**"
        elif vals["p"] < 0.10:
            sig = "*"
        lines.append(f"  {var:<22} {vals['coef']:>10.6f} {vals['se']:>10.6f} "
                     f"{vals['t']:>10.3f} {vals['p']:>10.4f} {sig}")

    lines.append(f"")
    lines.append(f"  Significance: *** p<0.01, ** p<0.05, * p<0.10")
    lines.append(f"  Industry fixed effects: 3-digit NAICS (coefficients suppressed)")
    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load data
    scores, ret, wrds = load_data()

    # Map tickers to PERMNOs
    scores_matched = map_tickers(scores, ret)

    # Compute CARs
    car_df = compute_cars(scores_matched, ret)

    # Build regression sample
    reg_df = build_regression_sample(car_df, scores_matched, wrds)

    # Save CARs
    car_out = os.path.join(OUT_DIR, "event_study_cars.csv")
    reg_df.to_csv(car_out, index=False)
    log.info(f"Saved CARs + scores: {car_out}")

    # ---- Descriptive stats ----
    primary_car = f"CAR_{PRIMARY_WINDOW}"
    print(f"\n{'='*65}")
    print(f"EVENT STUDY DESCRIPTIVE STATISTICS")
    print(f"{'='*65}")
    print(f"Firms with CARs:    {len(reg_df)}")
    print(f"Primary window:     {PRIMARY_WINDOW}")
    print(f"Mean CAR:           {reg_df[primary_car].mean():.4f}")
    print(f"Median CAR:         {reg_df[primary_car].median():.4f}")
    print(f"Std CAR:            {reg_df[primary_car].std():.4f}")
    print()

    # Mean CAR by exposure band
    reg_df["exp_band"] = pd.cut(reg_df["avg_score"],
                                 bins=[-0.1, 0, 2, 5, 10],
                                 labels=["0", "1-2", "3-5", "6-10"])
    band_stats = reg_df.groupby("exp_band", observed=True)[primary_car].agg(["count", "mean", "std"])
    print("Mean CAR by exposure band:")
    for idx, r in band_stats.iterrows():
        print(f"  Score {idx:<6} n={int(r['count']):<4} mean CAR={r['mean']:.4f}  std={r['std']:.4f}")
    print()

    # ---- Main regression: averaged score ----
    print("\n--- MAIN SPECIFICATION: Averaged score ---")
    main_result = run_regression(reg_df, primary_car, "avg_score", "naics")
    if main_result:
        output = format_results(main_result, PRIMARY_WINDOW, "avg_score")
        print(output)
        all_output = [output]
    else:
        print("Main regression failed")
        all_output = []

    # ---- Robustness: Claude score only ----
    print("\n--- ROBUSTNESS: Claude score only ---")
    claude_result = run_regression(reg_df, primary_car, "claude_total", "naics")
    if claude_result:
        output_c = format_results(claude_result, PRIMARY_WINDOW, "claude_total")
        print(output_c)
        all_output.append(output_c)

    # ---- Robustness: GPT score only ----
    print("\n--- ROBUSTNESS: GPT-4o score only ---")
    gpt_result = run_regression(reg_df, primary_car, "gpt4o_total", "naics")
    if gpt_result:
        output_g = format_results(gpt_result, PRIMARY_WINDOW, "gpt4o_total")
        print(output_g)
        all_output.append(output_g)

    # ---- Robustness: 2-digit industry FE ----
    print("\n--- ROBUSTNESS: 2-digit NAICS FE ---")
    reg_df["naics_2d"] = reg_df["naics"].astype(str).str[:2]
    twod_result = run_regression(reg_df, primary_car, "avg_score", "naics_2d")
    if twod_result:
        output_2d = format_results(twod_result, PRIMARY_WINDOW, "avg_score (2-digit FE)")
        print(output_2d)
        all_output.append(output_2d)

    # ---- Multiple event windows ----
    print("\n--- ALTERNATIVE EVENT WINDOWS ---")
    for wname in EVENT_WINDOWS:
        if wname != PRIMARY_WINDOW:
            w_car = f"CAR_{wname}"
            if w_car in reg_df.columns:
                w_result = run_regression(reg_df, w_car, "avg_score", "naics")
                if w_result:
                    output_w = format_results(w_result, wname, "avg_score")
                    print(output_w)
                    all_output.append(output_w)

    # ---- Save all results ----
    results_path = os.path.join(OUT_DIR, "regression_results.txt")
    with open(results_path, "w") as f:
        f.write("\n\n".join(all_output))
    log.info(f"All regression results saved: {results_path}")

    # ---- Scatter plot: CAR vs exposure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(reg_df["avg_score"], reg_df[primary_car], alpha=0.4, s=25)
        ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Averaged IRA Exposure Score")
        ax.set_ylabel(f"CAR {PRIMARY_WINDOW}")
        ax.set_title(f"Cumulative Abnormal Return vs IRA Exposure (n={len(reg_df)})")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "car_scatter.png"), dpi=150)
        log.info("Saved car_scatter.png")
    except Exception as e:
        log.warning(f"Could not produce scatter: {e}")

    print(f"\n{'='*65}")
    print("EVENT STUDY COMPLETE")
    print(f"{'='*65}")
    print(f"CARs saved:       {car_out}")
    print(f"Regressions saved: {results_path}")


if __name__ == "__main__":
    main()
