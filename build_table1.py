"""
TABLE 1 -- Descriptive Statistics for the Analysis Sample
============================================================
MSc Dissertation -- LSE Applied Social Data Science 2025-2026

Produces summary statistics for the 288-firm CAR estimation sample: the
exposure measure, the dependent variable (CARs across all four windows),
firm characteristics, and the composition of the sample by stratum and
exposure band.

INPUT: results/event_study_cars.csv
OUTPUT: results/table1_descriptives.txt
"""

import os
import numpy as np
import pandas as pd

CARS_CSV = "results/event_study_cars.csv"
OUT_DIR = "results"


def desc(series, pct=False, dp=2):
    """Return n, mean, median, sd, min, max for a series."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    mult = 100 if pct else 1
    suffix = "%" if pct else ""
    return {
        "n": len(s),
        "mean": f"{s.mean()*mult:.{dp}f}{suffix}",
        "median": f"{s.median()*mult:.{dp}f}{suffix}",
        "sd": f"{s.std()*mult:.{dp}f}{suffix}",
        "min": f"{s.min()*mult:.{dp}f}{suffix}",
        "max": f"{s.max()*mult:.{dp}f}{suffix}",
    }


def main():
    if not os.path.exists(CARS_CSV):
        print(f"ERROR: {CARS_CSV} not found."); return
    df = pd.read_csv(CARS_CSV)
    df = df.dropna(subset=["CAR_(-1,+1)", "avg_score"])

    lines = []
    lines.append("=" * 90)
    lines.append("TABLE 1. Descriptive statistics, CAR estimation sample")
    lines.append("=" * 90)
    lines.append(f"{'Variable':<32} {'n':>5} {'Mean':>10} {'Median':>10} {'SD':>10} {'Min':>9} {'Max':>9}")
    lines.append("-" * 90)

    # Exposure measures
    rows = [
        ("IRA exposure score (averaged)", "avg_score", False, 2),
        ("  Claude score", "claude_total", False, 2),
        ("  GPT-4o score", "gpt4o_total", False, 2),
    ]
    for label, col, pct, dp in rows:
        if col in df.columns:
            d = desc(df[col], pct, dp)
            lines.append(f"{label:<32} {d['n']:>5} {d['mean']:>10} {d['median']:>10} {d['sd']:>10} {d['min']:>9} {d['max']:>9}")

    lines.append("")
    # CARs across windows
    for label, col in [
        ("CAR (-1,+1)", "CAR_(-1,+1)"),
        ("CAR (0,+1)", "CAR_(0,+1)"),
        ("CAR (-1,+3)", "CAR_(-1,+3)"),
        ("CAR (0,0)", "CAR_(0,0)"),
    ]:
        if col in df.columns:
            d = desc(df[col], pct=True, dp=2)
            lines.append(f"{label:<32} {d['n']:>5} {d['mean']:>10} {d['median']:>10} {d['sd']:>10} {d['min']:>9} {d['max']:>9}")

    lines.append("")
    # Firm characteristics
    for label, col, pct, dp in [
        ("Firm size (log total assets)", "log_assets", False, 2),
        ("Market-model beta", "beta_mkt", False, 2),
    ]:
        if col in df.columns:
            d = desc(df[col], pct, dp)
            lines.append(f"{label:<32} {d['n']:>5} {d['mean']:>10} {d['median']:>10} {d['sd']:>10} {d['min']:>9} {d['max']:>9}")

    # Composition
    lines.append("")
    lines.append("-" * 90)
    lines.append("SAMPLE COMPOSITION")
    lines.append("-" * 90)
    n = len(df)
    lines.append(f"Total firms: {n}")
    if "stratum" in df.columns:
        for s, c in df["stratum"].value_counts().items():
            lines.append(f"  {s.capitalize()} stratum: {c} ({c/n:.0%})")
    lines.append("")
    bands = [(-0.1, 0, "Score 0"), (0, 2, "Score 1-2"), (2, 5, "Score 3-5"), (5, 10, "Score 6-10")]
    lines.append("Exposure distribution:")
    for lo, hi, lab in bands:
        c = ((df["avg_score"] > lo) & (df["avg_score"] <= hi)).sum()
        lines.append(f"  {lab:<12} {c:>4} ({c/n:.0%})")

    text = "\n".join(lines)
    print(text)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "table1_descriptives.txt"), "w") as f:
        f.write(text)
    print(f"\nSaved to {OUT_DIR}/table1_descriptives.txt")


if __name__ == "__main__":
    main()
