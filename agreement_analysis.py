"""
TWO-MODEL AGREEMENT ANALYSIS
==============================
MSc Dissertation — LSE Financial Economics 2025-2026

Treats Claude and GPT-4o as TWO INDEPENDENT MEASURES of each firm's IRA
exposure and studies their agreement, rather than collapsing them into one
score. This implements the "see if they agree, and if not, characterise the
disagreement" design.

The central question this answers:
  Is the disagreement between the two models SYSTEMATIC (concentrated in
  interpretable places — mid-exposure firms, specific rubric questions) or
  RANDOM (scattered noise)? Systematic disagreement is a defensible finding;
  random disagreement would suggest the measure is noisy.

INPUTS:
  results/ira_scores.csv  — must contain columns:
      ticker, claude_total, gpt4o_total, binary_answers (optional, per-Q)
  Optionally a stratum column (from sample_200_firms.csv) for sub-analysis.

OUTPUTS (all written to results/):
  agreement_summary.txt          — headline statistics for the write-up
  agreement_by_firm.csv          — per-firm Claude vs GPT score and gap
  agreement_by_question.csv      — per-rubric-question agreement rate (if
                                   binary_answers present)
  agreement_scatter.png          — Claude vs GPT scatter (visual correlation)
  disagreement_by_stratum.csv    — mean gap by exposure level / revenue band

USAGE:
  python agreement_analysis.py
"""

import os
import json
import logging
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s — %(levelname)s — %(message)s")
log = logging.getLogger(__name__)

SCORES_CSV = "./results/ira_scores.csv"
SAMPLE_CSV = "./sample_200_firms.csv"     # optional, for stratum join
OUT_DIR = "./results"

# Exposure classification threshold (matches the pipeline's primary cutoff)
EXPOSED_THRESHOLD = 6

ALL_QUESTIONS = ["A1", "A2", "A3", "B1_1", "B1_2", "B2_1", "B2_2",
                 "C1", "C2", "D1", "E1", "E2"]


def _safe_spearman(x, y):
    """Spearman rank correlation without scipy (rank then Pearson)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _cohens_kappa(a, b):
    """Cohen's kappa for two binary classification vectors (exposed/not)."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)
    if n == 0:
        return float("nan")
    po = np.mean(a == b)
    # expected agreement by chance
    pa1 = np.mean(a); pb1 = np.mean(b)
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    if pe == 1:
        return float("nan")
    return float((po - pe) / (1 - pe))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(SCORES_CSV)
    log.info(f"Loaded {len(df)} scored firms from {SCORES_CSV}")

    # Need both independent model scores
    needed = {"claude_total", "gpt4o_total"}
    if not needed.issubset(df.columns):
        log.error(f"CSV missing required columns {needed}. "
                  f"Present: {list(df.columns)}")
        return

    # Keep only firms where BOTH models produced a score (independent measures)
    both = df[df["claude_total"].notna() & df["gpt4o_total"].notna()].copy()
    both["claude_total"] = both["claude_total"].astype(float)
    both["gpt4o_total"]  = both["gpt4o_total"].astype(float)
    n_both = len(both)
    log.info(f"{n_both} firms have BOTH model scores (used for agreement)")

    only_claude = df["claude_total"].notna().sum() - n_both
    only_gpt    = df["gpt4o_total"].notna().sum() - n_both
    if only_claude or only_gpt:
        log.warning(f"{only_claude} firms Claude-only, {only_gpt} firms GPT-only "
                    f"(excluded from agreement stats; report as coverage note)")

    # ---- Firm-level agreement ----
    both["gap"] = (both["claude_total"] - both["gpt4o_total"]).abs()
    both["claude_exposed"] = (both["claude_total"] >= EXPOSED_THRESHOLD).astype(int)
    both["gpt_exposed"]    = (both["gpt4o_total"]  >= EXPOSED_THRESHOLD).astype(int)
    both["exposure_agree"] = (both["claude_exposed"] == both["gpt_exposed"]).astype(int)

    exact_agree   = float(np.mean(both["claude_total"] == both["gpt4o_total"]))
    within_1      = float(np.mean(both["gap"] <= 1))
    within_2      = float(np.mean(both["gap"] <= 2))
    mean_gap      = float(both["gap"].mean())
    median_gap    = float(both["gap"].median())
    spearman      = _safe_spearman(both["claude_total"], both["gpt4o_total"])
    pearson       = float(np.corrcoef(both["claude_total"], both["gpt4o_total"])[0, 1])
    class_agree   = float(both["exposure_agree"].mean())
    kappa         = _cohens_kappa(both["claude_exposed"], both["gpt_exposed"])

    # Directional bias: does one model systematically score higher?
    mean_signed   = float((both["claude_total"] - both["gpt4o_total"]).mean())

    # ---- Per-firm output ----
    firm_cols = ["ticker", "claude_total", "gpt4o_total", "gap",
                 "claude_exposed", "gpt_exposed", "exposure_agree"]
    firm_cols = [c for c in firm_cols if c in both.columns]
    both.sort_values("gap", ascending=False)[firm_cols].to_csv(
        os.path.join(OUT_DIR, "agreement_by_firm.csv"), index=False)

    # ---- Per-question TRUE model-vs-model agreement ----
    # Uses claude_answers / gpt4o_answers (each model's RAW answers) if present.
    question_rows = []
    if "claude_answers" in both.columns and "gpt4o_answers" in both.columns:
        c_parsed, g_parsed = [], []
        for _, row in both.iterrows():
            try:
                c_parsed.append(json.loads(row["claude_answers"]))
            except Exception:
                c_parsed.append({})
            try:
                g_parsed.append(json.loads(row["gpt4o_answers"]))
            except Exception:
                g_parsed.append({})
        for q in ALL_QUESTIONS:
            c_yes = np.array([1 if p.get(q) == "YES" else 0 for p in c_parsed])
            g_yes = np.array([1 if p.get(q) == "YES" else 0 for p in g_parsed])
            agree = float(np.mean(c_yes == g_yes))
            kap   = _cohens_kappa(c_yes, g_yes)
            question_rows.append({
                "question": q,
                "claude_yes_rate": round(float(c_yes.mean()), 3),
                "gpt4o_yes_rate":  round(float(g_yes.mean()), 3),
                "agreement_rate":  round(agree, 3),
                "kappa":           round(kap, 3) if kap == kap else None,
            })
        qdf = pd.DataFrame(question_rows).sort_values("agreement_rate")
        qdf.to_csv(os.path.join(OUT_DIR, "agreement_by_question.csv"), index=False)
        log.info("Wrote TRUE per-question model-vs-model agreement "
                 "(from raw claude_answers / gpt4o_answers).")
    elif "binary_answers" in both.columns:
        # Fallback: only combined answers present (older CSV without raw columns)
        parsed = []
        for _, row in both.iterrows():
            try:
                parsed.append(json.loads(row["binary_answers"]))
            except Exception:
                parsed.append({})
        for q in ALL_QUESTIONS:
            yes_rate = np.mean([1 if p.get(q) == "YES" else 0 for p in parsed])
            question_rows.append({"question": q, "combined_yes_rate": round(float(yes_rate), 3)})
        pd.DataFrame(question_rows).to_csv(
            os.path.join(OUT_DIR, "agreement_by_question.csv"), index=False)
        log.warning("Only combined binary_answers present — wrote descriptive "
                    "YES-rates. Re-run scoring with the updated pipeline to get "
                    "true per-question model-vs-model agreement.")

    # ---- Disagreement by exposure level ----
    # Bin by the average of the two scores to see WHERE gaps concentrate
    both["avg_score"] = (both["claude_total"] + both["gpt4o_total"]) / 2
    both["score_band"] = pd.cut(both["avg_score"],
                                bins=[-0.1, 2, 5, 7, 10],
                                labels=["0-2 (low)", "3-5 (mid-low)",
                                        "6-7 (mid-high)", "8-10 (high)"])
    band = both.groupby("score_band", observed=True)["gap"].agg(["count", "mean", "max"])
    band.to_csv(os.path.join(OUT_DIR, "disagreement_by_band.csv"))

    # ---- Optional: join stratum from sample for revenue-band analysis ----
    if os.path.exists(SAMPLE_CSV):
        try:
            samp = pd.read_csv(SAMPLE_CSV)
            samp["ticker_clean"] = samp["ticker"].astype(str).str.split(".").str[0]
            both["ticker_clean"] = both["ticker"].astype(str).str.split(".").str[0]
            merged = both.merge(samp[["ticker_clean", "stratum"]],
                                on="ticker_clean", how="left")
            if "stratum" in merged.columns:
                strat = merged.groupby("stratum", observed=True)["gap"].agg(
                    ["count", "mean", "max"])
                strat.to_csv(os.path.join(OUT_DIR, "disagreement_by_stratum.csv"))
        except Exception as e:
            log.warning(f"Could not join stratum: {e}")

    # ---- Scatter plot (visual correlation) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        # jitter slightly so overlapping integer points are visible
        jx = both["claude_total"] + np.random.uniform(-0.12, 0.12, n_both)
        jy = both["gpt4o_total"]  + np.random.uniform(-0.12, 0.12, n_both)
        ax.scatter(jx, jy, alpha=0.5, s=30)
        ax.plot([0, 10], [0, 10], "--", color="grey", linewidth=1, label="perfect agreement")
        ax.axhline(EXPOSED_THRESHOLD - 0.5, color="red", linewidth=0.6, alpha=0.4)
        ax.axvline(EXPOSED_THRESHOLD - 0.5, color="red", linewidth=0.6, alpha=0.4)
        ax.set_xlabel("Claude score")
        ax.set_ylabel("GPT-4o score")
        ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 10.5)
        ax.set_title(f"IRA exposure: Claude vs GPT-4o (n={n_both})\n"
                     f"Spearman ρ = {spearman:.3f}")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "agreement_scatter.png"), dpi=150)
        log.info("Wrote agreement_scatter.png")
    except Exception as e:
        log.warning(f"Could not produce scatter plot: {e}")

    # ---- Summary text ----
    lines = []
    lines.append("=" * 60)
    lines.append("TWO-MODEL AGREEMENT ANALYSIS — SUMMARY")
    lines.append("=" * 60)
    lines.append(f"Firms with both model scores:        {n_both}")
    lines.append(f"Claude-only / GPT-only (excluded):   {only_claude} / {only_gpt}")
    lines.append("")
    lines.append("CONTINUOUS SCORE AGREEMENT (0-10 scale)")
    lines.append(f"  Exact agreement (identical score): {exact_agree:.1%}")
    lines.append(f"  Agreement within 1 point:          {within_1:.1%}")
    lines.append(f"  Agreement within 2 points:         {within_2:.1%}")
    lines.append(f"  Mean absolute gap:                 {mean_gap:.2f}")
    lines.append(f"  Median absolute gap:               {median_gap:.2f}")
    lines.append(f"  Pearson correlation:               {pearson:.3f}")
    lines.append(f"  Spearman rank correlation:         {spearman:.3f}")
    lines.append(f"  Mean signed diff (Claude - GPT):   {mean_signed:+.2f}  "
                 f"({'Claude higher' if mean_signed > 0 else 'GPT higher'} on average)")
    lines.append("")
    lines.append(f"BINARY EXPOSURE AGREEMENT (threshold >= {EXPOSED_THRESHOLD})")
    lines.append(f"  Classification agreement:          {class_agree:.1%}")
    lines.append(f"  Cohen's kappa:                     {kappa:.3f}")
    lines.append("")
    lines.append("WHERE DISAGREEMENT CONCENTRATES (by avg score band)")
    for idx, r in band.iterrows():
        lines.append(f"  {str(idx):<18} n={int(r['count']):<4} "
                     f"mean gap={r['mean']:.2f}  max={int(r['max'])}")
    lines.append("")
    lines.append("INTERPRETATION GUIDE")
    lines.append("  - High correlation + classification agreement => the two")
    lines.append("    measures largely coincide; supports robustness claim.")
    lines.append("  - If mean gap is much larger in the mid bands than the")
    lines.append("    extreme bands => disagreement is SYSTEMATIC (concentrated")
    lines.append("    in genuinely ambiguous mid-exposure firms), which is a")
    lines.append("    defensible, interpretable finding.")
    lines.append("  - If gaps are uniform across bands => disagreement looks")
    lines.append("    more like noise; investigate rubric ambiguity further.")
    lines.append("  - Kappa: >0.8 almost perfect, 0.6-0.8 substantial,")
    lines.append("    0.4-0.6 moderate (rule-of-thumb only).")

    summary = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "agreement_summary.txt"), "w") as f:
        f.write(summary)
    print("\n" + summary)
    log.info(f"\nAll outputs written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
