"""
IRA-EXPOSED INDUSTRY UNIVERSE — PRE-SPECIFIED MAPPING
======================================================
MSc Dissertation — LSE Financial Economics 2025-2026

PURPOSE
-------
Defines the population of "potentially IRA-exposed" industries for the
TREATMENT stratum of the sample, using a pre-specified, outcome-blind rule
grounded in the specific Inflation Reduction Act (2022) tax-credit provisions.

DESIGN PRINCIPLE (defensibility)
--------------------------------
This mapping is committed BEFORE any stock-return data is examined. Industries
are included only because an IRA provision directly targets that activity, not
because of any knowledge of how firms in them performed around the event.
Each included code is justified by the specific IRA section it maps to.

SCOPE DECISIONS (agreed):
  1. PROVISION ANCHOR = STRICT. The industry boundary is anchored to exactly
     the provisions scored by the measurement rubric: sections 45, 48, 45X,
     45Q, 45V, 30D, 30C, 48C. A WIDER net (all major IRA climate provisions)
     is defined separately below and used only as a ROBUSTNESS CHECK.
  2. BREADTH = MEDIUM. Direct producers/operators (rubric dimension B2.1)
     PLUS named input suppliers to the clean-energy / EV value chain
     (rubric dimension B2.2). Excludes pure "heavy adopters" (diversified
     utilities, legacy automakers) from the CORE treatment definition; these
     are captured in the WIDE robustness set.

CLASSIFICATION SYSTEMS
----------------------
Primary boundary is defined in NAICS (2017/2022) for precision, then
cross-walked to SIC for a robustness definition. Firms are flagged as
treatment-eligible if EITHER their NAICS or SIC falls in the core set
(union rule) — deduplicated against the existing random sample.

  *** IMPORTANT: VERIFY EVERY CODE against the U.S. Census NAICS manual
      (https://www.census.gov/naics/) and an SIC reference before use.
      Codes below are a well-reasoned DRAFT, not authoritative. Confidence
      flags: [HIGH] = standard, stable code; [CHECK] = verify digits/scope. ***
"""

# ============================================================
# CORE TREATMENT SET — STRICT provisions, MEDIUM breadth
# ============================================================
# Structure: NAICS code -> (label, IRA provision(s), rubric dimension, confidence)

CORE_NAICS = {
    # ---- Renewable electricity generation (sec. 45 PTC, 48 ITC) : B2.1 ----
    "221114": ("Solar Electric Power Generation",       "48 ITC / 45 PTC", "B2.1", "HIGH"),
    "221115": ("Wind Electric Power Generation",        "45 PTC / 48 ITC", "B2.1", "HIGH"),
    # ---- Renewable electricity generation (sec. 45 PTC, 48 ITC) : B2.1 ----
    # NOTE: Compustat sometimes stores only the 4-digit NAICS "2211" (electric
    # power gen/trans/dist) rather than the 6-digit renewable-specific code.
    # The 6-digit codes below are the precise renewable generators; the 4-digit
    # "2211" is intentionally NOT in CORE (it also covers fossil generation and
    # transmission/distribution) — it appears in the WIDE robustness set so that
    # firms coded only at 4-digit level are captured in the widened definition
    # rather than the strict core. Firms coded 2211 that ARE genuine renewables
    # (e.g. NEE, ORA) are still caught via their SIC (4911) in the core SIC set.
    "221114": ("Solar Electric Power Generation",       "48 ITC / 45 PTC", "B2.1", "HIGH"),
    "221115": ("Wind Electric Power Generation",        "45 PTC / 48 ITC", "B2.1", "HIGH"),
    "221116": ("Geothermal Electric Power Generation",  "45 PTC / 48 ITC", "B2.1", "CHECK"),
    "221117": ("Biomass Electric Power Generation",     "45 PTC",          "B2.1", "CHECK"),
    "221118": ("Other Electric Power Generation",       "45 PTC / 48 ITC", "B2.1", "CHECK"),

    # ---- Clean-energy equipment MANUFACTURING (sec. 45X AMPC, 48C) : B2.1 ----
    "334413": ("Semiconductor & Related Device Mfg (incl. PV cells)",
                                                         "45X / 48C",       "B2.1", "CHECK"),
    "335999": ("Other Electrical Equipment & Component Mfg (incl. inverters)",
                                                         "45X / 48C",       "B2.1", "CHECK"),
    "333611": ("Turbine & Turbine Generator Set Mfg (wind components)",
                                                         "45X / 48C",       "B2.1", "CHECK"),
    "335911": ("Storage Battery Mfg",                   "45X / 48C",       "B2.1", "HIGH"),
    "335912": ("Primary Battery Mfg",                   "45X",             "B2.2", "CHECK"),

    # ---- Critical minerals / materials inputs (sec. 45X) : B2.2 ----
    "212290": ("Other Metal Ore Mining (incl. critical minerals)",
                                                         "45X",             "B2.2", "CHECK"),
    "331492": ("Secondary Smelting/Refining Nonferrous (battery materials)",
                                                         "45X",             "B2.2", "CHECK"),
    "325180": ("Other Basic Inorganic Chemical Mfg (cathode/anode materials)",
                                                         "45X",             "B2.2", "CHECK"),

    # ---- Hydrogen (sec. 45V) : B2.1 ----
    "325120": ("Industrial Gas Mfg (incl. hydrogen production)",
                                                         "45V",             "B2.1", "CHECK"),

    # ---- Carbon capture (sec. 45Q) : B2.1 ----
    # No dedicated NAICS; 45Q operators typically classified under their host
    # industry (power gen, chemicals, oil&gas). Captured via firm-level scoring
    # rather than an industry code. Flagged here as a known gap.

    # ---- EV & EV charging (sec. 30D vehicles, 30C charging infra) : B2.1/B2.2 ----
    "336110": ("Automobile & Light Duty Motor Vehicle Mfg (EV)", "30D",     "B2.1", "CHECK"),
    "336111": ("Automobile Mfg (EV assemblers)",        "30D",             "B2.1", "CHECK"),
    "336112": ("Light Truck & Utility Vehicle Mfg",     "30D",             "B2.1", "CHECK"),
    "336320": ("Motor Vehicle Electrical Equipment Mfg","30D / 45X",       "B2.2", "CHECK"),
    "334513": ("Instruments for Measuring/Controlling (EV charging equip.)",
                                                         "30C",             "B2.2", "CHECK"),
}

# ============================================================
# WIDE ROBUSTNESS SET — adds heavy adopters (NOT in core)
# ============================================================
# Used ONLY for a robustness check that widens the treatment definition.
# These industries benefit from IRA provisions but are more diversified /
# indirect, so including them dilutes the treatment signal.

WIDE_EXTRA_NAICS = {
    "221121": ("Electric Bulk Power Transmission & Control", "48 ITC (deployment)", "adopter", "CHECK"),
    "221122": ("Electric Power Distribution",               "48 ITC (deployment)", "adopter", "CHECK"),
    "2211":   ("Electric Power Gen/Trans/Dist (diversified utilities)",
                                                            "45/48 (deployment)",  "adopter", "HIGH"),
    "336399": ("All Other Motor Vehicle Parts Mfg",         "30D supply chain",    "adopter", "CHECK"),
    "237130": ("Power & Communication Line Construction (renewables build-out)",
                                                            "45/48 (construction)","adopter", "CHECK"),
}

# ============================================================
# SIC CROSS-WALK (robustness: define industries by SIC instead of NAICS)
# ============================================================
# SIC is coarser — several IRA-relevant activities collapse into broad codes.
# Provided so the industry definition can be shown robust across BOTH systems.

CORE_SIC = {
    "4911": ("Electric Services (incl. renewable generators)",   "45/48",  "CHECK"),
    "4931": ("Electric & Other Services Combined",               "45/48",  "CHECK"),
    "3674": ("Semiconductors & Related Devices (incl. PV cells)","45X/48C","CHECK"),
    "3691": ("Storage Batteries",                                "45X",    "HIGH"),
    "3692": ("Primary Batteries",                                "45X",    "CHECK"),
    "3620": ("Electrical Industrial Apparatus (inverters etc.)", "45X/48C","CHECK"),
    "3510": ("Engines & Turbines (wind components)",             "45X",    "CHECK"),
    "2810": ("Industrial Inorganic Chemicals (hydrogen/materials)","45V/45X","CHECK"),
    "3711": ("Motor Vehicles & Passenger Car Bodies (EV)",       "30D",    "CHECK"),
    "3714": ("Motor Vehicle Parts & Accessories",                "30D/45X","CHECK"),
    "1000": ("Metal Mining (critical minerals)",                 "45X",    "CHECK"),
}


def core_naics_prefixes():
    """Return the set of core NAICS codes for prefix matching.
    Compustat 'naics' can be 6-digit; we match on the codes as given.
    Some entries (e.g. '2211') are 4-digit prefixes for the WIDE set."""
    return set(CORE_NAICS.keys())

def core_sic_codes():
    return set(CORE_SIC.keys())


def classify_firm(naics, sic, include_wide=False):
    """
    Return (is_treatment_eligible, matched_code, matched_system, provision).
    Union rule: eligible if NAICS OR SIC matches the core set. If include_wide,
    also match the wide robustness set. Handles Compustat codes stored as
    ints/floats/strings by normalising to string prefix comparison.
    """
    def norm(x):
        if x is None:
            return ""
        s = str(x).strip()
        if s.endswith(".0"):
            s = s[:-2]
        return s

    n = norm(naics)
    s = norm(sic)

    naics_set = dict(CORE_NAICS)
    sic_set   = dict(CORE_SIC)
    if include_wide:
        naics_set.update(WIDE_EXTRA_NAICS)

    # NAICS: exact 6-digit match, or prefix match for shorter core keys
    for code, meta in naics_set.items():
        if n == code or (len(code) < 6 and n.startswith(code)):
            return (True, code, "NAICS", meta[1])

    # SIC: exact 4-digit, or prefix for shorter keys
    for code, meta in sic_set.items():
        if s == code or (len(code) < 4 and s.startswith(code)):
            return (True, code, "SIC", meta[1])

    return (False, None, None, None)


if __name__ == "__main__":
    # Print the mapping as a methodology-ready table
    print("=" * 78)
    print("CORE TREATMENT INDUSTRIES (strict provisions, medium breadth)")
    print("=" * 78)
    print(f"{'NAICS':<8} {'Provision':<16} {'Dim':<6} {'Conf':<6} Label")
    print("-" * 78)
    for code, (label, prov, dim, conf) in CORE_NAICS.items():
        print(f"{code:<8} {prov:<16} {dim:<6} {conf:<6} {label}")
    print()
    print(f"Core NAICS codes: {len(CORE_NAICS)}")
    print(f"Codes needing verification [CHECK]: "
          f"{sum(1 for v in CORE_NAICS.values() if v[3]=='CHECK')}")
    print()
    print("=" * 78)
    print("WIDE ROBUSTNESS ADD-ONS (heavy adopters — not in core)")
    print("=" * 78)
    for code, (label, prov, dim, conf) in WIDE_EXTRA_NAICS.items():
        print(f"{code:<8} {prov:<20} {label}")
