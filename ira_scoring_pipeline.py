"""
IRA EXPOSURE SCORING PIPELINE — v2.1
======================================
MSc Dissertation — LSE Financial Economics 2025-2026

TWO-STAGE PIPELINE:
  Stage 1 — Llama (local, free) reads the full 10-K and extracts only the
             paragraphs relevant for scoring: revenue by geography/segment,
             tax credit mentions, business description, IRA-eligible activities.
  Stage 2 — Claude (Anthropic API) AND GPT-4o (OpenAI API) independently
             score from the extracted text.
             Final score = average of both. Disagreements are flagged.

SETUP (run once before using this script):
------------------------------------------
1. Install Ollama:  https://ollama.com
2. Pull the model:  ollama pull llama3.2:3b
3. Start Ollama:    ollama serve
4. Install Python packages:
       pip install requests pandas pdfplumber openai anthropic tqdm
5. Set your API keys (one of):
       export OPENAI_API_KEY="sk-..."
       export ANTHROPIC_API_KEY="sk-ant-..."
       OR paste them directly into the config section below (less secure)
6. Place SEDAR PDFs in manual_filings/:
       BEP_FY2021.pdf, BEPC_FY2021.pdf, BLDP_FY2021.pdf

FOLDER STRUCTURE:
-----------------
IRA_Dissertation/
├── ira_scoring_pipeline.py   ← this file
├── manual_filings/           ← put SEDAR PDFs here
├── downloaded_filings/       ← auto-created; EDGAR text files cached here
└── results/
    ├── ira_scores.csv        ← final output
    └── failed_companies.txt
"""

import os
import re
import json
import time
import logging
import requests
import pandas as pd
import pdfplumber
from pathlib import Path
from tqdm import tqdm

# ── Optional: OpenAI SDK ────────────────────────────────────────────────────
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("WARNING: openai package not installed. Install with: pip install openai")
    print("         GPT-4o scoring will be skipped.")

# ── Optional: Anthropic SDK ──────────────────────────────────────────────────
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("WARNING: anthropic package not installed. Install with: pip install anthropic")
    print("         Claude scoring will be skipped.")

# ============================================================
# CONFIGURATION — edit these before running
# ============================================================

# ── Anthropic (Claude) ───────────────────────────────────────
# Either set the ANTHROPIC_API_KEY env variable or paste your key here.
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")  # ← paste key here if needed
CLAUDE_MODEL      = "claude-sonnet-4-5"

# ── OpenAI (GPT-4o) ──────────────────────────────────────────
# Either set the OPENAI_API_KEY env variable or paste your key here.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")        # ← paste key here if needed
OPENAI_MODEL   = "gpt-4o"

# ── Ollama (local Llama — Stage 1 extraction only) ───────────
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_URL   = "http://localhost:11434/api/generate"

# ── SEC EDGAR ────────────────────────────────────────────────
# Replace with your real email — SEC requires a User-Agent header.
SEC_USER_AGENT = "LSE Dissertation Research youremail@lse.ac.uk"

# ── Folders ──────────────────────────────────────────────────
MANUAL_FILINGS_DIR    = "./manual_filings"
DOWNLOADED_FILINGS_DIR = "./downloaded_filings"
RESULTS_DIR           = "./results"

# ── Stage 1 extraction ───────────────────────────────────────
# Max words Llama is allowed to return in extracted text.
# ~1200 words fits comfortably within a small-model context window
# while giving Stage 2 enough evidence to score all five dimensions.
MAX_EXTRACT_WORDS = 1200

# ── Disagreement threshold ───────────────────────────────────
# If Claude and GPT-4o total scores differ by more than this, flag it.
DISAGREEMENT_FLAG_THRESHOLD = 2

# ============================================================
# COMPANY LIST  (ticker, name, CIK, filing_type, source)
# CIK: SEC Central Index Key — https://www.sec.gov/cgi-bin/browse-edgar
# filing_type: "10-K", "20-F", or ignored for MANUAL
# source: "EDGAR" or "MANUAL" (SEDAR companies need manual PDF download)
# ============================================================

COMPANIES = [
    # ── Clean Energy — Solar ──────────────────────────────────
    ("FSLR",  "First Solar",              "0001274494", "10-K",  "EDGAR"),
    ("ENPH",  "Enphase Energy",           "0001463101", "10-K",  "EDGAR"),
    ("SEDG",  "SolarEdge Technologies",   "0001419612", "20-F",  "EDGAR"),
    ("RUN",   "Sunrun",                   "0001469367", "10-K",  "EDGAR"),
    ("NOVA",  "Sunnova Energy",           "0001756699", "10-K",  "EDGAR"),
    ("ARRY",  "Array Technologies",       "0001820175", "10-K",  "EDGAR"),
    ("MAXN",  "Maxeon Solar",             "0001796898", "20-F",  "EDGAR"),
    ("SPWR",  "SunPower",                 "0000867773", "10-K",  "EDGAR"),

    # ── Clean Energy — Utilities ──────────────────────────────
    ("NEE",   "NextEra Energy",           "0000753308", "10-K",  "EDGAR"),
    ("AES",   "AES Corporation",          "0000874761", "10-K",  "EDGAR"),
    ("CWEN",  "Clearway Energy",          "0001590584", "10-K",  "EDGAR"),
    ("BEP",   "Brookfield Renewable",     "",           "MANUAL","MANUAL"),
    ("AY",    "Atlantica Sustainable",    "0001601072", "20-F",  "EDGAR"),
    ("BEPC",  "Brookfield Renewable Corp","",           "MANUAL","MANUAL"),

    # ── Clean Energy — Finance and Storage ───────────────────
    ("HASI",  "Hannon Armstrong",         "0001561894", "10-K",  "EDGAR"),
    ("STEM",  "Stem Inc",                 "0001758474", "10-K",  "EDGAR"),

    # ── Clean Energy — Battery / Pre-Revenue ─────────────────
    ("ENVX",  "Enovix",                   "0001780129", "10-K",  "EDGAR"),
    ("QS",    "QuantumScape",             "0001811414", "10-K",  "EDGAR"),
    ("FLUX",  "Flux Power",               "0001083074", "10-K",  "EDGAR"),

    # ── Hydrogen and Fuel Cells ───────────────────────────────
    ("PLUG",  "Plug Power",               "0001093691", "10-K",  "EDGAR"),
    ("BE",    "Bloom Energy",             "0001664703", "10-K",  "EDGAR"),
    ("BLDP",  "Ballard Power Systems",    "",           "MANUAL","MANUAL"),
    ("FCEL",  "FuelCell Energy",          "0000886128", "10-K",  "EDGAR"),

    # ── EV Charging ───────────────────────────────────────────
    ("CHPT",  "ChargePoint",              "0001777393", "10-K",  "EDGAR"),
    ("BLNK",  "Blink Charging",           "0001409375", "10-K",  "EDGAR"),
    ("EVGO",  "EVgo",                     "0001828108", "10-K",  "EDGAR"),

    # ── EV Manufacturers ─────────────────────────────────────
    ("TSLA",  "Tesla",                    "0001318605", "10-K",  "EDGAR"),
    ("RIVN",  "Rivian",                   "0001874178", "10-K",  "EDGAR"),
    ("LCID",  "Lucid Group",              "0001811210", "10-K",  "EDGAR"),
    ("F",     "Ford Motor Company",       "0000037996", "10-K",  "EDGAR"),

    # ── Regulated Utilities ───────────────────────────────────
    ("XEL",   "Xcel Energy",              "0000101929", "10-K",  "EDGAR"),
    ("DUK",   "Duke Energy",              "0001326160", "10-K",  "EDGAR"),
    ("SO",    "Southern Company",         "0000092122", "10-K",  "EDGAR"),
    ("AEP",   "American Electric Power",  "0000004904", "10-K",  "EDGAR"),
    ("D",     "Dominion Energy",          "0000715957", "10-K",  "EDGAR"),
    ("EIX",   "Edison International",     "0000827054", "10-K",  "EDGAR"),
    ("PCG",   "PG&E",                     "0001004440", "10-K",  "EDGAR"),
    ("ES",    "Eversource Energy",        "0000072741", "10-K",  "EDGAR"),

    # ── Industrials ───────────────────────────────────────────
    ("ETN",   "Eaton Corporation",        "0001551182", "10-K",  "EDGAR"),
    ("EMR",   "Emerson Electric",         "0000032604", "10-K",  "EDGAR"),
    ("HON",   "Honeywell",                "0000773840", "10-K",  "EDGAR"),
    ("CAT",   "Caterpillar",              "0000018230", "10-K",  "EDGAR"),

    # ── Materials ────────────────────────────────────────────
    ("ALB",   "Albemarle",                "0000915779", "10-K",  "EDGAR"),
    ("MP",    "MP Materials",             "0001801368", "10-K",  "EDGAR"),
    ("SQM",   "SQM",                      "0000920522", "20-F",  "EDGAR"),

    # ── Fossil Fuels ─────────────────────────────────────────
    ("OXY",   "Occidental Petroleum",     "0000797468", "10-K",  "EDGAR"),
    ("XOM",   "ExxonMobil",               "0000034088", "10-K",  "EDGAR"),
    ("CVX",   "Chevron",                  "0000093410", "10-K",  "EDGAR"),
    ("COP",   "ConocoPhillips",           "0001163165", "10-K",  "EDGAR"),
    ("EOG",   "EOG Resources",            "0000821189", "10-K",  "EDGAR"),
    ("DVN",   "Devon Energy",             "0001090012", "10-K",  "EDGAR"),
    ("MRO",   "Marathon Oil",             "0000101778", "10-K",  "EDGAR"),
    ("HES",   "Hess Corporation",         "0000004447", "10-K",  "EDGAR"),
    ("PSX",   "Phillips 66",              "0001534992", "10-K",  "EDGAR"),
    ("VLO",   "Valero Energy",            "0001035002", "10-K",  "EDGAR"),
    ("MPC",   "Marathon Petroleum",       "0001510295", "10-K",  "EDGAR"),
    ("BTU",   "Peabody Energy",           "0001064728", "10-K",  "EDGAR"),
    ("ARCH",  "Arch Resources",           "0001037676", "10-K",  "EDGAR"),
    ("KMI",   "Kinder Morgan",            "0001110805", "10-K",  "EDGAR"),
    ("WMB",   "Williams Companies",       "0000107263", "10-K",  "EDGAR"),
]

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ============================================================
# STAGE 1 PROMPT — EXTRACTION
# Llama reads the raw filing and returns only the relevant paragraphs.
# ============================================================

EXTRACTION_SYSTEM = (
    "You are a research assistant. Extract only the paragraphs and tables "
    "that are relevant for scoring a company's clean energy tax credit exposure. "
    "Return plain text — no JSON, no commentary."
)

EXTRACTION_USER_TEMPLATE = """From the 10-K filing text below, extract and return ONLY paragraphs or table rows that contain:

1. Revenue or sales broken down by geography (especially US vs non-US)
2. Revenue or sales broken down by business segment
3. Any mention of solar, wind, storage, hydrogen, EV, carbon capture, or clean energy
4. Any mention of Investment Tax Credit (ITC), Production Tax Credit (PTC), Section 45, 48, 45X, 45Q, 45V, 30D, 30C, or energy tax credits
5. Description of what the company manufactures or operates
6. Any mention of US manufacturing facilities or US operations
7. Management's discussion of clean energy policy or tax credits as a business driver

Do NOT include: risk factor boilerplate, legal proceedings, executive compensation, audit reports, or general accounting policies.
Return up to {max_words} words. If a passage is relevant, quote it exactly.

COMPANY: {company_name} ({ticker})

FILING TEXT:
{filing_text}
"""


# ============================================================
# STAGE 2 PROMPT — SCORING
# Short rules + one-shot First Solar example → JSON output.
# ============================================================

SCORING_SYSTEM = (
    "You are a financial analyst specialising in US clean energy tax policy. "
    "Score the company's IRA exposure from the filing excerpts provided. "
    "Score ONLY from facts explicitly stated in the text. "
    "When in doubt, use the lower score. "
    "Return valid JSON only — no text outside the JSON object."
)

SCORING_USER_TEMPLATE = """Score this company's exposure to the Inflation Reduction Act of 2022 (IRA) using the rules below.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SCORING RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Score = A + B1 + B2 + C + D + E  (truncate total to [0, 10]; minimum 0)

A — US IRA-Relevant Revenue Share (0 to +3)
  Count ONLY US revenue from clean energy activities (solar, wind, storage,
  EVs, hydrogen, CCUS, clean energy manufacturing). Fossil fuel revenue = 0.
  3 = 50%+ of total revenue from US IRA-relevant activities (numeric evidence required)
  2 = 20–49% from US IRA-relevant activities OR one major US clean energy segment
  1 = US IRA-relevant activities present but under 20%, or qualitative evidence only
  0 = No US IRA-relevant activities, or all US ops are fossil fuels
  NOTE: If filing reports only North America (not US alone), A cannot exceed 2.

B1 — Provision Materiality (0 to +2)
  Substantive mentions of ITC, PTC, 45X, 45Q, 45V, 30D, 30C, or 48C in MD&A or
  Business Overview — must link the provision to THIS company's specific projects
  or tax strategy. Generic risk-factor boilerplate = 0.
  2 = Provision shown to be material to financial performance or tax strategy
  1 = Company-specific discussion but only qualitative, no clear materiality
  0 = Boilerplate only, or no mention at all

B2 — Nature of Benefit (0 to +2)
  2 = DIRECT: firm directly claims IRA credits (project owner, manufacturer, charging network)
  1 = INDIRECT: filing explicitly links the firm's products to clean energy demand or EV growth
  0 = No meaningful IRA benefit, or activities negatively correlated with IRA
  NOTE: Generic industrial suppliers with no explicit clean energy link = 0.

C — US Manufacturing of Eligible Components (0 to +2)
  2 = Active US manufacturing of 45X-eligible items: solar cells/modules, wind
      blades/nacelles/towers, battery cells/modules, inverters, critical minerals
  1 = US assembly only OR announced US manufacturing with committed capex and timeline
  0 = No US manufacturing; utilities, financiers, and software companies always = 0

D — Management Strategic Emphasis (0 to +1)
  1 = MD&A or Business Overview explicitly describes clean energy tax credits or
      decarbonisation policy as a key growth driver or strategic pillar, with
      specific project or capex linkage (not boilerplate)
  0 = No substantive management commentary on clean energy tax credits

E — Fossil Fuel Adjustment (-2 to 0)
  -2 = Fossil fuels ≥75% of revenue/assets AND clean energy <10% AND B2 = 0
  -1 = Fossil fuels 25–74% AND clean energy ≥10% or strategically highlighted
   0 = Not fossil-dominated (fossil ops <25%), or firm is not in extraction/refining
  NOTE: E cannot be -2 if B2 > 0.

Pre-revenue cap: if FY2021 revenue <$10M or firm is development-stage,
cap total score at 6 and set pre_revenue_cap_applied = true.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ONE-SHOT EXAMPLE — First Solar (FSLR)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

INPUT TEXT (excerpt):
"First Solar manufactures cadmium telluride photovoltaic solar modules at its
manufacturing facilities in Perrysburg, Ohio and is expanding capacity in Ohio
and Louisiana. US net revenue was $3,113M out of total net revenue of $2,923M
[sic — illustrative]. The company's customers claim the Investment Tax Credit
on projects using First Solar modules. Domestic content requirements under
current and proposed legislation are a key strategic consideration. Management
identified ITC policy and domestic content bonus credits as material to First
Solar's competitive positioning and long-term demand outlook."

CORRECT OUTPUT:
{{
  "ticker": "FSLR",
  "company_name": "First Solar Inc",
  "filing_type": "10-K",
  "fiscal_year": "2021",
  "dimension_a_score": 3,
  "dimension_a_rationale": "US solar module revenue ~84% of total — numeric from geographic note; entirely IRA-relevant",
  "dimension_b1_score": 2,
  "dimension_b1_provisions": ["ITC", "domestic content bonus"],
  "dimension_b1_rationale": "ITC and domestic content bonus discussed as material to competitive positioning in MD&A",
  "dimension_b2_score": 2,
  "dimension_b2_rationale": "Direct — manufactures 45X-eligible thin-film solar modules sold to ITC-claiming customers",
  "dimension_c_score": 2,
  "dimension_c_rationale": "Active US solar module manufacturing at Perrysburg Ohio confirmed in Business Overview",
  "dimension_d_score": 1,
  "dimension_d_rationale": "MD&A explicitly describes ITC and domestic content as material to long-term demand outlook",
  "dimension_e_modifier": 0,
  "dimension_e_rationale": "No fossil fuel operations",
  "total_score": 10,
  "pre_revenue_cap_applied": false,
  "ira_exposed_primary": 1,
  "ira_exposed_rc1": 1,
  "ira_exposed_rc2": 1,
  "us_revenue_pct": 84,
  "us_revenue_note": "Exact US figure from geographic segment note",
  "key_quote": "Domestic content requirements under current and proposed legislation are a key strategic consideration.",
  "flags": "None"
}}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
JSON FIELD GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ticker                 string  — stock ticker, e.g. "NEE"
company_name           string  — full company name
filing_type            string  — "10-K", "20-F", or "40-F"
fiscal_year            string  — "2021"
dimension_a_score      integer — 0, 1, 2, or 3
dimension_a_rationale  string  — one sentence explaining A score with numeric evidence if available
dimension_b1_score     integer — 0, 1, or 2
dimension_b1_provisions array  — list of provision names mentioned, e.g. ["ITC", "PTC", "45Q"]
dimension_b1_rationale string  — one sentence explaining B1 score
dimension_b2_score     integer — 0, 1, or 2
dimension_b2_rationale string  — one sentence explaining direct/indirect/none classification
dimension_c_score      integer — 0, 1, or 2
dimension_c_rationale  string  — one sentence; include facility name and product if C > 0
dimension_d_score      integer — 0 or 1
dimension_d_rationale  string  — one sentence; quote or paraphrase the management statement if D = 1
dimension_e_modifier   integer — 0, -1, or -2
dimension_e_rationale  string  — one sentence with fossil/clean revenue percentages used
total_score            integer — sum of all dimensions, truncated to [0, 10], minimum 0
pre_revenue_cap_applied boolean — true if FY2021 revenue <$10M or firm is development-stage
ira_exposed_primary    integer — 1 if total_score >= 6, else 0
ira_exposed_rc1        integer — 1 if total_score >= 5, else 0
ira_exposed_rc2        integer — 1 if total_score >= 7, else 0
us_revenue_pct         integer — US IRA-relevant revenue as % of total firm revenue (0–100);
                                  use 0 if not quantifiable; use best estimate if only N. America reported
us_revenue_note        string  — "Exact US figure", "North America proxy", "Estimated", or "Not available"
key_quote              string  — single most relevant sentence from the filing supporting the score
flags                  string  — any ambiguities, data gaps, or scoring uncertainties; "None" if clean

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COMPANY TO SCORE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Ticker:       {ticker}
Company:      {company_name}
Filing type:  {filing_type}
Fiscal year:  2021

FILING EXCERPTS (extracted from 10-K):
{extracted_text}

Return ONLY the JSON object. No text before or after it.
"""


# ============================================================
# SEC EDGAR DOWNLOAD
# ============================================================

def get_filing_text_from_edgar(ticker, cik, filing_type):
    """Downloads FY2021 10-K or 20-F from SEC EDGAR and returns full text."""
    headers = {"User-Agent": SEC_USER_AGENT}
    base_url = "https://data.sec.gov"
    archive_base = "https://www.sec.gov/Archives/edgar/data"

    try:
        # Step 1: Get company submissions index
        url = f"{base_url}/submissions/CIK{cik.zfill(10)}.json"
        r = requests.get(url, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()

        # Step 2: Find the FY2021 filing — widen date window to catch edge cases
        filings = data["filings"]["recent"]
        target_accession = None

        for i, form in enumerate(filings["form"]):
            if form == filing_type:
                filing_date = filings["filingDate"][i]
                # Widen window: some firms file as early as Nov 2021 (fiscal year
                # ending Sep/Oct) or as late as Sep 2022 (extensions)
                if "2021-10" <= filing_date <= "2022-09":
                    target_accession = filings["accessionNumber"][i]
                    log.info(f"{ticker}: Found {filing_type} filed {filing_date}")
                    break

        if not target_accession:
            log.warning(f"{ticker}: No FY2021 {filing_type} found in EDGAR")
            return None

        # Step 3: Get the filing index to find the actual document filename
        accession_clean = target_accession.replace("-", "")
        cik_clean = str(int(cik))  # remove leading zeros for archive URL
        index_url = (f"{archive_base}/{cik_clean}/{accession_clean}/"
                     f"{target_accession}-index.json")
        r = requests.get(index_url, headers=headers, timeout=30)
        time.sleep(0.1)

        if r.status_code != 200:
            # Fallback: try the htm index
            index_url = (f"{archive_base}/{cik_clean}/{accession_clean}/"
                         f"{target_accession}-index.htm")
            r = requests.get(index_url, headers=headers, timeout=30)
            if r.status_code != 200:
                log.warning(f"{ticker}: Could not get filing index")
                return None

            # Parse htm index to find primary document
            doc_url = None
            for line in r.text.splitlines():
                if filing_type.lower() in line.lower() and ".htm" in line.lower():
                    match = re.search(r'href="([^"]+\.htm)"', line, re.IGNORECASE)
                    if match:
                        doc_url = f"https://www.sec.gov{match.group(1)}"
                        break
        else:
            # Parse JSON index
            index_data = r.json()
            doc_url = None
            for doc in index_data.get("documents", []):
                doc_type = doc.get("type", "")
                filename = doc.get("filename", "")
                if doc_type == filing_type and filename.endswith(".htm"):
                    doc_url = (f"{archive_base}/{cik_clean}/{accession_clean}/"
                               f"{filename}")
                    break
                # Also accept the primary document (sequence 1)
                if doc.get("sequence") == "1" and filename.endswith(".htm"):
                    doc_url = (f"{archive_base}/{cik_clean}/{accession_clean}/"
                               f"{filename}")

        # Step 4: If we couldn't find a specific doc, try the full submission text
        if not doc_url:
            doc_url = (f"{archive_base}/{cik_clean}/{accession_clean}/"
                       f"{target_accession}.txt")

        # Step 5: Download the document
        log.info(f"{ticker}: Downloading from {doc_url}")
        r = requests.get(doc_url, headers=headers, timeout=120)
        time.sleep(0.2)

        if r.status_code == 200:
            text = r.text
            # Strip SGML/HTML tags for cleaner text
            text = re.sub(r'<[^>]+>', ' ', text)
            text = re.sub(r'&nbsp;', ' ', text)
            text = re.sub(r'&amp;', '&', text)
            text = re.sub(r'\s+', ' ', text)

            filepath = os.path.join(DOWNLOADED_FILINGS_DIR, f"{ticker}_FY2021.txt")
            with open(filepath, "w", encoding="utf-8", errors="ignore") as f:
                f.write(text)
            log.info(f"{ticker}: Downloaded ({len(text):,} chars)")
            return text
        else:
            log.warning(f"{ticker}: Download failed (HTTP {r.status_code})")
            return None

    except Exception as e:
        log.error(f"{ticker}: EDGAR error — {e}")
        return None


# ============================================================
# MANUAL PDF READER (SEDAR companies)
# ============================================================

def read_pdf_filing(ticker):
    """Reads a manually placed PDF and returns text."""
    pdf_path = os.path.join(MANUAL_FILINGS_DIR, f"{ticker}_FY2021.pdf")

    if not os.path.exists(pdf_path):
        log.warning(f"{ticker}: PDF not found at {pdf_path}")
        return None

    try:
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        log.info(f"{ticker}: Read PDF ({len(text):,} chars)")
        return text
    except Exception as e:
        log.error(f"{ticker}: PDF error — {e}")
        return None


# ============================================================
# STAGE 1 — EXTRACT RELEVANT PARAGRAPHS (Llama)
# ============================================================

def extract_relevant_text(ticker, company_name, raw_text):
    """
    Stage 1: Ask local Llama to read the full filing and return only
    the paragraphs relevant for IRA scoring. This replaces the old
    keyword-based section splitter with an LLM-driven extraction.
    """
    # Truncate raw input to ~15 000 words to fit Llama's context
    raw_words = raw_text.split()
    if len(raw_words) > 15_000:
        raw_words = raw_words[:15_000]
        log.info(f"{ticker}: Raw text truncated to 15 000 words for Stage 1")
    truncated_text = " ".join(raw_words)

    prompt = EXTRACTION_USER_TEMPLATE.format(
        max_words=MAX_EXTRACT_WORDS,
        company_name=company_name,
        ticker=ticker,
        filing_text=truncated_text,
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": EXTRACTION_SYSTEM,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 2000,
        },
    }

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=300)
        r.raise_for_status()
        extracted = r.json().get("response", "").strip()
        if not extracted:
            log.warning(f"{ticker}: Stage 1 returned empty extraction")
            return None
        log.info(f"{ticker}: Stage 1 extracted {len(extracted.split()):,} words")
        return extracted
    except requests.exceptions.ConnectionError:
        log.error(f"{ticker}: Cannot reach Ollama — is 'ollama serve' running?")
        return None
    except Exception as e:
        log.error(f"{ticker}: Stage 1 error — {e}")
        return None


# ============================================================
# STAGE 2 — SCORE WITH LLAMA (local)
# ============================================================

# ============================================================
# STAGE 2a — SCORE WITH CLAUDE (Anthropic API)
# ============================================================

def score_with_claude(ticker, company_name, filing_type, extracted_text):
    """Stage 2a: Score using Claude via Anthropic API."""
    if not ANTHROPIC_AVAILABLE:
        log.warning(f"{ticker}: anthropic package not installed — skipping Claude")
        return None
    if not ANTHROPIC_API_KEY:
        log.warning(f"{ticker}: ANTHROPIC_API_KEY not set — skipping Claude")
        return None

    user_prompt = SCORING_USER_TEMPLATE.format(
        ticker=ticker,
        company_name=company_name,
        filing_type=filing_type,
        extracted_text=extracted_text,
    )

    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        message = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1500,
            system=SCORING_SYSTEM,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
        )
        response_text = message.content[0].text if message.content else ""
        return parse_json_response(ticker, response_text, "Claude")
    except Exception as e:
        log.error(f"{ticker}: Claude error — {e}")
        return None


# ============================================================
# STAGE 2b — SCORE WITH GPT-4o (OpenAI API)
# ============================================================

def score_with_gpt4o(ticker, company_name, filing_type, extracted_text):
    """Stage 2b: Score using GPT-4o via OpenAI API."""
    if not OPENAI_AVAILABLE:
        log.warning(f"{ticker}: openai package not installed — skipping GPT-4o")
        return None
    if not OPENAI_API_KEY:
        log.warning(f"{ticker}: OPENAI_API_KEY not set — skipping GPT-4o")
        return None

    user_prompt = SCORING_USER_TEMPLATE.format(
        ticker=ticker,
        company_name=company_name,
        filing_type=filing_type,
        extracted_text=extracted_text,
    )

    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SCORING_SYSTEM},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1500,
        )
        response_text = response.choices[0].message.content or ""
        return parse_json_response(ticker, response_text, "GPT-4o")
    except Exception as e:
        log.error(f"{ticker}: GPT-4o error — {e}")
        return None


# ============================================================
# JSON PARSER (shared by both models)
# ============================================================

def parse_json_response(ticker, response_text, model_name):
    """Extract and validate JSON from an LLM response string."""
    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if not json_match:
        log.error(f"{ticker} [{model_name}]: No JSON found in response")
        log.debug(f"Raw: {response_text[:400]}")
        return None

    try:
        result = json.loads(json_match.group(0))
    except json.JSONDecodeError as e:
        log.error(f"{ticker} [{model_name}]: JSON parse error — {e}")
        return None

    # Enforce required fields with safe defaults
    required_int_fields = [
        "dimension_a_score", "dimension_b1_score", "dimension_b2_score",
        "dimension_c_score", "dimension_d_score", "dimension_e_modifier",
        "total_score", "ira_exposed_primary", "ira_exposed_rc1", "ira_exposed_rc2",
    ]
    for field in required_int_fields:
        if field not in result:
            log.warning(f"{ticker} [{model_name}]: Missing field '{field}' — defaulting to 0")
            result[field] = 0

    # Recompute total from parts (override LLM arithmetic errors)
    computed = (
        result["dimension_a_score"]
        + result["dimension_b1_score"]
        + result["dimension_b2_score"]
        + result["dimension_c_score"]
        + result["dimension_d_score"]
        + result["dimension_e_modifier"]
    )
    computed = max(0, min(10, computed))
    if computed != result["total_score"]:
        log.warning(
            f"{ticker} [{model_name}]: total_score {result['total_score']} "
            f"corrected to {computed}"
        )
        result["total_score"] = computed

    # Apply pre-revenue cap
    if result.get("pre_revenue_cap_applied"):
        result["total_score"] = min(result["total_score"], 6)

    # Recompute dummy variables from corrected total
    s = result["total_score"]
    result["ira_exposed_primary"] = 1 if s >= 6 else 0
    result["ira_exposed_rc1"]     = 1 if s >= 5 else 0
    result["ira_exposed_rc2"]     = 1 if s >= 7 else 0

    log.info(
        f"{ticker} [{model_name}]: "
        f"A={result['dimension_a_score']} B1={result['dimension_b1_score']} "
        f"B2={result['dimension_b2_score']} C={result['dimension_c_score']} "
        f"D={result['dimension_d_score']} E={result['dimension_e_modifier']} "
        f"→ Total={result['total_score']}"
    )
    return result


# ============================================================
# MAJORITY VOTE / AVERAGING
# ============================================================

def combine_scores(ticker, claude_result, gpt_result):
    """
    Combine Claude and GPT-4o scores into a final result.
    - If both models scored: final = average (rounded), flag if |diff| > threshold
    - If only one model scored: use that model's result, flag the gap
    Returns a single result dict with combined/averaged fields.
    """
    if claude_result is None and gpt_result is None:
        return None

    if claude_result is None:
        log.warning(f"{ticker}: Only GPT-4o score available")
        gpt_result["model_agreement"] = "GPT-4o only"
        gpt_result["claude_total"]    = None
        gpt_result["gpt4o_total"]     = gpt_result["total_score"]
        return gpt_result

    if gpt_result is None:
        log.warning(f"{ticker}: Only Claude score available")
        claude_result["model_agreement"] = "Claude only"
        claude_result["claude_total"]    = claude_result["total_score"]
        claude_result["gpt4o_total"]     = None
        return claude_result

    # Both available — average each dimension
    claude_s = claude_result["total_score"]
    gpt_s    = gpt_result["total_score"]
    diff     = abs(claude_s - gpt_s)

    combined = dict(claude_result)  # start from Claude result as base
    combined["claude_total"] = claude_s
    combined["gpt4o_total"]  = gpt_s

    # Average integer dimensions (round half-up)
    for dim in [
        "dimension_a_score", "dimension_b1_score", "dimension_b2_score",
        "dimension_c_score", "dimension_d_score",
    ]:
        avg = (claude_result.get(dim, 0) + gpt_result.get(dim, 0)) / 2
        combined[dim] = round(avg)

    # E modifier — average then round toward zero to be conservative
    e_avg = (claude_result.get("dimension_e_modifier", 0) +
             gpt_result.get("dimension_e_modifier", 0)) / 2
    combined["dimension_e_modifier"] = int(e_avg)  # truncates toward zero

    # Recompute averaged total
    avg_total = max(0, min(10, round(
        combined["dimension_a_score"]
        + combined["dimension_b1_score"]
        + combined["dimension_b2_score"]
        + combined["dimension_c_score"]
        + combined["dimension_d_score"]
        + combined["dimension_e_modifier"]
    )))

    # Pre-revenue cap
    if combined.get("pre_revenue_cap_applied"):
        avg_total = min(avg_total, 6)

    combined["total_score"]         = avg_total
    combined["ira_exposed_primary"] = 1 if avg_total >= 6 else 0
    combined["ira_exposed_rc1"]     = 1 if avg_total >= 5 else 0
    combined["ira_exposed_rc2"]     = 1 if avg_total >= 7 else 0

    if diff > DISAGREEMENT_FLAG_THRESHOLD:
        flag_msg = (
            f"MODEL DISAGREEMENT: Claude={claude_s}, GPT-4o={gpt_s} "
            f"(diff={diff}) — review manually"
        )
        log.warning(f"{ticker}: {flag_msg}")
        existing_flags = combined.get("flags", "None")
        combined["flags"] = (flag_msg if existing_flags == "None"
                             else f"{existing_flags}; {flag_msg}")
        combined["model_agreement"] = "DISAGREE"
    else:
        combined["model_agreement"] = "AGREE"

    log.info(
        f"{ticker}: Combined total={avg_total} "
        f"(Claude={claude_s}, GPT-4o={gpt_s}, diff={diff})"
    )
    return combined


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results, output_path):
    """Save all results to CSV."""
    if not results:
        log.warning("No results to save")
        return

    df = pd.DataFrame(results)

    priority_cols = [
        "ticker", "company_name", "filing_type", "fiscal_year",
        "total_score", "claude_total", "gpt4o_total", "model_agreement",
        "ira_exposed_primary", "ira_exposed_rc1", "ira_exposed_rc2",
        "dimension_a_score", "dimension_b1_score", "dimension_b2_score",
        "dimension_c_score", "dimension_d_score", "dimension_e_modifier",
        "us_revenue_pct", "us_revenue_note",
        "dimension_a_rationale", "dimension_b1_provisions",
        "dimension_b1_rationale", "dimension_b2_rationale",
        "dimension_c_rationale", "dimension_d_rationale",
        "dimension_e_rationale", "pre_revenue_cap_applied",
        "key_quote", "flags",
    ]

    existing  = [c for c in priority_cols if c in df.columns]
    remainder = [c for c in df.columns if c not in priority_cols]
    df = df[existing + remainder]

    df.to_csv(output_path, index=False, encoding="utf-8")
    log.info(f"Saved {len(df)} rows to {output_path}")

    if "total_score" in df.columns:
        scored = df[df["total_score"].notna()]
        log.info(f"Scored: {len(scored)}/{len(df)} | "
                 f"Mean: {scored['total_score'].mean():.2f}")
        log.info(f"IRA_Exposed (≥6): {df['ira_exposed_primary'].sum()}/{len(df)}")

        if "model_agreement" in df.columns:
            disagree = df[df["model_agreement"] == "DISAGREE"]
            if len(disagree):
                log.warning(
                    f"Model disagreements (>{DISAGREEMENT_FLAG_THRESHOLD} pts): "
                    f"{len(disagree)} — {list(disagree['ticker'])}"
                )


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_pipeline(resume=True):
    """
    Main pipeline — processes all 70 companies.

    Parameters
    ----------
    resume : bool
        If True, skip companies already in the output CSV.
        Set to False to re-score everything from scratch.
    """
    Path(MANUAL_FILINGS_DIR).mkdir(exist_ok=True)
    Path(DOWNLOADED_FILINGS_DIR).mkdir(exist_ok=True)
    Path(RESULTS_DIR).mkdir(exist_ok=True)

    output_path = os.path.join(RESULTS_DIR, "ira_scores.csv")

    # Load existing results if resuming
    existing_tickers = set()
    existing_results = []
    if resume and os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        existing_tickers = set(existing_df["ticker"].tolist())
        existing_results = existing_df.to_dict("records")
        log.info(f"Resuming — {len(existing_tickers)} companies already scored")

    results = existing_results.copy()
    failed  = []

    for ticker, company_name, cik, filing_type, source in tqdm(COMPANIES, desc="Scoring"):

        if ticker in existing_tickers:
            log.info(f"{ticker}: Already scored — skipping")
            continue

        log.info(f"\n{'='*60}\n{company_name} ({ticker})\n{'='*60}")

        # ── Step 1: Get raw filing text ──────────────────────
        raw_text = None

        if source == "MANUAL":
            raw_text = read_pdf_filing(ticker)
            if not raw_text:
                log.warning(
                    f"{ticker}: Place PDF at "
                    f"{MANUAL_FILINGS_DIR}/{ticker}_FY2021.pdf and re-run"
                )
                failed.append((ticker, "Manual PDF missing"))
                continue

        else:  # EDGAR
            cached = os.path.join(DOWNLOADED_FILINGS_DIR, f"{ticker}_FY2021.txt")
            if os.path.exists(cached):
                with open(cached, "r", encoding="utf-8", errors="ignore") as f:
                    raw_text = f.read()
                log.info(f"{ticker}: Loaded from cache")
            else:
                raw_text = get_filing_text_from_edgar(ticker, cik, filing_type)
                time.sleep(0.5)  # be polite to SEC servers

        if not raw_text:
            failed.append((ticker, "Filing not available"))
            continue

        # ── Step 2: Stage 1 — extract relevant paragraphs ────
        extracted_text = extract_relevant_text(ticker, company_name, raw_text)
        if not extracted_text:
            failed.append((ticker, "Stage 1 extraction failed"))
            continue

        # ── Step 3: Stage 2 — score with both models ─────────
        claude_result = score_with_claude(ticker, company_name, filing_type, extracted_text)
        time.sleep(0.5)
        gpt_result    = score_with_gpt4o(ticker, company_name, filing_type, extracted_text)

        combined = combine_scores(ticker, claude_result, gpt_result)

        if combined:
            combined["ticker"]       = ticker
            combined["company_name"] = company_name
            combined["filing_type"]  = filing_type
            combined["fiscal_year"]  = "2021"
            results.append(combined)
            save_results(results, output_path)  # save after each company
        else:
            failed.append((ticker, "Both models failed"))

        time.sleep(1)

    # Final save and failure report
    save_results(results, output_path)

    if failed:
        log.warning(f"\nFailed ({len(failed)}):")
        for t, reason in failed:
            log.warning(f"  {t}: {reason}")
        failed_path = os.path.join(RESULTS_DIR, "failed_companies.txt")
        with open(failed_path, "w") as f:
            for t, reason in failed:
                f.write(f"{t}: {reason}\n")
        log.info(f"Failed list → {failed_path}")

    log.info(f"\nDone. Results → {output_path}")
    return output_path


# ============================================================
# SINGLE-COMPANY TEST MODE
# ============================================================

def test_single_company(ticker, text_snippet, company_name="Test Company",
                        filing_type="10-K", skip_stage1=True):
    """
    Test both models on a single company.
    By default (skip_stage1=True) the text_snippet is treated as
    already-extracted text and goes straight to Stage 2 scoring.
    Set skip_stage1=False to run the full two-stage pipeline on a
    raw filing snippet.

    Example:
        test_single_company("NEE", "NextEra Energy operates the world's
        largest portfolio of wind and solar assets in the US. The company
        claims Investment Tax Credits on its renewable energy projects...")
    """
    log.info(f"Test mode: {ticker}")

    if skip_stage1:
        extracted = text_snippet
    else:
        extracted = extract_relevant_text(ticker, company_name, text_snippet)
        if not extracted:
            print("Stage 1 extraction failed")
            return None

    claude_r = score_with_claude(ticker, company_name, filing_type, extracted)
    gpt_r    = score_with_gpt4o(ticker, company_name, filing_type, extracted)
    combined = combine_scores(ticker, claude_r, gpt_r)

    if combined:
        print(json.dumps(combined, indent=2))
    else:
        print("Both models failed — check API keys are set and Ollama is running (for Stage 1)")
    return combined


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("IRA EXPOSURE SCORING PIPELINE v2.1")
    print("MSc Dissertation — LSE 2025-2026")
    print("=" * 60)

    # Check Ollama (Stage 1 extraction)
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        print(f"\nOllama running. Models: {models}")
        if not any(OLLAMA_MODEL in m for m in models):
            print(f"\nWARNING: '{OLLAMA_MODEL}' not found.")
            print(f"Run: ollama pull {OLLAMA_MODEL}")
            sys.exit(1)
    except Exception:
        print("\nERROR: Ollama not reachable. Run: ollama serve")
        print("Ollama is required for Stage 1 (text extraction).")
        sys.exit(1)

    # Check Anthropic (Claude — Stage 2a)
    if ANTHROPIC_AVAILABLE and ANTHROPIC_API_KEY:
        print(f"Anthropic API key: set  ({CLAUDE_MODEL} will be used)")
    else:
        print("Anthropic API key: NOT SET — Claude scores will be skipped")
        print("Set key: export ANTHROPIC_API_KEY='sk-ant-...'")

    # Check OpenAI (GPT-4o — Stage 2b)
    if OPENAI_AVAILABLE and OPENAI_API_KEY:
        print(f"OpenAI API key:    set  ({OPENAI_MODEL} will be used)")
    else:
        print("OpenAI API key:    NOT SET — GPT-4o scores will be skipped")
        print("Set key: export OPENAI_API_KEY='sk-...'")

    print(f"\nStage 1 model (extraction): {OLLAMA_MODEL} (local, free)")
    print(f"Stage 2 models (scoring):   {CLAUDE_MODEL} + {OPENAI_MODEL}")
    print(f"Companies to score:         {len(COMPANIES)}")
    print(f"Output:                     {RESULTS_DIR}/ira_scores.csv")
    print(f"Disagreement threshold:     {DISAGREEMENT_FLAG_THRESHOLD} pts")
    print("\nStarting pipeline...\n")

    output = run_pipeline(resume=True)
    print(f"\nComplete. Results: {output}")
