import os
import re
import json
import time
import requests
from datetime import datetime, timezone

PAID_KEY = os.environ["GEMINI_PAID_KEY"]
FREE_KEY = os.environ["GEMINI_FREE_KEY"]

# Real Gemini 4 Hydrogen first, with 3.5 Flash-Lite as automatic backup
GEMINI4_SEARCH_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
GEMINI4_FREE_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

EXTRACT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "name": {"type": "STRING"},
        "status": {"type": "STRING", "enum": ["OPEN", "UPCOMING"]},
        "dates": {"type": "STRING"},
        "sector": {"type": "STRING"},
        "priceBand": {"type": "STRING"},
        "upperPrice": {"type": "NUMBER"},
        "lotSize": {"type": "NUMBER"},
        "issueSizeCr": {"type": "NUMBER"},
        "freshCr": {"type": "NUMBER"},
        "ofsCr": {"type": "NUMBER"},
        "gmpRs": {"type": "NUMBER"},
        "peRatio": {"type": "NUMBER"},
        "peerPe": {"type": "NUMBER"},
        "revFY24": {"type": "NUMBER"},
        "revFY25": {"type": "NUMBER"},
        "revFY26": {"type": "NUMBER"},
        "patFY24": {"type": "NUMBER"},
        "patFY25": {"type": "NUMBER"},
        "patFY26": {"type": "NUMBER"},
        "briefBusiness": {"type": "STRING"},
        "briefGovernance": {"type": "STRING"},
        "briefSentiment": {"type": "STRING"},
        "revNote": {"type": "STRING"},
        "govNote": {"type": "STRING"},
        "litNote": {"type": "STRING"},
    },
    "required": [
        "name", "status", "priceBand", "upperPrice", "lotSize",
        "issueSizeCr", "freshCr", "ofsCr", "gmpRs",
        "revFY24", "revFY25", "revFY26", "patFY24", "patFY25", "patFY26"
    ],
}

def log(msg: str):
    print(msg, flush=True)

def post_gemini(models: list[str], api_key: str, payload: dict, timeout: int = 45) -> dict:
    last_error = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(2):
            try:
                res = requests.post(url, json=payload, timeout=timeout)
                if res.status_code == 200:
                    log(f"  -> OK ({model})")
                    return res.json()
                last_error = f"{model} HTTP {res.status_code}: {res.text[:200]}"
                log(f"  -> Retry notice: {last_error}")
                if res.status_code in (429, 500, 502, 503, 504):
                    time.sleep(5 * (attempt + 1))
                else:
                    break
            except requests.exceptions.Timeout:
                last_error = f"{model} timed out after {timeout}s"
                log(f"  -> Retry notice: {last_error}")
    raise RuntimeError(f"All models failed: {last_error}")

def call_gemini4_search(prompt: str) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": "low"},
            "maxOutputTokens": 1200,
        },
    }
    data = post_gemini(GEMINI4_SEARCH_MODELS, PAID_KEY, payload, timeout=45)
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])

def call_gemini4_extract(prompt: str, schema: dict) -> dict | list:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": "low"},
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    data = post_gemini(GEMINI4_FREE_MODELS, FREE_KEY, payload, timeout=45)
    raw = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    return json.loads(raw)

def call_real_decision2(brief: str) -> dict:
    """Calls Google's official gemini-decision-2 Decisions API (/v1beta/decisions)."""
    payload = {
        "model": "gemini-decision-2",
        "input": brief,
        "questions": {
            "revenue_quality": {
                "type": "choice",
                "instructions": "Classify the company's 3-year revenue and profit growth quality.",
                "criteria": {
                    "Strong": "Consistent high revenue growth (>20% CAGR) with healthy or expanding profit margins.",
                    "Moderate": "Steady single-digit/low-teens growth or mixed margin trends.",
                    "Weak": "Shrinking revenue, steep FY26 contraction, or worsening losses."
                },
            },
            "governance_stability": {
                "type": "score",
                "instructions": "Rate leadership, promoter alignment, and corporate governance stability from 1 (lowest) to 5 (highest).",
                "criteria": [
                    "1 - Severe governance red flags, promoter exits, or regulatory sanctions.",
                    "2 - Weak alignment (heavy OFS with unresolved governance/audit concerns).",
                    "3 - Average stability with minor regulatory or concentration watch items.",
                    "4 - Good governance, clean track record, solid institutional backing.",
                    "5 - Exceptional governance, 100% growth capital alignment, spotless record."
                ],
            },
            "litigation_risk": {
                "type": "noul",
                "instructions": "Is there material pending litigation, tax demand, regulatory notice, or negative promoter news?",
                "criteria": {
                    "true_description": "Material tax demands, GST/SEBI notices, court disputes, or negative regulatory news exist.",
                    "false_description": "Clean litigation profile or only minor routine operational matters."
                },
            },
            "listing_band": {
                "type": "choice",
                "instructions": "Estimate the most likely IPO listing-day gain band based on fundamentals, valuation, and GMP sentiment.",
                "criteria": {
                    "Negative": "Expected to list below issue price (< 0%).",
                    "Flat_0_10": "Muted or flat listing between 0% and 10%.",
                    "Moderate_10_25": "Healthy moderate listing gain between 10% and 25%.",
                    "Strong_25_plus": "Strong blockbuster listing gain of 25% or more."
                },
            },
        },
    }
    headers = {"x-goog-api-key": FREE_KEY, "Content-Type": "application/json"}
    res = requests.post(DECISIONS_URL, headers=headers, json=payload, timeout=30)
    res.raise_for_status()
    log("  -> OK (gemini-decision-2 Decisions API)")
    return res.json()["answers"]

def discover_upcoming_ipos() -> list[str]:
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    log("Step 1: Gemini 4 searching for OPEN & UPCOMING Indian Mainboard IPOs...")
    raw_list = call_gemini4_search(
        f"As of {today}, list up to 6 currently OPEN or UPCOMING Indian Mainboard IPOs "
        "on NSE/BSE (not SME IPOs) that have announced dates or price bands. "
        "Give only the company names as a plain bulleted list."
    )
    time.sleep(2)
    names = call_gemini4_extract(
        f"Extract the clean company names from this list into a JSON array (max 6 items):\n\n{raw_list}",
        {"type": "ARRAY", "items": {"type": "STRING"}},
    )
    time.sleep(6)
    return names[:6]

def process_ipo(company: str) -> dict:
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    brief = call_gemini4_search(
        f"As of {today}, research the Indian Mainboard IPO '{company}'. Provide exact verified numbers:\n"
        "1. Status (OPEN or UPCOMING), bidding dates, expected listing date, sector.\n"
        "2. Price band (Rs), upper price, lot size, total issue size (Rs Cr), Fresh Issue (Rs Cr), OFS (Rs Cr).\n"
        "3. Latest indicative GMP (Rs), P/E ratio and industry peer P/E.\n"
        "4. Last 3 fiscal years (FY24, FY25, FY26) Revenue (Rs Cr) and PAT / Net Profit (Rs Cr).\n"
        "5. Objects of the issue, promoter/leadership updates, pending litigation/tax notices, and market subscription sentiment."
    )

    d = call_gemini4_extract(
        "Extract structured numbers and concise 1-sentence notes from this IPO brief. "
        "Use 0 if a numeric figure is missing.\n\n"
        f"BRIEF:\n{brief}",
        EXTRACT_SCHEMA,
    )

    ans = call_real_decision2(brief)

    # Parse real Gemini Decision 2 calibrated outputs
    rev_ans = ans["revenue_quality"]
    rev_probs = {k: round(v * 100) for k, v in rev_ans["probabilities"].items()}

    gov_ans = ans["governance_stability"]
    gov_score = round(gov_ans["score"] + 1.0, 1)  # Maps 0..4 rubric index to 1.0..5.0
    gov_conf = round(gov_ans["confidence"] * 100)

    lit_ans = ans["litigation_risk"]
    lit_yes = round(lit_ans["noul"] * 100)
    lit_no = max(0, 100 - lit_yes)
    lit_label = "Elevated (Yes)" if lit_yes >= 55 else "Moderate (Yes)" if lit_yes >= 35 else "Low (No)"

    list_ans = ans["listing_band"]
    band_map = {
        "Negative": "Negative",
        "Flat_0_10": "Flat 0-10%",
        "Moderate_10_25": "Moderate 10-25%",
        "Strong_25_plus": "Strong 25%+",
    }
    raw_lp = list_ans["probabilities"]
    list_probs = {band_map[k]: round(raw_lp.get(k, 0) * 100) for k in band_map}
    top_band = band_map.get(list_ans["choice"], "Flat 0-10%")

    slug = re.sub(r"[^a-z0-9]+", "-", d["name"].lower()).strip("-")
    return {
        "id": slug,
        "name": d["name"],
        "status": d["status"],
        "dates": d.get("dates", "Dates TBA"),
        "sector": d.get("sector", "Mainboard IPO"),
        "priceBand": d["priceBand"],
        "upperPrice": d["upperPrice"],
        "lotSize": d["lotSize"],
        "issueSizeCr": d["issueSizeCr"],
        "freshCr": d["freshCr"],
        "ofsCr": d["ofsCr"],
        "gmpRs": d["gmpRs"],
        "peRatio": d.get("peRatio") or 35,
        "peerPe": d.get("peerPe") or 30,
        "financials": {
            "years": ["FY24", "FY25", "FY26"],
            "revenue": [d["revFY24"], d["revFY25"], d["revFY26"]],
            "pat": [d["patFY24"], d["patFY25"], d["patFY26"]],
        },
        "brief": {
            "business": d.get("briefBusiness", ""),
            "governance": d.get("briefGovernance", ""),
            "sentiment": d.get("briefSentiment", ""),
        },
        "decision2": {
            "revenueQuality": {
                "label": rev_ans["choice"],
                "probs": {
                    "Strong": rev_probs.get("Strong", 0),
                    "Moderate": rev_probs.get("Moderate", 0),
                    "Weak": rev_probs.get("Weak", 0),
                },
                "note": d.get("revNote", ""),
            },
            "governance": {
                "score": gov_score,
                "confidence": gov_conf,
                "note": d.get("govNote", ""),
            },
            "litigationRisk": {
                "label": lit_label,
                "yesProb": lit_yes,
                "noProb": lit_no,
                "note": d.get("litNote", ""),
            },
            "listingBand": {
                "topBand": top_band,
                "probs": list_probs,
            },
        },
    }

def main():
    companies = discover_upcoming_ipos()
    log(f"Discovered IPOs: {companies}")
    results = []
    for name in companies:
        try:
            log(f"Processing {name}...")
            results.append(process_ipo(name))
            time.sleep(6)
        except Exception as e:
            log(f"Error on {name}: {e}")

    if not results:
        raise RuntimeError("No IPOs processed; keeping existing data/ipos.json untouched.")

    os.makedirs("data", exist_ok=True)
    with open("data/ipos.json", "w", encoding="utf-8") as f:
        json.dump(
            {"lastUpdatedUtc": datetime.now(timezone.utc).isoformat(), "ipos": results},
            f,
            indent=2,
            ensure_ascii=False,
        )
    log(f"Successfully updated {len(results)} IPOs using Gemini 4 + Decision 2!")

if __name__ == "__main__":
    main()
