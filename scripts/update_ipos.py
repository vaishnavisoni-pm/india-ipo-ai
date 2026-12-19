import os
import re
import json
import time
import requests
from datetime import datetime, timezone

PAID_KEY = os.environ["GEMINI_PAID_KEY"]

GEMINI4_SEARCH_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
EXTRACT_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

PREFERRED_SOURCES = (
    "Prefer authoritative Indian IPO & RHP sources: Groww (especially its Strengths/Pros & Risks/Cons section), "
    "INDmoney, Economic Times, Chittorgarh, Zerodha IPO, InvestorGain, IPO Watch (for GMP & subscription), "
    "Moneycontrol, Livemint, Business Standard, NSE/BSE filings, and SEBI RHP summaries."
)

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
        "pros": {"type": "ARRAY", "items": {"type": "STRING"}},
        "cons": {"type": "ARRAY", "items": {"type": "STRING"}},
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
        "revFY24", "revFY25", "revFY26", "patFY24", "patFY25", "patFY26",
        "pros", "cons"
    ],
}

FALLBACK_D2_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "revQualityLabel": {"type": "STRING", "enum": ["Strong", "Moderate", "Weak"]},
        "revProbStrong": {"type": "NUMBER"},
        "revProbModerate": {"type": "NUMBER"},
        "revProbWeak": {"type": "NUMBER"},
        "govScore1to5": {"type": "NUMBER"},
        "govConfidencePct": {"type": "NUMBER"},
        "litYesProb": {"type": "NUMBER"},
        "listTopBand": {"type": "STRING", "enum": ["Negative", "Flat 0-10%", "Moderate 10-25%", "Strong 25%+"]},
        "listProbNeg": {"type": "NUMBER"},
        "listProbFlat": {"type": "NUMBER"},
        "listProbMod": {"type": "NUMBER"},
        "listProbStrong": {"type": "NUMBER"},
    },
    "required": [
        "revQualityLabel", "revProbStrong", "revProbModerate", "revProbWeak",
        "govScore1to5", "govConfidencePct", "litYesProb", "listTopBand",
        "listProbNeg", "listProbFlat", "listProbMod", "listProbStrong"
    ],
}

def log(msg: str):
    print(msg, flush=True)

def post_gemini(models: list[str], payload: dict, timeout: int = 40) -> dict:
    last_error = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={PAID_KEY}"
        for attempt in range(2):
            try:
                res = requests.post(url, json=payload, timeout=timeout)
                if res.status_code == 200:
                    log(f"  -> OK ({model})")
                    return res.json()
                last_error = f"{model} HTTP {res.status_code}: {res.text[:200]}"
                log(f"  -> Retry notice: {last_error}")
                if res.status_code in (429, 500, 502, 503, 504):
                    time.sleep(3 * (attempt + 1))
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
            "maxOutputTokens": 1500,
        },
    }
    data = post_gemini(GEMINI4_SEARCH_MODELS, payload, timeout=40)
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])

def call_paid_json(prompt: str, schema: dict) -> dict | list:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    data = post_gemini(EXTRACT_MODELS, payload, timeout=40)
    raw = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    return json.loads(raw)

def score_with_decision2_or_fallback(brief: str) -> dict:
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
                "instructions": "Rate leadership, promoter alignment, and corporate governance stability from 1 to 5.",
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
                "instructions": "Estimate the most likely IPO listing-day gain band.",
                "criteria": {
                    "Negative": "Expected to list below issue price (< 0%).",
                    "Flat_0_10": "Muted or flat listing between 0% and 10%.",
                    "Moderate_10_25": "Healthy moderate listing gain between 10% and 25%.",
                    "Strong_25_plus": "Strong blockbuster listing gain of 25% or more."
                },
            },
        },
    }
    headers = {"x-goog-api-key": PAID_KEY, "Content-Type": "application/json"}
    res = requests.post(DECISIONS_URL, headers=headers, json=payload, timeout=30)

    if res.status_code == 200:
        log("  -> OK (gemini-decision-2 Decisions API)")
        ans = res.json()["answers"]
        rev_ans = ans["revenue_quality"]
        rev_probs = {k: round(v * 100) for k, v in rev_ans["probabilities"].items()}
        gov_ans = ans["governance_stability"]
        lit_yes = round(ans["litigation_risk"]["noul"] * 100)
        list_ans = ans["listing_band"]
        band_map = {
            "Negative": "Negative",
            "Flat_0_10": "Flat 0-10%",
            "Moderate_10_25": "Moderate 10-25%",
            "Strong_25_plus": "Strong 25%+",
        }
        return {
            "revQualityLabel": rev_ans["choice"],
            "revProbStrong": rev_probs.get("Strong", 0),
            "revProbModerate": rev_probs.get("Moderate", 0),
            "revProbWeak": rev_probs.get("Weak", 0),
            "govScore1to5": round(gov_ans["score"] + 1.0, 1),
            "govConfidencePct": round(gov_ans["confidence"] * 100),
            "litYesProb": lit_yes,
            "listTopBand": band_map.get(list_ans["choice"], "Flat 0-10%"),
            "listProbNeg": round(list_ans["probabilities"].get("Negative", 0) * 100),
            "listProbFlat": round(list_ans["probabilities"].get("Flat_0_10", 0) * 100),
            "listProbMod": round(list_ans["probabilities"].get("Moderate_10_25", 0) * 100),
            "listProbStrong": round(list_ans["probabilities"].get("Strong_25_plus", 0) * 100),
        }

    log(f"  -> Decisions API returned {res.status_code} ({res.text[:140]}), using Flash-Lite fallback...")
    return call_paid_json(
        "Score this IPO brief objectively. Ensure probability groups sum to 100.\n\nBRIEF:\n" + brief,
        FALLBACK_D2_SCHEMA,
    )

def discover_upcoming_ipos() -> list[str]:
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    log("Step 1: Gemini 4 searching for OPEN & UPCOMING Indian Mainboard IPOs...")
    raw_list = call_gemini4_search(
        f"As of {today}, list up to 6 currently OPEN or UPCOMING Indian Mainboard IPOs "
        "on NSE/BSE (not SME IPOs) that have ALREADY announced an official price band (in Rs) and bidding dates. "
        "Do NOT include unannounced rumored IPOs, headings, or 'Not Available'. "
        f"{PREFERRED_SOURCES} Return only the company names as a plain bulleted list."
    )
    names = call_paid_json(
        "Extract ONLY valid real company names from this list into a JSON array (max 6 items). "
        f"Ignore any 'Not Available', 'None', or placeholder text:\n\n{raw_list}",
        {"type": "ARRAY", "items": {"type": "STRING"}},
    )
    clean_names = [
        n.strip() for n in names
        if n and not any(bad in n.lower() for bad in ("not available", "unknown", "none", "n/a", "tba"))
    ]
    return clean_names[:6]

def process_ipo(company: str) -> dict:
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    brief = call_gemini4_search(
        f"As of {today}, research the Indian Mainboard IPO '{company}'. {PREFERRED_SOURCES}\n"
        "Provide exact verified numbers and Groww/RHP Pros & Cons:\n"
        "1. Status (OPEN or UPCOMING), bidding dates, expected listing date, sector.\n"
        "2. Price band (Rs), upper price, lot size, total issue size (Rs Cr), Fresh Issue (Rs Cr), OFS (Rs Cr).\n"
        "3. Latest indicative GMP (Rs), subscription status, P/E ratio and industry peer P/E.\n"
        "4. Last 3 fiscal years (FY24, FY25, FY26) Revenue (Rs Cr) and PAT / Net Profit (Rs Cr).\n"
        "5. Groww IPO Strengths (Pros) — 3 concise points & Objects of the issue.\n"
        "6. Groww IPO Risks (Cons) — 3 concise points, promoter/leadership updates, pending litigation/tax notices, and market sentiment."
    )

    d = call_paid_json(
        "Extract structured numbers and concise summaries from this IPO brief. "
        "In 'pros', give 2-3 short crisp bullet strings from Groww Strengths (Pros). "
        "In 'cons', give 2-3 short crisp bullet strings from Groww Risks (Cons). "
        "Use 0 if a numeric figure is missing.\n\nBRIEF:\n" + brief,
        EXTRACT_SCHEMA,
    )

    cname = (d.get("name") or "").strip().lower()
    if (
        not cname
        or any(bad in cname for bad in ("not available", "unknown", "none", "n/a", "tba"))
        or (d.get("upperPrice") or 0) <= 0
        or (d.get("issueSizeCr") or 0) <= 0
    ):
        raise ValueError(f"Skipped incomplete/unannounced IPO entry: {d.get('name')}")

    s = score_with_decision2_or_fallback(brief)

    lit_yes = s["litYesProb"]
    lit_label = "Elevated (Yes)" if lit_yes >= 55 else "Moderate (Yes)" if lit_yes >= 35 else "Low (No)"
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
        "pros": (d.get("pros") or [])[:3],
        "cons": (d.get("cons") or [])[:3],
        "brief": {
            "business": d.get("briefBusiness", ""),
            "governance": d.get("briefGovernance", ""),
            "sentiment": d.get("briefSentiment", ""),
        },
        "decision2": {
            "revenueQuality": {
                "label": s["revQualityLabel"],
                "probs": {
                    "Strong": s["revProbStrong"],
                    "Moderate": s["revProbModerate"],
                    "Weak": s["revProbWeak"],
                },
                "note": d.get("revNote", ""),
            },
            "governance": {
                "score": s["govScore1to5"],
                "confidence": s["govConfidencePct"],
                "note": d.get("govNote", ""),
            },
            "litigationRisk": {
                "label": lit_label,
                "yesProb": lit_yes,
                "noProb": max(0, 100 - lit_yes),
                "note": d.get("litNote", ""),
            },
            "listingBand": {
                "topBand": s["listTopBand"],
                "probs": {
                    "Negative": s["listProbNeg"],
                    "Flat 0-10%": s["listProbFlat"],
                    "Moderate 10-25%": s["listProbMod"],
                    "Strong 25%+": s["listProbStrong"],
                },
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
            time.sleep(1.5)
        except Exception as e:
            log(f"Skipped {name}: {e}")

    if not results:
        raise RuntimeError("No valid IPOs processed; keeping existing data/ipos.json untouched.")

    os.makedirs("data", exist_ok=True)
    with open("data/ipos.json", "w", encoding="utf-8") as f:
        json.dump(
            {"lastUpdatedUtc": datetime.now(timezone.utc).isoformat(), "ipos": results},
            f,
            indent=2,
            ensure_ascii=False,
        )
    log(f"Successfully updated {len(results)} valid IPOs with Groww Pros & Cons!")

if __name__ == "__main__":
    main()
