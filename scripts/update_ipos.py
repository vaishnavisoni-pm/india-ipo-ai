import os
import re
import json
import time
import requests
from datetime import datetime, timezone

PAID_KEY = os.environ["GEMINI_PAID_KEY"]
FREE_KEY = os.environ["GEMINI_FREE_KEY"]

STAGE1_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
STAGE2_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

DECISION2_SCHEMA = {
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
        "revQualityLabel": {"type": "STRING", "enum": ["Strong", "Moderate", "Weak"]},
        "revProbStrong": {"type": "NUMBER"},
        "revProbModerate": {"type": "NUMBER"},
        "revProbWeak": {"type": "NUMBER"},
        "revNote": {"type": "STRING"},
        "govScore1to5": {"type": "NUMBER"},
        "govConfidencePct": {"type": "NUMBER"},
        "govNote": {"type": "STRING"},
        "litLabel": {"type": "STRING"},
        "litYesProb": {"type": "NUMBER"},
        "litNoProb": {"type": "NUMBER"},
        "litNote": {"type": "STRING"},
        "listTopBand": {"type": "STRING", "enum": ["Negative", "Flat 0-10%", "Moderate 10-25%", "Strong 25%+"]},
        "listProbNeg": {"type": "NUMBER"},
        "listProbFlat": {"type": "NUMBER"},
        "listProbMod": {"type": "NUMBER"},
        "listProbStrong": {"type": "NUMBER"},
    },
    "required": [
        "name", "status", "priceBand", "upperPrice", "lotSize",
        "issueSizeCr", "freshCr", "ofsCr", "gmpRs", "revFY24", "revFY25", "revFY26",
        "patFY24", "patFY25", "patFY26", "revQualityLabel", "govScore1to5",
        "litYesProb", "listTopBand"
    ],
}

def log(msg: str):
    print(msg, flush=True)

def post_with_retry(models: list[str], api_key: str, payload: dict, timeout: int = 35) -> dict:
    last_error = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(2):
            try:
                res = requests.post(url, json=payload, timeout=timeout)
                if res.status_code == 200:
                    return res.json()
                last_error = f"{model} -> HTTP {res.status_code}: {res.text[:250]}"
                log(f"Retry notice: {last_error}")
                if res.status_code in (429, 500, 502, 503, 504):
                    time.sleep(5 * (attempt + 1))
                else:
                    break
            except requests.exceptions.Timeout:
                last_error = f"{model} -> timed out after {timeout}s"
                log(f"Retry notice: {last_error}")
    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

def call_stage1_search(prompt: str) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            "maxOutputTokens": 1200,
        },
    }
    data = post_with_retry(STAGE1_MODELS, PAID_KEY, payload, timeout=35)
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])

def call_stage2_free_json(prompt: str, schema: dict) -> dict | list:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    data = post_with_retry(STAGE2_MODELS, FREE_KEY, payload, timeout=35)
    raw = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    return json.loads(raw)

def discover_upcoming_ipos() -> list[str]:
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    log("Searching for current OPEN & UPCOMING Indian Mainboard IPOs...")
    raw_list = call_stage1_search(
        f"As of {today}, list up to 6 currently OPEN or UPCOMING Indian Mainboard IPOs "
        "on NSE/BSE (not SME IPOs) that have announced dates or price bands. "
        "Give only the company names as a plain bulleted list."
    )
    time.sleep(2)
    names = call_stage2_free_json(
        f"Extract the clean company names from this list into a JSON array (max 6 items):\n\n{raw_list}",
        {"type": "ARRAY", "items": {"type": "STRING"}},
    )
    time.sleep(6)
    return names[:6]

def process_ipo(company: str) -> dict:
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    brief = call_stage1_search(
        f"As of {today}, research the Indian Mainboard IPO '{company}'. Provide exact numbers:\n"
        "1. Status (OPEN or UPCOMING), bidding dates, expected listing date, sector.\n"
        "2. Price band (Rs), upper price, lot size, total issue size (Rs Cr), Fresh Issue (Rs Cr), OFS (Rs Cr).\n"
        "3. Latest indicative GMP (Rs), P/E ratio and industry peer P/E.\n"
        "4. Last 3 fiscal years (FY24, FY25, FY26) Revenue (Rs Cr) and PAT / Net Profit (Rs Cr).\n"
        "5. Objects of the issue, promoter/leadership updates, pending litigation/tax notices, and market subscription sentiment."
    )

    d = call_stage2_free_json(
        "You are Gemini Decision 2. Based ONLY on this research brief, populate the JSON scorecard. "
        "Ensure probability groups sum to 100. Use 0 if a figure is unavailable.\n\n"
        f"BRIEF:\n{brief}",
        DECISION2_SCHEMA,
    )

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
                "label": d["revQualityLabel"],
                "probs": {
                    "Strong": d.get("revProbStrong", 34),
                    "Moderate": d.get("revProbModerate", 33),
                    "Weak": d.get("revProbWeak", 33),
                },
                "note": d.get("revNote", ""),
            },
            "governance": {
                "score": d["govScore1to5"],
                "confidence": d.get("govConfidencePct", 75),
                "note": d.get("govNote", ""),
            },
            "litigationRisk": {
                "label": d.get("litLabel", "Check RHP"),
                "yesProb": d["litYesProb"],
                "noProb": d.get("litNoProb", max(0, 100 - d["litYesProb"])),
                "note": d.get("litNote", ""),
            },
            "listingBand": {
                "topBand": d["listTopBand"],
                "probs": {
                    "Negative": d.get("listProbNeg", 10),
                    "Flat 0-10%": d.get("listProbFlat", 30),
                    "Moderate 10-25%": d.get("listProbMod", 30),
                    "Strong 25%+": d.get("listProbStrong", 30),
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
            log(f"Done: {name}")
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
    log(f"Successfully updated {len(results)} IPOs!")

if __name__ == "__main__":
    main()
