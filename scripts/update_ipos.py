import os
import re
import csv
import json
import time
import requests
from datetime import datetime, timezone, timedelta

PAID_KEY = os.environ["GEMINI_PAID_KEY"]

GEMINI4_SEARCH_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
EXTRACT_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

LOG_CSV_PATH = "data/ipo_predictions_log.csv"
IPOS_JSON_PATH = "data/ipos.json"
WEIGHTS_JSON_PATH = "data/causal_weights.json"
LEARNINGS_JSON_PATH = "data/gemini4_learnings.json"

MIN_LEARNED_IPOS = 30  # Change to 10 if you want Prediction #2 to unlock sooner

LOG_COLUMNS = [
    "company_key",
    "company_name",
    "status",
    "bidding_dates",
    "issue_price_upper_rs",
    "ai_gmp_predicted_pct",
    "ai_causal_ml_predicted_pct",
    "ai_decision2_band",
    "ai_learned_predicted_pct",
    "real_listing_date",
    "real_listing_open_rs",
    "real_listing_open_gain_pct",
    "real_listing_close_rs",
    "real_listing_close_gain_pct",
    "causal_ml_error_pct",
    "gmp_error_pct",
    "learned_error_pct",
    "first_seen_utc",
    "last_updated_utc",
]

PREFERRED_SOURCES = (
    "Prefer authoritative Indian IPO & RHP sources: Groww, Zerodha IPO, INDmoney, "
    "Chittorgarh, Economic Times, InvestorGain, IPO Watch (for GMP & subscription), "
    "Moneycontrol, Livemint, Business Standard, NSE/BSE filings, and SEBI RHP summaries."
)

EXTRACT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "name": {"type": "STRING"},
        "status": {"type": "STRING", "enum": ["OPEN", "UPCOMING"]},
        "openDate": {"type": "STRING"},
        "closeDate": {"type": "STRING"},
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
        "name", "status", "openDate", "closeDate", "priceBand", "upperPrice", "lotSize",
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

LISTING_CHECK_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "is_listed": {"type": "BOOLEAN"},
        "listing_date": {"type": "STRING"},
        "listing_open_price_rs": {"type": "NUMBER"},
        "listing_close_price_rs": {"type": "NUMBER"},
    },
    "required": ["is_listed", "listing_date", "listing_open_price_rs", "listing_close_price_rs"],
}

LEARNED_PRED_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "learnedGainPct": {"type": "NUMBER"},
        "rationale": {"type": "STRING"},
    },
    "required": ["learnedGainPct", "rationale"],
}

def log(msg: str):
    print(msg, flush=True)

def get_ist_now() -> datetime:
    return datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)

def make_company_key(name: str) -> str:
    cleaned = re.sub(r"\b(limited|ltd|private|pvt)\b", "", name.lower())
    return re.sub(r"[^a-z0-9]+", "", cleaned)

def load_causal_weights() -> dict:
    default = {
        "intercept": -6.3,
        "coefFreshPct": 0.21,
        "coefRevCagr": 0.18,
        "coefLitigation": -6.8,
        "coefExcessPe": -0.17,
        "coefGmpSignal": 0.55,
    }
    if os.path.exists(WEIGHTS_JSON_PATH):
        try:
            with open(WEIGHTS_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default

def compute_causal_gain_pct(ipo: dict, w: dict) -> float:
    issue_size = max(float(ipo.get("issueSizeCr") or 1), 1.0)
    fresh_pct = (float(ipo.get("freshCr") or 0) / issue_size) * 100.0
    rev = ipo.get("financials", {}).get("revenue", [1, 1, 1])
    rev0 = max(float(rev[0] or 1), 1.0)
    rev2 = max(float(rev[2] or 1), 1.0)
    rev_cagr = min(((rev2 / rev0) ** 0.5 - 1.0) * 100.0, 100.0)
    lit_prob = float(ipo.get("decision2", {}).get("litigationRisk", {}).get("yesProb", 0)) / 100.0
    excess_pe = float(ipo.get("peRatio") or 35) - float(ipo.get("peerPe") or 30)
    upper = max(float(ipo.get("upperPrice") or 1), 1.0)
    gmp_pct = (float(ipo.get("gmpRs") or 0) / upper) * 100.0

    pred = (
        float(w.get("intercept", 0))
        + float(w.get("coefFreshPct", 0)) * fresh_pct
        + float(w.get("coefRevCagr", 0)) * rev_cagr
        + float(w.get("coefLitigation", 0)) * lit_prob
        + float(w.get("coefExcessPe", 0)) * excess_pe
        + float(w.get("coefGmpSignal", 0.55)) * gmp_pct
    )
    return round(pred, 2)

def post_gemini(models: list[str], payload: dict, timeout: int = 45) -> dict:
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
            "maxOutputTokens": 1800,
        },
    }
    data = post_gemini(GEMINI4_SEARCH_MODELS, payload, timeout=45)
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])

def call_gemini4_reasoning(prompt: str, thinking_level: str = "medium", max_tokens: int = 1600) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": thinking_level},
            "maxOutputTokens": max_tokens,
        },
    }
    data = post_gemini(GEMINI4_SEARCH_MODELS, payload, timeout=60)
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])

def call_paid_json(prompt: str, schema: dict) -> dict | list:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    data = post_gemini(EXTRACT_MODELS, payload, timeout=45)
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

def load_prediction_log() -> dict[str, dict]:
    rows_by_key = {}
    if os.path.exists(LOG_CSV_PATH):
        with open(LOG_CSV_PATH, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = row.get("company_key") or make_company_key(row.get("company_name", ""))
                if key:
                    rows_by_key[key] = row
    elif os.path.exists(IPOS_JSON_PATH):
        try:
            with open(IPOS_JSON_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f).get("ipos", [])
            weights = load_causal_weights()
            now_iso = datetime.now(timezone.utc).isoformat()
            for ipo in existing:
                key = make_company_key(ipo.get("name", ""))
                upper = float(ipo.get("upperPrice") or 0)
                if not key or upper <= 0:
                    continue
                gmp_pct = round((float(ipo.get("gmpRs") or 0) / upper) * 100.0, 2)
                causal_pct = compute_causal_gain_pct(ipo, weights)
                rows_by_key[key] = {
                    "company_key": key,
                    "company_name": ipo["name"],
                    "status": ipo.get("status", "UPCOMING"),
                    "bidding_dates": ipo.get("dates", ""),
                    "issue_price_upper_rs": upper,
                    "ai_gmp_predicted_pct": gmp_pct,
                    "ai_causal_ml_predicted_pct": causal_pct,
                    "ai_decision2_band": ipo.get("decision2", {}).get("listingBand", {}).get("topBand", ""),
                    "ai_learned_predicted_pct": "",
                    "real_listing_date": "",
                    "real_listing_open_rs": "",
                    "real_listing_open_gain_pct": "",
                    "real_listing_close_rs": "",
                    "real_listing_close_gain_pct": "",
                    "causal_ml_error_pct": "",
                    "gmp_error_pct": "",
                    "learned_error_pct": "",
                    "first_seen_utc": now_iso,
                    "last_updated_utc": now_iso,
                }
        except Exception as e:
            log(f"Seed log warning: {e}")
    return rows_by_key

def reconcile_listed_ipos(rows_by_key: dict[str, dict]):
    today = get_ist_now().strftime("%B %d, %Y")
    now_iso = datetime.now(timezone.utc).isoformat()

    for key, row in rows_by_key.items():
        if row.get("real_listing_open_gain_pct"):
            continue

        cname = row["company_name"]
        upper = float(row.get("issue_price_upper_rs") or 0)
        if upper <= 0:
            continue

        log(f"Checking listing outcome for tracked IPO: {cname}...")
        try:
            search_text = call_gemini4_search(
                f"As of {today}, has the Indian Mainboard IPO '{cname}' (issue price Rs {upper}) "
                "already debuted/listed on NSE or BSE? Check NSE/BSE, Chittorgarh, Moneycontrol, Groww, Economic Times. "
                "If YES, give exact listing date, NSE/BSE listing OPEN price (Rs), and listing day CLOSE price (Rs). "
                "If it has NOT listed yet, clearly state it has not listed yet."
            )
            chk = call_paid_json(
                f"Determine if '{cname}' has listed on NSE/BSE based strictly on this text. "
                f"If not listed yet, set is_listed=false and 0 for prices:\n\n{search_text}",
                LISTING_CHECK_SCHEMA,
            )

            open_px = float(chk.get("listing_open_price_rs") or 0)
            close_px = float(chk.get("listing_close_price_rs") or 0)
            if chk.get("is_listed") and open_px > 0:
                open_gain = round(((open_px - upper) / upper) * 100.0, 2)
                close_gain = round(((close_px - upper) / upper) * 100.0, 2) if close_px > 0 else open_gain
                ai_causal = float(row.get("ai_causal_ml_predicted_pct") or 0)
                ai_gmp = float(row.get("ai_gmp_predicted_pct") or 0)
                ai_learned_raw = row.get("ai_learned_predicted_pct", "")

                row["status"] = "LISTED"
                row["real_listing_date"] = chk.get("listing_date", today)
                row["real_listing_open_rs"] = open_px
                row["real_listing_open_gain_pct"] = open_gain
                row["real_listing_close_rs"] = close_px if close_px > 0 else open_px
                row["real_listing_close_gain_pct"] = close_gain
                row["causal_ml_error_pct"] = round(open_gain - ai_causal, 2)
                row["gmp_error_pct"] = round(open_gain - ai_gmp, 2)
                if ai_learned_raw not in ("", None):
                    row["learned_error_pct"] = round(open_gain - float(ai_learned_raw), 2)
                row["last_updated_utc"] = now_iso
                log(f"  -> LISTED! {cname}: Open ₹{open_px} ({open_gain:+.2f}% vs Causal {ai_causal:+.2f}%)")
            else:
                log(f"  -> Not listed yet: {cname}")
            time.sleep(1.0)
        except Exception as e:
            log(f"  -> Listing check warning for {cname}: {e}")

def train_gemini4_learnings(listed_rows: list[dict]) -> str:
    summary_lines = [
        f"{r['company_name']} | Issue ₹{r['issue_price_upper_rs']} | GMP_Pred: {r['ai_gmp_predicted_pct']}% | "
        f"Causal_Pred: {r['ai_causal_ml_predicted_pct']}% | D2_Band: {r['ai_decision2_band']} | "
        f"Real_Open: {r['real_listing_open_gain_pct']}% | Real_Close: {r['real_listing_close_gain_pct']}% | "
        f"Causal_Err: {r['causal_ml_error_pct']}%"
        for r in listed_rows[-60:]
    ]
    table_text = "\n".join(summary_lines)
    log(f"Running Gemini 4 Empirical Learning on {len(listed_rows)} listed IPOs...")
    playbook = call_gemini4_reasoning(
        f"You are analyzing {len(listed_rows)} real Indian Mainboard IPO outcomes from our tracker:\n\n"
        f"{table_text}\n\n"
        "Identify 5 concrete, quantitative calibration rules for predicting future IPO listing open gain % "
        "(e.g., when GMP over-predicts or under-predicts, how Decision 2 bands map to actual open gains, "
        "and how much to adjust Causal ML predictions). Be concise and specific with numbers.",
        thinking_level="medium",
        max_tokens=1500,
    )
    os.makedirs("data", exist_ok=True)
    with open(LEARNINGS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "updatedAtUtc": datetime.now(timezone.utc).isoformat(),
                "listedCount": len(listed_rows),
                "playbook": playbook,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return playbook

def predict_with_gemini4_learning(ipo: dict, pred1_causal: float, pred1_gmp: float, playbook: str) -> tuple[float, str]:
    prompt = (
        f"Company: {ipo['name']} ({ipo['sector']})\n"
        f"Issue Size: ₹{ipo['issueSizeCr']} Cr (Fresh ₹{ipo['freshCr']} Cr / OFS ₹{ipo['ofsCr']} Cr)\n"
        f"P/E: {ipo['peRatio']}x vs Peer P/E: {ipo['peerPe']}x\n"
        f"3-Yr Revenue (₹ Cr): {ipo['financials']['revenue']} | PAT: {ipo['financials']['pat']}\n"
        f"Pros: {ipo['pros']} | Cons: {ipo['cons']}\n"
        f"Prediction #1 (Current Approach) -> GMP Est: {pred1_gmp:+.2f}%, Causal ML Est: {pred1_causal:+.2f}%, "
        f"Decision 2 Band: {ipo['decision2']['listingBand']['topBand']}, "
        f"Litigation Risk: {ipo['decision2']['litigationRisk']['yesProb']}%\n\n"
        f"EMPIRICAL PLAYBOOK LEARNED FROM {MIN_LEARNED_IPOS}+ REAL INDIAN IPOs:\n{playbook}\n\n"
        "Give Prediction #2: your calibrated listing open gain % forecast and a 1-sentence rationale referencing the learned rules."
    )
    raw = call_gemini4_reasoning(prompt, thinking_level="low", max_tokens=600)
    out = call_paid_json(
        f"Extract the numeric 'learnedGainPct' and 1-sentence 'rationale' from this forecast:\n\n{raw}",
        LEARNED_PRED_SCHEMA,
    )
    return round(float(out["learnedGainPct"]), 2), out["rationale"]

def discover_upcoming_ipos() -> list[str]:
    today_ist = get_ist_now().strftime("%B %d, %Y")
    log(f"Step 1: Gemini 4 searching for OPEN & UPCOMING Indian Mainboard IPOs as of {today_ist} IST...")
    raw_list = call_gemini4_search(
        f"Today is {today_ist} (IST). List up to 8 Indian Mainboard IPOs on NSE/BSE (NOT SME IPOs) whose "
        "bidding window is EITHER currently OPEN today OR UPCOMING in the next few days with an already-announced price band (in Rs). "
        "Do NOT include SME IPOs, unannounced rumored IPOs, or IPOs that already closed before today. "
        f"{PREFERRED_SOURCES} Return only the company names as a plain bulleted list."
    )
    names = call_paid_json(
        "Extract ONLY valid real company names from this list into a JSON array (max 8 items). "
        f"Ignore any 'Not Available', 'None', or placeholder text:\n\n{raw_list}",
        {"type": "ARRAY", "items": {"type": "STRING"}},
    )
    clean_names = [
        n.strip() for n in names
        if n and not any(bad in n.lower() for bad in ("not available", "unknown", "none", "n/a", "tba"))
    ]
    return clean_names[:8]

def process_ipo(company: str, weights: dict, playbook: str | None) -> dict:
    today_ist = get_ist_now()
    today_str = today_ist.strftime("%B %d, %Y")
    today_date = today_ist.date()

    brief = call_gemini4_search(
        f"Today is {today_str} (IST). Research the Indian Mainboard IPO '{company}'. {PREFERRED_SOURCES}\n"
        "IMPORTANT: On Groww, Risks are behind a second tab, so ALSO check Zerodha IPO, INDmoney, and RHP reviews specifically for Risks.\n"
        "Provide exact verified numbers and Pros & Cons:\n"
        "1. Exact IPO opening date (YYYY-MM-DD), exact IPO closing date (YYYY-MM-DD), expected listing date, sector.\n"
        "2. Price band (Rs), upper price, lot size, total issue size (Rs Cr), Fresh Issue (Rs Cr), OFS (Rs Cr).\n"
        "3. Latest indicative GMP (Rs), subscription status, P/E ratio and industry peer P/E.\n"
        "4. Last 3 fiscal years (FY24, FY25, FY26) Revenue (Rs Cr) and PAT / Net Profit (Rs Cr).\n"
        "5. Strengths / Pros (3 specific points from Groww/Zerodha/INDmoney) & Objects of the issue.\n"
        "6. Risks / Cons (MUST include 3 specific business/RHP risks from Zerodha/INDmoney/Groww/Chittorgarh such as client concentration, tariffs, litigation, tax notices, valuation, or debt) and market sentiment."
    )

    d = call_paid_json(
        f"Today's date is {today_date.isoformat()}. Extract structured numbers and dates from this IPO brief. "
        "Put exact ISO dates in 'openDate' (YYYY-MM-DD) and 'closeDate' (YYYY-MM-DD). "
        "In 'pros', give 3 short crisp bullet strings from Strengths (Pros). "
        "In 'cons', NEVER leave empty—always give 3 specific risk bullet strings. "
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

    # Deterministic IST date classification so OPEN IPOs never get mislabeled UPCOMING
    computed_status = d.get("status", "UPCOMING")
    try:
        od = datetime.strptime(d.get("openDate", ""), "%Y-%m-%d").date()
        cd = datetime.strptime(d.get("closeDate", ""), "%Y-%m-%d").date()
        if od <= today_date <= cd:
            computed_status = "OPEN"
        elif today_date < od:
            computed_status = "UPCOMING"
        else:
            raise ValueError(f"Bidding already closed on {cd} (today IST is {today_date})")
    except ValueError as ve:
        if "Bidding already closed" in str(ve):
            raise

    s = score_with_decision2_or_fallback(brief)

    lit_yes = s["litYesProb"]
    lit_label = "Elevated (Yes)" if lit_yes >= 55 else "Moderate (Yes)" if lit_yes >= 35 else "Low (No)"
    slug = re.sub(r"[^a-z0-9]+", "-", d["name"].lower()).strip("-")

    ipo_obj = {
        "id": slug,
        "name": d["name"],
        "status": computed_status,
        "dates": d.get("dates", f"{d.get('openDate', '')} to {d.get('closeDate', '')}"),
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
        "learnedPredictionPct": None,
        "learnedRationale": "",
    }

    if playbook:
        pred1_causal = compute_causal_gain_pct(ipo_obj, weights)
        pred1_gmp = round((float(ipo_obj["gmpRs"]) / max(float(ipo_obj["upperPrice"]), 1.0)) * 100.0, 2)
        lpct, lnote = predict_with_gemini4_learning(ipo_obj, pred1_causal, pred1_gmp, playbook)
        ipo_obj["learnedPredictionPct"] = lpct
        ipo_obj["learnedRationale"] = lnote

    return ipo_obj

def upsert_predictions(rows_by_key: dict[str, dict], ipos: list[dict], weights: dict):
    now_iso = datetime.now(timezone.utc).isoformat()
    for ipo in ipos:
        key = make_company_key(ipo["name"])
        upper = float(ipo["upperPrice"])
        gmp_pct = round((float(ipo["gmpRs"]) / max(upper, 1.0)) * 100.0, 2)
        causal_pct = compute_causal_gain_pct(ipo, weights)
        learned_pct = ipo.get("learnedPredictionPct")
        band = ipo["decision2"]["listingBand"]["topBand"]

        existing = rows_by_key.get(key)
        if existing and existing.get("real_listing_open_gain_pct"):
            continue

        rows_by_key[key] = {
            "company_key": key,
            "company_name": ipo["name"],
            "status": ipo["status"],
            "bidding_dates": ipo.get("dates", ""),
            "issue_price_upper_rs": upper,
            "ai_gmp_predicted_pct": gmp_pct,
            "ai_causal_ml_predicted_pct": causal_pct,
            "ai_decision2_band": band,
            "ai_learned_predicted_pct": "" if learned_pct is None else learned_pct,
            "real_listing_date": existing.get("real_listing_date", "") if existing else "",
            "real_listing_open_rs": existing.get("real_listing_open_rs", "") if existing else "",
            "real_listing_open_gain_pct": "",
            "real_listing_close_rs": existing.get("real_listing_close_rs", "") if existing else "",
            "real_listing_close_gain_pct": "",
            "causal_ml_error_pct": "",
            "gmp_error_pct": "",
            "learned_error_pct": "",
            "first_seen_utc": existing.get("first_seen_utc", now_iso) if existing else now_iso,
            "last_updated_utc": now_iso,
        }

def save_prediction_log(rows_by_key: dict[str, dict]):
    os.makedirs("data", exist_ok=True)
    ordered = sorted(rows_by_key.values(), key=lambda r: r.get("first_seen_utc", ""), reverse=True)
    with open(LOG_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        for row in ordered:
            writer.writerow({col: row.get(col, "") for col in LOG_COLUMNS})
    log(f"Saved {len(ordered)} tracked IPO rows to {LOG_CSV_PATH}")

def main():
    weights = load_causal_weights()
    log_rows = load_prediction_log()

    reconcile_listed_ipos(log_rows)

    listed_rows = [
        r for r in log_rows.values()
        if r.get("status") == "LISTED" and r.get("real_listing_open_gain_pct") not in ("", None)
    ]
    listed_count = len(listed_rows)
    log(f"Listed IPOs in accuracy database: {listed_count} / {MIN_LEARNED_IPOS}")

    playbook = None
    if listed_count >= MIN_LEARNED_IPOS:
        playbook = train_gemini4_learnings(listed_rows)

    companies = discover_upcoming_ipos()
    log(f"Discovered IPOs: {companies}")
    results = []
    for name in companies:
        try:
            log(f"Processing {name}...")
            results.append(process_ipo(name, weights, playbook))
            time.sleep(1.5)
        except Exception as e:
            log(f"Skipped {name}: {e}")

    if not results:
        raise RuntimeError("No valid IPOs processed; keeping existing data/ipos.json untouched.")

    os.makedirs("data", exist_ok=True)
    with open(IPOS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "lastUpdatedUtc": datetime.now(timezone.utc).isoformat(),
                "listedCount": listed_count,
                "learningThreshold": MIN_LEARNED_IPOS,
                "ipos": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    upsert_predictions(log_rows, results, weights)
    save_prediction_log(log_rows)
    log(f"Done! Updated {len(results)} IPOs | Tracked History: {listed_count}/{MIN_LEARNED_IPOS} listed.")

if __name__ == "__main__":
    main()
