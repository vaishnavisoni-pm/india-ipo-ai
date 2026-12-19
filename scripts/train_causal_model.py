import os
import json
import time
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from econml.dml import LinearDML

PAID_KEY = os.environ["GEMINI_PAID_KEY"]
SEARCH_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
EXTRACT_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]

BATCH_QUERIES = [
    "2024 Indian Mainboard IPOs: Jyoti CNC Automation, Bharti Hexacom, Go Digit General Insurance, Aadhar Housing Finance",
    "2024 Indian Mainboard IPOs: TBO Tek, Awfis Space Solutions, Ixigo (Le Travenues), Premier Energies",
    "2024 Indian Mainboard IPOs: Bajaj Housing Finance, Waaree Energies, Hyundai Motor India, Swiggy",
    "2024-2025 Indian Mainboard IPOs: NTPC Green Energy, FirstCry (Brainbees), Ola Electric, Ather Energy",
    "2025 Indian Mainboard IPOs: HDB Financial Services, NSDL, JSW Cement, Anthem Biosciences",
    "2025 Indian Mainboard IPOs: Urban Company, Vikram Solar, Belrise Industries, Aditya Infotech",
    "2025 Indian Mainboard IPOs: Bluestone Jewellery, Oswal Pumps, Travel Food Services, Aegis Vopak Terminals",
    "2025 Indian Mainboard IPOs: Meesho, ICICI Prudential AMC, Corona Remedies, Wakefit Innovations",
    "2025 Indian Mainboard IPOs: Nephrocare Health Services, Park Medi World, KSH International, Aequs",
    "2026 Indian Mainboard IPOs: Bharat Coking Coal, Tempsens Instruments, ESDS Software Solution, Crystal Crop Protection, Mahanadi Coalfields",
]

HISTORICAL_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "company_name": {"type": "STRING"},
            "listing_year": {"type": "NUMBER"},
            "issue_size_cr": {"type": "NUMBER"},
            "fresh_issue_pct": {"type": "NUMBER"},
            "rev_cagr_3y": {"type": "NUMBER"},
            "litigation_flag": {"type": "NUMBER"},
            "excess_pe_vs_peers": {"type": "NUMBER"},
            "qib_sub_x": {"type": "NUMBER"},
            "gmp_pct_prelisting": {"type": "NUMBER"},
            "listing_day_gain_pct": {"type": "NUMBER"},
        },
        "required": [
            "company_name", "listing_year", "issue_size_cr", "fresh_issue_pct",
            "rev_cagr_3y", "litigation_flag", "excess_pe_vs_peers",
            "qib_sub_x", "gmp_pct_prelisting", "listing_day_gain_pct"
        ],
    },
}

def log(msg: str):
    print(msg, flush=True)

def post_gemini(models: list[str], payload: dict, timeout: int = 60) -> dict:
    last_err = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={PAID_KEY}"
        for attempt in range(2):
            try:
                res = requests.post(url, json=payload, timeout=timeout)
                if res.status_code == 200:
                    return res.json()
                last_err = f"{model} HTTP {res.status_code}: {res.text[:200]}"
                log(f"  Retry: {last_err}")
                time.sleep(3 * (attempt + 1))
            except requests.exceptions.Timeout:
                last_err = f"{model} timeout"
    raise RuntimeError(f"Failed: {last_err}")

def fetch_batch(topic: str) -> list[dict]:
    log(f"Fetching batch: {topic[:62]}...")
    search_payload = {
        "contents": [{"parts": [{"text": (
            f"Look up these {topic} on Chittorgarh, Groww, INDmoney, Trendlyne, Mint, InvestorGain, and Moneycontrol. "
            "For EVERY company listed, return its details (use best available estimate or 0 if a minor metric isn't published, NEVER skip a company):\n"
            "- Company name, listing year (2024, 2025, or 2026), total issue size (Rs Cr)\n"
            "- Fresh issue % of total IPO (0 to 100)\n"
            "- Pre-IPO 3-year revenue CAGR % (approx %)\n"
            "- Material litigation flag (1 if notable legal/tax issue in RHP, else 0)\n"
            "- P/E minus peer P/E (e.g. +15 or -5; 0 if loss-making/N/A)\n"
            "- QIB subscription multiple (e.g. 42.5)\n"
            "- Indicative pre-listing GMP % and actual NSE/BSE listing day gain %."
        )}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}, "maxOutputTokens": 5000},
    }
    s_data = post_gemini(SEARCH_MODELS, search_payload, timeout=60)
    raw_text = "".join(p.get("text", "") for p in s_data["candidates"][0]["content"]["parts"])

    ext_payload = {
        "contents": [{"parts": [{"text": (
            "Convert ALL companies mentioned in this text into a JSON array. "
            "Include every company; put 0 for any missing numeric field instead of omitting the company:\n\n"
            f"{raw_text}"
        )}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": HISTORICAL_SCHEMA,
            "maxOutputTokens": 5000,
        },
    }
    e_data = post_gemini(EXTRACT_MODELS, ext_payload, timeout=60)
    return json.loads("".join(p.get("text", "") for p in e_data["candidates"][0]["content"]["parts"]))

def main():
    all_rows = []
    for q in BATCH_QUERIES:
        try:
            rows = fetch_batch(q)
            log(f"  -> Collected {len(rows)} IPOs")
            all_rows.extend(rows)
            time.sleep(1.0)
        except Exception as e:
            log(f"  -> Batch warning: {e}")

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError("No historical rows collected.")

    df = df.dropna(subset=["company_name"])
    df["clean_key"] = df["company_name"].astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    df = df.drop_duplicates(subset=["clean_key"]).drop(columns=["clean_key"])

    num_cols = [
        "listing_year", "issue_size_cr", "fresh_issue_pct", "rev_cagr_3y",
        "litigation_flag", "excess_pe_vs_peers", "qib_sub_x",
        "gmp_pct_prelisting", "listing_day_gain_pct"
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["fresh_issue_pct"] = df["fresh_issue_pct"].clip(0, 100)
    df["rev_cagr_3y"] = df["rev_cagr_3y"].clip(-30, 150)
    df["litigation_flag"] = (df["litigation_flag"] >= 0.5).astype(float)
    df["excess_pe_vs_peers"] = df["excess_pe_vs_peers"].clip(-50, 80)
    df["qib_sub_x"] = df["qib_sub_x"].clip(0, 300)
    df["gmp_pct_prelisting"] = df["gmp_pct_prelisting"].clip(-30, 150)
    df["listing_day_gain_pct"] = df["listing_day_gain_pct"].clip(-50, 160)
    df["log_issue_size"] = np.log1p(df["issue_size_cr"].clip(10, 50000))
    df["is_2026"] = (df["listing_year"] >= 2026).astype(float)

    if len(df) < 20:
        raise RuntimeError(f"Only {len(df)} historical rows collected; need at least 20 to fit EconML.")

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/historical_ipos.csv", index=False)
    log(f"Saved {len(df)} unique historical IPOs to data/historical_ipos.csv")

    T = df[["fresh_issue_pct", "rev_cagr_3y", "litigation_flag", "excess_pe_vs_peers"]].values
    W = df[["log_issue_size", "qib_sub_x", "gmp_pct_prelisting", "is_2026"]].values
    Y = df["listing_day_gain_pct"].values

    dml = LinearDML(
        model_y=GradientBoostingRegressor(n_estimators=60, max_depth=2, random_state=42),
        model_t=RandomForestRegressor(n_estimators=60, max_depth=2, random_state=42),
        discrete_treatment=False,
        cv=3,
        random_state=42,
    )
    dml.fit(Y, T, W=W)

    ate = np.asarray(dml.const_marginal_ate(X=None)).flatten()
    if ate.size != T.shape[1]:
        ate = np.asarray(dml.intercept_).flatten()
    log(f"Learned ATE vector: {ate}")

    residual = Y - (T @ ate)
    gmp_reg = Ridge(alpha=5.0).fit(df[["gmp_pct_prelisting"]].values, residual)
    base_intercept = float(gmp_reg.intercept_)
    gmp_weight = float(np.clip(gmp_reg.coef_[0], 0.15, 0.85))
    resid_std = float(np.std(residual - gmp_reg.predict(df[["gmp_pct_prelisting"]].values)))

    weights = {
        "trainedAtUtc": datetime.now(timezone.utc).isoformat(),
        "sampleSize": int(len(df)),
        "model": "EconML LinearDML (GradientBoosting + RandomForest)",
        "intercept": round(base_intercept, 4),
        "coefFreshPct": round(float(ate[0]), 4),
        "coefRevCagr": round(float(ate[1]), 4),
        "coefLitigation": round(float(ate[2]), 4),
        "coefExcessPe": round(float(ate[3]), 4),
        "coefGmpSignal": round(gmp_weight, 4),
        "residualStd": round(max(resid_std, 4.0), 2),
    }

    with open("data/causal_weights.json", "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)

    log(f"EconML Training Complete! Learned Weights: {json.dumps(weights)}")

if __name__ == "__main__":
    main()
