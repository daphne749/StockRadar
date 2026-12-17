import os
import re
import json
import time
import hashlib
import datetime
import email.utils
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from prompts_low_price import LOW_PRICE_SYSTEM_PROMPT, LOW_PRICE_USER_PROMPT_TEMPLATE
from decision_center import (
    compute_technical_and_trend,
    compute_fundamentals,
    compute_valuation,
    compute_risk,
    run_decision_engine,
    SECTOR_ETF_MAP,
    DEFAULT_PEERS,
)

BLACKLIST_FILE = "data/excluded_tickers.json"
CACHE_FILE = "data/low_price_cache.json"

# 美國主要交易所代碼（NYSE / NASDAQ / AMEX，排除 OTC 場外市場）
ALLOWED_US_EXCHANGES = {"NYQ", "NMS", "NGM", "NCM", "ASE", "PCX", "BTS", "NYSE", "NASDAQ", "AMEX"}

# 內建跨產業多元美股中低價備援候選池（當 yfinance.screen 不支援或限流時啟用）
FALLBACK_CANDIDATE_POOL = [
    # 科技 / AI / 雲端 / 軟體
    "PATH", "DOCN", "GTLB", "CFLT", "ESTC", "FSLY", "BOX", "DBX", "ZUO", "S", "HCP", "NTNX", "ASAN", "SMAR",
    # 半導體 / 硬體 / 光通訊
    "INTC", "STM", "GFS", "UMC", "ASX", "ACLS", "FORM", "AMKR", "WOLF", "RMBS", "AEHR", "AOSL", "LUMN", "HPE",
    # 電力 / 能源 / 再生能源
    "AES", "OXY", "DVN", "APA", "HAL", "BKR", "KMI", "ET", "PAA", "FSLR", "RUN", "BE", "FLNC", "AR",
    # 工業 / 航太 / 國防 / 自動化
    "KTOS", "RKLB", "ACHR", "JOBY", "SYM", "FAST", "CLF", "AA", "FCX", "MP", "STLA", "F", "GM", "WAB",
    # 金融 / 金融科技
    "SOFI", "NU", "AFRM", "PYPL", "HOOD", "KEY", "RF", "HBAN", "FITB", "ALLY", "SYF", "SCHW", "BAC",
    # 消費 / 零售 / 餐飲 / 旅遊
    "CELH", "ONON", "CAVA", "BROS", "SHAK", "AAL", "DAL", "CCL", "NCLH", "RIVN", "LCID", "UA", "GPS", "M",
    # 航運 / 物流 / 原物料 / 成熟醫材
    "ZIM", "SBLK", "STNG", "VALE", "RIO", "BHP", "NEM", "GOLD", "BSX", "BAX", "HOLX", "NVST", "ALGN",
]

# 硬性排除常數
CN_HK_COUNTRIES = {"china", "hong kong", "macau", "macao", "cn", "hk", "mo", "people's republic of china", "prc"}
TAX_HAVEN_COUNTRIES = {"cayman islands", "british virgin islands", "bvi", "bermuda"}
CN_HK_CITIES = {"beijing", "shanghai", "shenzhen", "guangzhou", "hangzhou", "hong kong", "macau", "suzhou", "nanjing", "chengdu", "xiamen"}
CN_SUMMARY_PATTERN = re.compile(
    r"(headquartered in|based in|located in|operates primarily in|principal executive offices in)[^.]{0,80}"
    r"(china|people's republic of china|\bprc\b|hong kong|beijing|shanghai|shenzhen|guangzhou|hangzhou)",
    re.IGNORECASE,
)
ADR_NAME_PATTERN = re.compile(r"\b(adr|ads|sponsored|depositary|american depositary)\b", re.IGNORECASE)
SPAC_PATTERN = re.compile(r"(blank check|special purpose acquisition|acquisition corp|spac\b)", re.IGNORECASE)
BIOTECH_INDUSTRY_STRICT = {"biotechnology"}
BIOTECH_INDUSTRY_RD = {
    "diagnostics & research",
    "drug manufacturers—specialty & generic",
    "drug manufacturers - specialty & generic",
    "drug manufacturers—general",
}
BIOTECH_KEYWORDS = [
    "clinical-stage", "clinical stage", "phase 1", "phase 2", "phase 3",
    "phase i", "phase ii", "phase iii", "biopharma", "biopharmaceutical",
    "biologics", "gene therapy", "cell therapy", "antibody", "oncology",
    "therapeutics", "fda nda", "fda bla", "investigational drug",
]

# 全產業題材關鍵字字典（排除生技新藥標籤）
THEME_KEYWORDS = {
    "AI/雲端": ["ai", "artificial intelligence", "cloud", "saas", "data center", "llm", "cybersecurity", "software"],
    "半導體": ["semiconductor", "chip", "wafer", "foundry", "gpu", "memory", "packaging", "silicon", "photonics"],
    "電力/能源": ["power", "energy", "grid", "nuclear", "solar", "oil", "gas", "pipeline", "utility", "battery", "electrification"],
    "工業/自動化": ["industrial", "automation", "robotics", "manufacturing", "machinery", "infrastructure", "construction"],
    "金融/金融科技": ["bank", "fintech", "payment", "credit", "lending", "insurance", "brokerage", "financial"],
    "消費/零售": ["retail", "consumer", "beverage", "restaurant", "apparel", "e-commerce", "travel", "hotel", "airline"],
    "國防/航太": ["defense", "aerospace", "satellite", "space", "drone", "military", "aviation"],
    "航運/物流": ["shipping", "freight", "logistics", "tanker", "container", "supply chain", "maritime"],
    "原物料": ["mining", "copper", "gold", "steel", "aluminum", "lithium", "materials", "chemical", "rare earth"],
    "醫療器材/醫療服務": ["medical device", "surgical", "diagnostic equipment", "hospital", "healthcare plan", "dental", "medtech"],
}


def _safe_float(val):
    try:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return None


def _retry_call(fn, retries=3, base_delay=0.8):
    last_err = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            sleep_sec = base_delay * (2 ** attempt)
            if "429" in err_str or "too many requests" in err_str or "rate" in err_str:
                sleep_sec *= 2.0
            time.sleep(sleep_sec)
    raise last_err


# =========================================================
# 第一階段：動態偵測 yfinance.screen 初篩候選池（30–80 檔）
# =========================================================
def fetch_stage1_candidates(max_candidates=75):
    """
    優先使用 yfinance EquityQuery + yf.screen（動態偵測版本支援度），
    若不支援或遭限流則降級使用內建跨產業候選池，確保服務不中斷。
    """
    source_label = ""
    candidates = []

    if hasattr(yf, "EquityQuery") and hasattr(yf, "screen"):
        try:
            q = yf.EquityQuery("and", [
                yf.EquityQuery("eq", ["region", "us"]),
                yf.EquityQuery("btwn", ["intradayprice", 1.0, 40.0]),
                yf.EquityQuery("gte", ["intradaymarketcap", 250_000_000]),
                yf.EquityQuery("gte", ["avgdailyvol3m", 300_000]),
            ])
            res = _retry_call(lambda: yf.screen(q, size=max_candidates, sortField="avgdailyvol3m", sortAsc=False), retries=2)
            quotes = res.get("quotes", []) if isinstance(res, dict) else []
            for item in quotes:
                sym = str(item.get("symbol", "")).strip().upper()
                qtype = str(item.get("quoteType", "")).upper()
                exch = str(item.get("exchange", "")).upper()
                if not sym or "^" in sym or "." in sym or "-" in sym:
                    continue
                if qtype and qtype != "EQUITY":
                    continue
                if exch and exch not in ALLOWED_US_EXCHANGES:
                    continue
                candidates.append(sym)
            if len(candidates) >= 15:
                source_label = f"yfinance EquityQuery Screener（即時初篩 {len(candidates)} 檔）"
                return list(dict.fromkeys(candidates))[:max_candidates], source_label
        except Exception as e:
            source_label = f"備援跨產業候選池（yfinance Screener 回應受限：{str(e)[:60]}）"

    if not source_label:
        source_label = f"備援跨產業候選池（yfinance {getattr(yf, '__version__', '未知')} 介面不支援 Screener）"

    merged = list(dict.fromkeys(candidates + FALLBACK_CANDIDATE_POOL))[:max_candidates]
    return merged, source_label


# =========================================================
# 第二階段：硬排除規則、日線指標與基本面補齊（快取原始 DataFrame）
# =========================================================
def evaluate_hard_exclusions(ticker, info, blacklist_set, strict_tax_haven=True, exclude_rd_pharma=True, exclude_all_healthcare=False, usa_only=False):
    """
    回傳 (is_excluded: bool, category: str, reason: str)
    category 可為: 'blacklist' | 'china' | 'biotech' | 'type_exchange' | 'ok'
    """
    if ticker in blacklist_set:
        return True, "blacklist", "位於手動黑名單 (data/excluded_tickers.json)"

    qtype = str(info.get("quoteType", "")).upper()
    exchange = str(info.get("exchange", "")).upper()
    name = str(info.get("shortName") or info.get("longName") or "")
    summary = str(info.get("longBusinessSummary") or "")
    summary_head = summary[:500]
    country = str(info.get("country") or "").strip()
    country_l = country.lower()
    city_l = str(info.get("city") or "").strip().lower()
    state_l = str(info.get("state") or "").strip().lower()
    phone = str(info.get("phone") or "").strip()
    sector = str(info.get("sector") or "").strip()
    industry = str(info.get("industry") or "").strip()
    industry_l = industry.lower()

    # 1. 標的類型與交易所過濾（僅保留美國主要交易所普通股，排除 ETF/SPAC/OTC/權證）
    if qtype and qtype != "EQUITY":
        return True, "type_exchange", f"非普通股（quoteType={qtype}）"
    if exchange and exchange not in ALLOWED_US_EXCHANGES:
        return True, "type_exchange", f"非美國主要交易所（exchange={exchange}）"
    if SPAC_PATTERN.search(name) or SPAC_PATTERN.search(summary_head):
        return True, "type_exchange", "空殼公司 / SPAC"

    # 2. 排除中概股（多層防漏）
    if country_l in CN_HK_COUNTRIES:
        return True, "china", f"國家／總部屬中港澳（{country}）"
    if phone.startswith("+86") or phone.startswith("+852") or phone.startswith("86 ") or phone.startswith("852 "):
        return True, "china", f"電話國碼指向中港（{phone[:8]}）"
    if city_l in CN_HK_CITIES or state_l in CN_HK_CITIES:
        return True, "china", f"公司地址指向中港城市（{city_l or state_l}）"
    if CN_SUMMARY_PATTERN.search(summary_head):
        return True, "china", "公司簡介顯示主要總部／營運位於中國或香港"
    if strict_tax_haven:
        if country_l in TAX_HAVEN_COUNTRIES or any(th in summary_head.lower() for th in ["cayman islands", "british virgin islands"]):
            return True, "china", f"嚴格模式排除開曼／BVI／百慕達註冊公司（{country or '簡介標註'}）"

    # ADR / ADS 過濾與僅限美國本土切換
    if ADR_NAME_PATTERN.search(name):
        return True, "china", f"排除 ADR / 外國存託憑證（{name}）"
    if usa_only and country_l not in ("united states", "usa", "us"):
        return True, "type_exchange", f"僅限美國本土企業（目前 country={country or 'N/A'}）"

    # 3. 排除生技股（產業 + 簡介雙重防漏）
    if exclude_all_healthcare and sector.lower() == "healthcare":
        return True, "biotech", "已開啟「排除整個 Healthcare 板塊」"
    if industry_l in BIOTECH_INDUSTRY_STRICT:
        return True, "biotech", f"強制排除產業：{industry}"
    if exclude_rd_pharma and industry_l in BIOTECH_INDUSTRY_RD:
        return True, "biotech", f"排除研發型製藥／檢測產業：{industry}"

    combined_text = f"{name} {summary}".lower()
    for kw in BIOTECH_KEYWORDS:
        if kw in combined_text:
            return True, "biotech", f"名稱／簡介含新藥研發關鍵字（{kw}）"

    return False, "ok", ""


def _compute_single_ticker_raw(ticker):
    """抓取單檔 info 與 6 個月日線並計算技術與基本面原始數據"""
    stock = yf.Ticker(ticker)
    info = _retry_call(lambda: stock.info or {}, retries=2, base_delay=0.6)
    hist = _retry_call(lambda: stock.history(period="6mo"), retries=2, base_delay=0.6)
    if hist is None or hist.empty:
        return None
    hist = hist.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(hist) < 25:
        return None

    close = hist["Close"]
    high = hist["High"]
    low = hist["Low"]
    price = _safe_float(close.iloc[-1])
    if price is None or price <= 0:
        return None

    ma20 = _safe_float(close.rolling(20).mean().iloc[-1])
    ma20_bias_pct = ((price - ma20) / ma20 * 100.0) if (ma20 and ma20 > 0) else None

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr14 = _safe_float(tr.rolling(14).mean().iloc[-1])
    atr_pct = (atr14 / price * 100.0) if (atr14 is not None and price > 0) else None

    hv60 = None
    if len(close) >= 61:
        rets = close.pct_change().dropna().tail(60)
        if len(rets) >= 40:
            hv60 = _safe_float(rets.std() * np.sqrt(252) * 100.0)

    # 20MA 位階標籤
    if ma20_bias_pct is None:
        pos_label = "資料不足"
    elif -2.0 <= ma20_bias_pct <= 3.0:
        pos_label = "回測 20MA 附近"
    elif 3.0 < ma20_bias_pct <= 8.0:
        pos_label = "站穩 20MA"
    elif ma20_bias_pct > 8.0:
        pos_label = "短線乖離偏大"
    else:
        pos_label = "位於 20MA 下方"

    # Debt/Equity 單位正規化（yfinance 多以百分比回傳，如 120 代表 1.20 倍）
    raw_dte = _safe_float(info.get("debtToEquity"))
    dte_ratio = (raw_dte / 100.0) if (raw_dte is not None and raw_dte > 10.0) else raw_dte

    rev_yoy = _safe_float(info.get("revenueGrowth"))
    rev_yoy_pct = rev_yoy * 100.0 if rev_yoy is not None else None
    gm = _safe_float(info.get("grossMargins"))
    gm_pct = gm * 100.0 if gm is not None else None
    opm = _safe_float(info.get("operatingMargins"))
    opm_pct = opm * 100.0 if opm is not None else None
    roe = _safe_float(info.get("returnOnEquity"))
    roe_pct = roe * 100.0 if roe is not None else None

    avg_vol_3m = _safe_float(info.get("averageVolume")) or _safe_float(hist["Volume"].tail(60).mean())

    missing_fields = []
    check_map = {
        "Beta": _safe_float(info.get("beta")),
        "營收年增%": rev_yoy_pct,
        "毛利率": gm_pct,
        "營益率": opm_pct,
        "FCF": _safe_float(info.get("freeCashflow")),
        "D/E": dte_ratio,
        "Forward P/E": _safe_float(info.get("forwardPE")),
        "ROE": roe_pct,
    }
    for k, v in check_map.items():
        if v is None:
            missing_fields.append(k)

    return {
        "ticker": ticker,
        "name": str(info.get("shortName") or info.get("longName") or ticker),
        "country": str(info.get("country") or "N/A"),
        "city": str(info.get("city") or ""),
        "state": str(info.get("state") or ""),
        "phone": str(info.get("phone") or ""),
        "quoteType": str(info.get("quoteType") or ""),
        "exchange": str(info.get("exchange") or ""),
        "sector": str(info.get("sector") or "N/A"),
        "industry": str(info.get("industry") or "N/A"),
        "price": round(price, 2),
        "market_cap": _safe_float(info.get("marketCap")),
        "avg_volume_3m": avg_vol_3m,
        "beta": _safe_float(info.get("beta")),
        "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
        "hv60": round(hv60, 2) if hv60 is not None else None,
        "ma20_bias_pct": round(ma20_bias_pct, 2) if ma20_bias_pct is not None else None,
        "position_label": pos_label,
        "revenue_yoy": round(rev_yoy_pct, 2) if rev_yoy_pct is not None else None,
        "gross_margin": round(gm_pct, 2) if gm_pct is not None else None,
        "operating_margin": round(opm_pct, 2) if opm_pct is not None else None,
        "eps_ttm": _safe_float(info.get("trailingEps")),
        "fcf": _safe_float(info.get("freeCashflow")),
        "debt_to_equity": round(dte_ratio, 2) if dte_ratio is not None else None,
        "forward_pe": round(_safe_float(info.get("forwardPE")), 2) if _safe_float(info.get("forwardPE")) is not None else None,
        "ps_ratio": round(_safe_float(info.get("priceToSalesTrailing12Months")), 2) if _safe_float(info.get("priceToSalesTrailing12Months")) is not None else None,
        "roe": round(roe_pct, 2) if roe_pct is not None else None,
        "missing_fields": missing_fields,
        "business_summary_snippet": str(info.get("longBusinessSummary") or "")[:550],
        "data_date": hist.index[-1].strftime("%Y-%m-%d"),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_raw_universe_cached(max_candidates=75):
    """快取兩段式抓回的原始 DataFrame，所有 UI 滑桿均在外部即時過濾"""
    tickers, stage1_source = fetch_stage1_candidates(max_candidates=max_candidates)
    rows = []
    failed_tickers = []
    for idx, tk in enumerate(tickers):
        try:
            rec = _compute_single_ticker_raw(tk)
            if rec:
                rows.append(rec)
        except Exception as e:
            failed_tickers.append({"ticker": tk, "error": str(e)[:80]})
        if (idx + 1) % 8 == 0:
            time.sleep(0.25)

    updated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    return {
        "updated_at": updated_at,
        "stage1_source": stage1_source,
        "stage1_count": len(tickers),
        "rows": rows,
        "failed_tickers": failed_tickers,
    }


# =========================================================
# 題材探勘（沿用 app.py 既有 Google News RSS）
# =========================================================
@st.cache_data(ttl=3600, show_spinner=False)
def parse_google_news_rss_cached(ticker, _fetch_news_text_fn, max_items=3, days=30):
    xml_text = _fetch_news_text_fn(ticker, is_tw=False)
    if not xml_text:
        return []
    items = []
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    try:
        root = ET.fromstring(xml_text)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            pub_str = pub_raw[:16]
            try:
                dt = email.utils.parsedate_to_datetime(pub_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=datetime.timezone.utc)
                if dt < cutoff:
                    continue
                pub_str = dt.strftime("%Y-%m-%d")
            except Exception:
                pass
            if title:
                items.append({"title": title, "pub_date": pub_str, "link": link})
            if len(items) >= max_items:
                break
    except Exception:
        return []
    return items


def tag_themes(sector, industry, summary, news_items):
    blob = f"{sector} {industry} {summary} " + " ".join(n.get("title", "") for n in news_items)
    blob_l = blob.lower()
    matched = []
    for theme, kws in THEME_KEYWORDS.items():
        if any(kw in blob_l for kw in kws):
            matched.append(theme)
    return matched[:3] if matched else ["其他"]


# =========================================================
# 100 分制透明評分公式
# =========================================================
def compute_scores(row, weights):
    # 1. 基本面分數 (0~100)
    f_score = 50.0
    rev = row.get("revenue_yoy")
    if rev is not None:
        f_score += 20 if rev >= 20 else (12 if rev >= 8 else (5 if rev > 0 else -15))
    opm = row.get("operating_margin")
    if opm is not None:
        f_score += 15 if opm >= 15 else (8 if opm > 0 else -10)
    fcf = row.get("fcf")
    if fcf is not None:
        f_score += 12 if fcf > 0 else -10
    dte = row.get("debt_to_equity")
    if dte is not None and row.get("sector") not in ("Financial Services", "Utilities"):
        f_score += 8 if dte < 0.8 else (-10 if dte > 1.8 else 0)
    f_score = float(np.clip(f_score, 0, 100))

    # 2. 波動穩定度分數 (0~100)
    v_score = 55.0
    beta = row.get("beta")
    if beta is not None:
        if 0.8 <= beta <= 1.25: v_score += 22
        elif 0.6 <= beta <= 1.5: v_score += 10
        else: v_score -= 12
    atr = row.get("atr_pct")
    if atr is not None:
        if 1.8 <= atr <= 3.8: v_score += 23
        elif 1.2 <= atr <= 4.8: v_score += 10
        else: v_score -= 15
    v_score = float(np.clip(v_score, 0, 100))

    # 3. 技術位階 / 20MA 距離分數 (0~100)
    t_score = 50.0
    bias = row.get("ma20_bias_pct")
    if bias is not None:
        if -1.5 <= bias <= 3.0: t_score = 92.0
        elif 3.0 < bias <= 6.5: t_score = 78.0
        elif 6.5 < bias <= 10.0: t_score = 60.0
        elif bias > 10.0: t_score = 38.0
        elif -5.0 <= bias < -1.5: t_score = 55.0
        else: t_score = 32.0

    # 4. 題材與新聞熱度分數 (0~100)
    news_items = row.get("news_items") or []
    themes = row.get("theme_tags") or ["其他"]
    n_score = 45.0
    if themes != ["其他"]:
        n_score += 20
    n_score += min(len(news_items) * 10, 30)
    pos_kws = ["beat", "growth", "contract", "upgrade", "partnership", "record", "surge", "expands", "order"]
    news_blob = " ".join(n.get("title", "") for n in news_items).lower()
    if any(k in news_blob for k in pos_kws):
        n_score += 10
    n_score = float(np.clip(n_score, 0, 100))

    w_sum = sum(weights.values()) or 100
    comp = (
        f_score * weights["fund"]
        + v_score * weights["vol"]
        + t_score * weights["tech"]
        + n_score * weights["theme"]
    ) / w_sum

    return {
        "score_fund": round(f_score, 1),
        "score_vol": round(v_score, 1),
        "score_tech": round(t_score, 1),
        "score_theme": round(n_score, 1),
        "composite_score": round(comp, 1),
    }


# =========================================================
# 供 GitHub Actions 盤後排程呼叫的快取輸出介面
# =========================================================
def export_low_price_cache(output_path=CACHE_FILE, max_candidates=75):
    """可由 daily_scan.py 呼叫，預先產生本地 JSON 快取供 Streamlit Cloud 秒開"""
    tickers, stage1_source = fetch_stage1_candidates(max_candidates=max_candidates)
    rows = []
    for idx, tk in enumerate(tickers):
        try:
            rec = _compute_single_ticker_raw(tk)
            if rec:
                rows.append(rec)
        except Exception:
            continue
        if (idx + 1) % 8 == 0:
            time.sleep(0.25)

    payload = {
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "stage1_source": f"排程快取｜{stage1_source}",
        "stage1_count": len(tickers),
        "rows": rows,
        "failed_tickers": [],
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


# =========================================================
# 內嵌 AI 決策中心呼叫模組（嚴禁寫死 API Key + Hash 快取）
# =========================================================
def _get_gemini_api_key(user_input_key=""):
    if user_input_key and user_input_key.strip():
        return user_input_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _resolve_gemini_models(api_key):
    """自動查詢此金鑰目前可用的 Gemini 文字模型，優先挑選最新 Flash 系列"""
    candidates = []
    try:
        res = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=10,
        )
        if res.status_code == 200:
            skip_kws = (
                "embedding", "imagen", "veo", "tts", "audio", "image",
                "aqa", "gemma", "robotics", "computer-use", "deep-research", "live"
            )
            flash_models, other_models = [], []
            for m in res.json().get("models", []):
                name = m.get("name", "")
                methods = m.get("supportedGenerationMethods", [])
                if "generateContent" not in methods or "gemini" not in name.lower():
                    continue
                nl = name.lower()
                if any(k in nl for k in skip_kws) or nl == "models/gemini-2.5-flash":
                    continue
                if "flash" in nl:
                    flash_models.append(name)
                else:
                    other_models.append(name)

            flash_models.sort(key=lambda x: (
                0 if "flash-latest" in x else (1 if "gemini-3" in x else (2 if "2.5-flash-lite" in x else 3)),
                x
            ))
            other_models.sort(reverse=True)
            candidates = flash_models + other_models
    except Exception:
        pass

    for fb in [
        "models/gemini-flash-latest",
        "models/gemini-2.5-flash-lite",
        "models/gemini-3-flash-preview",
        "models/gemini-2.0-flash",
    ]:
        if fb not in candidates:
            candidates.append(fb)
    return candidates[:8]


def call_low_price_ai_decision(api_key, candidates_payload, updated_at):
    if not api_key:
        return False, "尚未設定 GEMINI_API_KEY（請於 Streamlit Secrets、環境變數或下方欄位輸入 API Key）。"

    user_prompt = LOW_PRICE_USER_PROMPT_TEMPLATE.format(
        n=len(candidates_payload),
        updated_at=updated_at,
        candidates_json=json.dumps(candidates_payload, ensure_ascii=False, indent=2),
    )

    body = {
        "system_instruction": {"parts": [{"text": LOW_PRICE_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }

    models_to_try = _resolve_gemini_models(api_key)
    last_err = "⚠️ 無法找到可用的 Gemini 模型，請稍後再試。"

    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={api_key}"
        try:
            res = requests.post(url, json=body, timeout=45)
            if res.status_code == 200:
                text = res.json()["candidates"][0]["content"]["parts"][0]["text"]
                return True, f"*(使用模型：`{model_name.replace('models/', '')}`)*\n\n{text}"
            if res.status_code == 404:
                last_err = f"⚠️ 模型 `{model_name}` 目前不可用（404），已嘗試切換其他模型。"
                continue
            if res.status_code == 429:
                last_err = "⚠️ LLM API 額度不足或觸發速率限制（HTTP 429），請稍後再試或檢查 API 配額。"
                time.sleep(1.5)
                continue
            if res.status_code in (401, 403):
                return False, "⚠️ Gemini API Key 無效或權限不足（HTTP 401/403），請檢查金鑰設定。"
            last_err = f"⚠️ AI 服務回應異常（`{model_name}`，狀態碼 {res.status_code}）：{res.text[:400]}"
        except requests.exceptions.Timeout:
            last_err = "⚠️ LLM API 連線逾時（Timeout），建議減少勾選檔數（例如改選 5 檔）後重試。"
        except Exception as e:
            last_err = f"⚠️ 呼叫 AI 決策中心發生例外：{e}"

    return False, last_err


def _build_ai_candidate_json(row):
    return {
        "ticker": row["ticker"],
        "name": row["name"],
        "country": row["country"],
        "sector": row["sector"],
        "industry": row["industry"],
        "theme_tags": row.get("theme_tags", ["其他"]),
        "price": row["price"],
        "market_cap": row["market_cap"],
        "avg_volume_3m": row["avg_volume_3m"],
        "beta": row["beta"],
        "atr_pct": row["atr_pct"],
        "ma20_bias_pct": row["ma20_bias_pct"],
        "position_label": row["position_label"],
        "revenue_yoy": row["revenue_yoy"],
        "gross_margin": row["gross_margin"],
        "operating_margin": row["operating_margin"],
        "fcf": row["fcf"],
        "debt_to_equity": row["debt_to_equity"],
        "forward_pe": row["forward_pe"],
        "roe": row["roe"],
        "composite_score": row["composite_score"],
        "missing_fields": row["missing_fields"],
        "news_items": row.get("news_items", []),
        "business_summary_snippet": row["business_summary_snippet"],
    }


def _render_inline_single_deep_analysis(ticker, get_tw_monthly_revenue_fn):
    """直接呼叫既有 decision_center.py 函式，在本分頁展開單股深度健檢（不跳頁）"""
    st.markdown(f"#### 🔬 單股深度研究報告：{ticker}（沿用既有決策引擎）")
    with st.spinner(f"正在執行 {ticker} 五維度深研分析..."):
        stock = yf.Ticker(ticker)
        df_stock = stock.history(period="2y")
        if df_stock is None or df_stock.empty or len(df_stock.dropna(subset=["Close"])) < 60:
            st.error(f"❌ 無法取得 {ticker} 足夠的歷史資料。")
            return
        info = stock.info or {}
        df_bench = yf.Ticker("^GSPC").history(period="2y")
        sector = info.get("sector", "")
        sector_etf = SECTOR_ETF_MAP.get(sector)
        df_sector = yf.Ticker(sector_etf).history(period="1y") if sector_etf else None

        tech = compute_technical_and_trend(ticker, df_stock.tail(400), df_bench.tail(400), df_sector, sector_etf or "無對應 ETF")
        if not tech:
            st.error("❌ 技術指標計算失敗。")
            return
        fund = compute_fundamentals(ticker, stock, info, is_tw=False, get_tw_monthly_revenue_fn=get_tw_monthly_revenue_fn)
        val = compute_valuation(ticker, info, tech, fund, DEFAULT_PEERS.get(sector, []))
        risk = compute_risk(ticker, stock, df_stock, df_bench, tech, holding_cost=0.0)
        dec = run_decision_engine(tech, fund, val, risk, is_holding=False, holding_cost=0.0)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("決策", dec["decision"])
        c2.metric("整體評分", f"{dec['overall_score']}/100")
        c3.metric("技術 / 趨勢", f"{tech['tech_score']} / {tech['trend_score']}")
        c4.metric("基本面 / 估值", f"{fund['fund_score'] or 'N/A'} / {val['val_score'] or 'N/A'}")
        c5.metric("風險可控度", f"{risk['risk_score']}")
        st.info(f"**決策理由**：{dec['decision_reason']} ｜ **參考進場區間**：{tech['entry_range'][0]}～{tech['entry_range'][1]} ｜ **初始停損**：{risk['fixed_stop_loss']}")
        if dec["conflict_msg"]:
            st.warning(dec["conflict_msg"])


# =========================================================
# 主分頁渲染函式（供 app.py 呼叫）
# =========================================================
def render_low_price_tab(
    load_json_sync,
    save_json_sync,
    send_discord_msg,
    fetch_news_text_fn,
    get_tw_monthly_revenue_fn,
    db_watchlists_path="watchlists.json",
):
    st.header("💎 低價穩健選股（$1–$40）")
    st.caption("策略聚焦：$1–$40 美股普通股｜中等波動｜強制排除中概股與生技新藥｜配合單筆台幣 3 萬元碎股配置、20MA 防守與 30% 停利參考（僅供研究，無自動下單）。")

    # 專屬 session_state 初始化（全面加上 lp_ 前綴確保隔離）
    if "lp_raw_bundle" not in st.session_state:
        # 預設僅讀取本地快取檔，嚴禁自動觸發即時 API 掃描
        local_cache = load_json_sync(CACHE_FILE, None)
        st.session_state["lp_raw_bundle"] = local_cache if (isinstance(local_cache, dict) and local_cache.get("rows")) else None
    if "lp_blacklist_data" not in st.session_state:
        st.session_state["lp_blacklist_data"] = load_json_sync(BLACKLIST_FILE, {"excluded_tickers": []})
    if "lp_excluded_log" not in st.session_state:
        st.session_state["lp_excluded_log"] = []
    if "lp_selected_tickers" not in st.session_state:
        st.session_state["lp_selected_tickers"] = []
    if "lp_ai_result" not in st.session_state:
        st.session_state["lp_ai_result"] = None
    if "lp_ai_cache" not in st.session_state:
        st.session_state["lp_ai_cache"] = {}
    if "lp_deep_ticker" not in st.session_state:
        st.session_state["lp_deep_ticker"] = ""
    if "lp_pending_add_wl" not in st.session_state:
        st.session_state["lp_pending_add_wl"] = ""

    # --- 頂部操作列：手動觸發掃描 ---
    c_scan1, c_scan2, c_scan3 = st.columns([2, 1.5, 1.5])
    with c_scan1:
        max_pool_size = st.slider("第一階段初篩上限（檔數）", 30, 80, 60, 10, key="lp_pool_size")
    with c_scan2:
        st.write("")
        start_scan_btn = st.button("🚀 開始掃描 / 重新掃描", type="primary", use_container_width=True, key="lp_start_scan")
    with c_scan3:
        st.write("")
        clear_cache_btn = st.button("🧹 清除快取並重抓", use_container_width=True, key="lp_clear_cache")

    if clear_cache_btn:
        fetch_raw_universe_cached.clear()
        parse_google_news_rss_cached.clear()
        start_scan_btn = True

    if start_scan_btn:
        with st.spinner("正在執行兩段式擷取（初篩候選池 → 補齊日線與財報數據，含防限流退避）..."):
            bundle = fetch_raw_universe_cached(max_candidates=max_pool_size)
            st.session_state["lp_raw_bundle"] = bundle
            if not bundle or not bundle.get("rows"):
                st.error("❌ 抓不到任何股票資料，可能是 Yahoo Finance 暫時觸發速率限制（HTTP 429），請等待 1–2 分鐘後再試。")
                return

    # 尚未掃描提示（避免開啟網頁自動拖慢其他分頁）
    bundle = st.session_state.get("lp_raw_bundle")
    if not bundle or not bundle.get("rows"):
        st.info("📌 **尚未掃描**（為避免切換分頁時拖慢整體速度，本頁預設不自動爬蟲）。請點擊上方 **「🚀 開始掃描 / 重新掃描」** 按鈕啟動擷取。")
        return

    # --- 可折疊參數調整區（快取外部即時過濾，不重發 API）---
    with st.expander("⚙️ 篩選參數、硬排除選項與評分權重設定（調整即時生效，不重抓 API）", expanded=False):
        st.markdown("**1. 硬性排除與合規開關**")
        eh1, eh2, eh3, eh4 = st.columns(4)
        strict_tax_haven = eh1.checkbox("嚴格模式：排除開曼/BVI/百慕達", value=True, key="lp_strict_haven")
        usa_only = eh2.checkbox("僅限美國本土企業 (Country=USA)", value=False, key="lp_usa_only")
        exclude_rd_pharma = eh3.checkbox("同時排除研發型製藥／檢測股", value=True, key="lp_excl_rd")
        exclude_all_hc = eh4.checkbox("排除整個 Healthcare 板塊", value=False, key="lp_excl_hc")

        st.markdown("**2. 價格、流動性與波動條件**")
        p1, p2, p3 = st.columns(3)
        price_range = p1.slider("股價區間 (USD)", 1.0, 50.0, (1.0, 40.0), 0.5, key="lp_price_range")
        min_mcap_m = p2.selectbox("最低市值 (USD)", [300, 500, 1000, 2000], index=0, format_func=lambda x: f"≥ ${x}M", key="lp_min_mcap")
        min_vol = p3.number_input("近 3 月日均量下限（股）", min_value=100000, max_value=5000000, value=500000, step=100000, key="lp_min_vol")

        v1, v2, v3 = st.columns(3)
        beta_range = v1.slider("Beta 區間", 0.5, 2.0, (0.7, 1.4), 0.1, key="lp_beta_range")
        atr_range = v2.slider("14 日 ATR% 區間", 0.5, 8.0, (1.5, 4.5), 0.1, key="lp_atr_range")
        use_hv60 = v3.checkbox("啟用 60 日年化波動率過濾 (20%–45%)", value=False, key="lp_use_hv60")
        hv60_range = v3.slider("HV60 區間 (%)", 10.0, 80.0, (20.0, 45.0), 5.0, disabled=not use_hv60, key="lp_hv60_range")

        st.markdown("**3. 基本面健康度**")
        f1, f2, f3 = st.columns(3)
        min_rev_yoy = f1.number_input("營收年增率 YoY 下限 (%)", value=0.0, step=5.0, key="lp_min_rev")
        max_dte = f2.number_input("Debt/Equity 上限（倍）", min_value=0.2, max_value=5.0, value=1.5, step=0.1, key="lp_max_dte")
        require_profit = f3.checkbox("排除純燒錢（營益率/FCF/EPS 至少一項 > 0）", value=True, key="lp_req_profit")

        st.markdown("**4. 100 分制評分權重**")
        w1, w2, w3, w4 = st.columns(4)
        w_fund = w1.slider("基本面 (%)", 0, 100, 35, 5, key="lp_w_fund")
        w_vol = w2.slider("波動穩定 (%)", 0, 100, 25, 5, key="lp_w_vol")
        w_tech = w3.slider("技術位階 (%)", 0, 100, 20, 5, key="lp_w_tech")
        w_theme = w4.slider("題材熱度 (%)", 0, 100, 20, 5, key="lp_w_theme")
        weights = {"fund": w_fund, "vol": w_vol, "tech": w_tech, "theme": w_theme}

    # --- 執行硬排除與量化過濾 ---
    blacklist_set = set(x.strip().upper() for x in st.session_state["lp_blacklist_data"].get("excluded_tickers", []))
    raw_rows = bundle["rows"]

    excluded_log = []
    cnt_china, cnt_biotech, cnt_other_excl = 0, 0, 0
    after_hard = []

    for r in raw_rows:
        is_ex, cat, reason = evaluate_hard_exclusions(
            r["ticker"], r, blacklist_set,
            strict_tax_haven=strict_tax_haven,
            exclude_rd_pharma=exclude_rd_pharma,
            exclude_all_healthcare=exclude_all_hc,
            usa_only=usa_only,
        )
        if is_ex:
            excluded_log.append({"代號": r["ticker"], "名稱": r["name"], "國家": r["country"], "產業": r["industry"], "排除類別": cat, "原因": reason})
            if cat in ("china", "blacklist"): cnt_china += 1
            elif cat == "biotech": cnt_biotech += 1
            else: cnt_other_excl += 1
        else:
            after_hard.append(r)

    st.session_state["lp_excluded_log"] = excluded_log

    # 排除統計透明度摘要
    st.markdown(
        f"**📊 過濾摘要**：初篩 **{len(raw_rows)}** 檔（{bundle['stage1_source']}） → "
        f"已排除中概／黑名單 **{cnt_china}** 檔、生技研發 **{cnt_biotech}** 檔、非普通股／其他 **{cnt_other_excl}** 檔 → "
        f"合規剩餘 **{len(after_hard)}** 檔 ｜ 🕒 資料更新時間：`{bundle['updated_at']}`"
    )

    with st.expander(f"🛡️ 查看被排除名單與原因（共 {len(excluded_log)} 檔，含手動加入黑名單）", expanded=False):
        if excluded_log:
            st.dataframe(pd.DataFrame(excluded_log), use_container_width=True, hide_index=True)
        else:
            st.write("本次無被硬性排除之標的。")
        cb_in, cb_btn = st.columns([3, 1])
        new_bl = cb_in.text_input("手動補入漏網黑名單代號", placeholder="例如: GOTU", key="lp_add_bl_in", label_visibility="collapsed")
        if cb_btn.button("🚫 加入黑名單", key="lp_add_bl_btn", use_container_width=True):
            tk_bl = new_bl.strip().upper()
            if tk_bl and tk_bl not in blacklist_set:
                bl_list = st.session_state["lp_blacklist_data"].get("excluded_tickers", [])
                bl_list.append(tk_bl)
                st.session_state["lp_blacklist_data"]["excluded_tickers"] = sorted(list(set(bl_list)))
                _, sync_msg = save_json_sync(BLACKLIST_FILE, st.session_state["lp_blacklist_data"])
                st.toast(f"已將 {tk_bl} 加入黑名單（{sync_msg}）")
                st.rerun()

    # 量化條件過濾（資料缺漏時標記缺值，不當失敗報錯）
    passed_rows = []
    for r in after_hard:
        if not (price_range[0] <= r["price"] <= price_range[1]):
            continue
        if r["market_cap"] is not None and r["market_cap"] < min_mcap_m * 1_000_000:
            continue
        if r["avg_volume_3m"] is not None and r["avg_volume_3m"] < min_vol:
            continue
        if r["beta"] is not None and not (beta_range[0] <= r["beta"] <= beta_range[1]):
            continue
        if r["atr_pct"] is not None and not (atr_range[0] <= r["atr_pct"] <= atr_range[1]):
            continue
        if use_hv60 and r["hv60"] is not None and not (hv60_range[0] <= r["hv60"] <= hv60_range[1]):
            continue
        if r["revenue_yoy"] is not None and r["revenue_yoy"] <= min_rev_yoy:
            continue
        if require_profit:
            profit_vals = [r["operating_margin"], r["fcf"], r["eps_ttm"]]
            non_null_profits = [x for x in profit_vals if x is not None]
            if non_null_profits and not any(x > 0 for x in non_null_profits):
                continue
        is_fin_or_util = r["sector"] in ("Financial Services", "Utilities")
        if (not is_fin_or_util) and r["debt_to_equity"] is not None and r["debt_to_equity"] > max_dte:
            continue

        item = r.copy()
        item["leverage_note"] = "金融/公用事業不適用一般槓桿門檻" if is_fin_or_util else ""
        passed_rows.append(item)

    if not passed_rows:
        st.warning("⚠️ 目前設定的量化條件過於嚴格，導致**所有候選標的皆被過濾排除（0 檔）**。請展開上方「⚙️ 篩選參數」適度放寬 Beta、ATR% 或市值門檻。")
        return

    # 先以無新聞基礎分初步排序，僅針對前 25 檔呼叫 Google News RSS 探勘題材（避免過多請求）
    for item in passed_rows:
        base_s = compute_scores(item, weights)
        item.update(base_s)
    passed_rows.sort(key=lambda x: x["composite_score"], reverse=True)

    top_for_news = passed_rows[:25]
    for idx, item in enumerate(top_for_news):
        news_items = parse_google_news_rss_cached(item["ticker"], fetch_news_text_fn, max_items=3, days=30)
        item["news_items"] = news_items
        item["theme_tags"] = tag_themes(item["sector"], item["industry"], item["business_summary_snippet"], news_items)
        item.update(compute_scores(item, weights))

    for item in passed_rows[25:]:
        item["news_items"] = []
        item["theme_tags"] = tag_themes(item["sector"], item["industry"], item["business_summary_snippet"], [])
        item.update(compute_scores(item, weights))

    passed_rows.sort(key=lambda x: x["composite_score"], reverse=True)
    df_final = pd.DataFrame(passed_rows)
    st.session_state["lp_screener_df"] = df_final

    # --- 選股結果上方：AI 決策中心按鈕 ---
    st.markdown("---")
    top_ai_c1, top_ai_c2 = st.columns(2)
    run_ai_selected_top = top_ai_c1.button("🤖 送出勾選標的至 AI 決策中心（上限 10 檔）", use_container_width=True, key="lp_ai_sel_top")
    run_ai_top5_top = top_ai_c2.button("⚡ 一鍵送出綜合前 5 檔至 AI 決策中心", type="primary", use_container_width=True, key="lp_ai_top5_top")

    # --- 選股結果互動表格 ---
    st.subheader(f"📋 低價穩健候選名單（共 {len(df_final)} 檔，依綜合分數排序）")

    table_rows = []
    for _, row in df_final.iterrows():
        n_items = row["news_items"]
        main_news = n_items[0]["title"] if n_items else "近期無顯著新聞"
        main_link = n_items[0]["link"] if n_items else ""
        miss_str = ", ".join(row["missing_fields"]) if row["missing_fields"] else "完整"
        if row["leverage_note"]:
            miss_str = f"{miss_str}｜{row['leverage_note']}" if miss_str != "完整" else row["leverage_note"]

        table_rows.append({
            "送 AI": False,
            "代號": row["ticker"],
            "公司名稱": row["name"],
            "國家/總部": row["country"],
            "產業/題材標籤": f"{row['industry']}｜{'、'.join(row['theme_tags'])}",
            "現價": row["price"],
            "市值($M)": round(row["market_cap"] / 1e6, 1) if row["market_cap"] else None,
            "Beta": row["beta"],
            "ATR%": row["atr_pct"],
            "20MA 乖離%": row["ma20_bias_pct"],
            "位階": row["position_label"],
            "營收年增%": row["revenue_yoy"],
            "毛利率%": row["gross_margin"],
            "營益率%": row["operating_margin"],
            "Fwd P/E": row["forward_pe"],
            "綜合分數": row["composite_score"],
            "分數明細(基/波/技/題)": f"{row['score_fund']:.0f}/{row['score_vol']:.0f}/{row['score_tech']:.0f}/{row['score_theme']:.0f}",
            "主要新聞標題": main_news,
            "新聞連結": main_link,
            "缺值／備註": miss_str,
        })

    df_view = pd.DataFrame(table_rows)
    edited_df = st.data_editor(
        df_view,
        use_container_width=True,
        hide_index=True,
        key="lp_result_editor",
        column_config={
            "送 AI": st.column_config.CheckboxColumn("送 AI", default=False),
            "現價": st.column_config.NumberColumn(format="$%.2f"),
            "市值($M)": st.column_config.NumberColumn(format="%.1f"),
            "Beta": st.column_config.NumberColumn(format="%.2f"),
            "ATR%": st.column_config.NumberColumn(format="%.2f%%"),
            "20MA 乖離%": st.column_config.NumberColumn(format="%.2f%%"),
            "營收年增%": st.column_config.NumberColumn(format="%.1f%%"),
            "毛利率%": st.column_config.NumberColumn(format="%.1f%%"),
            "營益率%": st.column_config.NumberColumn(format="%.1f%%"),
            "Fwd P/E": st.column_config.NumberColumn(format="%.1f"),
            "綜合分數": st.column_config.ProgressColumn("綜合分數", min_value=0, max_value=100, format="%.1f"),
            "新聞連結": st.column_config.LinkColumn("新聞連結", display_text="開啟新聞"),
        },
        disabled=[c for c in df_view.columns if c != "送 AI"],
    )

    selected_tickers = edited_df[edited_df["送 AI"] == True]["代號"].tolist()
    st.session_state["lp_selected_tickers"] = selected_tickers

    # --- Inline 快速操作卡片：加入美股觀察清單 / 單股深研 / 新聞展開 ---
    with st.expander("📌 快速操作：加入美股觀察清單、檢視新聞與帶入單股深研（前 15 檔）", expanded=False):
        us_wl = st.session_state["watchlists"].get("US", [])
        for _, row in df_final.head(15).iterrows():
            tk = row["ticker"]
            in_wl = tk in us_wl
            c_l, c_b1, c_b2 = st.columns([4, 1.3, 1.3])
            with c_l:
                st.markdown(
                    f"**{tk}** ({row['name']})｜${row['price']:.2f}｜分數 **{row['composite_score']}**｜"
                    f"`{'、'.join(row['theme_tags'])}`｜{row['position_label']}"
                )
            with c_b1:
                if in_wl:
                    if st.button("🗑️ 移出清單", key=f"lp_rm_wl_{tk}", use_container_width=True):
                        st.session_state["watchlists"]["US"].remove(tk)
                        _, smsg = save_json_sync(db_watchlists_path, st.session_state["watchlists"])
                        st.toast(f"已從美股觀察清單移除 {tk}（{smsg}）")
                        st.rerun()
                else:
                    if st.button("➕ 加入美股清單", key=f"lp_add_wl_{tk}", use_container_width=True):
                        st.session_state["lp_pending_add_wl"] = tk
            with c_b2:
                if st.button("🔬 帶入深研分析", key=f"lp_deep_{tk}", use_container_width=True):
                    st.session_state["lp_deep_ticker"] = tk

        # 加入觀察清單確認提示（沿用既有確認風格）
        pending_tk = st.session_state.get("lp_pending_add_wl", "")
        if pending_tk:
            st.warning(f"⚠️ 確定要將 **{pending_tk}** 加入「美股觀察清單」並同步至 GitHub 嗎？")
            cy, cn = st.columns(2)
            if cy.button("✅ 確認加入", key="lp_confirm_add_wl", use_container_width=True):
                if pending_tk not in st.session_state["watchlists"]["US"]:
                    st.session_state["watchlists"]["US"].append(pending_tk)
                    _, smsg = save_json_sync(db_watchlists_path, st.session_state["watchlists"])
                    st.toast(f"已將 {pending_tk} 加入美股觀察清單（{smsg}）")
                st.session_state["lp_pending_add_wl"] = ""
                st.rerun()
            if cn.button("❌ 取消", key="lp_cancel_add_wl", use_container_width=True):
                st.session_state["lp_pending_add_wl"] = ""
                st.rerun()

    # 若使用者點擊了某檔「帶入深研分析」，直接於此展開
    if st.session_state.get("lp_deep_ticker"):
        with st.container(border=True):
            _render_inline_single_deep_analysis(st.session_state["lp_deep_ticker"], get_tw_monthly_revenue_fn)
            if st.button("✖️ 收合單股深研報告", key="lp_close_deep"):
                st.session_state["lp_deep_ticker"] = ""
                st.rerun()

    # --- 選股結果下方：AI 決策中心按鈕 ---
    st.markdown("---")
    bot_ai_c1, bot_ai_c2 = st.columns(2)
    run_ai_selected_bot = bot_ai_c1.button("🤖 送出勾選標的至 AI 決策中心（上限 10 檔）", use_container_width=True, key="lp_ai_sel_bot")
    run_ai_top5_bot = bot_ai_c2.button("⚡ 一鍵送出綜合前 5 檔至 AI 決策中心", type="primary", use_container_width=True, key="lp_ai_top5_bot")

    # =========================================================
    # 本分頁內嵌「AI 決策中心」區塊
    # =========================================================
    st.subheader("🧠 低價穩健選股・內嵌 AI 決策中心")
    user_api_key = st.text_input(
        "Gemini API Key（若已於 Streamlit Secrets 設定 GEMINI_API_KEY 可留空）",
        type="password",
        key="lp_gemini_key_input",
    )

    trigger_tickers = None
    if run_ai_selected_top or run_ai_selected_bot:
        if not selected_tickers:
            st.warning("⚠️ 請先在上方表格最左側勾選至少 1 檔股票，再點擊送出。")
        elif len(selected_tickers) > 10:
            st.warning(f"⚠️ 您目前勾選了 {len(selected_tickers)} 檔，超過上限 10 檔（為避免超長 Token 與逾時，請精簡至 10 檔以內）。")
        else:
            trigger_tickers = selected_tickers
    elif run_ai_top5_top or run_ai_top5_bot:
        trigger_tickers = df_final["ticker"].head(5).tolist()

    if trigger_tickers:
        api_key = _get_gemini_api_key(user_api_key)
        cache_sig = hashlib.md5(f"{','.join(sorted(trigger_tickers))}|{bundle['updated_at']}".encode("utf-8")).hexdigest()

        if cache_sig in st.session_state["lp_ai_cache"]:
            st.session_state["lp_ai_result"] = st.session_state["lp_ai_cache"][cache_sig]
            st.toast("⚡ 已命中快取結果，未重複消耗 API 額度。")
        else:
            sub_df = df_final[df_final["ticker"].isin(trigger_tickers)]
            payload = [_build_ai_candidate_json(row) for _, row in sub_df.iterrows()]
            with st.spinner(f"🤖 AI 決策中心正在深度分析 {len(payload)} 檔候選標的（含二次中概／生技合規檢查）..."):
                ok, ai_text = call_low_price_ai_decision(api_key, payload, bundle["updated_at"])
                if ok:
                    result_obj = {
                        "tickers": trigger_tickers,
                        "updated_at": bundle["updated_at"],
                        "markdown": ai_text,
                    }
                    st.session_state["lp_ai_cache"][cache_sig] = result_obj
                    st.session_state["lp_ai_result"] = result_obj
                else:
                    st.error(ai_text)

    ai_res = st.session_state.get("lp_ai_result")
    if ai_res:
        with st.container(border=True):
            st.caption(f"分析標的：{', '.join(ai_res['tickers'])} ｜ 資料基準時間：{ai_res['updated_at']}")
            st.markdown(ai_res["markdown"])
            if st.button("📲 將此 AI 決策摘要推播至 Discord", use_container_width=True, key="lp_push_ai_dc"):
                ok_dc, dc_msg = send_discord_msg(
                    f"**💎 低價穩健選股 AI 決策摘要 ({ai_res['updated_at']})**\n"
                    f"標的：{', '.join(ai_res['tickers'])}\n\n{ai_res['markdown']}"
                )
                if ok_dc: st.success("✅ 已成功推播至 Discord！")
                else: st.error(f"❌ 推播失敗：{dc_msg}")
    else:
        st.info("👆 請勾選上方標的或點擊「⚡ 一鍵送出綜合前 5 檔至 AI 決策中心」，分析結果將直接顯示於此處。")
