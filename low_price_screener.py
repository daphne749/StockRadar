import os
import re
import json
import time
import hashlib
import datetime
import email.utils
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup

try:
    from curl_cffi import requests as cffi_requests
except Exception:
    cffi_requests = None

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

ALLOWED_US_EXCHANGES = {"NYQ", "NMS", "NGM", "NCM", "ASE", "PCX", "BTS", "NYSE", "NASDAQ", "AMEX"}

FALLBACK_CANDIDATE_POOL = [
    "PATH", "DOCN", "GTLB", "CFLT", "ESTC", "FSLY", "BOX", "DBX", "S", "NTNX", "ASAN",
    "INTC", "STM", "GFS", "UMC", "ASX", "ACLS", "FORM", "AMKR", "WOLF", "RMBS", "HPE",
    "AES", "OXY", "DVN", "APA", "HAL", "BKR", "KMI", "ET", "PAA", "FSLR", "RUN", "BE", "FLNC", "AR",
    "KTOS", "RKLB", "ACHR", "JOBY", "SYM", "CLF", "AA", "FCX", "MP", "STLA", "F", "GM",
    "SOFI", "NU", "AFRM", "PYPL", "HOOD", "KEY", "RF", "HBAN", "FITB", "ALLY", "SYF", "BAC",
    "CELH", "ONON", "BROS", "AAL", "DAL", "CCL", "NCLH", "RIVN", "UA", "M",
    "ZIM", "SBLK", "STNG", "VALE", "RIO", "BHP", "NEM", "GOLD", "BAX", "HOLX", "NVST",
]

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
    "drug manufacturers - general",
}
BIOTECH_KEYWORDS = [
    "clinical-stage", "clinical stage", "phase 1", "phase 2", "phase 3",
    "phase i", "phase ii", "phase iii", "biopharma", "biopharmaceutical",
    "biologics", "gene therapy", "cell therapy", "antibody", "oncology",
    "therapeutics", "fda nda", "fda bla", "investigational drug",
]

THEME_KEYWORDS = {
    "AI/雲端": ["ai", "artificial intelligence", "cloud", "saas", "data center", "llm", "cybersecurity", "software"],
    "半導體": ["semiconductor", "chip", "wafer", "foundry", "gpu", "memory", "packaging", "silicon", "photonics"],
    "電力/能源": ["power", "energy", "grid", "nuclear", "solar", "oil", "gas", "pipeline", "midstream", "utility", "battery", "electrification"],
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


def _parse_finviz_num(val):
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s or s in ("-", "--", "N/A", "nan", "None"):
        return None
    if s.endswith("%"):
        return _safe_float(s[:-1])
    mult = 1.0
    if s.endswith("T"):
        mult, s = 1e12, s[:-1]
    elif s.endswith("B"):
        mult, s = 1e9, s[:-1]
    elif s.endswith("M"):
        mult, s = 1e6, s[:-1]
    elif s.endswith("K"):
        mult, s = 1e3, s[:-1]
    f = _safe_float(s)
    return f * mult if f is not None else None


def _http_get_text(url, timeout=12):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://finviz.com/",
    }
    for attempt in range(3):
        try:
            if cffi_requests is not None:
                res = cffi_requests.get(url, headers=headers, impersonate="chrome", timeout=timeout)
            else:
                res = requests.get(url, headers=headers, timeout=timeout)
            if res.status_code == 200:
                return res.text
            if res.status_code in (429, 503):
                time.sleep(1.2 * (attempt + 1))
                continue
            return ""
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return ""


# =========================================================
# Finviz 全美股初篩與四大財報檢視表抓取（避開 Yahoo 401）
# =========================================================
def _parse_finviz_screener_table(html):
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        trs = table.find_all("tr")
        if len(trs) < 2:
            continue
        headers = [c.get_text(" ", strip=True) for c in trs[0].find_all(["th", "td"])]
        if "No." in headers and "Ticker" in headers:
            records = []
            for tr in trs[1:]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all("td")]
                if len(cells) == len(headers):
                    rec = dict(zip(headers, cells))
                    if rec.get("Ticker") and rec.get("Ticker") != "Ticker":
                        records.append(rec)
            if records:
                return records
    return []


def _fetch_finviz_view(view_code, query_params, max_rows=60):
    merged = {}
    for start_r in range(1, max_rows + 1, 20):
        url = f"https://finviz.com/screener.ashx?v={view_code}&{query_params}&r={start_r}"
        html = _http_get_text(url, timeout=14)
        rows = _parse_finviz_screener_table(html)
        if not rows:
            break
        for r in rows:
            tk = str(r.get("Ticker", "")).strip().upper()
            if tk:
                merged[tk] = r
        if len(rows) < 20:
            break
        time.sleep(0.35)
    return merged


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_finviz_quote_detail_cached(ticker):
    """抓單檔 Finviz 個股頁面的 Sales Q/Q、EPS (ttm) 與公司簡介（供二次防漏與 AI 使用）"""
    html = _http_get_text(f"https://finviz.com/quote.ashx?t={ticker}", timeout=10)
    if not html:
        return {}
    soup = BeautifulSoup(html, "html.parser")
    metrics = {}
    snap_table = soup.find("table", class_="snapshot-table2")
    if snap_table:
        for tr in snap_table.find_all("tr"):
            tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            for i in range(0, len(tds) - 1, 2):
                metrics[tds[i]] = tds[i + 1]

    summary = ""
    prof = soup.find("td", class_="fullview-profile") or soup.find("div", class_="quote_profile-bio")
    if prof:
        summary = prof.get_text(" ", strip=True)
    else:
        for el in soup.find_all(["td", "div", "p"]):
            cls = " ".join(el.get("class") or []).lower()
            if "profile" in cls or "description" in cls:
                txt = el.get_text(" ", strip=True)
                if len(txt) > 80:
                    summary = txt
                    break

    return {
        "revenue_yoy": _parse_finviz_num(metrics.get("Sales Q/Q")),
        "eps_ttm": _parse_finviz_num(metrics.get("EPS (ttm)")),
        "avg_volume_3m": _parse_finviz_num(metrics.get("Avg Volume")),
        "beta": _parse_finviz_num(metrics.get("Beta")),
        "gross_margin": _parse_finviz_num(metrics.get("Gross Margin")),
        "operating_margin": _parse_finviz_num(metrics.get("Oper. Margin")),
        "debt_to_equity": _parse_finviz_num(metrics.get("Debt/Eq")),
        "forward_pe": _parse_finviz_num(metrics.get("Forward P/E")),
        "ps_ratio": _parse_finviz_num(metrics.get("P/S")),
        "p_fcf": _parse_finviz_num(metrics.get("P/FCF")),
        "roe": _parse_finviz_num(metrics.get("ROE")),
        "business_summary_snippet": summary[:550],
    }


def _batch_fetch_klines_yf(tickers):
    """用 yf.download 一次批次抓取 6 個月日線，精算收盤價、ATR14%、HV60 與 20MA 乖離%"""
    out = {}
    if not tickers:
        return out
    try:
        batch_df = yf.download(
            tickers=tickers,
            period="6mo",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception:
        return out
    if batch_df is None or batch_df.empty:
        return out

    is_multi = isinstance(batch_df.columns, pd.MultiIndex)
    for tk in tickers:
        try:
            if is_multi:
                if tk not in batch_df.columns.get_level_values(0):
                    continue
                hist = batch_df[tk].dropna(subset=["Close", "High", "Low", "Volume"])
            else:
                if len(tickers) != 1:
                    continue
                hist = batch_df.dropna(subset=["Close", "High", "Low", "Volume"])

            if len(hist) < 25:
                continue
            close, high, low = hist["Close"], hist["High"], hist["Low"]
            price = _safe_float(close.iloc[-1])
            if price is None or price <= 0:
                continue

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

            avg_vol_60 = _safe_float(hist["Volume"].tail(60).mean())
            out[tk] = {
                "price": round(price, 2),
                "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
                "hv60": round(hv60, 2) if hv60 is not None else None,
                "ma20_bias_pct": round(ma20_bias_pct, 2) if ma20_bias_pct is not None else None,
                "avg_vol_60": avg_vol_60,
                "data_date": hist.index[-1].strftime("%Y-%m-%d"),
            }
        except Exception:
            continue
    return out


# =========================================================
# 硬性排除規則（多層防漏）
# =========================================================
def evaluate_hard_exclusions(ticker, info, blacklist_set, strict_tax_haven=True, exclude_rd_pharma=True, exclude_all_healthcare=False, usa_only=False):
    if ticker in blacklist_set:
        return True, "blacklist", "位於手動黑名單 (data/excluded_tickers.json)"

    qtype = str(info.get("quoteType", "")).upper()
    exchange = str(info.get("exchange", "")).upper()
    name = str(info.get("name") or "")
    summary = str(info.get("business_summary_snippet") or "")
    summary_head = summary[:500]
    country = str(info.get("country") or "").strip()
    country_l = country.lower()
    city_l = str(info.get("city") or "").strip().lower()
    state_l = str(info.get("state") or "").strip().lower()
    phone = str(info.get("phone") or "").strip()
    sector = str(info.get("sector") or "").strip()
    industry = str(info.get("industry") or "").strip()
    industry_l = industry.lower()

    if qtype and qtype != "EQUITY":
        return True, "type_exchange", f"非普通股（quoteType={qtype}）"
    if exchange and exchange not in ALLOWED_US_EXCHANGES:
        return True, "type_exchange", f"非美國主要交易所（exchange={exchange}）"
    if SPAC_PATTERN.search(name) or SPAC_PATTERN.search(summary_head):
        return True, "type_exchange", "空殼公司 / SPAC"

    # 1. 中概股多層防漏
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

    if ADR_NAME_PATTERN.search(name):
        return True, "china", f"排除 ADR / 外國存託憑證（{name}）"
    if usa_only and country_l not in ("united states", "usa", "us"):
        return True, "type_exchange", f"僅限美國本土企業（目前 country={country or 'N/A'}）"

    # 2. 生技股雙重防漏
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


# =========================================================
# 兩段式快取資料擷取（Finviz 財報＋初篩 + yf.download 批次日線）
# =========================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_raw_universe_cached(max_candidates=60):
    # 第一階段：Finviz 全美股普通股初篩（$1–$40、市值 ≥ $300M、日均量 ≥ 500K、排除 ETF）
    base_filter = "f=ind_stocksonly,cap_smallover,sh_avgvol_o500,sh_price_u40&o=-volume"
    overview_map = _fetch_finviz_view(111, base_filter, max_rows=max_candidates)

    if overview_map:
        tickers = list(overview_map.keys())[:max_candidates]
        stage1_source = f"Finviz 全美股動態初篩 + Yahoo 日線（初篩 {len(tickers)} 檔）"
    else:
        tickers = FALLBACK_CANDIDATE_POOL[:max_candidates]
        t_param = f"t={','.join(tickers)}"
        overview_map = _fetch_finviz_view(111, t_param, max_rows=max_candidates)
        stage1_source = (
            f"備援跨產業候選池 + Finviz 財報（{len(tickers)} 檔）"
            if overview_map
            else f"備援跨產業候選池（Finviz 連線受限，僅含日線技術指標）"
        )

    # 第二階段 A：用同一批代號抓齊 Valuation(121)、Financial(161)、Technical(171)
    t_query = f"t={','.join(tickers)}"
    val_map = _fetch_finviz_view(121, t_query, max_rows=max_candidates) if overview_map else {}
    fin_map = _fetch_finviz_view(161, t_query, max_rows=max_candidates) if overview_map else {}
    tech_map = _fetch_finviz_view(171, t_query, max_rows=max_candidates) if overview_map else {}

    # 第二階段 B：批次下載 6 個月日線精算 ATR%、HV60 與 20MA 乖離
    kline_map = _batch_fetch_klines_yf(tickers)

    # 第二階段 C：針對非明顯中概／生技之前 30 檔，併發補抓 Finviz 個股頁（營收 YoY + EPS + 公司簡介）
    enrich_targets = []
    for tk in tickers:
        ov = overview_map.get(tk, {})
        c_l = str(ov.get("Country", "")).strip().lower()
        ind_l = str(ov.get("Industry", "")).strip().lower()
        if c_l in CN_HK_COUNTRIES or c_l in TAX_HAVEN_COUNTRIES or ind_l in BIOTECH_INDUSTRY_STRICT:
            continue
        enrich_targets.append(tk)
        if len(enrich_targets) >= 32:
            break

    detail_map = {}
    if overview_map and enrich_targets:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_fetch_finviz_quote_detail_cached, tk): tk for tk in enrich_targets}
            for fut in as_completed(futs):
                tk = futs[fut]
                try:
                    detail_map[tk] = fut.result() or {}
                except Exception:
                    detail_map[tk] = {}

    rows = []
    for tk in tickers:
        ov = overview_map.get(tk, {})
        vl = val_map.get(tk, {})
        fn = fin_map.get(tk, {})
        tc = tech_map.get(tk, {})
        kl = kline_map.get(tk, {})
        dt = detail_map.get(tk, {})

        price = kl.get("price") or _parse_finviz_num(ov.get("Price"))
        if price is None or price <= 0:
            continue

        market_cap = _parse_finviz_num(ov.get("Market Cap") or vl.get("Market Cap") or fn.get("Market Cap"))
        avg_vol_3m = dt.get("avg_volume_3m") or kl.get("avg_vol_60") or _parse_finviz_num(ov.get("Volume"))
        beta = dt.get("beta") if dt.get("beta") is not None else _parse_finviz_num(tc.get("Beta"))

        atr_pct = kl.get("atr_pct")
        if atr_pct is None:
            raw_atr = _parse_finviz_num(tc.get("ATR"))
            if raw_atr is not None and price > 0:
                atr_pct = round(raw_atr / price * 100.0, 2)

        ma20_bias_pct = kl.get("ma20_bias_pct")
        if ma20_bias_pct is None:
            ma20_bias_pct = _parse_finviz_num(tc.get("SMA20"))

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

        revenue_yoy = dt.get("revenue_yoy")
        gross_margin = dt.get("gross_margin") if dt.get("gross_margin") is not None else _parse_finviz_num(fn.get("Gross M"))
        operating_margin = dt.get("operating_margin") if dt.get("operating_margin") is not None else _parse_finviz_num(fn.get("Oper M"))
        debt_to_equity = dt.get("debt_to_equity") if dt.get("debt_to_equity") is not None else _parse_finviz_num(fn.get("Debt/Eq"))
        forward_pe = dt.get("forward_pe") if dt.get("forward_pe") is not None else _parse_finviz_num(vl.get("Fwd P/E"))
        ps_ratio = dt.get("ps_ratio") if dt.get("ps_ratio") is not None else _parse_finviz_num(vl.get("P/S"))
        p_fcf = dt.get("p_fcf") if dt.get("p_fcf") is not None else _parse_finviz_num(vl.get("P/FCF"))
        roe = dt.get("roe") if dt.get("roe") is not None else _parse_finviz_num(fn.get("ROE"))
        eps_ttm = dt.get("eps_ttm")
        fcf = round(market_cap / p_fcf, 2) if (market_cap and p_fcf and p_fcf > 0) else None

        missing_fields = []
        for k, v in {
            "Beta": beta,
            "營收年增%": revenue_yoy,
            "毛利率": gross_margin,
            "營益率": operating_margin,
            "FCF": fcf,
            "D/E": debt_to_equity,
            "Forward P/E": forward_pe,
            "ROE": roe,
        }.items():
            if v is None:
                missing_fields.append(k)

        rows.append({
            "ticker": tk,
            "name": str(ov.get("Company") or tk),
            "country": str(ov.get("Country") or "N/A"),
            "city": "",
            "state": "",
            "phone": "",
            "quoteType": "EQUITY",
            "exchange": "",
            "sector": str(ov.get("Sector") or "N/A"),
            "industry": str(ov.get("Industry") or "N/A"),
            "price": round(price, 2),
            "market_cap": market_cap,
            "avg_volume_3m": avg_vol_3m,
            "beta": round(beta, 2) if beta is not None else None,
            "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
            "hv60": kl.get("hv60"),
            "ma20_bias_pct": round(ma20_bias_pct, 2) if ma20_bias_pct is not None else None,
            "position_label": pos_label,
            "revenue_yoy": round(revenue_yoy, 2) if revenue_yoy is not None else None,
            "gross_margin": round(gross_margin, 2) if gross_margin is not None else None,
            "operating_margin": round(operating_margin, 2) if operating_margin is not None else None,
            "eps_ttm": round(eps_ttm, 2) if eps_ttm is not None else None,
            "fcf": fcf,
            "debt_to_equity": round(debt_to_equity, 2) if debt_to_equity is not None else None,
            "forward_pe": round(forward_pe, 2) if forward_pe is not None else None,
            "ps_ratio": round(ps_ratio, 2) if ps_ratio is not None else None,
            "roe": round(roe, 2) if roe is not None else None,
            "missing_fields": missing_fields,
            "business_summary_snippet": dt.get("business_summary_snippet", ""),
            "data_date": kl.get("data_date") or datetime.date.today().strftime("%Y-%m-%d"),
        })

    return {
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "stage1_source": stage1_source,
        "stage1_count": len(tickers),
        "rows": rows,
        "failed_tickers": [],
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
    if dte is not None and row.get("sector") not in ("Financial", "Financial Services", "Utilities"):
        f_score += 8 if dte < 0.8 else (-10 if dte > 1.8 else 0)
    f_score = float(np.clip(f_score, 0, 100))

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

    t_score = 50.0
    bias = row.get("ma20_bias_pct")
    if bias is not None:
        if -1.5 <= bias <= 3.0: t_score = 92.0
        elif 3.0 < bias <= 6.5: t_score = 78.0
        elif 6.5 < bias <= 10.0: t_score = 60.0
        elif bias > 10.0: t_score = 38.0
        elif -5.0 <= bias < -1.5: t_score = 55.0
        else: t_score = 32.0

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


def export_low_price_cache(output_path=CACHE_FILE, max_candidates=60):
    payload = fetch_raw_universe_cached.__wrapped__(max_candidates=max_candidates)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


# =========================================================
# 內嵌 AI 決策中心（自動偵測金鑰支援的最新 Gemini 模型）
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
    st.markdown(f"#### 🔬 單股深度研究報告：{ticker}（沿用既有決策引擎）")
    with st.spinner(f"正在執行 {ticker} 五維度深研分析..."):
        stock = yf.Ticker(ticker)
        df_stock = stock.history(period="2y")
        if df_stock is None or df_stock.empty or len(df_stock.dropna(subset=["Close"])) < 60:
            st.error(f"❌ 無法取得 {ticker} 足夠的歷史資料。")
            return
        try:
            info = stock.info or {}
        except Exception:
            info = {}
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

    if "lp_raw_bundle" not in st.session_state:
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
        _fetch_finviz_quote_detail_cached.clear()
        parse_google_news_rss_cached.clear()
        start_scan_btn = True

    if start_scan_btn:
        with st.spinner("正在透過 Finviz 抓取全美股初篩與財報數據，並同步計算 6 個月日線指標..."):
            bundle = fetch_raw_universe_cached(max_candidates=max_pool_size)
            st.session_state["lp_raw_bundle"] = bundle
            if not bundle or not bundle.get("rows"):
                st.error("❌ 抓不到任何股票資料，可能是暫時觸發速率限制，請等待 1–2 分鐘後再試。")
                return

    bundle = st.session_state.get("lp_raw_bundle")
    if not bundle or not bundle.get("rows"):
        st.info("📌 **尚未掃描**（為避免切換分頁時拖慢整體速度，本頁預設不自動爬蟲）。請點擊上方 **「🚀 開始掃描 / 重新掃描」** 按鈕啟動擷取。")
        return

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
        is_fin_or_util = r["sector"] in ("Financial", "Financial Services", "Utilities")
        if (not is_fin_or_util) and r["debt_to_equity"] is not None and r["debt_to_equity"] > max_dte:
            continue

        item = r.copy()
        item["leverage_note"] = "金融/公用事業不適用一般槓桿門檻" if is_fin_or_util else ""
        passed_rows.append(item)

    if not passed_rows:
        st.warning("⚠️ 目前設定的量化條件過於嚴格，導致**所有候選標的皆被過濾排除（0 檔）**。請展開上方「⚙️ 篩選參數」適度放寬 Beta、ATR% 或市值門檻。")
        return

    for item in passed_rows:
        item.update(compute_scores(item, weights))
    passed_rows.sort(key=lambda x: x["composite_score"], reverse=True)

    for item in passed_rows[:25]:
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

    st.markdown("---")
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

    if st.session_state.get("lp_deep_ticker"):
        with st.container(border=True):
            _render_inline_single_deep_analysis(st.session_state["lp_deep_ticker"], get_tw_monthly_revenue_fn)
            if st.button("✖️ 收合單股深研報告", key="lp_close_deep"):
                st.session_state["lp_deep_ticker"] = ""
                st.rerun()

    # 只保留表格下方單一組 AI 決策按鈕
    st.markdown("---")
    bot_ai_c1, bot_ai_c2 = st.columns(2)
    run_ai_selected_bot = bot_ai_c1.button("🤖 送出勾選標的至 AI 決策中心（上限 10 檔）", use_container_width=True, key="lp_ai_sel_bot")
    run_ai_top5_bot = bot_ai_c2.button("⚡ 一鍵送出綜合前 5 檔至 AI 決策中心", type="primary", use_container_width=True, key="lp_ai_top5_bot")

    st.subheader("🧠 低價穩健選股・內嵌 AI 決策中心")
    user_api_key = st.text_input(
        "Gemini API Key（若已於 Streamlit Secrets 設定 GEMINI_API_KEY 可留空）",
        type="password",
        key="lp_gemini_key_input",
    )

    trigger_tickers = None
    if run_ai_selected_bot:
        if not selected_tickers:
            st.warning("⚠️ 請先在上方表格最左側勾選至少 1 檔股票，再點擊送出。")
        elif len(selected_tickers) > 10:
            st.warning(f"⚠️ 您目前勾選了 {len(selected_tickers)} 檔，超過上限 10 檔（為避免超長 Token 與逾時，請精簡至 10 檔以內）。")
        else:
            trigger_tickers = selected_tickers
    elif run_ai_top5_bot:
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
