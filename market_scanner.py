import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup

try:
    from curl_cffi import requests as cffi_requests
except Exception:
    cffi_requests = None

ALLOWED_US_EXCHANGES = {"NYQ", "NMS", "NGM", "NCM", "ASE", "PCX", "BTS", "NYSE", "NASDAQ", "AMEX"}

FALLBACK_TW_POOL = [
    "1504.TW", "1519.TW", "1605.TW", "2308.TW", "2313.TW", "2317.TW", "2330.TW",
    "2345.TW", "2368.TW", "2376.TW", "2382.TW", "2449.TW", "2454.TW", "2520.TW",
    "2603.TW", "2609.TW", "2618.TW", "3017.TW", "3231.TW", "3324.TW", "3661.TW",
    "6669.TW", "8996.TW", "9958.TW", "3293.TWO", "5274.TWO", "6488.TWO", "8299.TWO",
]

FALLBACK_US_NICHE = [
    "FOUR", "VRT", "ONON", "CELH", "ELF", "UBER", "HOOD", "RDDT", "WING",
    "DKNG", "PLTR", "DDOG", "CRWD", "ARM", "SOFI", "RKLB", "KTOS", "CAVA",
    "DOCN", "GTLB", "PATH", "NTNX", "AFRM", "TOST", "DUOL", "APP",
]

FALLBACK_US_HOT = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AVGO",
    "AMD", "NFLX", "MU", "ORCL", "CRM", "TSM", "JPM", "LLY",
]


def _to_float(val):
    try:
        s = str(val).replace(",", "").strip()
        if not s or s in ("--", "---", "-", "N/A", "nan", "None"):
            return None
        return float(s)
    except Exception:
        return None


def _parse_finviz_num(val):
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s or s in ("-", "--", "N/A", "nan", "None"):
        return None
    if s.endswith("%"):
        return _to_float(s[:-1])
    mult = 1.0
    if s.endswith("T"):
        mult, s = 1e12, s[:-1]
    elif s.endswith("B"):
        mult, s = 1e9, s[:-1]
    elif s.endswith("M"):
        mult, s = 1e6, s[:-1]
    elif s.endswith("K"):
        mult, s = 1e3, s[:-1]
    f = _to_float(s)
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


def _fetch_us_via_finviz(max_price=1000, stealth_only=True, min_vol=500000, top_n=80):
    """使用 Finviz 動態初篩全美股普通股（避開雲端 Yahoo HTTP 401）"""
    if min_vol >= 1_000_000:
        vol_filter = "sh_avgvol_o1000"
    elif min_vol >= 500_000:
        vol_filter = "sh_avgvol_o500"
    else:
        vol_filter = "sh_avgvol_o200"

    base_filters = ["ind_stocksonly", "cap_smallover", "sh_price_o5", vol_filter]
    if max_price <= 20:
        base_filters.append("sh_price_u20")
    elif max_price <= 50:
        base_filters.append("sh_price_u50")

    # 隱藏多頭模式優先加上「站上 50 日均線」濾網，提高技術面命中率
    filter_sets = [base_filters + ["ta_sma50_pa"], base_filters] if stealth_only else [base_filters]

    for flist in filter_sets:
        f_param = ",".join(flist)
        raw_rows = []
        max_fetch = min(max(top_n + 40, 100), 160)
        for start_r in range(1, max_fetch + 1, 20):
            url = f"https://finviz.com/screener.ashx?v=111&f={f_param}&o=-volume&r={start_r}"
            html = _http_get_text(url, timeout=14)
            rows = _parse_finviz_screener_table(html)
            if not rows:
                break
            raw_rows.extend(rows)
            if len(rows) < 20:
                break
            time.sleep(0.3)

        if not raw_rows:
            continue

        selected = []
        for r in raw_rows:
            sym = str(r.get("Ticker", "")).strip().upper()
            if not sym or "^" in sym or "." in sym or "-" in sym:
                continue
            price = _parse_finviz_num(r.get("Price"))
            mcap = _parse_finviz_num(r.get("Market Cap"))
            if price is not None and price > float(max_price):
                continue
            # 隱藏多頭模式排除超大型權值巨頭（市值 > $100B），聚焦中小型成長股
            if stealth_only and mcap is not None and mcap > 100_000_000_000:
                continue
            selected.append(sym)
            if len(selected) >= top_n:
                break

        if selected:
            return list(dict.fromkeys(selected)), len(raw_rows)

    return [], 0


def _is_valid_tw_ordinary_code(code):
    """僅保留台灣普通股（4 碼純數字，排除 00xx ETF 與 91xx TDR）"""
    code = str(code).strip()
    if len(code) != 4 or not code.isdigit():
        return False
    if code.startswith("00") or code.startswith("91"):
        return False
    return True


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_tw_all_quotes_raw():
    """一次抓取上市（TWSE）＋上櫃（TPEx）全市場每日收盤行情"""
    headers = {"User-Agent": "Mozilla/5.0"}
    rows = []
    sources = []

    try:
        res = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
            headers=headers,
            timeout=12,
        )
        if res.status_code == 200:
            data = res.json()
            for item in data:
                code = str(item.get("Code", "")).strip()
                if not _is_valid_tw_ordinary_code(code):
                    continue
                price = _to_float(item.get("ClosingPrice"))
                shares = _to_float(item.get("TradeVolume"))
                turnover = _to_float(item.get("TradeValue"))
                if price and price > 0 and shares is not None:
                    rows.append({
                        "ticker": f"{code}.TW",
                        "price": price,
                        "lots": shares / 1000.0,
                        "turnover": turnover if turnover is not None else (price * shares),
                    })
            sources.append("TWSE 上市")
    except Exception:
        pass

    try:
        res = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",
            headers=headers,
            timeout=12,
        )
        if res.status_code == 200:
            data = res.json()
            for item in data:
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                if not _is_valid_tw_ordinary_code(code):
                    continue
                price = _to_float(item.get("Close"))
                shares = _to_float(item.get("TradingShares"))
                turnover = _to_float(item.get("TransactionAmount"))
                if price and price > 0 and shares is not None:
                    rows.append({
                        "ticker": f"{code}.TWO",
                        "price": price,
                        "lots": shares / 1000.0,
                        "turnover": turnover if turnover is not None else (price * shares),
                    })
            sources.append("TPEx 上櫃")
    except Exception:
        pass

    return rows, " + ".join(sources)


def fetch_tw_full_market_candidates(max_price=150, min_vol_lots=500, top_n=80, include_otc=True):
    """第一階段：台股全市場價量初篩，回傳 (tickers_list, stats_dict)"""
    all_rows, src_str = _fetch_tw_all_quotes_raw()

    if not all_rows:
        return FALLBACK_TW_POOL, {
            "source": "備援池（證交所／櫃買中心 API 暫時無法連線）",
            "total_market": len(FALLBACK_TW_POOL),
            "after_liq": len(FALLBACK_TW_POOL),
            "selected_n": len(FALLBACK_TW_POOL),
        }

    filtered = []
    for r in all_rows:
        if (not include_otc) and r["ticker"].endswith(".TWO"):
            continue
        if 10.0 <= r["price"] <= float(max_price) and r["lots"] >= float(min_vol_lots):
            filtered.append(r)

    filtered.sort(key=lambda x: x["turnover"], reverse=True)
    selected = [x["ticker"] for x in filtered[:top_n]]

    return selected, {
        "source": f"全市場即時行情（{src_str}）",
        "total_market": len(all_rows),
        "after_liq": len(filtered),
        "selected_n": len(selected),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_us_full_market_candidates(max_price=1000, stealth_only=True, min_vol=500000, top_n=80):
    """第一階段：美股全市場動態初篩（Finviz 優先，yfinance EquityQuery 備援）"""
    err_reasons = []

    # 1. 優先使用 Finviz 全美股初篩（Streamlit Cloud 穩定不吃 Yahoo 401）
    try:
        fv_tickers, fv_raw_cnt = _fetch_us_via_finviz(
            max_price=max_price,
            stealth_only=stealth_only,
            min_vol=min_vol,
            top_n=top_n,
        )
        if fv_tickers:
            return fv_tickers, {
                "source": "Finviz 全美股動態初篩",
                "total_market": fv_raw_cnt,
                "after_liq": fv_raw_cnt,
                "selected_n": len(fv_tickers),
            }
        err_reasons.append("Finviz 未回傳符合清單")
    except Exception as e:
        err_reasons.append(f"Finviz 例外：{str(e)[:45]}")

    # 2. 備援：嘗試 yfinance EquityQuery Screener
    if hasattr(yf, "EquityQuery") and hasattr(yf, "screen"):
        try:
            conditions = [
                yf.EquityQuery("eq", ["region", "us"]),
                yf.EquityQuery("btwn", ["intradayprice", 5.0, float(max_price)]),
                yf.EquityQuery("gte", ["avgdailyvol3m", int(min_vol)]),
            ]
            if stealth_only:
                conditions.append(yf.EquityQuery("btwn", ["intradaymarketcap", 500_000_000, 100_000_000_000]))
            else:
                conditions.append(yf.EquityQuery("gte", ["intradaymarketcap", 500_000_000]))

            q = yf.EquityQuery("and", conditions)
            fetch_size = min(max(top_n * 2, 120), 250)

            res = None
            last_yf_err = None
            for attempt in range(2):
                try:
                    res = yf.screen(q, size=fetch_size, sortField="avgdailyvol3m", sortAsc=False)
                    break
                except Exception as inner_e:
                    last_yf_err = inner_e
                    time.sleep(1.2 * (attempt + 1))

            quotes = res.get("quotes", []) if isinstance(res, dict) else []
            total_matched = res.get("total", len(quotes)) if isinstance(res, dict) else len(quotes)

            selected = []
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
                selected.append(sym)
                if len(selected) >= top_n:
                    break

            if selected:
                return list(dict.fromkeys(selected)), {
                    "source": "yfinance EquityQuery 全美股動態初篩",
                    "total_market": total_matched,
                    "after_liq": len(quotes),
                    "selected_n": len(selected),
                }
            if last_yf_err is not None:
                err_reasons.append(f"Yahoo 受限：{str(last_yf_err)[:45]}")
            else:
                err_reasons.append("Yahoo 初篩結果為空")
        except Exception as e:
            err_reasons.append(f"Yahoo 例外：{str(e)[:45]}")
    else:
        err_reasons.append(f"yfinance {getattr(yf, '__version__', '舊版')} 不支援 Screener")

    # 3. 最後退回內建多元候選池（確保不中斷、不報錯）
    fallback = FALLBACK_US_NICHE if stealth_only else list(dict.fromkeys(FALLBACK_US_NICHE + FALLBACK_US_HOT))
    err_hint = "；".join(err_reasons) if err_reasons else "外部初篩暫時無回應"
    return fallback, {
        "source": f"備援候選池（{err_hint}）",
        "total_market": len(fallback),
        "after_liq": len(fallback),
        "selected_n": len(fallback),
    }


def batch_technical_prefilter(tickers, stealth_only=True, max_price=99999, max_output=25):
    """
    第二階段 A：使用 yf.download 一次批次下載 6 個月日線並快篩技術面（20MA／60MA／近一月漲幅），
    僅將過關標的送進精算引擎補抓籌碼與新聞，避免限流與逾時。
    """
    if not tickers:
        return [], 0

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
        return tickers[:max_output], 0

    if batch_df is None or batch_df.empty:
        return tickers[:max_output], 0

    is_multi = isinstance(batch_df.columns, pd.MultiIndex)
    passed = []
    valid_count = 0

    for tk in tickers:
        try:
            if is_multi:
                if tk not in batch_df.columns.get_level_values(0):
                    continue
                sub = batch_df[tk].dropna(subset=["Close"])
            else:
                if len(tickers) == 1:
                    sub = batch_df.dropna(subset=["Close"])
                else:
                    continue

            if len(sub) < 60:
                continue
            valid_count += 1

            close = sub["Close"]
            latest_price = float(close.iloc[-1])
            if np.isnan(latest_price) or latest_price <= 0 or latest_price > float(max_price):
                continue

            ma20 = float(close.rolling(20).mean().iloc[-1])
            ma60 = float(close.rolling(60).mean().iloc[-1])
            ret_20d = float((close.iloc[-1] / close.iloc[-21] - 1) * 100)

            if np.isnan(ma20) or np.isnan(ma60) or np.isnan(ret_20d):
                continue

            is_long_uptrend = latest_price > ma60
            near_support = (ma20 * 0.98) <= latest_price <= (ma20 * 1.05)
            is_stealth = 0 < ret_20d <= 15

            if stealth_only:
                if is_long_uptrend and near_support and is_stealth:
                    dist_ma20 = abs((latest_price - ma20) / ma20)
                    passed.append((tk, dist_ma20))
            else:
                priority = 0 if (is_long_uptrend and near_support) else (1 if is_long_uptrend else 2)
                dist_ma20 = abs((latest_price - ma20) / ma20)
                passed.append((tk, priority * 10 + dist_ma20))
        except Exception:
            continue

    passed.sort(key=lambda x: x[1])
    return [x[0] for x in passed[:max_output]], valid_count
