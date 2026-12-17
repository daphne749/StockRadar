import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import json
import requests

DB_DECISION_HISTORY = "decision_history.json"

SECTOR_ETF_MAP = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

DEFAULT_PEERS = {
    "Technology": ["MSFT", "AAPL", "NVDA", "AVGO"],
    "Financial Services": ["JPM", "BAC", "GS", "MS"],
    "Healthcare": ["UNH", "JNJ", "LLY", "ABBV"],
    "Energy": ["XOM", "CVX", "COP", "SLB"],
    "Industrials": ["CAT", "GE", "HON", "UNP"],
    "Consumer Cyclical": ["AMZN", "TSLA", "HD", "MCD"],
    "Consumer Defensive": ["WMT", "PG", "COST", "KO"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS"],
}


def get_cached_decision_badge(ticker, history_dict):
    """供自選觀察清單表格即時顯示最新 AI 決策標籤（不額外發送 API 請求）"""
    if not history_dict or ticker not in history_dict or not history_dict[ticker]:
        return "⚪ 尚未分析"
    last = history_dict[ticker][-1]
    dec = last.get("decision", "WAIT")
    score = last.get("overall_score", "-")
    dt = last.get("date", "")
    icon_map = {
        "BUY": "🟢",
        "HOLD": "🔵",
        "WAIT": "🟡",
        "REDUCE": "🟠",
        "SELL": "🔴",
    }
    icon = icon_map.get(dec, "⚪")
    return f"{icon} {dec} ({score}分｜{dt[5:]})" if len(dt) >= 10 else f"{icon} {dec} ({score}分)"


def _safe_float(val):
    try:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        return None if np.isinf(f) or np.isnan(f) else f
    except Exception:
        return None


def _fmt(val, suffix="", prefix="", digits=2):
    f = _safe_float(val)
    if f is None:
        return "無法判斷"
    return f"{prefix}{f:,.{digits}f}{suffix}"


def _get_stmt_series(df, candidates):
    if df is None or df.empty:
        return []
    for key in candidates:
        if key in df.index:
            row = df.loc[key].dropna()
            if len(row) > 0:
                items = []
                for col_dt, val in row.items():
                    f = _safe_float(val)
                    if f is not None:
                        dt_str = col_dt.strftime("%Y-%m-%d") if hasattr(col_dt, "strftime") else str(col_dt)[:10]
                        items.append((dt_str, f))
                items.sort(key=lambda x: x[0], reverse=True)
                return items
    return []


# =========================================================
# 模組 A & B：技術分析與趨勢分析（含 Minervini / CAN SLIM）
# =========================================================
def compute_technical_and_trend(ticker, df_stock, df_bench, df_sector, sector_etf_name):
    df = df_stock.copy().dropna(subset=["Close"])
    if len(df) < 60:
        return None

    data_date = df.index[-1].strftime("%Y-%m-%d")
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    df["MA20"] = close.rolling(20).mean()
    df["MA50"] = close.rolling(50).mean()
    df["MA150"] = close.rolling(150).mean()
    df["MA200"] = close.rolling(200).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    direction = np.sign(close.diff()).fillna(0)
    df["OBV"] = (direction * vol).cumsum()
    df["Vol_MA20"] = vol.rolling(20).mean()

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    price = _safe_float(latest["Close"])
    ma20 = _safe_float(latest["MA20"])
    ma50 = _safe_float(latest["MA50"])
    ma150 = _safe_float(latest["MA150"])
    ma200 = _safe_float(latest["MA200"])
    rsi14 = _safe_float(latest["RSI14"])
    macd = _safe_float(latest["MACD"])
    macd_sig = _safe_float(latest["MACD_Signal"])
    macd_hist = _safe_float(latest["MACD_Hist"])
    atr14 = _safe_float(latest["ATR14"])

    def ma_dir(col, lookback=5):
        if len(df) <= lookback or pd.isna(df[col].iloc[-1]) or pd.isna(df[col].iloc[-1 - lookback]):
            return "無法判斷"
        diff = df[col].iloc[-1] - df[col].iloc[-1 - lookback]
        return "向上" if diff > 0 else "向下" if diff < 0 else "走平"

    ma20_dir = ma_dir("MA20", 5)
    ma50_dir = ma_dir("MA50", 10)
    ma200_dir = ma_dir("MA200", 20)

    bias_20 = ((price - ma20) / ma20 * 100) if (price and ma20) else None
    bias_50 = ((price - ma50) / ma50 * 100) if (price and ma50) else None
    bias_200 = ((price - ma200) / ma200 * 100) if (price and ma200) else None

    prev_20_high = _safe_float(high.iloc[-21:-1].max()) if len(df) >= 21 else None
    prev_20_low = _safe_float(low.iloc[-21:-1].min()) if len(df) >= 21 else None
    prev_60_high = _safe_float(high.iloc[-61:-1].max()) if len(df) >= 61 else None

    vol_ratio = (float(latest["Volume"]) / float(latest["Vol_MA20"])) if _safe_float(latest["Vol_MA20"]) else None
    is_breakout = bool(prev_20_high and price > prev_20_high)
    is_vol_breakout = bool(is_breakout and vol_ratio and vol_ratio >= 1.5)
    is_price_up_vol_shrink = bool(
        price > float(prev["Close"]) and vol_ratio is not None and vol_ratio < 0.8
    )

    obv_divergence = "無明顯背離"
    if len(df) >= 25:
        price_chg_20 = (close.iloc[-1] / close.iloc[-21] - 1) * 100
        obv_chg_20 = df["OBV"].iloc[-1] - df["OBV"].iloc[-21]
        if price_chg_20 > 5 and obv_chg_20 < 0:
            obv_divergence = "⚠️ 頂背離（價漲量能未跟上）"
        elif price_chg_20 < -5 and obv_chg_20 > 0:
            obv_divergence = "🟢 底背離（價跌籌碼暗中承接）"

    support_candidates = [x for x in [ma20, ma50, prev_20_low] if x and x <= price]
    support_level = max(support_candidates) if support_candidates else (prev_20_low or price * 0.95)
    resistance_candidates = [x for x in [prev_20_high, prev_60_high, ma50] if x and x >= price]
    resistance_level = min(resistance_candidates) if resistance_candidates else (price * 1.15)
    entry_low = round(support_level * 0.99, 2)
    entry_high = round(min(price, support_level * 1.03), 2)
    if entry_low > entry_high:
        entry_low, entry_high = round(support_level * 0.99, 2), round(support_level * 1.02, 2)

    hh_hl_status = "無法判斷"
    if len(df) >= 60:
        h2, h3 = high.iloc[-40:-20].max(), high.iloc[-20:].max()
        l2, l3 = low.iloc[-40:-20].min(), low.iloc[-20:].min()
        if h3 > h2 and l3 > l2:
            hh_hl_status = "高點與低點持續墊高（多頭結構）"
        elif h3 < h2 and l3 < l2:
            hh_hl_status = "高點與低點持續降低（空頭結構）"
        else:
            hh_hl_status = "高低點交錯（盤整／轉折過渡期）"

    if ma20 and ma50 and ma200 and price > ma20 > ma50 > ma200:
        trend_state = "上升趨勢（多頭排列）"
    elif ma20 and ma50 and ma200 and price < ma20 < ma50 < ma200:
        trend_state = "下降趨勢（空頭排列）"
    elif ma50 and ma200 and price > ma50 and price > ma200:
        trend_state = "偏多上升趨勢"
    elif ma50 and ma200 and price < ma50 and price < ma200:
        trend_state = "偏空下降趨勢"
    else:
        trend_state = "盤整趨勢"

    early_signals = []
    if ma20 and ma50 and df["MA20"].iloc[-2] >= df["MA50"].iloc[-2] and ma20 < ma50:
        early_signals.append("🔴 20MA 剛跌破 50MA（死亡交叉）")
    elif ma20 and ma50 and df["MA20"].iloc[-2] <= df["MA50"].iloc[-2] and ma20 > ma50:
        early_signals.append("🟢 20MA 剛突破 50MA（黃金交叉）")
    if price and prev_20_low and price < prev_20_low:
        early_signals.append("🔴 跌破近 20 日支撐低點")
    if macd is not None and macd_sig is not None:
        if df["MACD"].iloc[-2] >= df["MACD_Signal"].iloc[-2] and macd < macd_sig:
            early_signals.append("🟡 MACD 轉為死亡交叉（中期動能轉弱）")
        elif df["MACD"].iloc[-2] <= df["MACD_Signal"].iloc[-2] and macd > macd_sig:
            early_signals.append("🟢 MACD 轉為黃金交叉（動能轉強）")
    if "背離" in obv_divergence:
        early_signals.append(obv_divergence)
    if rsi14 is not None and rsi14 >= 75:
        early_signals.append(f"🟡 RSI(14) 達 {rsi14:.1f}，進入超買極端區域")
    elif rsi14 is not None and rsi14 <= 25:
        early_signals.append(f"🟡 RSI(14) 達 {rsi14:.1f}，進入超賣極端區域")

    def calc_rs(other_df):
        if other_df is None or other_df.empty or len(df) < 61 or len(other_df) < 61:
            return None
        s_ret = (close.iloc[-1] / close.iloc[-61] - 1) * 100
        b_close = other_df["Close"].dropna()
        if len(b_close) < 61:
            return None
        b_ret = (b_close.iloc[-1] / b_close.iloc[-61] - 1) * 100
        return float(s_ret - b_ret)

    rs_vs_market = calc_rs(df_bench)
    rs_vs_sector = calc_rs(df_sector)

    high_52w = _safe_float(high.tail(252).max())
    low_52w = _safe_float(low.tail(252).min())
    minervini_checks = {
        "股價 > 150MA 且 > 200MA": bool(ma150 and ma200 and price > ma150 and price > ma200),
        "150MA > 200MA": bool(ma150 and ma200 and ma150 > ma200),
        "200MA 趨勢向上": (ma200_dir == "向上"),
        "50MA > 150MA 且 > 200MA": bool(ma50 and ma150 and ma200 and ma50 > ma150 and ma50 > ma200),
        "股價 > 50MA": bool(ma50 and price > ma50),
        "高於 52 週低點至少 25%": bool(low_52w and price >= low_52w * 1.25),
        "距離 52 週高點 25% 以內": bool(high_52w and price >= high_52w * 0.75),
        "相對大盤強度為正": bool(rs_vs_market is not None and rs_vs_market > 0),
    }
    minervini_passed = sum(1 for v in minervini_checks.values() if v)

    tech_score = 50
    if ma20 and price > ma20: tech_score += 10
    else: tech_score -= 10
    if ma50 and price > ma50: tech_score += 10
    else: tech_score -= 10
    if ma200 and price > ma200: tech_score += 10
    else: tech_score -= 10
    if macd is not None and macd_sig is not None:
        tech_score += 8 if macd > macd_sig else -8
    if rsi14 is not None:
        if 45 <= rsi14 <= 68: tech_score += 7
        elif rsi14 > 75 or rsi14 < 30: tech_score -= 8
    if is_vol_breakout: tech_score += 10
    if is_price_up_vol_shrink: tech_score -= 6
    if "頂背離" in obv_divergence: tech_score -= 10
    elif "底背離" in obv_divergence: tech_score += 6
    if bias_20 is not None and bias_20 > 12: tech_score -= 8
    tech_score = int(np.clip(tech_score, 0, 100))

    trend_score = int(round((minervini_passed / 8) * 70))
    if "多頭結構" in hh_hl_status: trend_score += 15
    elif "空頭結構" in hh_hl_status: trend_score -= 15
    if rs_vs_market is not None:
        trend_score += 10 if rs_vs_market > 5 else (5 if rs_vs_market > 0 else -10)
    if rs_vs_sector is not None:
        trend_score += 5 if rs_vs_sector > 0 else -5
    trend_score = int(np.clip(trend_score, 0, 100))

    return {
        "data_date": data_date,
        "price": price,
        "ma20": ma20, "ma20_dir": ma20_dir,
        "ma50": ma50, "ma50_dir": ma50_dir,
        "ma200": ma200, "ma200_dir": ma200_dir,
        "rsi14": rsi14,
        "macd": macd, "macd_sig": macd_sig, "macd_hist": macd_hist,
        "obv_divergence": obv_divergence,
        "vol_ratio": vol_ratio,
        "is_breakout": is_breakout,
        "is_vol_breakout": is_vol_breakout,
        "is_price_up_vol_shrink": is_price_up_vol_shrink,
        "bias_20": bias_20, "bias_50": bias_50, "bias_200": bias_200,
        "support": support_level,
        "resistance": resistance_level,
        "entry_range": (entry_low, entry_high),
        "atr14": atr14,
        "trend_state": trend_state,
        "hh_hl_status": hh_hl_status,
        "early_signals": early_signals,
        "rs_vs_market": rs_vs_market,
        "rs_vs_sector": rs_vs_sector,
        "sector_etf_name": sector_etf_name,
        "minervini_checks": minervini_checks,
        "minervini_passed": minervini_passed,
        "tech_score": tech_score,
        "trend_score": trend_score,
    }


# =========================================================
# 模組 C：基本面分析
# =========================================================
def compute_fundamentals(ticker, stock, info, is_tw, get_tw_monthly_revenue_fn=None):
    try: q_inc = stock.quarterly_income_stmt
    except Exception: q_inc = None
    try: q_cf = stock.quarterly_cashflow
    except Exception: q_cf = None
    try: q_bs = stock.quarterly_balance_sheet
    except Exception: q_bs = None

    rev_series = _get_stmt_series(q_inc, ["Total Revenue", "Operating Revenue"])
    eps_series = _get_stmt_series(q_inc, ["Diluted EPS", "Basic EPS"])
    gp_series = _get_stmt_series(q_inc, ["Gross Profit"])
    op_series = _get_stmt_series(q_inc, ["Operating Income", "EBIT"])
    fcf_series = _get_stmt_series(q_cf, ["Free Cash Flow"])
    ocf_series = _get_stmt_series(q_cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    debt_series = _get_stmt_series(q_bs, ["Total Debt", "Long Term Debt"])
    cash_series = _get_stmt_series(q_bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])

    stmt_date = rev_series[0][0] if rev_series else "無法判斷"

    rev_qoq, rev_yoy, prev_rev_yoy = None, None, None
    if len(rev_series) >= 2 and rev_series[1][1] != 0:
        rev_qoq = (rev_series[0][1] - rev_series[1][1]) / abs(rev_series[1][1]) * 100
    if len(rev_series) >= 5 and rev_series[4][1] != 0:
        rev_yoy = (rev_series[0][1] - rev_series[4][1]) / abs(rev_series[4][1]) * 100
    elif _safe_float(info.get("revenueGrowth")) is not None:
        rev_yoy = _safe_float(info.get("revenueGrowth")) * 100
    if len(rev_series) >= 6 and rev_series[5][1] != 0:
        prev_rev_yoy = (rev_series[1][1] - rev_series[5][1]) / abs(rev_series[5][1]) * 100

    eps_yoy = None
    if len(eps_series) >= 5 and eps_series[4][1] > 0:
        eps_yoy = (eps_series[0][1] - eps_series[4][1]) / abs(eps_series[4][1]) * 100
    elif _safe_float(info.get("earningsGrowth")) is not None:
        eps_yoy = _safe_float(info.get("earningsGrowth")) * 100

    gm_now = (gp_series[0][1] / rev_series[0][1] * 100) if (gp_series and rev_series and rev_series[0][1]) else (
        _safe_float(info.get("grossMargins")) * 100 if _safe_float(info.get("grossMargins")) is not None else None
    )
    gm_prev = (gp_series[1][1] / rev_series[1][1] * 100) if (len(gp_series) >= 2 and len(rev_series) >= 2 and rev_series[1][1]) else None

    opm_now = (op_series[0][1] / rev_series[0][1] * 100) if (op_series and rev_series and rev_series[0][1]) else (
        _safe_float(info.get("operatingMargins")) * 100 if _safe_float(info.get("operatingMargins")) is not None else None
    )
    opm_prev = (op_series[1][1] / rev_series[1][1] * 100) if (len(op_series) >= 2 and len(rev_series) >= 2 and rev_series[1][1]) else None

    fcf_now = fcf_series[0][1] if fcf_series else _safe_float(info.get("freeCashflow"))
    ocf_now = ocf_series[0][1] if ocf_series else _safe_float(info.get("operatingCashflow"))
    debt_now = debt_series[0][1] if debt_series else _safe_float(info.get("totalDebt"))
    cash_now = cash_series[0][1] if cash_series else _safe_float(info.get("totalCash"))
    debt_to_equity = _safe_float(info.get("debtToEquity"))

    tw_rev_info = None
    if is_tw and get_tw_monthly_revenue_fn:
        code = ticker.replace(".TW", "").replace(".TWO", "")
        tw_rev_info = get_tw_monthly_revenue_fn(code)

    eps_revision_str = "無法判斷（免費公開資料庫無此項目）"
    try:
        rev_df = stock.eps_revisions
        if rev_df is not None and not rev_df.empty and "upLast30days" in rev_df.columns and "downLast30days" in rev_df.columns:
            up_30 = int(rev_df["upLast30days"].iloc[0])
            down_30 = int(rev_df["downLast30days"].iloc[0])
            if up_30 > down_30:
                eps_revision_str = f"上修趨勢（近 30 日上修 {up_30} 次 / 下修 {down_30} 次）"
            elif down_30 > up_30:
                eps_revision_str = f"下修趨勢（近 30 日上修 {up_30} 次 / 下修 {down_30} 次）"
            elif up_30 == 0 and down_30 == 0:
                eps_revision_str = "近 30 日無明顯修正"
            else:
                eps_revision_str = f"多空分歧（上修 {up_30} 次 / 下修 {down_30} 次）"
    except Exception:
        pass

    deteriorating_flags, slowing_flags, improving_flags = 0, 0, 0
    if rev_yoy is not None:
        if rev_yoy >= 15: improving_flags += 1
        elif rev_yoy < 0: deteriorating_flags += 2
        elif prev_rev_yoy is not None and rev_yoy < prev_rev_yoy - 5: slowing_flags += 1
    if eps_yoy is not None:
        if eps_yoy >= 15: improving_flags += 1
        elif eps_yoy < -10: deteriorating_flags += 2
    if gm_now is not None and gm_prev is not None:
        if gm_now >= gm_prev: improving_flags += 1
        elif gm_now < gm_prev - 2: deteriorating_flags += 1
    if fcf_now is not None:
        if fcf_now > 0: improving_flags += 1
        else: deteriorating_flags += 2
    if "下修趨勢" in eps_revision_str:
        deteriorating_flags += 1

    if rev_yoy is None and eps_yoy is None and gm_now is None:
        fund_status = "無法判斷（財報資料不足）"
        fund_score = None
    else:
        if deteriorating_flags >= 4:
            fund_status = "4. 原本投資邏輯已經改變（獲利與現金流同步轉弱）"
        elif deteriorating_flags >= 2:
            fund_status = "3. 基本面出現惡化"
        elif slowing_flags >= 1 and improving_flags <= 2:
            fund_status = "2. 基本面成長趨緩"
        else:
            fund_status = "1. 基本面持續改善"

        score = 55
        if rev_yoy is not None:
            score += 15 if rev_yoy > 20 else (8 if rev_yoy > 5 else (-15 if rev_yoy < 0 else 0))
        if eps_yoy is not None:
            score += 15 if eps_yoy > 20 else (8 if eps_yoy > 5 else (-15 if eps_yoy < 0 else 0))
        if opm_now is not None:
            score += 10 if opm_now > 20 else (5 if opm_now > 10 else -10)
        if fcf_now is not None:
            score += 10 if fcf_now > 0 else -15
        if debt_now is not None and cash_now is not None:
            score += 5 if cash_now >= debt_now else (-8 if debt_now > cash_now * 2.5 else 0)
        fund_score = int(np.clip(score, 0, 100))

    return {
        "stmt_date": stmt_date,
        "source": "FinMind（月營收）+ Yahoo Finance（季報/財報）" if is_tw else "Yahoo Finance（SEC 財報資料）",
        "rev_yoy": rev_yoy, "rev_qoq": rev_qoq, "eps_yoy": eps_yoy,
        "gm_now": gm_now, "gm_prev": gm_prev,
        "opm_now": opm_now, "opm_prev": opm_prev,
        "fcf_now": fcf_now, "ocf_now": ocf_now,
        "debt_now": debt_now, "cash_now": cash_now, "debt_to_equity": debt_to_equity,
        "tw_rev_info": tw_rev_info,
        "eps_revision": eps_revision_str,
        "guidance_note": "無法判斷（需查閱最新官方新聞稿／法說會簡報）",
        "fund_status": fund_status,
        "fund_score": fund_score,
    }


# =========================================================
# 模組 D：估值分析
# =========================================================
def compute_valuation(ticker, info, tech, fund, peer_tickers):
    fwd_pe = _safe_float(info.get("forwardPE"))
    trailing_pe = _safe_float(info.get("trailingPE"))
    peg = _safe_float(info.get("pegRatio"))
    if peg is None and fwd_pe and fund.get("eps_yoy") and fund["eps_yoy"] > 0:
        peg = fwd_pe / fund["eps_yoy"]

    mkt_cap = _safe_float(info.get("marketCap"))
    fcf_ttm = _safe_float(info.get("freeCashflow"))
    p_fcf = (mkt_cap / fcf_ttm) if (mkt_cap and fcf_ttm and fcf_ttm > 0) else None

    peer_rows, peer_fwd_pes = [], []
    for pt in peer_tickers[:4]:
        pt = pt.strip().upper()
        if not pt or pt == ticker:
            continue
        try:
            p_info = yf.Ticker(pt).info
            p_fpe = _safe_float(p_info.get("forwardPE"))
            p_peg = _safe_float(p_info.get("pegRatio"))
            if p_fpe and p_fpe > 0:
                peer_fwd_pes.append(p_fpe)
            peer_rows.append({
                "代號": pt,
                "Forward PE": _fmt(p_fpe),
                "PEG": _fmt(p_peg),
                "營益率": _fmt(_safe_float(p_info.get("operatingMargins")) * 100 if _safe_float(p_info.get("operatingMargins")) is not None else None, "%")
            })
        except Exception:
            continue

    peer_avg_pe = float(np.mean(peer_fwd_pes)) if peer_fwd_pes else None

    fwd_eps = _safe_float(info.get("forwardEps"))
    fair_range = None
    if fwd_eps and fwd_eps > 0:
        base_pe = peer_avg_pe if (peer_avg_pe and 10 <= peer_avg_pe <= 35) else 20.0
        fair_range = (round(fwd_eps * base_pe * 0.85, 2), round(fwd_eps * base_pe * 1.15, 2))

    priced_in_note = "無法判斷"
    if fwd_pe is not None:
        if (peg is not None and peg > 2.2) or fwd_pe > 35:
            priced_in_note = "偏高：目前股價已大幅提前反映未來成長預期"
        elif (peg is not None and peg < 1.2) or fwd_pe < 18:
            priced_in_note = "合理偏低：估值具安全邊際，尚未過度透支成長"
        else:
            priced_in_note = "中性合理：估值大致符合市場成長預期"

    price = tech["price"]
    stop_ref = tech["support"] * 0.97
    target_low = max(tech["resistance"], price * 1.15)
    target_high = max(fair_range[1] if fair_range else price * 1.25, price * 1.25)
    risk_dist = max(price - stop_ref, price * 0.03)
    reward_dist = max(target_high - price, 0)
    rr_ratio = reward_dist / risk_dist if risk_dist > 0 else None

    if fwd_pe is None and p_fcf is None:
        val_score = None
    else:
        score = 55
        if fwd_pe is not None:
            if fwd_pe < 15: score += 20
            elif fwd_pe <= 25: score += 10
            elif fwd_pe <= 35: score -= 5
            else: score -= 20
        if peg is not None:
            if peg < 1.2: score += 15
            elif peg <= 2.0: score += 5
            else: score -= 15
        if peer_avg_pe and fwd_pe:
            score += 8 if fwd_pe < peer_avg_pe else -8
        if p_fcf is not None:
            score += 8 if p_fcf < 25 else (-10 if p_fcf > 50 else 0)
        val_score = int(np.clip(score, 0, 100))

    return {
        "fwd_pe": fwd_pe, "trailing_pe": trailing_pe, "peg": peg, "p_fcf": p_fcf,
        "hist_val_note": "無法判斷（免費資料庫未提供完整歷史估值序列）",
        "peer_avg_pe": peer_avg_pe, "peer_rows": peer_rows,
        "priced_in_note": priced_in_note, "fair_range": fair_range,
        "target_range": (round(target_low, 2), round(target_high, 2)),
        "rr_ratio": rr_ratio, "val_score": val_score,
    }


# =========================================================
# 模組 E：風險分析（嚴格區分固定成本停損與移動停利）
# =========================================================
def compute_risk(ticker, stock, df_stock, df_bench, tech, holding_cost=0.0):
    close = df_stock["Close"].dropna()
    price = tech["price"]
    atr14 = tech["atr14"]

    tail_1y = close.tail(252)
    roll_max = tail_1y.cummax()
    max_dd_1y = float(((tail_1y / roll_max) - 1).min() * 100)
    ann_vol = float(tail_1y.pct_change().dropna().std() * np.sqrt(252) * 100) if len(tail_1y) > 20 else None
    atr_pct = (atr14 / price * 100) if (atr14 and price) else None
    support_dist_pct = ((price - tech["support"]) / price * 100) if tech["support"] else None
    avg_dollar_vol = float((df_stock["Close"] * df_stock["Volume"]).tail(20).mean())

    market_regime = "無法判斷"
    if df_bench is not None and len(df_bench) >= 200:
        b_close = df_bench["Close"].dropna()
        b_ma50 = b_close.rolling(50).mean().iloc[-1]
        b_ma200 = b_close.rolling(200).mean().iloc[-1]
        b_now = b_close.iloc[-1]
        if b_now > b_ma200 and b_ma50 > b_ma200:
            market_regime = "多頭市場（大盤站穩 200MA）"
        elif b_now < b_ma200 and b_ma50 < b_ma200:
            market_regime = "空頭市場（大盤位於 200MA 下方）"
        else:
            market_regime = "盤整／震盪市場"

    next_earnings = "無法判斷（資料庫未公布）"
    try:
        cal = stock.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
            ed = cal["Earnings Date"][0]
            next_earnings = ed.strftime("%Y-%m-%d") if hasattr(ed, "strftime") else str(ed)[:10]
    except Exception:
        pass

    if holding_cost > 0:
        fixed_stop_loss = round(holding_cost * 0.92, 2)
        fixed_stop_note = f"固定成本停損（買入成本 {holding_cost:.2f} 下緣 -8%）：{fixed_stop_loss:.2f}"
    else:
        fixed_stop_loss = round(min(tech["support"] * 0.97, price - (2 * atr14 if atr14 else price * 0.07)), 2)
        fixed_stop_note = f"新倉初始停損參考（支撐下方 3% 或 2×ATR）：{fixed_stop_loss:.2f}"

    recent_20_high = float(df_stock["High"].tail(20).max())
    trailing_stop = round(max(tech["ma20"] * 0.98 if tech["ma20"] else 0, recent_20_high - (2.5 * atr14 if atr14 else recent_20_high * 0.08)), 2)
    trailing_stop_note = f"移動停利線（20MA 防守 / 高點回落 2.5×ATR，僅用於鎖住獲利）：{trailing_stop:.2f}"

    risk_score = 70
    if ann_vol is not None:
        if ann_vol > 55: risk_score -= 20
        elif ann_vol > 35: risk_score -= 10
        elif ann_vol < 22: risk_score += 10
    if max_dd_1y < -35: risk_score -= 15
    elif max_dd_1y < -20: risk_score -= 8
    if "空頭" in market_regime: risk_score -= 15
    elif "多頭" in market_regime: risk_score += 8
    if support_dist_pct is not None and support_dist_pct < 1.5:
        risk_score -= 8
    risk_score = int(np.clip(risk_score, 0, 100))

    return {
        "max_dd_1y": max_dd_1y, "ann_vol": ann_vol, "atr_pct": atr_pct,
        "support_dist_pct": support_dist_pct, "avg_dollar_vol": avg_dollar_vol,
        "market_regime": market_regime, "next_earnings": next_earnings,
        "fixed_stop_loss": fixed_stop_loss, "fixed_stop_note": fixed_stop_note,
        "trailing_stop": trailing_stop, "trailing_stop_note": trailing_stop_note,
        "risk_score": risk_score,
    }


# =========================================================
# 模組 2：AI 決策引擎（衝突感知）
# =========================================================
def run_decision_engine(tech, fund, val, risk, is_holding=False, holding_cost=0.0):
    t_s, tr_s, f_s, v_s, r_s = tech["tech_score"], tech["trend_score"], fund["fund_score"], val["val_score"], risk["risk_score"]

    weights = [("tech", t_s, 0.25), ("trend", tr_s, 0.25), ("fund", f_s, 0.25), ("val", v_s, 0.12), ("risk", r_s, 0.13)]
    valid = [(k, s, w) for k, s, w in weights if s is not None]
    total_w = sum(w for _, _, w in valid)
    overall_score = int(round(sum(s * w for _, s, w in valid) / total_w)) if total_w > 0 else 50

    conflict_msg = None
    tech_avg = (t_s + tr_s) / 2
    if f_s is not None:
        if tech_avg >= 68 and f_s <= 45:
            conflict_msg = (
                f"⚠️ **訊號衝突（技術強、基本面弱）**：技術/趨勢面平均 {tech_avg:.0f} 分，但基本面僅 {f_s} 分（{fund['fund_status']}）。"
                "股價上漲可能由資金題材推動而非獲利支撐，不以平均分數掩蓋矛盾，應降級觀望或嚴控部位。"
            )
        elif tech_avg <= 42 and f_s >= 70:
            conflict_msg = (
                f"⚠️ **訊號衝突（基本面佳、技術破線）**：基本面達 {f_s} 分（{fund['fund_status']}），但技術/趨勢面僅 {tech_avg:.0f} 分。"
                "可能遭遇大盤拖累或市場提前反映未知利空，禁止左側盲目接刀，須等待技術面止跌站回均線。"
            )

    price = tech["price"]
    breach_fixed_stop = is_holding and holding_cost > 0 and price <= risk["fixed_stop_loss"]
    breach_trailing = is_holding and holding_cost > 0 and price > holding_cost and price <= risk["trailing_stop"]
    fund_broken = ("惡化" in fund["fund_status"]) or ("改變" in fund["fund_status"])

    if is_holding:
        if breach_fixed_stop or (fund_broken and tech_avg < 45):
            decision = "SELL"
            reason = "觸及固定成本停損線，或基本面惡化合併技術面轉空，優先執行本金保護。"
        elif breach_trailing or (conflict_msg and tech_avg < 50) or (tech["bias_20"] is not None and tech["bias_20"] > 18):
            decision = "REDUCE"
            reason = "觸及移動停利防守、乖離過大或訊號出現分歧，建議先減碼鎖住部分獲利並降低曝險。"
        elif tech_avg >= 68 and (f_s is None or f_s >= 60) and (v_s is None or v_s >= 45) and r_s >= 50 and not conflict_msg:
            decision = "HOLD"
            reason = "趨勢與基本面同步支持，續抱並以移動停利線作為防守基準。"
        else:
            decision = "HOLD"
            reason = "目前尚無明確賣出或減碼條件，維持持有並持續追蹤關鍵支撐與財報變化。"
    else:
        if conflict_msg:
            decision = "WAIT"
            reason = "技術面與基本面存在明顯矛盾，不符合高勝率共振進場條件，維持觀望。"
        elif tech_avg >= 70 and (f_s is not None and f_s >= 65) and (v_s is None or v_s >= 45) and r_s >= 50 and (tech["bias_20"] is None or tech["bias_20"] <= 10):
            decision = "BUY"
            reason = "技術面、趨勢結構、基本面與風險評估同步共振，且乖離未過度擴大，具備進場條件。"
        else:
            decision = "WAIT"
            reason = "尚未同時滿足技術支撐、基本面成長與合理風險報酬比，暫不強迫進場，等待更佳切入點。"

    dt, fdt = tech["data_date"], fund["stmt_date"]
    positives, negatives = [], []

    if tech["minervini_passed"] >= 6:
        positives.append(f"【趨勢｜{dt}】通過 Minervini 趨勢模板 {tech['minervini_passed']}/8 項，呈現「{tech['trend_state']}」。")
    elif tech["minervini_passed"] <= 3:
        negatives.append(f"【趨勢｜{dt}】僅通過 Minervini 模板 {tech['minervini_passed']}/8 項，處於「{tech['trend_state']}」。")
    if tech["is_vol_breakout"]:
        positives.append(f"【技術｜{dt}】放量突破近 20 日整理區間（量比 {_fmt(tech['vol_ratio'])} 倍）。")
    if tech["is_price_up_vol_shrink"]:
        negatives.append(f"【技術｜{dt}】出現價漲量縮現象（量比 {_fmt(tech['vol_ratio'])} 倍），追價動能偏弱。")
    if tech["rs_vs_market"] is not None:
        if tech["rs_vs_market"] > 3:
            positives.append(f"【相對強度｜{dt}】近 60 日表現領先大盤 +{tech['rs_vs_market']:.1f}%。")
        elif tech["rs_vs_market"] < -3:
            negatives.append(f"【相對強度｜{dt}】近 60 日表現落後大盤 {tech['rs_vs_market']:.1f}%。")
    if fund["rev_yoy"] is not None:
        if fund["rev_yoy"] >= 10:
            positives.append(f"【基本面｜{fdt}】營收年增率達 +{fund['rev_yoy']:.1f}%，{fund['fund_status']}。")
        elif fund["rev_yoy"] < 0:
            negatives.append(f"【基本面｜{fdt}】營收年增率轉負（{fund['rev_yoy']:.1f}%），需求動能轉弱。")
    if fund["fcf_now"] is not None:
        if fund["fcf_now"] > 0:
            positives.append(f"【現金流｜{fdt}】最新季度自由現金流為正（{fund['fcf_now']/1e6:,.1f} 百萬），具備自我造血能力。")
        else:
            negatives.append(f"【現金流｜{fdt}】最新季度自由現金流為負（{fund['fcf_now']/1e6:,.1f} 百萬），需留意資金消耗。")
    if val["fwd_pe"] is not None:
        if val["fwd_pe"] < 20:
            positives.append(f"【估值｜{dt}】Forward PE 為 {val['fwd_pe']:.1f} 倍，估值具備安全邊際。")
        elif val["fwd_pe"] > 35:
            negatives.append(f"【估值｜{dt}】Forward PE 高達 {val['fwd_pe']:.1f} 倍，股價已提前反映高度成長預期。")
    if risk["ann_vol"] is not None and risk["ann_vol"] > 45:
        negatives.append(f"【風險｜{dt}】年化波動率達 {risk['ann_vol']:.1f}%，單日震盪幅度偏高。")
    for sig in tech["early_signals"]:
        if "🔴" in sig or "⚠️" in sig: negatives.append(f"【訊號｜{dt}】{sig}")
        elif "🟢" in sig: positives.append(f"【訊號｜{dt}】{sig}")

    while len(positives) < 3:
        positives.append("無其他額外顯著正面訊號（依現有可查證數據）。")
    while len(negatives) < 3:
        negatives.append("無其他額外顯著負面訊號（仍須持續追蹤財報與大盤風險）。")

    next_eval_days = 3 if decision in ("SELL", "REDUCE") else (5 if tech["early_signals"] else 14)
    next_eval_date = (datetime.date.today() + datetime.timedelta(days=next_eval_days)).strftime("%Y-%m-%d")

    return {
        "decision": decision, "decision_reason": reason, "overall_score": overall_score,
        "conflict_msg": conflict_msg, "top3_pos": positives[:3], "top3_neg": negatives[:3],
        "next_event": f"下次財報日：{risk['next_earnings']}；關鍵支撐防守：{_fmt(tech['support'])}",
        "next_eval_date": f"{next_eval_date}（或觸及停損／突破整理區間時提前重評）",
    }


# =========================================================
# 模組 3：訊號變化偵測
# =========================================================
def detect_signal_changes(prev_snap, curr_snap):
    if not prev_snap:
        return None
    changes = []
    if prev_snap.get("ma20_above_ma50") is True and curr_snap.get("ma20_above_ma50") is False:
        changes.append(("20MA 跌破 50MA", "由多頭排列轉為死亡交叉", "趨勢改變"))
    elif prev_snap.get("ma20_above_ma50") is False and curr_snap.get("ma20_above_ma50") is True:
        changes.append(("20MA 突破 50MA", "由空轉多黃金交叉", "趨勢改變"))

    p_old, p_new = prev_snap.get("price"), curr_snap.get("price")
    if p_old and p_new:
        pct = (p_new - p_old) / p_old * 100
        if abs(pct) >= 5:
            kind = "趨勢改變" if abs(pct) >= 10 else "短期雜訊（待量能確認）"
            changes.append(("股價變動", f"自 {p_old:.2f} 變動至 {p_new:.2f}（{pct:+.1f}%）", kind))

    r_old, r_new = prev_snap.get("rsi14"), curr_snap.get("rsi14")
    if r_new is not None and (r_new >= 75 or r_new <= 25) and (r_old is None or (25 < r_old < 75)):
        changes.append(("RSI(14) 進入極端區", f"自 {_fmt(r_old)} 變動至 {r_new:.1f}", "短期雜訊（留意過熱或反彈）"))

    if not prev_snap.get("is_vol_breakout") and curr_snap.get("is_vol_breakout"):
        changes.append(("放量突破整理區間", "新出現放量突破訊號", "趨勢改變"))
    if prev_snap.get("obv_divergence") != curr_snap.get("obv_divergence") and "背離" in curr_snap.get("obv_divergence", ""):
        changes.append(("OBV 量價背離", f"轉為 {curr_snap['obv_divergence']}", "趨勢改變"))

    rev_old, rev_new = prev_snap.get("rev_yoy"), curr_snap.get("rev_yoy")
    if rev_old is not None and rev_new is not None and (rev_new - rev_old) <= -8:
        changes.append(("營收年增率明顯減速", f"自 {rev_old:.1f}% 降至 {rev_new:.1f}%（{rev_new - rev_old:+.1f}%）", "趨勢改變"))
    if (prev_snap.get("fcf_now") or 0) > 0 and (curr_snap.get("fcf_now") or 0) < 0:
        changes.append(("自由現金流轉負", "最新季報自由現金流由正轉負", "趨勢改變"))

    return {
        "prev_date": prev_snap.get("date", "未知"),
        "prev_decision": prev_snap.get("decision", "未知"),
        "curr_decision": curr_snap.get("decision"),
        "decision_changed": prev_snap.get("decision") != curr_snap.get("decision"),
        "changes": changes,
    }


# =========================================================
# 模組 6：歷史回測與驗證（排除前視偏誤 + 成本滑價）
# =========================================================
def run_historical_backtest(df_stock, df_bench, fee_pct=0.15, slippage_pct=0.10):
    df = df_stock.copy().dropna(subset=["Open", "Close", "High", "Low", "Volume"])
    if len(df) < 260:
        return None

    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    df["Vol_MA20"] = df["Volume"].rolling(20).mean()
    df["High_20_prev"] = df["High"].rolling(20).max().shift(1)

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    df["RSI14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    raw_buy = (
        (df["Close"] > df["MA50"]) &
        (df["MA50"] > df["MA200"]) &
        (
            ((df["Close"] >= df["MA20"] * 0.98) & (df["Close"] <= df["MA20"] * 1.04) & (df["RSI14"] >= 45)) |
            ((df["Close"] > df["High_20_prev"]) & (df["Volume"] > df["Vol_MA20"] * 1.3))
        )
    )
    raw_sell = (df["Close"] < df["MA20"] * 0.97) | (df["MA20"] < df["MA50"])

    buy_exec = raw_buy.shift(1).fillna(False)
    sell_exec = raw_sell.shift(1).fillna(False)

    regime_series = pd.Series("盤整", index=df.index)
    if df_bench is not None and len(df_bench) >= 200:
        b = df_bench["Close"].dropna().reindex(df.index, method="ffill")
        b_ma50 = b.rolling(50).mean()
        b_ma200 = b.rolling(200).mean()
        regime_series = pd.Series(
            np.where((b > b_ma200) & (b_ma50 > b_ma200), "多頭",
            np.where((b < b_ma200) & (b_ma50 < b_ma200), "空頭", "盤整")),
            index=df.index
        )

    cost_rate = (fee_pct + slippage_pct) / 100.0
    in_pos, entry_price, entry_date, entry_regime = False, 0.0, None, "盤整"
    trades, equity = [], [1.0]
    bh_start_price = float(df["Open"].iloc[200])

    for i in range(200, len(df)):
        dt, op, cl, prev_cl = df.index[i], float(df["Open"].iloc[i]), float(df["Close"].iloc[i]), float(df["Close"].iloc[i - 1])
        if not in_pos and buy_exec.iloc[i]:
            in_pos = True
            entry_price = op * (1 + cost_rate)
            entry_date = dt
            entry_regime = regime_series.iloc[i]
            equity.append(equity[-1] * (cl / entry_price))
        elif in_pos:
            if sell_exec.iloc[i] or (op <= entry_price * 0.92):
                exit_price = op * (1 - cost_rate)
                ret_pct = (exit_price / entry_price - 1) * 100
                trades.append({
                    "進場日": entry_date.strftime("%Y-%m-%d"),
                    "出場日": dt.strftime("%Y-%m-%d"),
                    "市場環境": entry_regime,
                    "報酬率(%)": round(ret_pct, 2),
                })
                equity.append(equity[-1] * (exit_price / prev_cl))
                in_pos = False
            else:
                equity.append(equity[-1] * (cl / prev_cl))
        else:
            equity.append(equity[-1])

    eq_series = pd.Series(equity[1:], index=df.index[200:])
    bh_series = df["Close"].iloc[200:] / bh_start_price

    strat_total_ret = (eq_series.iloc[-1] - 1) * 100
    bh_total_ret = (bh_series.iloc[-1] - 1) * 100
    strat_mdd = float(((eq_series / eq_series.cummax()) - 1).min() * 100)
    bh_mdd = float(((bh_series / bh_series.cummax()) - 1).min() * 100)

    strat_daily, bh_daily = eq_series.pct_change().dropna(), bh_series.pct_change().dropna()
    strat_sharpe = float((strat_daily.mean() / strat_daily.std()) * np.sqrt(252)) if strat_daily.std() > 0 else 0.0
    bh_sharpe = float((bh_daily.mean() / bh_daily.std()) * np.sqrt(252)) if bh_daily.std() > 0 else 0.0

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        wins = trades_df[trades_df["報酬率(%)"] > 0]["報酬率(%)"]
        losses = trades_df[trades_df["報酬率(%)"] <= 0]["報酬率(%)"]
        win_rate = len(wins) / len(trades_df) * 100
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0

        regime_summary = []
        for reg in ["多頭", "空頭", "盤整"]:
            sub = trades_df[trades_df["市場環境"] == reg]
            if len(sub) > 0:
                rw = len(sub[sub["報酬率(%)"] > 0]) / len(sub) * 100
                regime_summary.append({
                    "市場環境": reg, "交易次數": len(sub),
                    "勝率(%)": round(rw, 1), "平均報酬(%)": round(float(sub["報酬率(%)"].mean()), 2),
                })
            else:
                regime_summary.append({"市場環境": reg, "交易次數": 0, "勝率(%)": "無交易", "平均報酬(%)": "無交易"})
    else:
        win_rate, avg_win, avg_loss, regime_summary = 0.0, 0.0, 0.0, []

    return {
        "period": f"{df.index[200].strftime('%Y-%m-%d')} ～ {df.index[-1].strftime('%Y-%m-%d')}",
        "trade_count": len(trades_df), "win_rate": win_rate, "avg_win": avg_win, "avg_loss": avg_loss,
        "strat_total_ret": strat_total_ret, "bh_total_ret": bh_total_ret,
        "strat_mdd": strat_mdd, "bh_mdd": bh_mdd,
        "strat_sharpe": strat_sharpe, "bh_sharpe": bh_sharpe,
        "improved_risk_adj": (strat_sharpe > bh_sharpe and abs(strat_mdd) < abs(bh_mdd)),
        "regime_summary": regime_summary, "trades_df": trades_df,
        "equity_df": pd.DataFrame({"策略淨值(含成本滑價)": eq_series, "買進持有(Buy & Hold)": bh_series}),
    }


def call_gemini_decision_brief(api_key, payload):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    prompt = f"""
你是嚴謹的專業投資決策分析師，請根據以下已驗證的 JSON 數據，以台灣繁體中文撰寫精簡且具執行價值的投資決策備忘錄。
嚴格規範：
1. 不可編造任何 JSON 中未出現的數字；缺失項目維持「無法判斷」。
2. 必須明確分段區分：【已公布事實】、【分析師預估】、【AI 推論與執行建議】。
3. 若存在技術面與基本面衝突，必須深入剖析背後可能原因，絕不可掩蓋矛盾。
4. 不可出現自動下單承諾。

分析數據 JSON：
{json.dumps(payload, ensure_ascii=False, indent=2)}
"""
    try:
        res = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=30)
        if res.status_code == 200:
            return res.json()["candidates"][0]["content"]["parts"][0]["text"]
        return f"⚠️ AI 連線失敗（狀態碼 {res.status_code}）。"
    except Exception as e:
        return f"⚠️ 呼叫 AI 失敗：{e}"


# =========================================================
# 嵌入式主介面：直接整合進「台股波段雷達」與「美股波段雷達」
# =========================================================
def render_watchlist_decision_panel(
    market_key,
    watchlist_tickers,
    user_config,
    load_json_sync,
    save_json_sync,
    send_discord_msg,
    tw_stock_names,
    get_tw_monthly_revenue_fn,
):
    is_tw_market = (market_key == "TW")
    st.subheader(f"🧠 自選觀察清單・AI 投資決策中心（{'台股' if is_tw_market else '美股'}）")
    st.caption("從上方自選清單挑選標的，整合技術、趨勢、基本面、估值與風險進行決策評估（未經您確認絕不自動下單）。")

    if "decision_history" not in st.session_state:
        st.session_state["decision_history"] = load_json_sync(DB_DECISION_HISTORY, {})

    if not watchlist_tickers:
        st.info("請先在上方自選觀察清單新增股票，即可在此執行 AI 投資決策分析。")
        return

    def _format_option(tk):
        if is_tw_market:
            code = tk.replace(".TW", "").replace(".TWO", "")
            nm = tw_stock_names.get(code, "")
            return f"{tk} {nm}".strip()
        return tk

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1.6, 1.4])
        with c1:
            selected_ticker = st.selectbox(
                "選擇自選清單標的",
                options=watchlist_tickers,
                format_func=_format_option,
                key=f"dc_{market_key}_select",
            )

        # 若該標的已在監控規則中設定過持股狀態與成本，自動作為參考提示
        alert_ref = user_config.get(selected_ticker, {}) if isinstance(user_config, dict) else {}
        default_pos_idx = 1 if alert_ref.get("status") == "holding" else 0
        default_cost = float(alert_ref.get("cost", 0.0))

        with c2:
            pos_status = st.selectbox(
                "部位狀態",
                ["尚未持有（評估進場）", "已持有（評估續抱／減碼／停損）"],
                index=default_pos_idx,
                key=f"dc_{market_key}_pos_{selected_ticker}",
            )
        with c3:
            holding_cost = st.number_input(
                "買入成本（空手填 0）",
                min_value=0.0,
                step=1.0,
                value=default_cost,
                key=f"dc_{market_key}_cost_{selected_ticker}",
            )

        with st.expander("⚙️ 進階選項（同業比較代號 / Gemini API Key）", expanded=False):
            ca1, ca2 = st.columns(2)
            with ca1:
                custom_peers = st.text_input(
                    "同產業比較代號（逗號分隔，留空自動帶入）",
                    placeholder="例如: 2317.TW, 2308.TW" if is_tw_market else "例如: AMD, AVGO, TSM",
                    key=f"dc_{market_key}_peers",
                )
            with ca2:
                gemini_key = st.text_input(
                    "Gemini API Key（選填，產出深度決策備忘錄）",
                    type="password",
                    key=f"dc_{market_key}_gemini",
                )

        run_btn = st.button(
            f"🚀 對 {_format_option(selected_ticker)} 執行 AI 投資決策分析",
            type="primary",
            use_container_width=True,
            key=f"dc_{market_key}_run",
        )

    result_state_key = f"last_dc_result_{market_key}"

    if run_btn and selected_ticker:
        ticker = selected_ticker.strip().upper()
        is_tw = ticker.endswith(".TW") or ticker.endswith(".TWO")
        is_holding = "已持有" in pos_status

        with st.spinner(f"正在對 {_format_option(ticker)} 執行五維度決策分析與歷史回測..."):
            stock = yf.Ticker(ticker)
            df_stock = stock.history(period="5y")
            if df_stock is None or df_stock.empty or len(df_stock.dropna(subset=["Close"])) < 60:
                st.error(f"❌ 無法取得 {ticker} 足夠的歷史股價資料，請確認代號是否正確。")
                return

            try:
                info = stock.info or {}
            except Exception:
                info = {}

            bench_ticker = "^TWII" if is_tw else "^GSPC"
            df_bench = yf.Ticker(bench_ticker).history(period="5y")

            sector = info.get("sector", "")
            sector_etf = SECTOR_ETF_MAP.get(sector) if not is_tw else None
            df_sector = yf.Ticker(sector_etf).history(period="1y") if sector_etf else None

            tech = compute_technical_and_trend(ticker, df_stock.tail(400), df_bench.tail(400), df_sector, sector_etf or "無對應 ETF")
            if not tech:
                st.error("❌ 技術指標計算失敗，資料筆數不足。")
                return

            fund = compute_fundamentals(ticker, stock, info, is_tw, get_tw_monthly_revenue_fn)
            if custom_peers.strip():
                peer_list = [x.strip().upper() for x in custom_peers.split(",") if x.strip()]
            else:
                peer_list = DEFAULT_PEERS.get(sector, []) if not is_tw else []

            val = compute_valuation(ticker, info, tech, fund, peer_list)
            risk = compute_risk(ticker, stock, df_stock, df_bench, tech, holding_cost=holding_cost if is_holding else 0.0)
            dec = run_decision_engine(tech, fund, val, risk, is_holding=is_holding, holding_cost=holding_cost)

            history_all = st.session_state["decision_history"]
            ticker_hist = history_all.get(ticker, [])
            prev_snap = ticker_hist[-1] if ticker_hist else None

            curr_snap = {
                "date": tech["data_date"],
                "analyzed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "decision": dec["decision"],
                "overall_score": dec["overall_score"],
                "price": round(tech["price"], 2),
                "ma20_above_ma50": bool(tech["ma20"] and tech["ma50"] and tech["ma20"] > tech["ma50"]),
                "rsi14": round(tech["rsi14"], 2) if tech["rsi14"] is not None else None,
                "is_vol_breakout": tech["is_vol_breakout"],
                "obv_divergence": tech["obv_divergence"],
                "rev_yoy": round(fund["rev_yoy"], 2) if fund["rev_yoy"] is not None else None,
                "fcf_now": fund["fcf_now"],
            }
            change_report = detect_signal_changes(prev_snap, curr_snap)

            if ticker_hist and ticker_hist[-1].get("date") == curr_snap["date"]:
                ticker_hist[-1] = curr_snap
            else:
                ticker_hist.append(curr_snap)
            history_all[ticker] = ticker_hist[-20:]
            st.session_state["decision_history"] = history_all
            _, sync_msg = save_json_sync(DB_DECISION_HISTORY, history_all)

            st.session_state[result_state_key] = {
                "ticker": ticker, "is_tw": is_tw, "info": info,
                "tech": tech, "fund": fund, "val": val, "risk": risk,
                "dec": dec, "change_report": change_report,
                "df_stock": df_stock, "df_bench": df_bench,
                "sync_msg": sync_msg, "gemini_key": gemini_key,
            }
            st.rerun()

    res = st.session_state.get(result_state_key)
    if not res:
        return

    ticker = res["ticker"]
    tech, fund, val, risk, dec = res["tech"], res["fund"], res["val"], res["risk"], res["dec"]
    code_clean = ticker.replace(".TW", "").replace(".TWO", "")
    stock_title = f"{ticker} {tw_stock_names.get(code_clean, '')}".strip() if res["is_tw"] else f"{ticker} ({res['info'].get('shortName', '')})"

    color_map = {"BUY": "#00cc96", "HOLD": "#3b82f6", "WAIT": "#f59e0b", "REDUCE": "#f97316", "SELL": "#ef4444"}
    badge_color = color_map.get(dec["decision"], "#6b7280")

    st.markdown(f"""
    <div style="border-left: 6px solid {badge_color}; background-color: #1e1e1e; padding: 16px; border-radius: 10px; margin-bottom: 14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <h4 style="margin:0;">{stock_title}</h4>
            <span style="background:{badge_color}; color:#fff; padding:5px 14px; border-radius:20px; font-weight:bold;">
                最新決策：{dec['decision']}（{dec['overall_score']} / 100）
            </span>
        </div>
        <p style="margin-top:8px; margin-bottom:6px; color:#e5e7eb;"><b>決策核心理由：</b>{dec['decision_reason']}</p>
        <small style="color:#9ca3af;">📅 股價基準日：{tech['data_date']}（Yahoo Finance）｜📄 財報期別：{fund['stmt_date']}（{fund['source']}）｜☁️ {res['sync_msg']}</small>
    </div>
    """, unsafe_allow_html=True)

    if dec["conflict_msg"]:
        st.error(dec["conflict_msg"])

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("整體評分", f"{dec['overall_score']}")
    s2.metric("技術面", f"{tech['tech_score']}")
    s3.metric("趨勢面", f"{tech['trend_score']}")
    s4.metric("基本面", f"{fund['fund_score']}" if fund["fund_score"] is not None else "無法判斷")
    s5.metric("估值面", f"{val['val_score']}" if val["val_score"] is not None else "無法判斷")
    s6.metric("風險可控度", f"{risk['risk_score']}")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("最新收盤價", _fmt(tech["price"]))
    p2.metric("建議進場區間", f"{tech['entry_range'][0]} ～ {tech['entry_range'][1]}")
    p3.metric("固定成本／初始停損", _fmt(risk["fixed_stop_loss"]))
    p4.metric("獲利目標區間", f"{val['target_range'][0]} ～ {val['target_range'][1]}")

    st.info(f"🗓️ **下一個觀察事件**：{dec['next_event']} ｜ 🔄 **建議下次重評**：{dec['next_eval_date']}")

    cp, cn = st.columns(2)
    with cp:
        st.markdown("**✅ 最重要的三個正面訊號**")
        for item in dec["top3_pos"]:
            st.markdown(f"- {item}")
    with cn:
        st.markdown("**⚠️ 最重要的三個負面訊號**")
        for item in dec["top3_neg"]:
            st.markdown(f"- {item}")

    chg = res["change_report"]
    if chg:
        with st.expander(f"📡 訊號變化偵測（比對前次：{chg['prev_date']}，前次決策：{chg['prev_decision']}）", expanded=chg["decision_changed"]):
            if chg["changes"]:
                for idx, (metric_name, mag, kind) in enumerate(chg["changes"], 1):
                    st.markdown(f"**{idx}. 變化指標**：{metric_name} ｜ **幅度**：{mag} ｜ **性質判讀**：{kind}")
                if chg["decision_changed"]:
                    st.warning(f"🔄 **決策已更新**：由 **{chg['prev_decision']}** 變更為 **{chg['curr_decision']}**。")
                else:
                    st.success(f"📌 **維持原決策**：目前維持 **{chg['curr_decision']}**，避免因短期雜訊頻繁切換。")
            else:
                st.success("✅ 與前次紀錄相比，關鍵技術與基本面指標無重大變化。")

    if st.button("📲 將此決策報告推播至 Discord", use_container_width=True, key=f"dc_{market_key}_push"):
        dc_text = (
            f"**🧠 AI 投資決策報告｜{stock_title} ({tech['data_date']})**\n"
            f"• **最新決策**：**{dec['decision']}**（整體評分 {dec['overall_score']}/100）\n"
            f"• **五維評分**：技術 {tech['tech_score']}｜趨勢 {tech['trend_score']}｜基本面 {fund['fund_score'] or '無法判斷'}｜估值 {val['val_score'] or '無法判斷'}｜風險 {risk['risk_score']}\n"
            f"• **基本面狀態**：{fund['fund_status']}\n"
            f"• **操作價位**：現價 {_fmt(tech['price'])}｜進場 {tech['entry_range'][0]}~{tech['entry_range'][1]}｜固定停損 {_fmt(risk['fixed_stop_loss'])}｜移動停利 {_fmt(risk['trailing_stop'])}\n"
            f"• **核心理由**：{dec['decision_reason']}"
        )
        ok, msg = send_discord_msg(dc_text)
        if ok: st.success("✅ 已成功推播至 Discord！")
        else: st.error(f"❌ 推播失敗：{msg}")

    with st.expander("🔍 展開完整五維度分析、歷史回測與決策紀錄", expanded=False):
        sub_a, sub_b, sub_c, sub_d, sub_e, sub_bt, sub_hist = st.tabs([
            "A. 技術", "B. 趨勢", "C. 基本面", "D. 估值", "E. 風險", "📊 歷史回測", "🕒 紀錄"
        ])

        with sub_a:
            st.table(pd.DataFrame([
                {"指標": "20MA / 方向 / 乖離率", "數值與判讀": f"{_fmt(tech['ma20'])} / {tech['ma20_dir']} / {_fmt(tech['bias_20'], '%')}"},
                {"指標": "50MA / 方向 / 乖離率", "數值與判讀": f"{_fmt(tech['ma50'])} / {tech['ma50_dir']} / {_fmt(tech['bias_50'], '%')}"},
                {"指標": "200MA / 方向 / 乖離率", "數值與判讀": f"{_fmt(tech['ma200'])} / {tech['ma200_dir']} / {_fmt(tech['bias_200'], '%')}"},
                {"指標": "RSI (14)", "數值與判讀": _fmt(tech["rsi14"])},
                {"指標": "MACD / Signal / 柱狀體", "數值與判讀": f"{_fmt(tech['macd'])} / {_fmt(tech['macd_sig'])} / {_fmt(tech['macd_hist'])}"},
                {"指標": "OBV 與量能結構", "數值與判讀": f"{tech['obv_divergence']}（量比 {_fmt(tech['vol_ratio'])} 倍）"},
                {"指標": "整理突破與量價", "數值與判讀": f"突破20日區間：{'是' if tech['is_breakout'] else '否'}｜放量突破：{'是' if tech['is_vol_breakout'] else '否'}｜價漲量縮：{'是' if tech['is_price_up_vol_shrink'] else '否'}"},
                {"指標": "支撐位 / 壓力位", "數值與判讀": f"支撐 {_fmt(tech['support'])} ｜ 壓力 {_fmt(tech['resistance'])}"},
            ]))

        with sub_b:
            st.markdown(f"**趨勢**：{tech['trend_state']} ｜ **高低點結構**：{tech['hh_hl_status']}")
            st.markdown(f"**相對大盤強度（60日）**：{_fmt(tech['rs_vs_market'], '%')} ｜ **相對產業 ETF（{tech['sector_etf_name']}）**：{_fmt(tech['rs_vs_sector'], '%')}")
            st.table(pd.DataFrame([{"Minervini 檢核項目": k, "結果": "✅ 符合" if v else "❌ 未符合"} for k, v in tech["minervini_checks"].items()]))

        with sub_c:
            st.markdown(f"**基本面狀態**：**{fund['fund_status']}**（期別：{fund['stmt_date']}｜來源：{fund['source']}）")
            if fund["tw_rev_info"]:
                r_tw = fund["tw_rev_info"]
                st.success(f"🇹🇼 FinMind 最新月營收（{r_tw['最新期別']}）：{r_tw['月營收(億)']} 億元｜年增率 {r_tw['營收年增率(%)']}%")
            st.table(pd.DataFrame([
                {"項目": "營收成長率（YoY / QoQ）", "數值": f"YoY {_fmt(fund['rev_yoy'], '%')} / QoQ {_fmt(fund['rev_qoq'], '%')}"},
                {"項目": "EPS 年增率", "數值": _fmt(fund["eps_yoy"], "%")},
                {"項目": "毛利率（最新 / 前期）", "數值": f"{_fmt(fund['gm_now'], '%')} / {_fmt(fund['gm_prev'], '%')}"},
                {"項目": "營益率（最新 / 前期）", "數值": f"{_fmt(fund['opm_now'], '%')} / {_fmt(fund['opm_prev'], '%')}"},
                {"項目": "自由現金流 / 營運現金流", "數值": f"{_fmt(fund['fcf_now']/1e6 if fund['fcf_now'] else None, ' 百萬')} / {_fmt(fund['ocf_now']/1e6 if fund['ocf_now'] else None, ' 百萬')}"},
                {"項目": "總負債 / 現金 / 負債權益比", "數值": f"{_fmt(fund['debt_now']/1e6 if fund['debt_now'] else None, ' 百萬')} / {_fmt(fund['cash_now']/1e6 if fund['cash_now'] else None, ' 百萬')} / {_fmt(fund['debt_to_equity'], '%')}"},
                {"項目": "分析師 EPS 預估修正（預估）", "數值": fund["eps_revision"]},
                {"項目": "公司財測與展望", "數值": fund["guidance_note"]},
            ]))

        with sub_d:
            st.table(pd.DataFrame([
                {"估值項目": "Forward PE / Trailing PE", "數值與解讀": f"{_fmt(val['fwd_pe'])} / {_fmt(val['trailing_pe'])}"},
                {"估值項目": "PEG / Price to FCF", "數值與解讀": f"{_fmt(val['peg'])} / {_fmt(val['p_fcf'])}"},
                {"估值項目": "歷史估值區間比較", "數值與解讀": val["hist_val_note"]},
                {"估值項目": "合理估值區間（估算）", "數值與解讀": f"{val['fair_range'][0]} ～ {val['fair_range'][1]}" if val["fair_range"] else "無法判斷"},
                {"估值項目": "提前反映評估（AI 推論）", "數值與解讀": val["priced_in_note"]},
                {"估值項目": "預期報酬風險比（R/R）", "數值與解讀": f"{val['rr_ratio']:.2f} 倍" if val["rr_ratio"] is not None else "無法判斷"},
            ]))
            if val["peer_rows"]:
                st.table(pd.DataFrame(val["peer_rows"]))

        with sub_e:
            st.markdown(f"- **固定成本停損**：{risk['fixed_stop_note']}")
            st.markdown(f"- **移動停利防守**：{risk['trailing_stop_note']}")
            st.table(pd.DataFrame([
                {"風險項目": "近一年最大回撤", "數值": _fmt(risk["max_dd_1y"], "%")},
                {"風險項目": "年化波動率 / ATR(14) 佔比", "數值": f"{_fmt(risk['ann_vol'], '%')} / {_fmt(risk['atr_pct'], '%')}"},
                {"風險項目": "距離關鍵支撐幅度", "數值": _fmt(risk["support_dist_pct"], "%")},
                {"風險項目": "近 20 日均成交額", "數值": _fmt(risk["avg_dollar_vol"]/1e6, " 百萬")},
                {"風險項目": "市場整體趨勢", "數值": risk["market_regime"]},
                {"風險項目": "下次財報公布日", "數值": risk["next_earnings"]},
            ]))

        with sub_bt:
            cb1, cb2 = st.columns(2)
            with cb1:
                fee_pct = st.number_input("單邊交易成本（%）", value=0.30 if res["is_tw"] else 0.05, step=0.05, key=f"bt_{market_key}_fee")
            with cb2:
                slip_pct = st.number_input("單邊滑價（%）", value=0.10, step=0.05, key=f"bt_{market_key}_slip")
            bt = run_historical_backtest(res["df_stock"], res["df_bench"], fee_pct=fee_pct, slippage_pct=slip_pct)
            if not bt:
                st.warning("歷史股價不足 260 個交易日，無法回測。")
            else:
                st.caption(f"回測區間：{bt['period']}｜總交易次數：{bt['trade_count']} 次（T 日訊號、T+1 日開盤成交，無前視偏誤）")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("策略勝率", f"{bt['win_rate']:.1f}%")
                m2.metric("平均獲利 / 虧損", f"+{bt['avg_win']:.1f}% / {bt['avg_loss']:.1f}%")
                m3.metric("策略總報酬", f"{bt['strat_total_ret']:.1f}%", delta=f"{bt['strat_total_ret'] - bt['bh_total_ret']:+.1f}% vs B&H")
                m4.metric("策略最大回撤", f"{bt['strat_mdd']:.1f}%", delta=f"B&H {bt['bh_mdd']:.1f}%")
                st.markdown(
                    f"**Sharpe Ratio**：策略 **{bt['strat_sharpe']:.2f}** vs 買進持有 **{bt['bh_sharpe']:.2f}** → "
                    + ("✅ **有效改善風險調整後報酬**" if bt["improved_risk_adj"] else "⚠️ **未顯著優於單純買進持有**")
                )
                st.line_chart(bt["equity_df"])
                if bt["regime_summary"]:
                    st.table(pd.DataFrame(bt["regime_summary"]))

        with sub_hist:
            hist_list = st.session_state["decision_history"].get(ticker, [])
            if hist_list:
                st.dataframe(pd.DataFrame(hist_list)[::-1], use_container_width=True, hide_index=True)
            else:
                st.info("尚無歷史紀錄。")

    if res["gemini_key"]:
        with st.expander("🤖 Gemini AI 深度決策備忘錄（區分事實／預估／推論）", expanded=True):
            with st.spinner("正在撰寫深度決策備忘錄..."):
                brief_payload = {
                    "ticker": stock_title,
                    "decision": dec,
                    "technical": {k: tech[k] for k in ["data_date", "price", "ma20", "ma50", "ma200", "rsi14", "obv_divergence", "trend_state", "minervini_passed", "early_signals"]},
                    "fundamental": {k: fund[k] for k in ["stmt_date", "rev_yoy", "rev_qoq", "eps_yoy", "gm_now", "opm_now", "fcf_now", "eps_revision", "fund_status"]},
                    "valuation": {k: val[k] for k in ["fwd_pe", "peg", "p_fcf", "priced_in_note", "rr_ratio"]},
                    "risk": {k: risk[k] for k in ["max_dd_1y", "ann_vol", "market_regime", "fixed_stop_note", "trailing_stop_note", "next_earnings"]},
                }
                st.markdown(call_gemini_decision_brief(res["gemini_key"], brief_payload))
