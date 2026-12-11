"""Streamlit dashboard: Sector Breakout Scanner.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import math
import os
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import requests
import streamlit as st

from core.data import fetch_30m_ohlcv, fetch_all_time_highs, fetch_daily_ohlcv, fetch_latest_quote, fetch_ohlcv, truncate_frames, get_fund_info
import core.etfs as etfs
import core.indicators as ind
import core.stocks as stocks
from core.etfs import MARKETS, LOAD_ERRORS
from core.scoring import score_sector, breakout_snapshot, imminence_snapshot, score_snapshot, lifecycle_stage, PRIMARY_ORDER, mtf_supertrend_all, ST_COMBOS, supertrend_reversal, _frames_back, ST_LOOKBACK, SCALE_OUT_T1_PCT
from core.patterns import detect_breakout_retest
import core.ipos as ipos
import core.alerts as alertmod
import core.flows as flows
import core.rotation as rotation
import core.trend_entry as trend_entry
import core.options as optmod

st.set_page_config(page_title="Sector Breakout Scanner", layout="wide", page_icon="📈")


@st.cache_data(ttl=21600, show_spinner=False)
def cached_fund_info(ticker: str) -> dict:
    return get_fund_info(ticker)


@st.cache_data(ttl=21600, show_spinner=False)
def cached_recent_ipos(within_days: int) -> list[dict]:
    """Fetch recent NSE IPOs from the official NSE API (cached 6h)."""
    return ipos.fetch_recent_ipos(within_days)


@st.cache_data(ttl=900, show_spinner=False)
def cached_last_price(ticker: str) -> float | None:
    """Latest daily close for a ticker (cached 15 min), or None."""
    try:
        d = fetch_ohlcv(ticker).get("1d", pd.DataFrame())
        return float(d["Close"].iloc[-1]) if not d.empty else None
    except Exception:
        return None


def tradingview_url(ticker: str) -> str:
    """Build a TradingView chart URL. NSE tickers (.NS) map to the NSE exchange."""
    if ticker.upper().endswith(".NS"):
        return f"https://www.tradingview.com/chart/?symbol=NSE:{ticker[:-3].upper()}"
    return f"https://www.tradingview.com/chart/?symbol={ticker.upper()}"


def ipo_closes_since(ticker: str, listing_date) -> "pd.Series | None":
    """Daily closes for an IPO since its listing date (cached), or None."""
    d = cached_ohlcv(ticker).get("1d", pd.DataFrame())
    if d is None or d.empty or "Close" not in d:
        return None
    s = d["Close"].dropna()
    try:
        s = s[s.index >= pd.Timestamp(listing_date)]
    except Exception:
        pass
    return s if len(s) else None


def format_aum(aum, currency) -> str | None:
    if not aum:
        return None
    sym = {"USD": "$", "INR": "₹"}.get(currency, "")
    if aum >= 1e9:
        return f"{sym}{aum / 1e9:.2f}B"
    if aum >= 1e6:
        return f"{sym}{aum / 1e6:.0f}M"
    return f"{sym}{aum:,.0f}"


@st.cache_data(ttl=900, show_spinner=False)
def cached_ohlcv(ticker: str) -> dict:
    return fetch_ohlcv(ticker)


def load_frames(ticker: str) -> dict:
    return cached_ohlcv(ticker)


@st.cache_data(ttl=900, show_spinner=False)
def cached_rotation_nse_snapshot() -> dict:
    return rotation.fetch_india_etf_snapshot()


@st.cache_data(ttl=86400, show_spinner=False)
def cached_rotation_amfi_aum() -> dict:
    return rotation.fetch_amfi_scheme_aum()


@st.cache_data(ttl=21600, show_spinner=False)
def cached_rotation_us_funds(tickers: tuple[str, ...]) -> dict:
    return rotation.fetch_yahoo_fund_snapshots(list(tickers))


@st.cache_data(ttl=3600, show_spinner=False)
def cached_rotation_histories(tickers: tuple[str, ...]) -> dict:
    """Fetch price history even when an ETF has no volume data."""
    return rotation.fetch_rotation_histories(list(tickers))


def parse_tradingview_stock_csv(csv_text: str) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Convert a TradingView stock export into yfinance ticker lists by market."""
    try:
        stocks_df = pd.read_csv(StringIO(csv_text), dtype=str, skipinitialspace=True)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError,
            UnicodeDecodeError) as exc:
        return {"US": {}, "India": {}}, [f"Could not read CSV: {exc}"]

    stocks_df.columns = [str(column).strip().lstrip("\ufeff") for column in stocks_df.columns]
    if "Symbol" not in stocks_df.columns and "TV Code" not in stocks_df.columns:
        return {"US": {}, "India": {}}, [
            "CSV needs a Symbol or TV Code column (for example, NSE:RELIANCE)."
        ]

    markets = {"US": {}, "India": {}}
    skipped = 0
    for _, row in stocks_df.iterrows():
        tv_code = str(row.get("TV Code", "") or "").strip().upper()
        symbol = str(row.get("Symbol", "") or "").strip().upper()
        match = re.search(r"\b(NSE|BSE|NASDAQ|NYSE|AMEX):([A-Z0-9&.-]+)", tv_code)
        if match:
            exchange, symbol = match.groups()
        else:
            exchange = ""

        if not symbol or symbol == "NAN":
            skipped += 1
            continue
        if exchange == "NSE" or symbol.endswith(".NS"):
            market, ticker = "India", symbol.removesuffix(".NS") + ".NS"
        elif exchange == "BSE" or symbol.endswith(".BO"):
            market, ticker = "India", symbol.removesuffix(".BO") + ".BO"
        elif exchange in {"NASDAQ", "NYSE", "AMEX"}:
            market, ticker = "US", symbol
        else:
            skipped += 1
            continue

        description = str(row.get("Description", "") or "").strip()
        sector = str(row.get("Sector", "") or "").strip()
        name = description if description and description != "nan" else ticker
        if sector and sector != "nan":
            name = f"{name} · {sector}"
        markets[market][ticker] = name

    messages = []
    if skipped:
        messages.append(f"Skipped {skipped} row(s) without a supported exchange code.")
    if not any(markets.values()):
        messages.append("No supported NSE, BSE, NASDAQ, NYSE, or AMEX stocks found.")
    return markets, messages


NASDAQ_NDX_WEIGHTING_URL = "https://indexes.nasdaqomx.com/Index/WeightingData"
NIFTY100_CONSTITUENT_URLS = (
    "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_niftynext50list.csv",
)
NIFTY_MIDCAP150_CONSTITUENT_URLS = (
    "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv",
)
NIFTY_SMALLCAP250_CONSTITUENT_URLS = (
    "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv",
)
NIFTY500_CONSTITUENT_URLS = (
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
)


@st.cache_data(ttl=21600, show_spinner=False)
def nasdaq100_constituents_cached() -> dict:
    """Fetch the latest available Nasdaq-100 component list from Nasdaq."""
    today = pd.Timestamp.now(tz="America/New_York").normalize()
    latest_error = ""
    for offset in range(10):
        trade_date = (today - pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
        body = urlencode({
            "id": "NDX",
            "tradeDate": trade_date,
            "timeOfDay": "",
        }).encode()
        request = Request(
            NASDAQ_NDX_WEIGHTING_URL,
            data=body,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://indexes.nasdaqomx.com/Index/Weighting/NDX",
                "X-Requested-With": "XMLHttpRequest",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
        except (OSError, TimeoutError, json.JSONDecodeError) as exc:
            latest_error = str(exc)
            continue

        rows = payload.get("aaData") or []
        members = {
            str(row.get("Symbol", "")).strip().upper(): str(
                row.get("Name", "")).strip()
            for row in rows
            if row.get("Symbol")
        }
        if members:
            return {"members": members, "as_of": trade_date, "error": ""}
    return {
        "members": {},
        "as_of": None,
        "error": latest_error or "No recent Nasdaq-100 component data was returned.",
    }


@st.cache_data(ttl=900, show_spinner=False)
def nasdaq100_near_ath_cached(threshold_pct: float) -> dict:
    """Return Nasdaq-100 stocks trading no more than ``threshold_pct`` below ATH."""
    constituent_data = nasdaq100_constituents_cached()
    members = constituent_data.get("members") or {}
    if not members:
        return {
            "stocks": {},
            "as_of": constituent_data.get("as_of"),
            "error": constituent_data.get("error") or "Nasdaq-100 list unavailable.",
        }

    ath_data = fetch_all_time_highs(list(members))
    qualifying = {}
    for ticker, stats in ath_data.items():
        pct_from_ath = stats.get("pct_from_ath")
        if pct_from_ath is None or pct_from_ath < -threshold_pct:
            continue
        name = members.get(ticker) or ticker
        qualifying[ticker] = (
            f"{name} · Nasdaq-100 near ATH ({pct_from_ath:.1f}% from ATH)"
        )
    return {
        "stocks": qualifying,
        "as_of": constituent_data.get("as_of"),
        "error": "",
    }


def _fetch_nifty_constituents(urls: tuple[str, ...]) -> dict:
    """Fetch one or more Nifty constituent CSVs as yfinance NSE symbols."""
    members: dict[str, str] = {}
    errors = []
    for url in urls:
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urlopen(request, timeout=30) as response:
                text = response.read().decode("utf-8-sig")
            constituents = pd.read_csv(StringIO(text), dtype=str)
        except (OSError, TimeoutError, UnicodeDecodeError,
                pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            errors.append(str(exc))
            continue
        if not {"Symbol", "Company Name"}.issubset(constituents.columns):
            errors.append(f"Unexpected constituent CSV format at {url}.")
            continue
        for _, row in constituents.iterrows():
            symbol = str(row.get("Symbol", "") or "").strip().upper()
            if not symbol or symbol == "NAN":
                continue
            company = str(row.get("Company Name", "") or "").strip()
            industry = str(row.get("Industry", "") or "").strip()
            name = company if company and company != "nan" else symbol
            if industry and industry != "nan":
                name = f"{name} · {industry}"
            members[f"{symbol}.NS"] = name

    return {
        "members": members,
        "error": "; ".join(errors) if not members else "",
    }


def _nifty_near_ath(constituent_data: dict, index_name: str,
                    threshold_pct: float) -> dict:
    """Filter Nifty index constituents to stocks no more than ``threshold_pct`` below ATH."""
    members = constituent_data.get("members") or {}
    if not members:
        return {
            "stocks": {},
            "error": constituent_data.get("error") or f"{index_name} list unavailable.",
        }

    ath_data = fetch_all_time_highs(list(members))
    qualifying = {}
    for ticker, stats in ath_data.items():
        pct_from_ath = stats.get("pct_from_ath")
        if pct_from_ath is None or pct_from_ath < -threshold_pct:
            continue
        name = members.get(ticker) or ticker
        qualifying[ticker] = (
            f"{name} · {index_name} near ATH ({pct_from_ath:.1f}% from ATH)"
        )
    return {"stocks": qualifying, "error": ""}


@st.cache_data(ttl=21600, show_spinner=False)
def nifty100_constituents_cached() -> dict:
    """Fetch and combine the Nifty 50 and Nifty Next 50 constituent lists."""
    return _fetch_nifty_constituents(NIFTY100_CONSTITUENT_URLS)


@st.cache_data(ttl=21600, show_spinner=False)
def nifty_midcap150_constituents_cached() -> dict:
    """Fetch the Nifty Midcap 150 constituent list."""
    return _fetch_nifty_constituents(NIFTY_MIDCAP150_CONSTITUENT_URLS)


@st.cache_data(ttl=21600, show_spinner=False)
def nifty_smallcap250_constituents_cached() -> dict:
    """Fetch the Nifty Smallcap 250 constituent list."""
    return _fetch_nifty_constituents(NIFTY_SMALLCAP250_CONSTITUENT_URLS)


@st.cache_data(ttl=21600, show_spinner=False)
def nifty500_constituents_cached() -> dict:
    """Fetch the Nifty 500 constituent list."""
    return _fetch_nifty_constituents(NIFTY500_CONSTITUENT_URLS)


@st.cache_data(ttl=900, show_spinner=False)
def nifty100_near_ath_cached(threshold_pct: float) -> dict:
    """Return Nifty 100 stocks trading no more than ``threshold_pct`` below ATH."""
    return _nifty_near_ath(
        nifty100_constituents_cached(), "Nifty 100", threshold_pct)


@st.cache_data(ttl=900, show_spinner=False)
def nifty_midcap150_near_ath_cached(threshold_pct: float) -> dict:
    """Return Nifty Midcap 150 stocks trading no more than ``threshold_pct`` below ATH."""
    return _nifty_near_ath(
        nifty_midcap150_constituents_cached(), "Nifty Midcap 150", threshold_pct)


@st.cache_data(ttl=900, show_spinner=False)
def nifty_smallcap250_near_ath_cached(threshold_pct: float) -> dict:
    """Return Nifty Smallcap 250 stocks trading no more than ``threshold_pct`` below ATH."""
    return _nifty_near_ath(
        nifty_smallcap250_constituents_cached(), "Nifty Smallcap 250", threshold_pct)


@st.cache_data(ttl=900, show_spinner=False)
def nifty500_near_ath_cached(threshold_pct: float) -> dict:
    """Return Nifty 500 stocks trading no more than ``threshold_pct`` below ATH."""
    return _nifty_near_ath(
        nifty500_constituents_cached(), "Nifty 500", threshold_pct)


ETF_BUY_DATA_PATHS = {
    "India": Path(__file__).parent / "config" / "etf_data.csv",
    "US": Path(__file__).parent / "config" / "us_etf_data.csv",
}


def _nse_etf_symbol(value) -> str:
    """Normalize config/broker NSE ETF symbols to their Yahoo Finance ticker."""
    symbol = str(value or "").strip().upper().replace("\\", "")
    if symbol.startswith("NSE:"):
        symbol = symbol[4:]
    return symbol if symbol.endswith(".NS") else f"{symbol}.NS"


def _etf_trade_symbol(value, market: str) -> str:
    """Normalize an ETF symbol from the configured market for market data."""
    if market == "India":
        return _nse_etf_symbol(value)
    return str(value or "").strip().upper()


@st.cache_data(show_spinner=False)
def load_etf_buy_universe(market: str) -> list[dict]:
    """Load the explicitly configured ETF universe and its categories."""
    data_path = ETF_BUY_DATA_PATHS.get(market)
    if data_path is None:
        return []
    try:
        frame = pd.read_csv(data_path)
    except (OSError, pd.errors.ParserError):
        return []
    columns = {str(c).strip().lower(): c for c in frame.columns}
    if "symbol" not in columns or "category" not in columns:
        return []
    rows = []
    for _, row in frame.iterrows():
        yf = _etf_trade_symbol(row[columns["symbol"]], market)
        if not yf or yf == ".NS":
            continue
        rows.append({
            "symbol": yf[:-3] if market == "India" else yf,
            "yf": yf,
            "category": str(row[columns["category"]]).strip() or "Uncategorized",
        })
    return rows


@st.cache_data(ttl=900, show_spinner=False)
def etf_buy_stats_cached(ticker: str) -> dict | None:
    """Return one-day, 30-calendar-day, and daily-volume ETF screen inputs."""
    daily = fetch_daily_ohlcv(ticker)
    if daily.empty or len(daily) < 22 or not {"Close", "Volume"}.issubset(daily.columns):
        return None
    close = daily["Close"].astype(float).dropna()
    if len(close) < 2:
        return None
    as_of = pd.Timestamp(close.index[-1])
    old = close.loc[close.index <= as_of - pd.Timedelta(days=30)]
    if old.empty:
        return None
    price = float(close.iloc[-1])
    previous = float(close.iloc[-2])
    month_start = float(old.iloc[-1])
    return {
        "price": price,
        "daily_change": round((price / previous - 1) * 100, 2),
        "monthly_change": round((price / month_start - 1) * 100, 2),
        "volume": float(daily["Volume"].iloc[-1]),
        "as_of": as_of.strftime("%Y-%m-%d"),
    }


@st.cache_data(ttl=900, show_spinner=False)
def supertrend_performance_cached(ticker: str) -> dict | None:
    """Return live-quote daily and one-calendar-month change for Supertrend rows."""
    daily = load_frames(ticker).get("1d", pd.DataFrame())
    if daily.empty or "Close" not in daily.columns:
        return None
    close = daily["Close"].astype(float).dropna()
    if len(close) < 2:
        return None
    as_of = pd.Timestamp(close.index[-1])
    one_month_ago = close.loc[close.index <= as_of - pd.DateOffset(months=1)]
    if one_month_ago.empty:
        return None
    quote = fetch_latest_quote(ticker)
    price = quote.get("last_price") or float(close.iloc[-1])
    previous_close = quote.get("previous_close") or float(close.iloc[-2])
    return {
        "daily_change": round((price / previous_close - 1) * 100, 2),
        "monthly_change": round((price / float(one_month_ago.iloc[-1]) - 1) * 100, 2),
        "as_of": as_of.strftime("%Y-%m-%d"),
    }


@st.cache_data(ttl=900, show_spinner=False)
def bollinger_midpoint_cached(ticker: str, timeframe: str) -> dict | None:
    """Return the latest 20-period Bollinger midpoint for an entry timeframe."""
    candles = (fetch_30m_ohlcv(ticker) if timeframe == "30m"
               else load_frames(ticker).get(timeframe, pd.DataFrame()))
    if candles.empty or len(candles) < 20 or "Close" not in candles.columns:
        return None
    mid, _, _, _ = ind.bollinger(candles["Close"].astype(float), window=20)
    value = mid.iloc[-1]
    if pd.isna(value):
        return None
    return {
        "midpoint": float(value),
        "as_of": pd.Timestamp(candles.index[-1]).strftime("%Y-%m-%d %H:%M"),
    }


@st.cache_data(ttl=900, show_spinner=False)
def preferred_buy_zone_cached(ticker: str) -> dict | None:
    """Return a normal-pullback buy zone from daily support and mean reversion.

    The lower edge is the recent five-day daily low. The upper edge is the
    nearest valid daily or four-hour EMA20 above that support, capped at half a
    daily ATR so a stale moving average cannot create an impractically wide zone.
    Current price is Within the band, Near when up to half a daily ATR above it,
    Far beyond that, and Below when it has fallen through the lower edge.
    """
    frames = load_frames(ticker)
    daily = frames.get("1d", pd.DataFrame())
    four_hour = frames.get("4h", pd.DataFrame())
    required = {"High", "Low", "Close"}
    if (len(daily) < 20 or len(four_hour) < 20
            or not required.issubset(daily.columns)
            or "Close" not in four_hour.columns):
        return None

    daily_close = daily["Close"].astype(float)
    daily_low = daily["Low"].astype(float)
    four_hour_close = four_hour["Close"].astype(float)
    lower = float(daily_low.tail(5).min())
    daily_atr = float(ind.atr(
        daily["High"].astype(float), daily_low, daily_close).iloc[-1])
    if pd.isna(daily_atr) or daily_atr <= 0:
        return None

    mean_reversion_levels = [
        float(ind.ema(daily_close, 20).iloc[-1]),
        float(ind.ema(four_hour_close, 20).iloc[-1]),
    ]
    valid_levels = [
        level for level in mean_reversion_levels
        if not pd.isna(level) and level >= lower
    ]
    upper = min(valid_levels) if valid_levels else lower + 0.5 * daily_atr
    upper = min(upper, lower + 0.5 * daily_atr)
    if upper <= lower:
        upper = lower + min(0.25 * daily_atr, max(lower * 0.0025, 0.01))

    price = float(daily_close.iloc[-1])
    if price < lower:
        position = "🔵 Below"
    elif price <= upper:
        position = "🟢 Within"
    elif price <= upper + 0.5 * daily_atr:
        position = "🟡 Near"
    else:
        position = "🔴 Far"

    return {
        "lower": round(lower, 2),
        "upper": round(upper, 2),
        "sizing_price": round(upper, 2),
        "position": position,
        "as_of": pd.Timestamp(daily.index[-1]).strftime("%Y-%m-%d"),
    }


@st.cache_data(ttl=900, show_spinner=False)
def rsi_cached(ticker: str, timeframe: str) -> float | None:
    """Return the latest 14-period RSI for a selected timeframe."""
    frame = load_frames(ticker).get(timeframe, pd.DataFrame())
    if frame.empty or len(frame) < 14 or "Close" not in frame.columns:
        return None
    value = ind.rsi(frame["Close"].astype(float)).iloc[-1]
    return round(float(value), 1) if pd.notna(value) else None


@st.cache_data(ttl=900, show_spinner=False)
def macd_coil_cached(ticker: str, timeframe: str) -> dict | None:
    """Score a near-zero MACD base followed by a bullish confirmation cross."""
    frame = load_frames(ticker).get(timeframe, pd.DataFrame())
    required = {"High", "Low", "Close"}
    if frame.empty or len(frame) < 36 or not required.issubset(frame.columns):
        return None

    close = frame["Close"].astype(float)
    macd_line, signal_line, histogram = ind.macd(close)
    atr = ind.atr(frame["High"].astype(float), frame["Low"].astype(float), close)
    values = pd.DataFrame({
        "close": close,
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram,
        "atr": atr,
    }).dropna()
    if len(values) < 9 or (values["atr"].tail(9) <= 0).any():
        return None

    base = values.iloc[-9:-1]
    current = values.iloc[-1]
    zero_atr = base[["macd", "signal"]].abs().max(axis=1) / base["atr"]
    spread_atr = (base["macd"] - base["signal"]).abs() / base["atr"]
    base_coil = (zero_atr <= 0.35) & (spread_atr <= 0.12)
    coil_days = int(base_coil.sum())
    overlap_bars = int((spread_atr <= 0.12).sum())

    zero_score = (1 - zero_atr / 0.35).clip(0, 1).mean() * 100
    spread_score = (1 - spread_atr / 0.12).clip(0, 1).mean() * 100
    base_score = base_coil.mean() * 100
    recent = values.tail(4)
    crosses = (
        (recent["macd"] > recent["signal"])
        & (recent["macd"].shift(1) <= recent["signal"].shift(1))
    )
    recent_cross_up = bool(crosses.iloc[1:].any())
    histogram_positive = current["histogram"] > 0
    histogram_rising = current["histogram"] > values["histogram"].iloc[-2]
    confirmation_score = 20 if recent_cross_up else 0
    histogram_score = 15 if histogram_positive and histogram_rising else (
        8 if histogram_positive or histogram_rising else 0)
    score = round(
        0.25 * zero_score + 0.25 * spread_score + 0.40 * base_score
        + confirmation_score + histogram_score)
    score = min(score, 100)

    current_near_zero = max(abs(current["macd"]), abs(current["signal"])) / current["atr"] <= 0.35
    if coil_days >= 6 and recent_cross_up and histogram_positive and histogram_rising:
        status = "Confirmed up-cross"
    elif coil_days >= 6:
        status = "Coiling - await cross"
    elif recent_cross_up and histogram_positive:
        status = "Up-cross - weak base"
    else:
        status = "No confirmation"
    return {
        "score": score,
        "coil_days": coil_days,
        "overlap_bars": overlap_bars,
        "status": status,
        "detail": (
            f"{status} | {'Near 0' if current_near_zero else 'Away from 0'} "
            f"| Base {coil_days}/8 | Overlap {overlap_bars}/8"),
        "display": (
            f"{score} | {status} | {'Near 0' if current_near_zero else 'Away from 0'} "
            f"| Base {coil_days}/8 | Overlap {overlap_bars}/8"),
    }


MACD_REVERSAL_STATUS_RANK = {
    "Reversal up-cross confirmed": 4,
    "Up-cross - momentum fading": 3,
    "Up-cross above zero": 2,
    "Up-cross aged over 10 bars": 2,
    "Histogram turning - await cross": 1,
    "No reversal confirmation": 1,
}


@st.cache_data(ttl=900, show_spinner=False)
def macd_reversal_cached(ticker: str, timeframe: str,
                         lower_timeframe: str | None) -> dict | None:
    """Score a MACD up-cross as confirmation of a bearish-trend reversal.

    Unlike the near-zero coil score, a cross well below zero is not penalised:
    after a downtrend MACD is normally negative, and a bullish cross below the
    zero line is the classic early reversal signal. Points: MACD above its signal
    after an up-cross within the latest 3 bars (30) or 11 bars (20), histogram
    positive and rising (20, or 10 for one of the two), histogram rising for
    3+ bars (15), lower-timeframe MACD above its signal (10), the cross
    happening below zero (10), and MACD/signal overlapping on the preceding
    eight anchor bars (up to 15).
    """
    frame = load_frames(ticker).get(timeframe, pd.DataFrame())
    required = {"High", "Low", "Close"}
    if frame.empty or len(frame) < 36 or not required.issubset(frame.columns):
        return None

    close = frame["Close"].astype(float)
    macd_line, signal_line, histogram = ind.macd(close)
    atr = ind.atr(frame["High"].astype(float), frame["Low"].astype(float), close)
    values = pd.DataFrame({
        "macd": macd_line, "signal": signal_line, "histogram": histogram,
        "atr": atr,
    }).dropna()
    if len(values) < 10 or (values["atr"].tail(9) <= 0).any():
        return None

    base = values.iloc[-9:-1]
    overlap_bars = int(
        ((base["macd"] - base["signal"]).abs() / base["atr"] <= 0.12).sum())
    overlap_score = round(15 * overlap_bars / 8)

    # Bars since MACD last crossed above its signal, while it is still above.
    above = values["macd"] > values["signal"]
    cross_age = None
    if above.iloc[-1]:
        below_positions = [i for i, flag in enumerate(above) if not flag]
        if below_positions:
            cross_age = len(above) - 1 - (below_positions[-1] + 1)
    recent_cross_up = cross_age is not None and cross_age <= 10
    cross_below_zero = bool(
        recent_cross_up and values["macd"].iloc[-1 - cross_age] < 0)

    hist = values["histogram"]
    histogram_positive = hist.iloc[-1] > 0
    histogram_rising = hist.iloc[-1] > hist.iloc[-2]
    rising_bars = 0
    for i in range(len(hist) - 1, 0, -1):
        if hist.iloc[i] <= hist.iloc[i - 1] or rising_bars >= 9:
            break
        rising_bars += 1

    lower_above_signal = None
    if lower_timeframe:
        lower = load_frames(ticker).get(lower_timeframe, pd.DataFrame())
        if not lower.empty and len(lower) >= 36 and "Close" in lower.columns:
            lower_macd, lower_signal, _ = ind.macd(lower["Close"].astype(float))
            if not (pd.isna(lower_macd.iloc[-1]) or pd.isna(lower_signal.iloc[-1])):
                lower_above_signal = bool(lower_macd.iloc[-1] > lower_signal.iloc[-1])

    score = (
        (30 if recent_cross_up and cross_age <= 2 else 20 if recent_cross_up else 0)
        + (20 if histogram_positive and histogram_rising else (
            10 if histogram_positive or histogram_rising else 0))
        + (15 if rising_bars >= 3 else 0)
        + (10 if lower_above_signal else 0)
        + (10 if cross_below_zero else 0)
        + overlap_score
    )

    if (recent_cross_up and cross_below_zero
            and histogram_positive and histogram_rising):
        status = "Reversal up-cross confirmed"
    elif recent_cross_up:
        status = ("Up-cross - momentum fading" if cross_below_zero
                  else "Up-cross above zero")
    elif cross_age is not None:
        status = "Up-cross aged over 10 bars"
    elif not histogram_positive and rising_bars >= 2:
        status = "Histogram turning - await cross"
    else:
        status = "No reversal confirmation"

    zero_side = "Below 0" if values["macd"].iloc[-1] < 0 else "Above 0"
    if lower_above_signal is None:
        lower_text = f"{lower_timeframe} MACD n/a" if lower_timeframe else "No lower TF"
    else:
        lower_text = (f"{lower_timeframe} MACD "
                      f"{'above' if lower_above_signal else 'below'} signal")
    cross_text = (f"Crossed {cross_age} bars ago" if cross_age
                  else "Crossed this bar" if cross_age == 0 else "No up-cross")
    detail = (f"{status} | {zero_side} | {cross_text} | Overlap {overlap_bars}/8 "
              f"| Hist up {rising_bars} bars | {lower_text}")
    return {
        "score": score,
        "status": status,
        "overlap_bars": overlap_bars,
        "detail": detail,
        "display": f"{score} | {detail}",
    }


@st.cache_data(ttl=900, show_spinner=False)
def etf_bottom_confirmation_cached(ticker: str, tfs: tuple) -> dict | None:
    """Return the bottoming checks used before averaging a bearish ETF."""
    frames = load_frames(ticker)
    daily = frames.get("1d", pd.DataFrame())
    reversal = st_reversal_tf_cached(ticker, tfs)
    if (daily.empty or len(daily) < 20 or reversal is None
            or not {"High", "Low", "Close", "Volume"}.issubset(daily.columns)):
        return None

    close = daily["Close"].astype(float)
    high = daily["High"].astype(float)
    low = daily["Low"].astype(float)
    volume = daily["Volume"].astype(float)
    price = float(close.iloc[-1])
    ema20 = float(ind.ema(close, 20).iloc[-1])
    lookback = min(len(daily), 90)
    low_window = low.iloc[-lookback:]
    anchor = len(daily) - lookback + int(low_window.values.argmin())
    avwap = float(ind.anchored_vwap(high, low, close, volume, anchor).iloc[-1])
    lower_bulls = reversal.get("stack", "").count("🟢")

    four_hour = supertrend_reversal(frames, ["4h"])
    four_hour_bull = bool(four_hour and "Bull" in (four_hour.get("trend") or ""))
    daily_bear = (
        reversal.get("anchor") == "1d"
        and "Bear" in (reversal.get("trend") or ""))
    support_reclaimed = price >= ema20 or price >= avwap
    return {
        "price": price,
        "reversal_score": reversal.get("score"),
        "daily_bear": daily_bear,
        "lower_bulls": lower_bulls,
        "four_hour_bull": four_hour_bull,
        "ema20": ema20,
        "avwap": avwap,
        "support_reclaimed": support_reclaimed,
        "daily_flip_price": reversal.get("flip_price"),
    }


@st.cache_data(ttl=900, show_spinner=False)
def st_reversal_cached(ticker: str) -> dict:
    """MTF Supertrend reversal read for any ticker (all combos), cached 15 min.
    Same data the Supertrend Reversal tab uses (``mtf_supertrend_all``)."""
    try:
        return mtf_supertrend_all(load_frames(ticker)) or {}
    except Exception:
        return {}


@st.cache_data(ttl=900, show_spinner=False)
def st_reversal_tf_cached(ticker: str, tfs: tuple) -> dict | None:
    """Supertrend reversal for the **exact** timeframe stack selected in the
    sidebar (not just the predefined MTF combos), including the score 1w/2w ago.
    Anchor = the last timeframe in ``tfs``. Returns the reversal dict or None."""
    try:
        frames = load_frames(ticker)
        cur = supertrend_reversal(frames, list(tfs))
        if cur is None:
            return None
        p1 = supertrend_reversal(_frames_back(frames, ST_LOOKBACK["1w"]), list(tfs))
        p2 = supertrend_reversal(_frames_back(frames, ST_LOOKBACK["2w"]), list(tfs))
        cur["score_1w"] = p1["score"] if p1 else None
        cur["score_2w"] = p2["score"] if p2 else None
        return cur
    except Exception:
        return None


def _tf_stack_label(tfs) -> str:
    """Human label for a timeframe stack, e.g. ('1h','2h','4h','1d') → '1h+2h+4h+1d',
    ('1d','1wk') → '1d+1w'."""
    return "+".join("1w" if t == "1wk" else str(t) for t in tfs)


@st.cache_data(ttl=3600, show_spinner=False)
def ticker_is_valid(ticker: str) -> bool:
    """Quick check that yfinance returns any recent data for a ticker."""
    try:
        frames = fetch_ohlcv(ticker)
        return not frames.get("1d", pd.DataFrame()).empty
    except Exception:
        return False


# ----------------------------- Sidebar -----------------------------
st.sidebar.title("⚙️ Scanner Settings")

if LOAD_ERRORS:
    for mkt_err, msg in LOAD_ERRORS.items():
        st.sidebar.error(f"⚠️ {mkt_err} config not loaded (using defaults):\n\n{msg}")

market_choice = st.sidebar.radio("Market", ["US", "India", "Both"], index=0)

selected_markets = ["US", "India"] if market_choice == "Both" else [market_choice]

tf_choice = st.sidebar.radio(
    "Timeframe",
    ["Blend (4h + 1D)", "Blend (4h + 1D + 1W)", "Blend (1D + 1W)",
     "1D only", "4h only", "1W only",
     "MTF 1h+2h+4h", "MTF 1h+2h+4h+1D", "MTF 1h+2h+4h+1D+1W"],
    index=7,
    help="Which timeframe(s) the breakout/exit scores are based on. "
         "1W (weekly) captures the higher-timeframe trend. The **MTF** stacks add "
         "intraday 1h/2h bars — they re-score *every* tab on those timeframes and "
         "drive the Supertrend-reversal anchor (the largest timeframe in the stack).",
)
TF_MAP = {
    "Blend (4h + 1D)": ("4h", "1d"),
    "Blend (4h + 1D + 1W)": ("4h", "1d", "1wk"),
    "Blend (1D + 1W)": ("1d", "1wk"),
    "1D only": ("1d",),
    "4h only": ("4h",),
    "1W only": ("1wk",),
    "MTF 1h+2h+4h": ("1h", "2h", "4h"),
    "MTF 1h+2h+4h+1D": ("1h", "2h", "4h", "1d"),
    "MTF 1h+2h+4h+1D+1W": ("1h", "2h", "4h", "1d", "1wk"),
}
selected_tf = TF_MAP[tf_choice]

BOLLINGER_ENTRY_TFS = {
    "30 minutes": "30m",
    "1 hour": "1h",
    "2 hours": "2h",
    "4 hours": "4h",
    "1 day": "1d",
    "1 week": "1wk",
}
BOLLINGER_TF_LABELS = {value: label for label, value in BOLLINGER_ENTRY_TFS.items()}


def bollinger_entry_timeframe_selector(key: str) -> tuple[str, str]:
    """Select an entry timeframe, defaulting to the scanner MTF anchor."""
    anchor_tf = selected_tf[-1]
    anchor_label = f"Scanner MTF anchor ({BOLLINGER_TF_LABELS[anchor_tf]})"
    choice = st.selectbox(
        "Bollinger entry timeframe",
        [anchor_label, *BOLLINGER_ENTRY_TFS],
        key=key,
        help="Uses a 20-period Bollinger middle band. The default follows the "
        "largest timeframe selected in Scanner Settings; choose 30 minutes or "
        "another listed timeframe to override it for this entry plan.",
    )
    return (
        anchor_tf if choice == anchor_label else BOLLINGER_ENTRY_TFS[choice],
        choice,
    )


# Which Supertrend-reversal combo (ST_COMBOS key) a selected timeframe maps to.
# MTF stacks map 1:1; the classic blends fall back to a sensible default so the
# Supertrend tab always has an anchor.
ST_STACK_MAP = {
    ("1h", "2h", "4h"): "1h+2h+4h",
    ("1h", "2h", "4h", "1d"): "1h+2h+4h+1d",
    ("1h", "2h", "4h", "1d", "1wk"): "1h+2h+4h+1d+1w",
}

# Optional 'as-of' date for backtesting / validating a past setup.
import datetime as _dt
backtest = st.sidebar.checkbox(
    "🕐 Score as of a past date (validate)", value=False,
    help="Truncates data to the chosen day so you can check a historical setup, "
         "then compare it to what actually happened afterward.",
)
as_of_date = None
if backtest:
    as_of_date = st.sidebar.date_input(
        "As-of date",
        value=_dt.date.today() - _dt.timedelta(days=30),
        max_value=_dt.date.today(),
    )

# Build an editable ticker list per market.
if st.sidebar.button("🔄 Load fresh lists from config files (US & India)"):
    etfs.reload()
    for _m in ("US", "India"):
        st.session_state.pop(f"list_{_m}", None)
    if etfs.LOAD_ERRORS:
        st.sidebar.error("Reloaded, but some config files had errors (see above).")
    else:
        st.sidebar.success("Reloaded US & India lists from config files.")
    st.rerun()

custom_lists: dict[str, dict] = {}
for mkt in selected_markets:
    default_map = etfs.MARKETS[mkt]["etfs"]
    default_text = "\n".join(f"{t} = {n}" for t, n in default_map.items())
    with st.sidebar.expander(f"{mkt} ETFs ({len(default_map)})", expanded=False):
        if st.button(f"↺ Reset {mkt} list to defaults", key=f"reset_{mkt}"):
            st.session_state[f"list_{mkt}"] = default_text

        # ---- Add an ETF via a simple form (processed before the text box below) ----
        with st.form(f"add_form_{mkt}", clear_on_submit=True):
            st.caption("➕ Add an ETF")
            suffix_hint = " (use .NS suffix for NSE, e.g. NIFTYBEES.NS)" if mkt == "India" else ""
            new_ticker = st.text_input(f"Ticker{suffix_hint}", key=f"add_tkr_{mkt}")
            new_name = st.text_input("Name (optional)", key=f"add_name_{mkt}")
            validate = st.checkbox("Validate ticker with yfinance", value=True, key=f"add_val_{mkt}")
            submitted = st.form_submit_button("Add ETF")

        if submitted and new_ticker.strip():
            tkr = new_ticker.strip().upper()
            name = new_name.strip() or tkr
            current = st.session_state.get(f"list_{mkt}", default_text)
            existing = {
                ln.split("=")[0].strip().upper()
                for ln in current.splitlines() if ln.strip()
            }
            if tkr in existing:
                st.warning(f"{tkr} is already in the {mkt} list.")
            elif validate and not ticker_is_valid(tkr):
                st.error(f"'{tkr}' returned no data from yfinance. Check the symbol/suffix.")
            else:
                st.session_state[f"list_{mkt}"] = current.rstrip() + f"\n{tkr} = {name}"
                st.success(f"Added {tkr} — {name}. Click 'Scan / Refresh' to include it.")

        text = st.text_area(
            f"{mkt} tickers (one per line, TICKER = Name)",
            value=default_text,
            height=180,
            key=f"list_{mkt}",
        )
    parsed = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if "=" in line:
            t, n = line.split("=", 1)
            parsed[t.strip()] = n.strip()
        else:
            parsed[line] = line
    custom_lists[mkt] = parsed

st.sidebar.markdown("---")
st.sidebar.subheader("📄 Supertrend stock-list CSV")
st.sidebar.caption(
    "Optionally add a TradingView stock export to the next scan. Supported exchange "
    "codes: NSE, BSE, NASDAQ, NYSE, and AMEX."
)
stock_csv_upload = st.sidebar.file_uploader(
    "Upload stock-list CSV", type=["csv"], key="supertrend_stock_csv_upload",
)
stock_csv_path = st.sidebar.text_input(
    "Or local CSV path",
    placeholder=r"C:\path\to\Dump of stocks.csv",
    key="supertrend_stock_csv_path",
)
imported_stock_lists = {"US": {}, "India": {}}
stock_csv_messages: list[str] = []
stock_csv_source = ""
if stock_csv_upload is not None:
    imported_stock_lists, stock_csv_messages = parse_tradingview_stock_csv(
        stock_csv_upload.getvalue().decode("utf-8-sig", errors="ignore"))
    stock_csv_source = stock_csv_upload.name
elif stock_csv_path.strip():
    csv_path = Path(os.path.expandvars(stock_csv_path.strip())).expanduser()
    try:
        imported_stock_lists, stock_csv_messages = parse_tradingview_stock_csv(
            csv_path.read_text(encoding="utf-8-sig", errors="ignore"))
        stock_csv_source = str(csv_path)
    except OSError as exc:
        st.sidebar.error(f"Could not read stock-list CSV: {exc}")

scan_markets = list(selected_markets)
imported_count = 0
for mkt, imported in imported_stock_lists.items():
    if not imported:
        continue
    current = custom_lists.setdefault(mkt, {})
    additions = {
        ticker: name for ticker, name in imported.items()
        if ticker not in current
    }
    current.update(additions)
    imported_count += len(additions)
    if mkt not in scan_markets:
        scan_markets.append(mkt)

if stock_csv_source:
    st.sidebar.success(
        f"Loaded {imported_count} additional stock(s) from {Path(stock_csv_source).name}. "
        "Click Scan / Refresh to include them."
    )
for message in stock_csv_messages:
    st.sidebar.warning(message)

st.sidebar.markdown("---")
ath_threshold_pct = st.sidebar.number_input(
    "ATH proximity (%)",
    min_value=0.5,
    max_value=30.0,
    value=7.0,
    step=0.5,
    key="ath_threshold_pct",
    help="Include a stock when it is no more than this percentage below its "
    "split-adjusted all-time high. This threshold applies to every Nasdaq and "
    "Nifty near-ATH scanner below.",
)
st.sidebar.subheader("🏔️ Nasdaq-100 near ATH")
include_nasdaq100_near_ath = st.sidebar.checkbox(
    f"Add Nasdaq-100 stocks within {ath_threshold_pct:g}% of ATH",
    value=False,
    key="include_nasdaq100_near_ath",
    help="Fetches current Nasdaq-100 components and adds only stocks within the "
    "configured ATH proximity to the next scan.",
)
if include_nasdaq100_near_ath:
    nasdaq_near_ath = nasdaq100_near_ath_cached(float(ath_threshold_pct))
    nasdaq_stocks = nasdaq_near_ath.get("stocks") or {}
    if nasdaq_near_ath.get("error"):
        st.sidebar.error(
            f"Could not load Nasdaq-100 near-ATH stocks: {nasdaq_near_ath['error']}"
        )
    elif not nasdaq_stocks:
        st.sidebar.info(
            f"No Nasdaq-100 stocks are currently within {ath_threshold_pct:g}% of ATH."
        )
    else:
        us_list = custom_lists.setdefault("US", {})
        additions = {
            ticker: name for ticker, name in nasdaq_stocks.items()
            if ticker not in us_list
        }
        us_list.update(additions)
        if "US" not in scan_markets:
            scan_markets.append("US")
        st.sidebar.success(
            f"Loaded {len(additions)} Nasdaq-100 near-ATH stock(s) "
            f"(components as of {nasdaq_near_ath.get('as_of')}). Click Scan / Refresh."
        )

st.sidebar.subheader("🏔️ Nifty 100 near ATH")
include_nifty100_near_ath = st.sidebar.checkbox(
    f"Add Nifty 100 stocks within {ath_threshold_pct:g}% of ATH",
    value=False,
    key="include_nifty100_near_ath",
    help="Combines Nifty 50 and Nifty Next 50 constituents, then adds only stocks "
    "within the configured ATH proximity to the next scan.",
)
if include_nifty100_near_ath:
    nifty_near_ath = nifty100_near_ath_cached(float(ath_threshold_pct))
    nifty_stocks = nifty_near_ath.get("stocks") or {}
    if nifty_near_ath.get("error"):
        st.sidebar.error(
            f"Could not load Nifty 100 near-ATH stocks: {nifty_near_ath['error']}"
        )
    elif not nifty_stocks:
        st.sidebar.info(
            f"No Nifty 100 stocks are currently within {ath_threshold_pct:g}% of ATH."
        )
    else:
        india_list = custom_lists.setdefault("India", {})
        additions = {
            ticker: name for ticker, name in nifty_stocks.items()
            if ticker not in india_list
        }
        india_list.update(additions)
        if "India" not in scan_markets:
            scan_markets.append("India")
        st.sidebar.success(
            f"Loaded {len(additions)} Nifty 100 near-ATH stock(s) "
            "(Nifty 50 + Nifty Next 50). Click Scan / Refresh."
        )

st.sidebar.subheader("🏔️ Nifty Midcap 150 near ATH")
include_nifty_midcap150_near_ath = st.sidebar.checkbox(
    f"Add Nifty Midcap 150 stocks within {ath_threshold_pct:g}% of ATH",
    value=False,
    key="include_nifty_midcap150_near_ath",
    help="Adds only Nifty Midcap 150 stocks within the configured ATH proximity "
    "to the next India scan.",
)
if include_nifty_midcap150_near_ath:
    midcap_near_ath = nifty_midcap150_near_ath_cached(float(ath_threshold_pct))
    midcap_stocks = midcap_near_ath.get("stocks") or {}
    if midcap_near_ath.get("error"):
        st.sidebar.error(
            "Could not load Nifty Midcap 150 near-ATH stocks: "
            f"{midcap_near_ath['error']}"
        )
    elif not midcap_stocks:
        st.sidebar.info(
            f"No Nifty Midcap 150 stocks are currently within {ath_threshold_pct:g}% "
            "of ATH."
        )
    else:
        india_list = custom_lists.setdefault("India", {})
        additions = {
            ticker: name for ticker, name in midcap_stocks.items()
            if ticker not in india_list
        }
        india_list.update(additions)
        if "India" not in scan_markets:
            scan_markets.append("India")
        st.sidebar.success(
            f"Loaded {len(additions)} Nifty Midcap 150 near-ATH stock(s). "
            "Click Scan / Refresh."
        )

st.sidebar.subheader("🏔️ Nifty Smallcap 250 near ATH")
include_nifty_smallcap250_near_ath = st.sidebar.checkbox(
    f"Add Nifty Smallcap 250 stocks within {ath_threshold_pct:g}% of ATH",
    value=False,
    key="include_nifty_smallcap250_near_ath",
    help="Adds only Nifty Smallcap 250 stocks within the configured ATH proximity "
    "to the next India scan.",
)
if include_nifty_smallcap250_near_ath:
    smallcap_near_ath = nifty_smallcap250_near_ath_cached(float(ath_threshold_pct))
    smallcap_stocks = smallcap_near_ath.get("stocks") or {}
    if smallcap_near_ath.get("error"):
        st.sidebar.error(
            "Could not load Nifty Smallcap 250 near-ATH stocks: "
            f"{smallcap_near_ath['error']}"
        )
    elif not smallcap_stocks:
        st.sidebar.info(
            f"No Nifty Smallcap 250 stocks are currently within {ath_threshold_pct:g}% "
            "of ATH."
        )
    else:
        india_list = custom_lists.setdefault("India", {})
        additions = {
            ticker: name for ticker, name in smallcap_stocks.items()
            if ticker not in india_list
        }
        india_list.update(additions)
        if "India" not in scan_markets:
            scan_markets.append("India")
        st.sidebar.success(
            f"Loaded {len(additions)} Nifty Smallcap 250 near-ATH stock(s). "
            "Click Scan / Refresh."
        )

st.sidebar.subheader("🏔️ Nifty 500 near ATH")
include_nifty500_near_ath = st.sidebar.checkbox(
    f"Add Nifty 500 stocks within {ath_threshold_pct:g}% of ATH",
    value=False,
    key="include_nifty500_near_ath",
    help="Adds only Nifty 500 stocks within the configured ATH proximity to the "
    "next India scan. Fetching all-time-high data for this 500-stock universe "
    "can take longer than the smaller index screens.",
)
if include_nifty500_near_ath:
    nifty500_near_ath = nifty500_near_ath_cached(float(ath_threshold_pct))
    nifty500_stocks = nifty500_near_ath.get("stocks") or {}
    if nifty500_near_ath.get("error"):
        st.sidebar.error(
            f"Could not load Nifty 500 near-ATH stocks: {nifty500_near_ath['error']}"
        )
    elif not nifty500_stocks:
        st.sidebar.info(
            f"No Nifty 500 stocks are currently within {ath_threshold_pct:g}% of ATH."
        )
    else:
        india_list = custom_lists.setdefault("India", {})
        additions = {
            ticker: name for ticker, name in nifty500_stocks.items()
            if ticker not in india_list
        }
        india_list.update(additions)
        if "India" not in scan_markets:
            scan_markets.append("India")
        st.sidebar.success(
            f"Loaded {len(additions)} Nifty 500 near-ATH stock(s). "
            "Click Scan / Refresh."
        )

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Display")
show_aum = st.sidebar.checkbox(
    "Show fund size / AUM (slower)", value=False,
    help="Fetches each fund's net assets from yfinance. Adds a second or two per ETF.",
)
fast_move = st.sidebar.slider(
    "Fast-move threshold (2-wk score Δ)", 3, 15, 6,
    help="Rows are colored GREEN when the breakout score is rising faster than this "
         "(demand building / consolidating tighter) and RED when it is falling that fast.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("💰 Investment Allocation")
default_ccy = "₹" if market_choice == "India" else "$"
ccy = st.sidebar.selectbox(
    "Currency", ["$", "₹"], index=(1 if default_ccy == "₹" else 0)
)
invest_amount = st.sidebar.number_input(
    "Amount to invest", min_value=0.0, value=100000.0, step=1000.0, format="%.2f"
)
top_n = st.sidebar.slider("Split across top N candidates", 2, 3, 3)
min_breakout = st.sidebar.slider("Min breakout score to qualify", 40, 80, 55)
breakout_patience = st.sidebar.slider(
    "Trim if no breakout within N days", 5, 120, 30,
    help="For holdings that are still coiling below their breakout trigger: if "
         "the breakout hasn't fired within this many days of holding (or of the "
         "consolidation), the exit plan flags the position as stale and suggests "
         "a light trim to free up dead money.",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Scoring timeframe: **{tf_choice}**.\n\n"
    "Blend weights 4h = 0.4, 1D = 0.6, 1W = 0.5 (normalised across the "
    "selected timeframes). Data via yfinance, cached 15 min. Not investment advice."
)
run = st.sidebar.button("🔄 Scan / Refresh", type="primary", use_container_width=True)


# ----------------------------- Scan logic -----------------------------
SCAN_MAX_WORKERS = 8


def _score_scan_task(index: int, market: str, ticker: str, name: str,
                     bench_frames: dict, timeframes: tuple, as_of=None) -> tuple:
    """Fetch and score one ticker without touching Streamlit UI state."""
    try:
        frames = truncate_frames(load_frames(ticker), as_of)
        score = score_sector(ticker, name, frames, bench_frames, timeframes)
        score.breakout_1w_ago = breakout_snapshot(
            ticker, name, frames, bench_frames, timeframes, "1w")
        score.breakout_2w_ago = breakout_snapshot(
            ticker, name, frames, bench_frames, timeframes, "2w")
        score.imminence_1w_ago = imminence_snapshot(
            ticker, name, frames, bench_frames, timeframes, "1w")
        score.st_mtf = mtf_supertrend_all(frames)
        for st_data in score.st_mtf.values():
            if not st_data:
                continue
            anchor_frame = frames.get(st_data.get("anchor"), pd.DataFrame())
            st_data["score_fallback"] = not bool(
                anchor_frame.attrs.get("is_current_session"))
            st_data["score_as_of"] = (
                pd.Timestamp(anchor_frame.index[-1]).strftime("%Y-%m-%d")
                if not anchor_frame.empty else None)
        return index, market, score, None
    except Exception as exc:
        return index, market, None, f"Failed to score {ticker}: {exc}"


def run_scan(markets: list[str], lists: dict[str, dict], timeframes: tuple,
             as_of=None) -> list:
    tasks = []
    for mkt in markets:
        for ticker, name in lists[mkt].items():
            tasks.append((mkt, ticker, name))

    bench_cache: dict[str, dict] = {}
    progress = st.progress(0.0, text="Starting scan…")
    total = max(1, len(tasks))
    for mkt in markets:
        bench_ticker = MARKETS[mkt]["benchmark"]
        if bench_ticker not in bench_cache:
            bench_cache[bench_ticker] = truncate_frames(load_frames(bench_ticker), as_of)

    completed = 0
    scored: dict[int, tuple] = {}
    failures = []
    worker_count = min(SCAN_MAX_WORKERS, len(tasks))
    if worker_count:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    _score_scan_task, index, market, ticker, name,
                    bench_cache[MARKETS[market]["benchmark"]], timeframes, as_of,
                ): (ticker, name)
                for index, (market, ticker, name) in enumerate(tasks)
            }
            for future in as_completed(futures):
                ticker, name = futures[future]
                index, market, score, error = future.result()
                completed += 1
                progress.progress(
                    completed / total,
                    text=f"Scanned {ticker} — {name} ({completed}/{len(tasks)})",
                )
                if error:
                    failures.append(error)
                elif score is not None:
                    scored[index] = (market, score)

    progress.empty()
    for failure in failures:
        st.warning(failure)
    return [scored[index] for index in sorted(scored)]


def run_retest_scan(markets: list[str], min_conf: float) -> list[dict]:
    """Scan the large-cap stock universes for a 52-week-high breakout that is
    now retesting the breakout level. Returns rows sorted by confidence."""
    tasks = []
    for mkt in markets:
        for ticker, name in stocks.STOCK_MARKETS[mkt].items():
            tasks.append((mkt, ticker, name))

    hits: list[dict] = []
    progress = st.progress(0.0, text="Starting retest scan…")
    total = max(1, len(tasks))
    for i, (mkt, ticker, name) in enumerate(tasks, start=1):
        progress.progress(i / total, text=f"Checking {ticker} — {name} ({i}/{total})")
        try:
            frames = load_frames(ticker)
            res = detect_breakout_retest(frames.get("1d", pd.DataFrame()))
        except Exception:
            res = {}
        if res and res.get("confidence", 0) >= min_conf:
            hits.append(
                {
                    "Market": mkt,
                    "Ticker": tradingview_url(ticker),
                    "Symbol": ticker,
                    "Name": name,
                    "Price": res["price"],
                    "52W High": res["high_52w"],
                    "% from High": res["pct_from_high"],
                    "Breakout Level": res["breakout_level"],
                    "Retest (% vs level)": res["dist_to_level_pct"],
                    "Pullback %": res["retest_depth_pct"],
                    "Vol light": "✓" if res["vol_light"] else "",
                    "Confidence": res["confidence"],
                    "Detail": res["note"],
                }
            )
    progress.empty()
    hits.sort(key=lambda h: h["Confidence"], reverse=True)
    return hits


st.title("📈 Sector Breakout Scanner")
st.caption(
    "Finds sectors **consolidating and ready for a bull breakout** (MACD near 0, "
    "tight range, neutral-bullish RSI, positive relative strength, low-rising ADX, "
    "volume pickup) — and flags sectors that are **over-extended and due for an exit**."
)

if backtest and as_of_date:
    st.warning(
        f"🕐 **Backtest mode** — scores computed **as of {as_of_date:%d %b %Y}** "
        "(data after this date is ignored). Compare against later price action to "
        "validate the signal. Uncheck the sidebar option for live scores."
    )

SCORE_INPUT_VERSION = "live-session-bars-v1"
if st.session_state.get("score_input_version") != SCORE_INPUT_VERSION:
    # Do not render session-persisted scores computed before a score-input change.
    st.session_state["score_input_version"] = SCORE_INPUT_VERSION
    st.session_state.pop("results", None)

if run:
    if not backtest:
        # A live refresh must rebuild score inputs from the newest quote/session data.
        cached_ohlcv.clear()
        bollinger_midpoint_cached.clear()
        rsi_cached.clear()
        macd_coil_cached.clear()
        macd_reversal_cached.clear()
    st.session_state["results"] = run_scan(scan_markets, custom_lists, selected_tf, as_of_date)

results = st.session_state.get("results", [])
scan_ready = bool(results)
# Note: we no longer st.stop() here when there is no scan yet — the Exit-plan
# tab is designed to work standalone (it scores only your uploaded holdings).
# The scanner-dependent tabs are gated later with `if not scan_ready: st.stop()`
# rendered *after* the Exit-plan tab, so that tab always works without a scan.


# ----------------------------- Build table -----------------------------
def build_score_df(scored: list, with_aum: bool) -> pd.DataFrame:
    """Turn a list of (market, SectorScore) into the breakout table DataFrame."""
    rows = []
    for mkt, s in scored:
        aum_str = None
        if with_aum:
            fi = cached_fund_info(s.ticker)
            aum_str = format_aum(fi.get("aum"), fi.get("currency"))
        rows.append(
            {
                "Market": mkt,
                "Ticker": tradingview_url(s.ticker),
                "Symbol": s.ticker,
                "Sector": s.name,
                "AUM": aum_str,
                "Score": round(0.6 * s.breakout_score + 0.4 * s.imminence, 1),
                "Breakout": s.breakout_score,
                "Imminence": s.imminence,
                "Trigger": s.imminence_label,
                "HNI flow": s.accumulation_score,
                "Vol score": s.volume_score,
                "1W ago": s.breakout_1w_ago,
                "2W ago": s.breakout_2w_ago,
                "Trend": f"{s.breakout_trend} ({s.breakout_delta:+.1f})",
                "_delta": s.breakout_delta,
                "Consol. since": s.consolidation.get("start"),
                "Consol. (bars)": (
                    f"{s.consolidation.get('bars')} {s.consolidation.get('unit')}"
                    if s.consolidation else None
                ),
                "Range%": s.consolidation.get("range_pct"),
                "Maturity": s.maturity,
                "Pattern": s.patterns.get("labels") or "—",
                "Exit": s.exit_score,
                "Signal": s.signal,
                "Action": s.action,
                "T1": s.targets.get("target1"),
                "T1%": s.targets.get("target1_pct"),
                "T2": s.targets.get("target"),
                "Upside%": s.targets.get("upside_pct"),
                "R:R": s.targets.get("risk_reward"),
                "RSI(1d)": s.tf["1d"].raw.get("rsi") if s.tf["1d"].ok else None,
                "ADX(1d)": s.tf["1d"].raw.get("adx") if s.tf["1d"].ok else None,
                "RelStr%(1d)": s.tf["1d"].raw.get("rel_strength_pct") if s.tf["1d"].ok else None,
                "MACD%(1d)": s.tf["1d"].raw.get("macd_pct") if s.tf["1d"].ok else None,
            }
        )
    frame = pd.DataFrame(rows)
    if not with_aum and "AUM" in frame.columns:
        frame = frame.drop(columns=["AUM"])
    return frame


df = build_score_df(results, show_aum)


def parse_watchlist(uploaded) -> list[dict]:
    """Parse a TradingView watchlist export (.xlsx/.csv) into [{yf, name}].
    Accepts a 'Symbol' column, or falls back to 'TV Code' (e.g. 'NSE:AEGISLOG,')."""
    import io
    fname = uploaded.name.lower()
    data = uploaded.getvalue()
    try:
        if fname.endswith((".xlsx", ".xls")):
            frame = pd.read_excel(io.BytesIO(data))
        else:
            frame = pd.read_csv(io.BytesIO(data))
    except Exception:
        return []
    frame.columns = [str(c).strip() for c in frame.columns]

    def _find(*names):
        for c in frame.columns:
            if c.lower() in names:
                return c
        return None

    sym_col = _find("symbol", "ticker")
    tv_col = next((c for c in frame.columns if "tv code" in c.lower()), None)
    desc_col = _find("description", "name", "company")
    sec_col = _find("sector")

    out, seen = [], set()
    for _, r in frame.iterrows():
        sym = None
        if sym_col and pd.notna(r.get(sym_col)):
            sym = str(r[sym_col])
        elif tv_col and pd.notna(r.get(tv_col)):
            sym = str(r[tv_col])
        if not sym:
            continue
        sym = sym.split(":")[-1].strip().strip(",").strip().upper()
        if not sym or sym in ("SYMBOL", "NAN"):
            continue
        yf = sym if sym.endswith(".NS") else f"{sym}.NS"
        if yf in seen:
            continue
        seen.add(yf)
        name = None
        if desc_col and pd.notna(r.get(desc_col)):
            name = str(r[desc_col]).strip()
        elif sec_col and pd.notna(r.get(sec_col)):
            name = str(r[sec_col]).strip()
        out.append({"yf": yf, "name": name or sym})
    return out


def run_list_scan(pairs: list[dict], market: str, timeframes: tuple) -> list:
    """Score an arbitrary list of tickers against a market's benchmark."""
    bench = truncate_frames(load_frames(MARKETS[market]["benchmark"]), None)
    out = []
    prog = st.progress(0.0, text="Scoring watchlist…")
    n = max(1, len(pairs))
    for i, p in enumerate(pairs, start=1):
        prog.progress(i / n, text=f"Scoring {p['yf']} ({i}/{n})")
        try:
            frames = load_frames(p["yf"])
            s = score_sector(p["yf"], p["name"], frames, bench, timeframes)
            s.breakout_1w_ago = breakout_snapshot(
                p["yf"], p["name"], frames, bench, timeframes, "1w")
            s.breakout_2w_ago = breakout_snapshot(
                p["yf"], p["name"], frames, bench, timeframes, "2w")
            s.imminence_1w_ago = imminence_snapshot(
                p["yf"], p["name"], frames, bench, timeframes, "1w")
            out.append((market, s))
        except Exception as exc:
            st.warning(f"Failed to score {p['yf']}: {exc}")
    prog.empty()
    return out


def _style_by_trend(row):
    """Green when the 2-week score is rising fast, red when falling fast.

    Uses solid mid-tone backgrounds with explicit white text so it stays legible
    on both light and dark themes.
    """
    d = row.get("_delta", 0)
    if d >= fast_move:
        style = "background-color: #1e7d46; color: #ffffff; font-weight: 600"  # green
    elif d <= -fast_move:
        style = "background-color: #b23b3b; color: #ffffff; font-weight: 600"  # red
    else:
        style = ""
    return [style] * len(row)


TICKER_LINK = st.column_config.LinkColumn(
    "Ticker", help="Opens the TradingView chart", display_text=r"symbol=(.+)$"
)


def render_table(frame):
    styler = frame.style.apply(_style_by_trend, axis=1)
    cfg = {
        "Ticker": TICKER_LINK,
        "_delta": None,  # hide helper column
        "Score": st.column_config.ProgressColumn(
            "Score", help="Combined breakout score = 60% readiness (base quality) + "
            "40% imminence (is it firing NOW). This is the ranking column — it lifts "
            "candidates that are actually triggering above pretty-but-dormant bases",
            min_value=0, max_value=100, format="%d"
        ),
        "Breakout": st.column_config.ProgressColumn(
            "Breakout", help="Readiness — how well-formed the base is (setup quality)",
            min_value=0, max_value=100, format="%d"
        ),
        "Imminence": st.column_config.ProgressColumn(
            "Imminence", help="Is the breakout firing NOW — price at the line, volume "
            "expanding, ADX rising, squeeze firing, and price above the base's "
            "anchored VWAP. A high readiness with low imminence is still just coiling",
            min_value=0, max_value=100, format="%d"
        ),
        "HNI flow": st.column_config.ProgressColumn(
            "HNI flow", help="Smart-money / HNI accumulation proxy — how strongly "
            "large investors appear to be buying, from Chaikin Money Flow, up-day "
            "volume dominance, OBV confirmation, Money-Flow Index and relative "
            "strength (0 = distribution, 100 = heavy accumulation)",
            min_value=0, max_value=100, format="%d"
        ),
        "Vol score": st.column_config.ProgressColumn(
            "Vol score", help="Volume-confirmation score — is recent volume expanding "
            "to back the move (ideal ≈1.3–1.6× baseline). Low = volume dry-up, "
            "100 = strong volume thrust",
            min_value=0, max_value=100, format="%d"
        ),
        "1W ago": st.column_config.NumberColumn(
            "1W ago", help="Breakout score as of ~1 week ago", format="%d"
        ),
        "2W ago": st.column_config.NumberColumn(
            "2W ago", help="Breakout score as of ~2 weeks ago", format="%d"
        ),
        "Exit": st.column_config.ProgressColumn(
            "Exit", min_value=0, max_value=100, format="%d"
        ),
    }
    st.dataframe(styler, use_container_width=True, hide_index=True, column_config=cfg)


# ------------------- SIP & Exit Plan (tab8) --------------------------
# A weekly-primary rotation helper aimed at ~5%/month: accumulate (SIP) into
# the top-3 coiling leaders of the selected market, and scale out of held
# positions (uploaded CSV) as they get over-extended.
CCY_SYM = {"US": "$", "India": "₹"}

# Dip-buying ladder: (price offset from today's close, share of the daily chunk).
# More capital is queued at lower prices so a falling ETF lowers your average
# cost. Shares sum to 1.0; the blended fill price is ~2% below market.
SIP_LADDER = [(0.00, 0.40), (-0.02, 0.30), (-0.04, 0.20), (-0.06, 0.10)]


def todays_sip_entry(sc, price, held_qty, held_pct, recently_bought,
                     cash=0.0, sym="$"):
    """Decide whether — and at what laddered prices — to SIP into one candidate
    *today*, accounting for the breakout trigger (imminence), how much you
    already hold, and whether you just bought it.

    ``sc`` is a SectorScore; ``held_qty`` / ``held_pct`` come from the uploaded
    positions; ``recently_bought`` is True when the order history shows a buy
    inside the current bar. Returns a row dict for the SIP-entry table.
    """
    b = sc.breakout_score or 0
    e = sc.exit_score or 0
    imm = sc.imminence if sc.imminence is not None else 0

    # How much of today's chunk to actually place, and the action label.
    if not price or price <= 0:
        action, size = "⬜ No price", 0.0
    elif e >= 50:
        action, size = "⚠️ Extended — book, don't add", 0.0
    elif recently_bought:
        action, size = "✋ Just bought — skip today", 0.0
    elif held_pct is not None and held_pct >= 0.20:
        # Already a core-sized position — only top up on the lower dip rungs.
        action, size = "🟢 Core holding — add on dips only", 0.5
    elif imm >= 55 and b >= 45:
        action, size = "🟢 BUY today — trigger firing", 1.0
    elif imm >= 40 and b >= 45:
        action, size = "🟢 BUY small — trigger building", 0.5
    elif b >= 45:
        action, size = "⏳ WAIT — coiling, no trigger", 0.0
    else:
        action, size = "⬜ Not a SIP candidate", 0.0

    # Build the laddered limit prices for the rungs we intend to place. When
    # sizing at 0.5 we skip the market rung and queue only the dip rungs.
    rungs = SIP_LADDER if size >= 1.0 else SIP_LADDER[1:] if size > 0 else []
    rung_prices = [round(price * (1 + off), 2) for off, _ in rungs] if price else []
    entries = " / ".join(f"{sym}{p:,.2f}" for p in rung_prices) if rung_prices else "—"

    chunk = round(cash * size, 2) if cash else None
    units = None
    if chunk and price and rung_prices:
        # Rough total units if every intended rung fills, weighted by the ladder.
        wsum = sum(w for _, w in rungs) or 1.0
        units = int(sum((chunk * (w / wsum)) // rp
                        for (_, w), rp in zip(rungs, rung_prices)))

    return {
        "action": action,
        "entries": entries,
        "chunk": chunk,
        "units": units,
    }


def _pos_num(x):
    """Parse a messy CSV cell ('$119.37', '1,234', '-5.08%', '--') to float."""
    if x is None:
        return None
    s = str(x).replace("$", "").replace(",", "").replace("%", "").strip()
    if s in ("", "--", "N/A", "nan"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_positions_text(text: str):
    """Auto-detect a Schwab (US) or Zerodha (India) positions CSV and normalise
    it to a list of dicts: {market, yf, symbol, qty, avg, ltp, gain_pct}."""
    import io
    lines = text.splitlines()
    header_idx, fmt = None, None
    for i, ln in enumerate(lines):
        low = ln.lower()
        if "symbol" in low and "asset type" in low:
            header_idx, fmt = i, "us"
            break
        if "instrument" in low and "ltp" in low:
            header_idx, fmt = i, "india"
            break
    if fmt is None:
        return [], None
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
    except Exception:
        return [], None
    df.columns = [str(c).strip() for c in df.columns]
    out = []
    if fmt == "us":
        for _, r in df.iterrows():
            sym = str(r.get("Symbol", "")).strip()
            atype = str(r.get("Asset Type", "")).strip().lower()
            if not sym or sym.lower() in ("cash & cash investments", "positions total"):
                continue
            if "cash" in atype or "money market" in atype:
                continue
            qty = _pos_num(r.get("Qty (Quantity)", r.get("Qty")))
            if qty is None:
                continue
            out.append({
                "market": "US", "yf": sym.upper(), "symbol": sym.upper(),
                "qty": qty, "avg": _pos_num(r.get("Cost/Share")),
                "ltp": _pos_num(r.get("Price")),
                "gain_pct": _pos_num(r.get("Gain % (Gain/Loss %)", r.get("Gain %"))),
            })
    else:
        for _, r in df.iterrows():
            sym = str(r.get("Instrument", "")).strip()
            if not sym or sym.lower() == "instrument":
                continue
            qty = _pos_num(r.get("Qty.", r.get("Qty")))
            out.append({
                "market": "India", "yf": f"{sym.upper()}.NS", "symbol": sym.upper(),
                "qty": qty, "avg": _pos_num(r.get("Avg. cost")),
                "ltp": _pos_num(r.get("LTP")),
                "gain_pct": _pos_num(r.get("Net chg.")),
            })
    return out, fmt


@st.cache_data(ttl=900, show_spinner=False)
def score_holding_cached(ticker: str, market: str, timeframes: tuple):
    """Score any held ticker (stock or ETF) and return the fields the exit plan
    needs. Cached 15 min. Returns a plain dict (picklable)."""
    bench = load_frames(MARKETS[market]["benchmark"])
    frames = load_frames(ticker)
    s = score_sector(ticker, ticker, frames, bench, timeframes)
    snap_1w = score_snapshot(ticker, ticker, frames, bench, timeframes, "1w")
    imm_1w = snap_1w.imminence if snap_1w else None
    exit_imm_1w = snap_1w.exit_imminence if snap_1w else None
    # ---- MTF Supertrend reversal read (same model as the Supertrend tab) ----
    # The selected timeframe picks the ST combo; classic blends fall back to the
    # 1D-anchored stack (the more reliable reversal anchor per backtest).
    st_combo = ST_STACK_MAP.get(tuple(timeframes), "1h+2h+4h+1d")
    st_cur = (mtf_supertrend_all(frames) or {}).get(st_combo) or {}
    # ---- Chandelier Exit on the selected stack's anchor timeframe ----
    # This intentionally follows the sidebar selection exactly, unlike the
    # legacy Supertrend holding read that maps classic blends to an MTF combo.
    ce_stop = ce_dist_atr = None
    ce_anchor = timeframes[-1] if timeframes else None
    ce_df = frames.get(ce_anchor) if ce_anchor else None
    if (ce_df is not None and len(ce_df) >= 22
            and {"High", "Low", "Close"}.issubset(ce_df.columns)):
        ce_long, _ = ind.chandelier_exit(
            ce_df["High"], ce_df["Low"], ce_df["Close"], period=22, mult=3.0)
        ce_last = ce_long.iloc[-1]
        ce_atr = ind.atr(ce_df["High"], ce_df["Low"], ce_df["Close"], 22).iloc[-1]
        ce_price = float(ce_df["Close"].iloc[-1])
        if pd.notna(ce_last):
            ce_stop = float(ce_last)
            if pd.notna(ce_atr) and ce_atr > 0:
                ce_dist_atr = (ce_price - ce_stop) / float(ce_atr)
    # ---- 10-day EMA proximity (for SIP entry sizing) ----
    ema10 = ema10_dist = None
    d1 = frames.get("1d")
    if d1 is not None and not d1.empty and "Close" in d1.columns and len(d1) >= 10:
        e10 = d1["Close"].ewm(span=10, adjust=False).mean()
        if not e10.empty:
            ema10 = float(e10.iloc[-1])
            px = float(d1["Close"].iloc[-1])
            if ema10:
                ema10_dist = round((px / ema10 - 1) * 100, 2)
    return {
        "exit_score": s.exit_score,
        "breakout": s.breakout_score,
        "signal": s.signal,
        "price": (s.targets or {}).get("entry"),
        "target1": (s.targets or {}).get("target1"),
        "target1_pct": (s.targets or {}).get("target1_pct"),
        "scale_out_pct": (s.targets or {}).get("scale_out_pct"),
        "target": (s.targets or {}).get("target"),
        "stop": (s.targets or {}).get("stop"),
        "breakout_level": (s.targets or {}).get("breakout_level"),
        "cons_days": (s.consolidation or {}).get("days"),
        "rsi": s.tf["1d"].raw.get("rsi") if s.tf["1d"].ok else None,
        # ---- Breakout-trigger (imminence) algorithm fields ----
        "imminence": s.imminence,
        "imminence_label": s.imminence_label,
        "imminence_note": s.imminence_note,
        "imminence_1w_ago": imm_1w,
        "dist_to_breakout_pct": s.dist_to_breakout_pct,
        "range_position": s.range_position,
        "accumulation": s.accumulation_score,
        "volume_score": s.volume_score,
        # ---- Breakdown-trigger (exit-imminence) algorithm fields ----
        "exit_imminence": s.exit_imminence,
        "exit_imminence_label": s.exit_imminence_label,
        "exit_imminence_note": s.exit_imminence_note,
        "exit_imminence_1w_ago": exit_imm_1w,
        # ---- MTF Supertrend reversal fields ----
        "st_combo": st_combo,
        "st_trend": st_cur.get("trend"),
        "st_reversal": st_cur.get("score"),
        "st_reversal_to": st_cur.get("reversal_to"),
        "st_stack": st_cur.get("stack"),
        "st_flip_price": st_cur.get("flip_price"),
        "st_dist_atr": st_cur.get("dist_atr"),
        "st_reversal_1w": st_cur.get("score_1w"),
        "st_anchor": st_cur.get("anchor"),
        # ---- Chandelier Exit fields (22-bar highest-high, 3x ATR) ----
        "ce_stop": ce_stop,
        "ce_dist_atr": ce_dist_atr,
        "ce_anchor": ce_anchor,
        # ---- 10-day EMA (SIP entry proximity) ----
        "ema10": ema10,
        "ema10_dist_pct": ema10_dist,
    }


def exit_tier(exit_score):
    """Map an exit score to a scale-out % and label."""
    if exit_score is None:
        return 0, "❔ No data"
    if exit_score >= 65:
        return 100, "🔴 Exit fully — over-extended"
    if exit_score >= 50:
        return 50, "🟠 Trim half — getting extended"
    if exit_score >= 40:
        return 25, "🟡 Trim a quarter — watch"
    return 0, "🟢 Hold — trend intact"


# Local exchange trading hours: tz name, (open h, m), (close h, m).
MARKET_HOURS = {
    "US": ("America/New_York", (9, 30), (16, 0)),
    "India": ("Asia/Kolkata", (9, 15), (15, 30)),
}
ACTION_WINDOW_MIN = 30  # act within this many minutes of a bar close


def market_last_15_window_status(market: str) -> tuple[str, bool]:
    """Return whether the selected market's final 15-minute window is open."""
    spec = MARKET_HOURS.get(market)
    if not spec:
        return f"{market} close window: schedule unavailable", False
    try:
        from datetime import datetime, time
        from zoneinfo import ZoneInfo
        tzname, (_, _), (close_hour, close_minute) = spec
        now = datetime.now(ZoneInfo(tzname))
    except Exception:
        return f"{market} close window: timezone unavailable", False
    if now.weekday() >= 5:
        return f"{market} close window: market closed (weekend)", False
    close = time(close_hour, close_minute)
    start_dt = now.replace(hour=close_hour, minute=close_minute, second=0,
                           microsecond=0) - pd.Timedelta(minutes=15)
    start = start_dt.time()
    now_time = now.timetz().replace(tzinfo=None)
    if now_time < start:
        return (f"{market} close window opens at {start.strftime('%I:%M %p')} "
                f"({now.strftime('%I:%M %p')} now)", False)
    if now_time > close:
        return f"{market} close window closed at {close.strftime('%I:%M %p')}", False
    return (f"{market} close window is open until {close.strftime('%I:%M %p')} "
            f"({now.strftime('%I:%M %p')} now)", True)


def _primary_tf(timeframes) -> str:
    """The highest (longest) timeframe drives the action cadence."""
    for tf in ("1wk", "1d", "4h"):
        if tf in timeframes:
            return tf
    return "1d"


def bar_close_status(market, timeframes):
    """(message, in_window) describing when to act, based on the selected
    timeframe's bar cadence at this market rather than a fixed daily close.

    * 4h  → next 4-hour bar close within the session
    * 1d  → the daily close
    * 1wk → the weekly close (Friday)
    """
    tf = _primary_tf(timeframes)
    label = {"4h": "4-hour", "1d": "daily", "1wk": "weekly"}[tf]
    spec = MARKET_HOURS.get(market)
    if not spec:
        return (f"{market} ({label} bar): schedule unknown", False)
    tzname, (oh, om), (ch, cm) = spec
    try:
        from zoneinfo import ZoneInfo
        import datetime as _d
        now = _d.datetime.now(ZoneInfo(tzname))
    except Exception:
        return (f"{market} ({label} bar): timezone unavailable", False)

    dow = now.weekday()  # 0=Mon … 6=Sun
    if dow >= 5:
        return (f"{market} ({label} bar): market closed (weekend)", False)

    close_today = now.replace(hour=ch, minute=cm, second=0, microsecond=0)
    open_today = now.replace(hour=oh, minute=om, second=0, microsecond=0)

    if tf == "1wk":
        if dow < 4:  # Mon–Thu
            days = 4 - dow
            return (f"{market} (weekly bar): act Friday near close (~{days}d away)", False)
        mins = int((close_today - now).total_seconds() // 60)  # Friday
        if mins < 0:
            return (f"{market} (weekly bar): Friday session closed", False)
        return (f"{market} (weekly bar): {mins} min to Friday close",
                mins <= ACTION_WINDOW_MIN)

    # Build today's bar-close times for 4h / 1d.
    if tf == "4h":
        closes, t = [], open_today
        while t < close_today:
            t = t + _d.timedelta(hours=4)
            closes.append(min(t, close_today))
        closes = sorted(set(closes))
    else:  # 1d
        closes = [close_today]

    upcoming = [c for c in closes if (c - now).total_seconds() > -60]
    if not upcoming:
        return (f"{market} ({label} bar): closed for today", False)
    mins = int((upcoming[0] - now).total_seconds() // 60)
    return (f"{market} ({label} bar): {mins} min to next bar close",
            mins <= ACTION_WINDOW_MIN)


def daily_action(sc):
    """End-of-day two-sided decision for one holding.

    Returns dict(side, label, pct, act_price, day_target) where side is one of
    add / trim / exit / hold. ADD when the setup is still building (strong
    breakout, low exit) and price is above its stop but below the first target;
    TRIM at the first target or a rising exit score; EXIT when over-extended.

    The **ADD** side uses the Breakout-Trigger algorithm: a strong base
    (readiness) is not enough — the breakout must actually be *firing* now
    (imminence). A ready-but-dormant base is held, not added to, which avoids
    piling into names that quietly coil for weeks (the ITB problem).
    """
    b = sc.get("breakout") or 0
    e = sc.get("exit_score") or 0
    rsi = sc.get("rsi") or 0
    price = sc.get("price")
    t1 = sc.get("target1")
    t2 = sc.get("target")
    stop = sc.get("stop")
    imm = sc.get("imminence")
    imm = imm if imm is not None else 50  # neutral if the trigger can't be scored
    xi = sc.get("exit_imminence")
    xi = xi if xi is not None else 50  # neutral if the breakdown trigger is n/a

    # ---- Hard exits: non-negotiable regardless of the breakdown trigger ----
    if e >= 65 or rsi >= 80 or (t2 and price and price >= t2):
        return {"side": "exit", "label": "🔴 EXIT — over-extended",
                "pct": 100, "act_price": price, "day_target": t2 or price}
    # Hitting the first target is a prudent book-partial on its own.
    if t1 and price and price >= t1:
        return {"side": "trim", "label": "🟠 TRIM — booked at target",
                "pct": 40, "act_price": price, "day_target": t1}
    # ---- TRIM side, gated by the breakdown trigger (exit-imminence) ----
    # Symmetric to the ADD gating: being *extended* isn't enough — trim harder
    # only when a top is actually *firing* now (price losing support, selling
    # volume expanding, momentum rolling down). Extended-but-still-trending
    # winners are trimmed lightly / left to run instead of dumped early.
    if e >= 50:
        if xi >= 52:
            return {"side": "trim", "label": "🔴 TRIM — extended + rolling over",
                    "pct": 40, "act_price": price, "day_target": t1 or price}
        if xi >= 32:
            return {"side": "trim", "label": "🟠 TRIM — extended, wobbling",
                    "pct": 25, "act_price": price, "day_target": t1 or price}
        return {"side": "trim", "label": "🟡 TRIM light — extended, still holding",
                "pct": 15, "act_price": price, "day_target": t1 or price}
    if e >= 40:
        if xi >= 52:
            return {"side": "trim", "label": "🟠 TRIM — breakdown firing",
                    "pct": 25, "act_price": price, "day_target": t1 or price}
        return {"side": "hold", "label": "🟢 HOLD — extended, no breakdown yet",
                "pct": 0, "act_price": price, "day_target": t1 or price}
    # ---- ADD side, gated by the breakout trigger (imminence) ----
    base_ok = b >= 58 and e < 45 and price and stop and price > stop and (not t1 or price < t1)
    if base_ok and imm >= 55:
        # Ready AND firing — scale add size by how strong the trigger is.
        add_pct = 30 if imm >= 70 else 20 if imm >= 62 else 15
        return {"side": "add", "label": "🟢 ADD — ready + firing",
                "pct": add_pct, "act_price": round(price * 0.99, 2),
                "day_target": t1 or price}
    if base_ok and imm >= 40:
        # Ready, trigger building — small starter add only.
        return {"side": "add", "label": "🟢 ADD small — trigger building",
                "pct": 10, "act_price": round(price * 0.99, 2),
                "day_target": t1 or price}
    if base_ok:
        # Ready but no trigger (coiling) — do NOT add; wait for it to fire.
        return {"side": "hold", "label": "⏳ HOLD — ready, no trigger yet",
                "pct": 0, "act_price": price, "day_target": t1 or price}
    return {"side": "hold", "label": "⚪ HOLD — do nothing",
            "pct": 0, "act_price": price, "day_target": t1 or price}


def apply_supertrend(act, sc):
    """Overlay the MTF Supertrend reversal read on a two-sided action.

    The Supertrend anchor is the largest timeframe in the selected stack. Its
    direction plus the reversal score (0-100, higher = a flip is more likely
    soon) refine the add/trim/exit call:

      * **Bull anchor + high reversal score** → topping risk → escalate to a
        TRIM (or withhold an ADD) even if the breakout metrics still look fine.
      * **Bear anchor already flipped down** → the long-trend stop is hit →
        EXIT (the anchor Supertrend line is the trailing stop).
      * **Bear anchor + very high reversal score** → a bull flip is imminent
        (the backtest's highest-edge long trigger) → convert a would-be
        exit/hold into a small anticipatory starter ADD, unless a breakdown is
        actively firing.

    Returns (act, note). ``act`` is unchanged when Supertrend adds nothing.
    """
    trend = sc.get("st_trend")
    rev = sc.get("st_reversal")
    if trend is None or rev is None:
        return act, None
    is_bull = "Bull" in trend
    price = sc.get("price")
    flip = sc.get("st_flip_price")
    side = act["side"]

    if is_bull:
        # Uptrend intact — only a strongly firing reversal should override.
        if rev >= 75 and side in ("hold", "add"):
            return ({"side": "trim",
                     "label": "🟠 TRIM — ST topping (reversal imminent)",
                     "pct": 33, "act_price": price,
                     "day_target": sc.get("target1")},
                    f"MTF Supertrend still Bull but reversal score {rev:.0f} — high "
                    "flip risk; trim into strength.")
        if rev >= 75 and side == "trim":
            return ({**act, "pct": max(act.get("pct", 0), 50),
                     "label": "🔴 TRIM more — ST topping"},
                    f"Supertrend reversal score {rev:.0f} reinforces the trim.")
        if rev >= 60 and side == "add":
            return ({"side": "hold",
                     "label": "⏳ HOLD — ST reversal pressure building",
                     "pct": 0, "act_price": price,
                     "day_target": sc.get("target1")},
                    f"Add withheld — Supertrend reversal score {rev:.0f} is rising.")
        return act, None

    # ---- Bearish anchor: the long-trend Supertrend has flipped down ----
    xi = sc.get("exit_imminence") or 0
    if rev >= 65 and side in ("hold", "exit") and xi < 55:
        return ({"side": "add",
                 "label": "🟢 ADD starter — ST bull flip imminent",
                 "pct": 8,
                 "act_price": round(price * 0.99, 2) if price else price,
                 "day_target": sc.get("target1")},
                f"Supertrend Bear but reversal score {rev:.0f} — bull flip imminent; "
                "anticipatory starter only.")
    if side in ("hold", "add"):
        return ({"side": "exit",
                 "label": "🔴 EXIT — ST flipped bearish (trend stop)",
                 "pct": 100, "act_price": price, "day_target": flip or price},
                "MTF Supertrend anchor is Bearish — trend stop hit"
                + (f" (flip line {flip:.2f})." if flip else "."))
    return act, None


def breakout_watch(sc, days_waited, patience_days):
    """Track whether a held setup has actually broken out yet, and flag it as
    stale if the breakout hasn't fired within `patience_days`.

    Returns dict(trigger, status, stale, waited, to_trigger_pct):
      * trigger        — the price that must be crossed for a breakout
      * to_trigger_pct — how far (%) price still is from that trigger
      * stale          — True when it's still coiling below the trigger past the
                         patience window (dead money → consider trimming/exiting)
    """
    price = sc.get("price")
    trig = sc.get("breakout_level")
    if not trig or not price:
        return {"trigger": trig, "status": "—", "stale": False,
                "waited": days_waited, "to_trigger_pct": None}
    if price >= trig:
        return {"trigger": trig, "status": "✅ broken out", "stale": False,
                "waited": days_waited, "to_trigger_pct": 0.0}
    to_pct = round((trig / price - 1) * 100, 1)
    w = days_waited
    if w is not None and patience_days and w >= patience_days:
        return {"trigger": trig, "status": f"⌛ stale {w}d — no breakout",
                "stale": True, "waited": w, "to_trigger_pct": to_pct}
    wtxt = f"{w}/{patience_days}d" if (w is not None and patience_days) else "coiling"
    return {"trigger": trig, "status": f"⏳ {wtxt} · +{to_pct}% to trigger",
            "stale": False, "waited": w, "to_trigger_pct": to_pct}


# ---- Order-history (tradebook / transactions) enrichment ------------------
# The positions file is the source of truth for what you *hold today*; an
# order-history export (Zerodha tradebook .xlsx/.csv or Schwab transactions
# .csv) is layered on top to make the add/trim/exit call smarter: it tells us
# your true average cost, how long you've held, and — crucially — whether you
# already traded this name in the current bar, so the plan doesn't tell you to
# keep adding to something you just bought (or re-trim what you just sold).

def _orders_from_frame(frame):
    """Normalise a tradebook/transactions frame to a list of order dicts:
    {market, symbol, yf, side, qty, price, date}. Auto-detects the broker."""
    frame.columns = [str(c).strip() for c in frame.columns]
    cols = {c.lower(): c for c in frame.columns}
    out = []
    # Zerodha tradebook (India): Symbol, Trade Type (buy/sell), Quantity, Price.
    if "trade type" in cols and "symbol" in cols and "quantity" in cols:
        for _, r in frame.iterrows():
            sym = str(r[cols["symbol"]]).strip().upper()
            side = str(r[cols["trade type"]]).strip().lower()
            if side not in ("buy", "sell") or not sym or sym in ("NAN", ""):
                continue
            date = r.get(cols.get("trade date")) or r.get(cols.get("order execution time"))
            out.append({
                "market": "India", "symbol": sym, "yf": f"{sym}.NS", "side": side,
                "qty": _pos_num(r[cols["quantity"]]), "price": _pos_num(r[cols["price"]]),
                "date": pd.to_datetime(date, errors="coerce"),
            })
        return out, "zerodha_tradebook"
    # Schwab transactions (US): Date, Action (Buy/Sell…), Symbol, Quantity, Price.
    if "action" in cols and "symbol" in cols and "quantity" in cols:
        for _, r in frame.iterrows():
            act = str(r[cols["action"]]).strip().lower()
            side = "buy" if "buy" in act else "sell" if "sell" in act else None
            sym = str(r[cols["symbol"]]).strip().upper()
            if side is None or not sym or sym in ("NAN", ""):
                continue
            out.append({
                "market": "US", "symbol": sym, "yf": sym, "side": side,
                "qty": _pos_num(r[cols["quantity"]]), "price": _pos_num(r[cols["price"]]),
                "date": pd.to_datetime(r.get(cols.get("date")), errors="coerce"),
            })
        return out, "schwab_txn"
    return [], None


def parse_orders_bytes(data: bytes, filename: str):
    """Parse an uploaded order-history file (.xlsx/.xls/.csv) into order dicts.
    Header rows are auto-located (broker exports carry title/metadata rows on
    top). Returns (orders, fmt)."""
    import io
    low = filename.lower()
    try:
        if low.endswith((".xlsx", ".xls")):
            raw = pd.read_excel(io.BytesIO(data), header=None)
        else:
            raw = pd.read_csv(io.BytesIO(data), header=None, dtype=str,
                              on_bad_lines="skip")
    except Exception:
        return [], None
    hidx = None
    for i in range(min(40, len(raw))):
        vals = [str(v).strip().lower() for v in raw.iloc[i].values]
        if "symbol" in vals and ("trade type" in vals or "action" in vals):
            hidx = i
            break
    if hidx is None:
        return [], None
    frame = raw.iloc[hidx + 1:].copy()
    frame.columns = list(raw.iloc[hidx].values)
    frame = frame.dropna(how="all")
    return _orders_from_frame(frame)


def summarize_orders(orders: list) -> dict:
    """Aggregate a flat order list into per-holding stats, keyed by
    'MARKET:SYMBOL'. Returns {net_qty, buy_qty, sell_qty, avg_buy, first_buy,
    last_date, last_side, n_trades}."""
    from collections import defaultdict
    agg = defaultdict(lambda: {
        "buy_qty": 0.0, "sell_qty": 0.0, "cost": 0.0, "trades": [],
        "first_buy": None, "last_date": None, "last_side": None, "n_trades": 0})
    for o in orders:
        key = f"{o['market']}:{o['symbol']}"
        a = agg[key]
        a["n_trades"] += 1
        q = o["qty"] or 0
        a["trades"].append({"date": o["date"], "side": o["side"], "qty": q})
        if o["side"] == "buy":
            a["buy_qty"] += q
            a["cost"] += q * (o["price"] or 0)
            d = o["date"]
            if pd.notna(d) and (a["first_buy"] is None or d < a["first_buy"]):
                a["first_buy"] = d
        else:
            a["sell_qty"] += q
        d = o["date"]
        if pd.notna(d) and (a["last_date"] is None or d >= a["last_date"]):
            a["last_date"] = d
            a["last_side"] = o["side"]
    out = {}
    for key, a in agg.items():
        out[key] = {
            "net_qty": a["buy_qty"] - a["sell_qty"],
            "buy_qty": a["buy_qty"], "sell_qty": a["sell_qty"],
            "avg_buy": (a["cost"] / a["buy_qty"]) if a["buy_qty"] else None,
            "first_buy": a["first_buy"], "last_date": a["last_date"],
            "last_side": a["last_side"], "n_trades": a["n_trades"],
            "trades": a["trades"],
        }
    return out


def _bar_window_days(timeframes) -> int:
    """How many calendar days count as 'within the current bar' for the chosen
    cadence — used to detect a trade you already made this bar."""
    return {"4h": 1, "1d": 1, "1wk": 7}.get(_primary_tf(timeframes), 1)


def apply_order_history(act: dict, hist: dict, timeframes, pos_qty=None) -> tuple:
    """Refine a daily_action() result using this holding's order history.
    Returns (act, note). Guards against over-trading within the current bar,
    but is **quantity-aware**: a recent trade only suppresses a repeat call if
    you already traded *at least* as many shares as the tool is now suggesting.
    A smaller prior trade lets the call stand, netted down to the remaining size.

      • recent BUY  vs an ADD  → if you already added ≥ the suggested shares,
        downgrade to HOLD; else keep ADD for the remaining shares only.
      • recent SELL vs a TRIM  → if you already trimmed ≥ the suggested shares,
        downgrade to HOLD; else keep TRIM for the remaining shares only.
      • a genuine EXIT (over-extended) is always allowed through in full.
    """
    if not hist:
        return act, ""
    note_bits = []
    last = hist.get("last_date")
    days_since = None
    if last is not None and pd.notna(last):
        days_since = (pd.Timestamp.now(tz=None).normalize()
                      - pd.Timestamp(last).normalize()).days
    win = _bar_window_days(timeframes)
    recent = days_since is not None and days_since <= win

    # Shares traded on the guarding side *within the current bar window*.
    def _recent_qty(side: str) -> float:
        tot = 0.0
        for t in (hist.get("trades") or []):
            d = t.get("date")
            if pd.isna(d) or t.get("side") != side:
                continue
            dd = (pd.Timestamp.now(tz=None).normalize()
                  - pd.Timestamp(d).normalize()).days
            if 0 <= dd <= win:
                tot += (t.get("qty") or 0)
        return tot

    guard_side = {"add": "buy", "trim": "sell"}.get(act["side"])
    if recent and guard_side and hist.get("last_side") == guard_side:
        orig_pct = act.get("pct") or 0
        suggested_shares = (pos_qty or 0) * orig_pct / 100.0
        traded = _recent_qty(guard_side)
        verb = "added" if guard_side == "buy" else "trimmed"
        if suggested_shares <= 0 or not pos_qty:
            # No position size to compare against — fall back to recency guard.
            act = dict(act, side="hold",
                       label=f"✋ HOLD — {verb} recently", pct=0)
            note_bits.append(f"{verb} {days_since}d ago — skip repeating")
        elif traded >= suggested_shares - 1e-9:
            # Already traded at least as much as suggested → stand down.
            already_pct = round(traded / pos_qty * 100)
            act = dict(act, side="hold",
                       label=f"✋ HOLD — already {verb} {already_pct}%", pct=0)
            note_bits.append(
                f"{verb} ~{already_pct}% {days_since}d ago "
                f"(≥ suggested {round(orig_pct)}%) — enough for now")
        else:
            # Partial: recommend only the *remaining* size.
            remaining = suggested_shares - traded
            new_pct = max(1, round(remaining / pos_qty * 100))
            already_pct = round(traded / pos_qty * 100)
            act = dict(act, pct=new_pct)
            note_bits.append(
                f"already {verb} ~{already_pct}% {days_since}d ago — "
                f"suggesting the remaining ~{new_pct}%")
    elif recent and hist.get("last_side") == "sell" and act["side"] == "exit":
        note_bits.append(f"sold {days_since}d ago — but over-extended, exit stands")
    elif hist.get("last_side"):
        note_bits.append(f"last {hist['last_side']} {days_since}d ago"
                         if days_since is not None else f"last {hist['last_side']}")
    return act, "; ".join(note_bits)


def _days_held(hist) -> int:
    """Calendar days since the first recorded buy (holding age)."""
    if not hist or hist.get("first_buy") is None or pd.isna(hist.get("first_buy")):
        return None
    return (pd.Timestamp.now(tz=None).normalize()
            - pd.Timestamp(hist["first_buy"]).normalize()).days



SHOW_SIP_TAB = False  # SIP & Exit Plan tab hidden; flip to True to restore it
tab_opt, tab_st, tab_swp, tab_trend_entry, tab_rotation, tab_etf_trade, tab_dump, tab_watch, tab_ipo_ath, tab_exit, tab_trigger, tab1, tab2, tab3, tab_rate, tab_life, tab_flows, tab4, tab5, tab6, tab7, tab_alerts = st.tabs(
    ["📊 Option Chain & PCR", "🔀 Supertrend Reversal", "🏧 SWP Exit — Supertrend", "🛡️ Trend Entry (safer)", "🧭 Sector Rotation",
     "🛒 ETF Buying & Selling Instructions",
     "📥 Dump Screen — Supertrend", "⭐ Watchlist — Supertrend",
     "🏆 IPO near ATH — Supertrend",
     "🎯 Exit plan — your holdings", "⚡ Breakout Trigger",
     "🚀 Breakout Candidates", "💰 Allocation", "🔴 Exit Watch", "⭐ Rate My List",
     "🔄 Sector Lifecycle", "🏦 Institutional Flows", "🔎 Details", "🔁 52W-High Retest",
     "🆕 NSE IPOs near launch", "🎯 Near-Zero MACD Coil", "🔔 Alerts"]
)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_us_quote_type(ticker: str) -> str | None:
    try:
        import yfinance as yf
        return (yf.Ticker(ticker).info or {}).get("quoteType")
    except Exception:
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def cached_us_top_holdings(ticker: str) -> tuple[str, ...]:
    try:
        import yfinance as yf
        holdings = yf.Ticker(ticker).funds_data.top_holdings
        return tuple(str(s) for s in list(holdings.index)[:5])
    except Exception:
        return ()


@st.cache_data(ttl=21600, show_spinner=False)
def cached_holding_earnings(symbols: tuple[str, ...], days: int, suffix: str = "") -> list[str]:
    """Holdings (Yahoo symbols = base + ``suffix``) reporting within ``days``."""
    import yfinance as yf
    today = _dt.date.today()
    hits = []
    for sym in symbols:
        try:
            dates = (yf.Ticker(sym + suffix).calendar or {}).get("Earnings Date") or []
        except Exception:
            continue
        for d in dates:
            d = pd.Timestamp(d).date()
            if today <= d <= today + _dt.timedelta(days=days):
                hits.append(f"{sym} {d:%b %d}")
                break
    return hits


def _trend_entry_universe(market: str) -> tuple[list[str], str | None]:
    """Config ETFs for ``market`` minus single stocks and case-duplicates."""
    seen, tickers = set(), []
    for t in MARKETS[market]["etfs"]:
        key = t.upper()
        if key not in seen:
            seen.add(key)
            tickers.append(t)
    note = None
    if market == "India":
        try:
            listed = set(cached_rotation_nse_snapshot()["frame"]["symbol"])
            tickers = [t for t in tickers if trend_entry.base_symbol(t) in listed]
        except Exception as exc:
            note = f"NSE ETF list unavailable ({exc}); stocks could not be excluded."
    else:
        with ThreadPoolExecutor(max_workers=SCAN_MAX_WORKERS) as pool:
            kinds = dict(zip(tickers, pool.map(cached_us_quote_type, tickers)))
        if all(v is None for v in kinds.values()):
            note = "Yahoo fund type unavailable; stocks could not be excluded."
        else:
            tickers = [t for t in tickers if kinds[t] in ("ETF", None)]
    return tickers, note


@st.cache_data(ttl=300, show_spinner=False)
def cached_option_expiries(ticker: str, market: str = "US") -> tuple[str, ...]:
    if market == "India":
        return optmod.nse_expiries(ticker)
    import yfinance as yf
    return tuple(yf.Ticker(ticker).options or ())


@st.cache_data(ttl=60, show_spinner=False)
def cached_option_chain(ticker: str, expiry: str, market: str = "US"
                        ) -> tuple[pd.DataFrame, float | None, str | None]:
    if market == "India":
        return optmod.nse_option_chain(ticker, expiry)
    import yfinance as yf
    oc = yf.Ticker(ticker).option_chain(expiry)
    spot = (oc.underlying or {}).get("regularMarketPrice")
    return optmod.merge_chain(oc.calls, oc.puts), (float(spot) if spot else None), None


@st.cache_data(ttl=60, show_spinner=False)
def cached_underlying_vwap(ticker: str, market: str = "US", chain_timestamp: str | None = None
                           ) -> tuple[float | None, float | None]:
    """(VWAP, last price) from NSE quotes or Yahoo 5-minute bars."""
    if market == "India":
        try:
            return optmod.nse_underlying_vwap(ticker, chain_timestamp)
        except optmod.NSEOptionsError:
            return None, None
    import yfinance as yf
    df = yf.Ticker(ticker).history(period="5d", interval="5m")
    if df is None or df.empty:
        return None, None
    return optmod.vwap_today(df), float(df["Close"].iloc[-1])


def _opt_style(view: pd.DataFrame, atm: float, side: str):
    """Highlight the ATM strike, the max-OI cell and +/- change in OI."""
    oi_col, chg_col = "Open Int", "Change in OI"
    max_oi = view[oi_col].max()

    def _row(r):
        styles = [""] * len(r)
        cols = list(r.index)
        if r["Strike"] == atm:
            styles[cols.index("Strike")] = "background-color:#1f5fbf;color:white;font-weight:bold"
        if max_oi and r[oi_col] == max_oi:
            styles[cols.index(oi_col)] = "background-color:#1f5fbf;color:white;font-weight:bold"
        v = r[chg_col]
        if pd.notna(v) and v != 0:
            styles[cols.index(chg_col)] = ("background-color:#2e9e4f;color:white" if v > 0
                                           else "background-color:#d9412b;color:white")
        return styles

    fmt = {"Strike": "{:,.2f}", "Last": "{:,.2f}", "Open Int": "{:,.0f}",
           "Change in OI": lambda v: "—" if pd.isna(v) else f"{v:+,.0f}",
           "Volume": "{:,.0f}", "IV %": lambda v: "—" if pd.isna(v) else f"{v:.1f}",
           "PCR (OI)": lambda v: "—" if pd.isna(v) else f"{v:.2f}"}
    return view.style.apply(_row, axis=1).format(
        {k: v for k, v in fmt.items() if k in view.columns})


def _vwap_alert(prox: dict, spot: float, vwap: float, pcr_signal: str, beep: bool) -> None:
    """Blinking banner (+ optional Web-Audio beep) when price is at VWAP."""
    import time
    import streamlit.components.v1 as components
    hint = ("testing VWAP from above — support; a hold with put-heavy PCR favours a bounce"
            if prox["side"] == "above" else
            "testing VWAP from below — resistance; a reclaim with rising PCR favours a breakout")
    st.markdown(
        """<style>@keyframes vwapblink{0%,100%{background:#fff3b0;box-shadow:0 0 6px #ffd400}
        50%{background:#ffd400;box-shadow:0 0 22px #ffb300}}
        .vwap-alert{animation:vwapblink 1s ease-in-out infinite;border:2px solid #e0a800;
        border-radius:8px;padding:10px 14px;color:#3b2f00;font-weight:600;margin:6px 0}</style>"""
        f"<div class='vwap-alert'>🔔 PRICE AT VWAP — {spot:,.2f} vs VWAP {vwap:,.2f} "
        f"({prox['gap_pct']:+.2f}%) · {hint} · PCR signal: {pcr_signal}</div>",
        unsafe_allow_html=True)
    if beep:
        # Timestamp forces a fresh iframe so the beep replays on every refresh.
        components.html(
            f"""<script>/*{time.time()}*/
            try {{
              const ctx = new (window.AudioContext || window.webkitAudioContext)();
              [0, 0.35, 0.7].forEach(t => {{
                const o = ctx.createOscillator(), g = ctx.createGain();
                o.type = "sine"; o.frequency.value = 880;
                g.gain.setValueAtTime(0.25, ctx.currentTime + t);
                g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + t + 0.25);
                o.connect(g); g.connect(ctx.destination);
                o.start(ctx.currentTime + t); o.stop(ctx.currentTime + t + 0.25);
              }});
            }} catch (e) {{}}
            </script>""",
            height=0)

_TAB_BLINK_JS = r"""
window.__vwapTab = (function () {
  var timer = null, orig = null, phase = false;
  function iconLink() {
    var l = document.querySelector("link[rel~='icon']");
    if (!l) { l = document.createElement("link"); l.rel = "icon"; document.head.appendChild(l); }
    return l;
  }
  function dot(color, filled) {
    return "data:image/svg+xml," + encodeURIComponent(
      "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><circle cx='8' cy='8' r='6' fill='"
      + (filled ? color : "none") + "' stroke='" + color + "' stroke-width='2.5'/></svg>");
  }
  function stop() {
    if (timer) { clearInterval(timer); timer = null; }
    if (orig) { document.title = orig.title; iconLink().href = orig.href; orig = null; }
  }
  function start(color, emoji, label) {
    if (timer) { clearInterval(timer); }
    if (!orig) { orig = { title: document.title, href: iconLink().href }; }
    function tick() {
      phase = !phase;
      // Both phases carry the colour and the label, so the state stays readable even
      // when the browser slows timers in a background tab.
      document.title = (phase ? emoji : "⚪") + " " + label;
      iconLink().href = dot(color, phase);
    }
    tick();
    timer = setInterval(tick, 700);
  }
  return { start: start, stop: stop };
})();
"""
_TAB_BIAS = {"bullish": ("#2e9e4f", "🟢", "Bullish"), "bearish": ("#d9412b", "🔴", "Bearish"),
             "sideways": ("#e0a800", "🟡", "Sideways")}


def _browser_tab_alert(state: dict | None) -> None:
    """Blink the browser tab's title and icon while price is at VWAP.

    Colour follows the options bias: red bearish, green bullish, yellow sideways.
    ``None`` stops the blinking and restores the normal title and icon. The blinker
    runs in the main page (not the component iframe), so it keeps going between
    reruns and while the tab is in the background.
    """
    import json
    import time
    import streamlit.components.v1 as components
    if state:
        color, emoji, word = _TAB_BIAS.get(state["bias"], _TAB_BIAS["sideways"])
        pcr = state.get("pcr")
        pcr_text = "" if pcr is None else (" PCR ∞" if pcr == float("inf") else f" PCR {pcr:.2f}")
        label = f"{state['ticker']} at VWAP {state['vwap']:,.2f} · {word}{pcr_text}"
        call = f"w.__vwapTab.start({json.dumps(color)}, {json.dumps(emoji)}, {json.dumps(label)});"
    else:
        call = "w.__vwapTab.stop();"
    components.html(
        f"""<script>/*{time.time()}*/
        try {{
          var w = window.parent;
          if (!w.__vwapTab) {{
            var s = w.document.createElement("script");
            s.textContent = {json.dumps(_TAB_BLINK_JS)};
            w.document.head.appendChild(s);
          }}
          {call}
        }} catch (e) {{}}
        </script>""",
        height=0)

def _render_weekly_range(ticker: str, expiries: tuple, market: str, log_it: bool) -> None:
    """Weekly range from the expiry covering the next week: nearest OI walls,
    pin strikes and the options-implied expected move."""
    import altair as alt
    now = optmod.now_market(market)
    default, is_weekly = optmod.weekly_expiry(expiries, now.date(), market)
    st.markdown("#### 📏 Weekly range (from options)")
    if default is None:
        st.info("No upcoming expiry to build a weekly range from.")
        return
    head = st.columns([1, 3])
    upcoming = [e for e in expiries if e > f"{now:%Y-%m-%d}"]
    expiry = head[0].selectbox("Range expiry", upcoming, index=upcoming.index(default),
                               key=f"wr_exp_{market}_{ticker}",
                               help="Defaults to the last expiry within the next 7 days "
                                    "(a Friday for US where there is one).")
    today_open = (now.weekday() < 5
                  and now < optmod.expiry_close(f"{now:%Y-%m-%d}", market))
    first = now.date() if today_open else now.date() + pd.Timedelta(days=1)
    sessions = len(pd.bdate_range(first, expiry))
    if expiry == default and not is_weekly:
        head[1].warning(f"No weekly expiry for {ticker} — using **{expiry}**. Its open "
                        "interest covers positions to that date, not just this week.")
    else:
        head[1].caption(f"Expiry **{expiry}** · **{sessions}** trading session"
                        f"{'s' if sessions != 1 else ''} left"
                        + (", including today" if today_open else "") + " (holidays not counted).")
    try:
        chain, spot, _ = cached_option_chain(ticker, expiry, market)
    except Exception as exc:
        st.warning(f"Couldn't load the {expiry} chain: {exc}")
        return
    if not spot:
        try:
            spot = cached_underlying_vwap(ticker, market)[1]
        except Exception:
            spot = None
    if chain.empty or not spot:
        st.warning("Option chain or underlying price unavailable for the weekly range.")
        return
    snap = optmod.nse_symbol(ticker) + ".NS" if market == "India" else ticker
    if market == "US":
        baseline, _ = optmod.load_baseline(snap, expiry, now)
        if log_it and optmod.oi_is_reliable(chain):
            optmod.save_strike_snapshot(snap, expiry, chain, now)
        chain = optmod.add_change_in_oi(chain, baseline)
    wr = optmod.weekly_range(chain, float(spot), expiry, now, market)
    _illiquid_range_warning(chain, float(spot), wr, market)
    _range_view(wr, float(spot), "this week", key="weekly")


def _illiquid_range_warning(chain, spot: float, wr: dict, market: str = "US") -> None:
    width = max(wr["move"]["band"] or 0.05 * spot, 0.02 * spot)
    liq = optmod.near_spot_liquidity(chain, spot, width)
    if not optmod.oi_is_reliable(chain, market):
        st.warning("Open interest isn't reported for this expiry yet, so there are no walls "
                   "or pin below — only the expected-move band from option prices.")
    elif liq["oi"] < optmod.BIAS_MIN_OI:
        st.warning(
            f"Thin option market: only {liq['oi']:,.0f} contracts of open interest near "
            "spot, so the walls and pin below are a few contracts each and don't mark real "
            "support or resistance. The expected-move band (from implied volatility) is "
            "still a rough guide if the option prices are fresh.")


def _range_view(wr: dict, spot: float, period: str, key: str) -> None:
    """Metrics, range chart and level table for one expiry's options range."""
    import altair as alt
    mv = wr["move"]

    def lvl(v):
        return f"{v:,.2f}" if v is not None else "—"

    def pct(v):
        return f"{(v / spot - 1) * 100:+.1f}%" if v is not None else None

    m = st.columns(5)
    m[0].metric("Range low", lvl(wr["range_low"]), pct(wr["range_low"]), delta_color="off",
                help=f"From the {wr['low_basis']}: the nearest put wall when it lies inside the "
                     "expected move, otherwise the bottom of the expected move.")
    m[1].metric("Spot", lvl(spot),
                f"{wr['position_pct']:.0f}% up the range" if wr["position_pct"] is not None else None,
                delta_color="off")
    m[2].metric("Range high", lvl(wr["range_high"]), pct(wr["range_high"]), delta_color="off",
                help=f"From the {wr['high_basis']}: the nearest call wall when it lies inside the "
                     "expected move, otherwise the top of the expected move.")
    m[3].metric("Expected move", f"±{mv['band']:,.2f}" if mv["band"] else "—",
                f"±{mv['band'] / spot * 100:.1f}%" if mv["band"] else None, delta_color="off",
                help="About one standard deviation to expiry (roughly a 68% chance of finishing "
                     "inside). "
                     + (f"From ATM IV {mv['iv']:.1f}%." if mv["basis"] == "IV" else
                        "From the ATM straddle (IV unavailable)." if mv["basis"] else "")
                     + (f" ATM straddle costs {mv['straddle']:,.2f}." if mv["straddle"] else ""))
    m[4].metric("Pin", ", ".join(f"{x:,.2f}" for x in wr["pins"]) or "None",
                help="Strike with large, matched call and put OI — usually one combined position. "
                     "It tends to pull price toward it in the last sessions before expiry, and "
                     "only matters once price is within about 1% of it.")

    pts = [("Range low", wr["range_low"], "#7a1f2b"), ("Range high", wr["range_high"], "#2e9e4f"),
           ("Spot", float(spot), "#1f5fbf")]
    pts += [(f"Pin {x:,.2f}", x, "#e0a800") for x in wr["pins"]]
    pts = [(n, v, c) for n, v, c in pts if v is not None]
    xs = [v for _, v, _ in pts] + [x for x in (wr["low"], wr["high"]) if x is not None]
    pad = (max(xs) - min(xs)) * 0.08 or spot * 0.01
    scale = alt.Scale(domain=[min(xs) - pad, max(xs) + pad], zero=False)
    marks = pd.DataFrame(pts, columns=["Level", "Price", "Colour"]).sort_values("Price")
    # Alternate labels above and below the line so close levels don't overlap.
    marks["dy"] = [-16 if i % 2 == 0 else 18 for i in range(len(marks))]
    layers = []
    if wr["low"] is not None:
        layers.append(alt.Chart(pd.DataFrame({"a": [wr["low"]], "b": [wr["high"]]})).mark_rect(
            opacity=0.15, color="#1f5fbf", height=34).encode(
            x=alt.X("a:Q", scale=scale, title=None), x2="b:Q"))
    if wr["range_low"] is not None and wr["range_high"] is not None:
        layers.append(alt.Chart(pd.DataFrame({"a": [wr["range_low"]], "b": [wr["range_high"]]}))
                      .mark_rule(strokeWidth=4, color="gray").encode(
            x=alt.X("a:Q", scale=scale, title=None), x2="b:Q"))
    base = alt.Chart(marks).encode(x=alt.X("Price:Q", scale=scale, title=None),
                                   color=alt.Color("Colour:N", scale=None),
                                   tooltip=["Level", alt.Tooltip("Price:Q", format=",.2f")])
    layers.append(base.mark_point(filled=True, size=160, shape="diamond"))
    for dy in (-16, 18):
        layers.append(base.transform_filter(f"datum.dy == {dy}")
                      .mark_text(dy=dy, fontSize=12, fontWeight="bold")
                      .encode(text=alt.Text("Price:Q", format=",.2f")))
    st.altair_chart(alt.layer(*layers).properties(height=90), use_container_width=True)
    st.caption("Shaded band: expected move to expiry · grey bar: range to watch · "
               "diamonds: range low (maroon), spot (blue), range high (green), pins (amber).")

    if wr["rows"]:
        tbl = pd.DataFrame(wr["rows"])
        tbl["Change in OI"] = pd.to_numeric(tbl["Change in OI"], errors="coerce")
        tbl["Inside expected move"] = tbl["Inside expected move"].map(
            {True: "Yes", False: f"No — less likely tested {period}", None: "—"})
        st.dataframe(tbl, hide_index=True, use_container_width=True,
                     height=45 + 36 * len(tbl), key=f"range_tbl_{key}", column_config={
            "Strike": st.column_config.NumberColumn(format="%.2f"),
            "OI": st.column_config.NumberColumn(format="%d"),
            "Change in OI": st.column_config.NumberColumn(
                format="%+d", help="Growing OI strengthens a wall; shrinking OI weakens it. "
                                   "For US tickers this is blank until a snapshot of this "
                                   "expiry from an earlier session exists."),
            "From spot %": st.column_config.NumberColumn(format="%+.1f%%"),
        })
    st.caption("Walls show where option positions are concentrated, not prices the market must "
               "respect: price breaks through them regularly, and they shift as positions roll. "
               "A nearest wall needs at least 2× the typical strike's OI and 5% of the largest. "
               "Educational info, not investment advice.")


def _bias_gauge(bias: dict) -> None:
    """Horizontal -100..+100 gauge: red bearish, amber sideways, green bullish."""
    import altair as alt
    cut = optmod.BIAS_CUTOFF
    zones = pd.DataFrame({"a": [-100, -cut, cut], "b": [-cut, cut, 100],
                          "c": ["#d9412b", "#e0a800", "#2e9e4f"],
                          "t": ["Bearish", "Sideways", "Bullish"], "m": [-62, 0, 62]})
    x = alt.X("a:Q", scale=alt.Scale(domain=[-100, 100]), title=None,
              axis=alt.Axis(values=[-100, -50, -cut, 0, cut, 50, 100]))
    layers = [
        alt.Chart(zones).mark_rect(opacity=0.28, height=30).encode(
            x=x, x2="b:Q", color=alt.Color("c:N", scale=None)),
        alt.Chart(zones).mark_text(fontSize=11, opacity=0.8).encode(
            x=alt.X("m:Q", scale=alt.Scale(domain=[-100, 100])), text="t:N",
            color=alt.Color("c:N", scale=None)),
    ]
    if bias["score"] is not None:
        colour = {"Bullish": "#2e9e4f", "Bearish": "#d9412b"}.get(bias["label"], "#e0a800")
        pt = pd.DataFrame({"s": [bias["score"]], "txt": [f"{bias['label']} {bias['score']:+d}"],
                           "c": [colour]})
        sx = alt.X("s:Q", scale=alt.Scale(domain=[-100, 100]))
        layers += [
            alt.Chart(pt).mark_rule(strokeWidth=4).encode(x=sx, color=alt.Color("c:N", scale=None)),
            alt.Chart(pt).mark_point(shape="triangle-down", filled=True, size=260, yOffset=-22)
            .encode(x=sx, color=alt.Color("c:N", scale=None)),
            alt.Chart(pt).mark_text(fontSize=14, fontWeight="bold", dy=-38).encode(
                x=sx, text="txt:N", color=alt.Color("c:N", scale=None)),
        ]
    st.altair_chart(alt.layer(*layers).properties(height=95), use_container_width=True)



def _render_bias(bias: dict, spot: float) -> None:
    sc = bias["scores"]
    if bias["label"] == "OI missing":
        st.info("The feed hasn't reported open interest for this expiry yet (Yahoo shows "
                "zero OI before the U.S. open and often on expiry day), and there isn't "
                "enough volume to read a bias from. Check again after the open.")
        return
    if bias["label"] == "Illiquid":
        liq = bias["liquidity"]
        st.warning(
            f"**Too illiquid to read a bias.** Only {liq['oi']:,.0f} contracts of open "
            f"interest and {liq['volume']:,.0f} traded within ±{bias['width']:,.0f} of spot "
            f"(need at least {optmod.BIAS_MIN_OI:,}). With so few contracts, one trade "
            "swings the PCR, so it says nothing about direction. Use the underlying's "
            "chart, or a liquid proxy (e.g. NIFTY or BANKNIFTY options).")
        return
    if bias["score"] is None:
        st.info("Not enough option data near spot to read a bias for this expiry.")
        return
    _bias_gauge(bias)

    def part(col, title, value, key, help_text):
        v = sc.get(key)
        word = ("—" if v is None else "bullish" if v >= 0.25 else "bearish" if v <= -0.25
                else "neutral")
        # Lead with the signed score so the arrow and colour follow the direction.
        col.metric(title, value,
                   "too few contracts" if v is None and value != "—" else
                   None if v is None else f"{v:+.2f} {word}",
                   delta_color="off" if v is None or abs(v) < 0.25 else "normal",
                   delta_arrow="off" if v is None else "auto",
                   help=help_text)

    def fmt(x):
        return "—" if x is None else "∞" if x == float("inf") else f"{x:.2f}"

    c = st.columns(5)
    c[0].metric("Bias", f"{bias['label']} {bias['score']:+d}",
                f"{bias['agree']} of {bias['used']} readings agree", delta_color="off",
                delta_arrow="off",
                help=f"Weighted score from −100 to +100: PCR by OI 35%, PCR by volume 25%, "
                     f"PCR by change in OI 25%, price vs VWAP 15%. ±{optmod.BIAS_CUTOFF} or beyond "
                     "reads bullish or bearish. More readings agreeing = a cleaner signal.")
    part(c[1], "PCR OI · near spot", fmt(bias["pcr_oi"]), "pcr_oi",
         "Put ÷ call open interest near spot. Above 1 = put-heavy (writers defending below).")
    part(c[2], "PCR Vol · near spot", fmt(bias["pcr_vol"]), "pcr_vol",
         "Put ÷ call volume near spot: today's flow.")
    part(c[3], "PCR ΔOI · near spot", fmt(bias["pcr_chg_oi"]), "pcr_chg_oi",
         "Put ÷ call change in OI near spot: positions added today. ∞ = puts added while "
         "calls were cut. The score uses the size of the shift: net puts added minus calls "
         f"added, where {optmod.CHG_OI_SPAN:.0%} of the OI near spot scores ±1.")
    vw = sc.get("vwap")
    c[4].metric("Price vs VWAP", "Above" if vw and vw > 0 else "Below" if vw else "—",
                None if vw is None else ("+ bullish" if vw > 0 else "- bearish"),
                delta_color="normal", help="Whether price action agrees with the options reading.")
    if bias.get("oi_missing"):
        st.caption("⚠️ Open interest isn't reported yet, so this reading uses volume "
                   "(and VWAP) only — before the open that is the previous session's volume.")
    st.caption(f"Readings use strikes within ±{bias['width']:,.2f} of spot (the expected move), so "
               "distant hedges don't swamp them. This reads current positioning — it is not a "
               "tested forecast, and PCR can stay extreme while price keeps trending. "
               "Educational info, not investment advice.")


_MARKER_STYLE = {   # kind -> (band colour, band opacity, label colour)
    "pin": ("#e0a800", 0.30, "#e0a800"),
    "resistance": ("#2e9e4f", 0.25, "#2e9e4f"),
    "support": ("#d9412b", 0.25, "#d9412b"),
    "resistance_major": ("#2e9e4f", 0.10, "#2e9e4f"),
    "support_major": ("#d9412b", 0.10, "#d9412b"),
}


def _oi_chart(view: pd.DataFrame, full: pd.DataFrame, spot: float, atm: float,
              oi_long: pd.DataFrame, measure: str = "oi"):
    """OI-by-strike bars with pins, nearest walls and largest walls marked.

    measure="volume" draws volume instead (used when the feed reports no OI);
    the wall/pin markers are OI-based, so they are left off then.
    """
    import altair as alt
    y_title = "OI" if measure == "oi" else "Volume"
    shown = set(view["strike"])
    marks = (pd.DataFrame([m for m in optmod.strike_markers(full, spot)
                           if m["strike"] in shown])
             if measure == "oi" else pd.DataFrame())
    top = float(oi_long["OI"].max() or 1)
    x = alt.X("strike:O", title="Strike", sort="ascending")
    y_scale = alt.Scale(domain=[0, top * 1.25])
    layers = []
    if not marks.empty:
        tops = view.set_index("strike")[["c_oi", "p_oi"]].max(axis=1)
        marks["top"] = marks["strike"].map(tops).astype(float)
        marks["band"] = marks["kind"].map(lambda k: _MARKER_STYLE[k][0])
        marks["opacity"] = marks["kind"].map(lambda k: _MARKER_STYLE[k][1])
        marks["ink"] = marks["kind"].map(lambda k: _MARKER_STYLE[k][2])
        marks["what"] = marks["kind"].map({
            "pin": "Pin: matched call and put OI", "resistance": "Nearest resistance",
            "support": "Nearest support", "resistance_major": "Largest call OI above spot",
            "support_major": "Largest put OI below spot"})
        tip = [alt.Tooltip("strike:O", title="Strike"), alt.Tooltip("what:N", title="Marker")]
        layers.append(alt.Chart(marks).mark_rect().encode(
            x=x, color=alt.Color("band:N", scale=None),
            opacity=alt.Opacity("opacity:Q", scale=None), tooltip=tip))
    layers.append(alt.Chart(oi_long).mark_bar().encode(
        x=x, y=alt.Y("OI:Q", scale=y_scale, title=y_title),
        color=alt.Color("side:N", scale=alt.Scale(range=["#2e9e4f", "#7a1f2b"])),
        xOffset="side:N", tooltip=["strike", "side", alt.Tooltip("OI:Q", format=",")]))
    spot_df = pd.DataFrame({"strike": [atm], "y": [top * 1.17], "label": ["Spot"]})
    layers.append(alt.Chart(spot_df).mark_rule(color="#1f5fbf", strokeWidth=2,
                                               strokeDash=[6, 3]).encode(x=x))
    layers.append(alt.Chart(spot_df).mark_text(color="#1f5fbf", fontWeight="bold",
                                               fontSize=12, dx=18).encode(
        x=x, y=alt.Y("y:Q", scale=y_scale, title=y_title), text="label:N"))
    if not marks.empty:
        layers.append(alt.Chart(marks).mark_text(fontWeight="bold", fontSize=12, dy=-9).encode(
            x=x, y=alt.Y("top:Q", scale=y_scale, title=y_title), text="label:N",
            color=alt.Color("ink:N", scale=None)))
    return alt.layer(*layers).resolve_scale(color="independent")



_PLAN_STYLE = {   # action -> (colour, icon, label)
    "BUY": ("#2e9e4f", "🟢", "BUY — bullish"),
    "SELL": ("#d9412b", "🔴", "SELL — bearish"),
    "WAIT": ("#e0a800", "⏳", "WAIT — not triggered yet"),
    "SELL PREMIUM": ("#e0a800", "🟡", "SIDEWAYS — sell premium"),
    "NO TRADE": ("#6b7280", "⚪", "NO TRADE"),
}


def _render_trade_plan(plan: dict, ticker: str, expiry: str, market: str) -> None:
    """Direction, option trade, stop and target from optmod.trade_plan."""
    cur = "₹" if market == "India" else "$"
    st.markdown(f"#### 🎯 Trade plan — {ticker} · expiry {expiry} ({plan['tenor']})")
    colour, icon, label = _PLAN_STYLE.get(plan["action"], _PLAN_STYLE["NO TRADE"])
    if plan["action"] == "WAIT":
        label = "WAIT — " + ("bullish" if plan["direction"] == "bull" else "bearish") + \
            ", entry not triggered"
    trade = plan["trade"] or "No position"
    cond = (f"<div style='margin-top:4px'>⏳ {plan['condition']}</div>"
            if plan.get("condition") else "")
    st.markdown(
        f"<div style='border-left:6px solid {colour};background:{colour}22;padding:10px 14px;"
        f"border-radius:6px'><div style='font-size:1.4rem;font-weight:700;color:{colour}'>"
        f"{icon} {label}</div><div style='margin-top:2px'>{plan.get('headline', '')}</div>"
        f"<div style='font-size:1.1rem;font-weight:600;margin-top:6px'>{trade}</div>{cond}</div>",
        unsafe_allow_html=True)
    if plan["stop"] is not None and plan["target"] is not None and plan["rr"] is not None:
        c = st.columns(4)
        c[0].metric("Underlying entry", f"{plan['entry']:,.2f}",
                    help="Current price, or for WAIT the VWAP level that triggers the entry. "
                         "Stop, target and reward/risk are measured from here.")
        c[1].metric("Stop (underlying)", f"{plan['stop']:,.2f}",
                    f"{(plan['stop'] / plan['entry'] - 1) * 100:+.2f}%", delta_arrow="off",
                    delta_color="off", help=plan["stop_basis"])
        c[2].metric("Target (underlying)", f"{plan['target']:,.2f}",
                    f"{(plan['target'] / plan['entry'] - 1) * 100:+.2f}%", delta_arrow="off",
                    delta_color="off", help=plan["target_basis"])
        c[3].metric("Reward / risk", f"{plan['rr']:.1f}",
                    help=f"Distance to target ÷ distance to stop. Needs "
                         f"{optmod.PLAN_MIN_RR} or more to trade.")
    pr = plan.get("premium")
    if pr:
        c = st.columns(4)
        if pr["type"] == "debit":
            c[0].metric("Option entry (premium)", f"{cur}{pr['entry']:,.2f}",
                        help="Last traded premium, or a model estimate when the last trade is "
                             "stale or the entry waits for a trigger — check the live bid/ask.")
            c[1].metric("Premium stop", f"{cur}{pr['stop']:,.2f}",
                        f"{(pr['stop'] / pr['entry'] - 1) * 100:+.0f}%", delta_arrow="off",
                        help="Exit when the option falls to this or the underlying hits its "
                             "stop, whichever comes first (estimate).")
            c[2].metric("Premium target", f"{cur}{pr['target']:,.2f}",
                        f"{(pr['target'] / pr['entry'] - 1) * 100:+.0f}%", delta_arrow="off",
                        help="Estimated premium when the underlying reaches its target, "
                             "assuming it gets there halfway through the time left.")
            c[3].metric("Risk per unit", f"{cur}{pr['max_loss']:,.2f}",
                        help=f"Entry minus premium stop. Worst case (a gap through the stop) "
                             f"is the whole premium, {cur}{pr['entry']:,.2f}. Multiply by the "
                             "lot size / contract multiplier.")
        else:
            c[0].metric("Credit received", f"{cur}{pr['entry']:,.2f}",
                        help="Net premium collected (last traded prices).")
            c[1].metric("Take profit: buy back at", f"{cur}{pr['target']:,.2f}",
                        help="Close once half the credit is earned.")
            c[2].metric("Stop: buy back at", f"{cur}{pr['stop']:,.2f}",
                        help="Close if the spread costs this much — or the underlying "
                             "closes beyond a short strike.")
            c[3].metric("Max loss per unit", f"{cur}{pr['max_loss']:,.2f}",
                        help="Spread width minus credit, if held to expiry beyond the wing. "
                             "Multiply by the lot size / contract multiplier.")
        legs = pd.DataFrame([{
            "Side": leg["side"].upper(), "Option": "CALL" if leg["kind"] == "c" else "PUT",
            "Strike": leg["strike"], "Premium": leg["premium"],
            "IV %": leg["iv"] * 100 if leg["iv"] else None,
            "Price source": ("model estimate at the entry trigger" if leg.get("at_trigger")
                             else "model estimate (last trade looks stale)" if leg.get("stale")
                             else "model estimate" if leg["estimated"] else "last traded"),
        } for leg in plan["legs"]])
        st.dataframe(legs, hide_index=True, use_container_width=True,
                     height=38 + 35 * len(legs),
                     column_config={
                         "Premium": st.column_config.NumberColumn(format=f"{cur}%.2f"),
                         "IV %": st.column_config.NumberColumn(format="%.1f"),
                         "Strike": st.column_config.NumberColumn(format="%g")})
    if plan.get("time_stop"):
        st.markdown(f"**Time stop:** {plan['time_stop']}")
    if plan["reasons"]:
        st.markdown("**Why:**\n" + "\n".join(f"- {r}" for r in plan["reasons"]))
    st.caption(
        "How the option is chosen: expiry today → buy the at-the-money call/put (only a quick "
        "move pays; exit before the close). Later expiry with a strong bias (±50) or more "
        f"than {optmod.PLAN_LONG_DAYS} days left → buy one strike in the money. Later expiry "
        "with a moderate bias → sell a credit spread at the wall on the other side. Sideways "
        "with walls outside half the expected move → iron condor. Rule-based and **not "
        "backtested**; premiums are last-traded prices and model estimates, so check the live "
        "bid/ask, and size for the lot. Educational, not investment advice.")


def _render_option_chain(ticker: str, expiry: str, n_strikes: int, log_it: bool,
                         alert: dict | None = None, market: str = "US") -> None:
    import altair as alt
    try:
        chain, spot, source_timestamp = cached_option_chain(ticker, expiry, market)
    except Exception as exc:
        st.error(f"Could not load the {ticker} {expiry} chain: {exc}")
        _browser_tab_alert(None)
        return
    try:
        vwap, last = cached_underlying_vwap(ticker, market, source_timestamp)
    except Exception:
        vwap, last = None, None
    spot = spot or last
    if chain.empty or not spot:
        st.warning("Option chain or underlying price unavailable.")
        _browser_tab_alert(None)
        return

    now = optmod.now_market(market)
    snapshot_ticker = optmod.nse_symbol(ticker) + ".NS" if market == "India" else ticker
    base_date = None
    if market == "India":
        full = chain
    else:
        baseline, base_date = optmod.load_baseline(snapshot_ticker, expiry, now)
        full = optmod.add_change_in_oi(chain, baseline)
    view = optmod.strike_window(full, spot, int(n_strikes))
    atm = optmod.atm_strike(view["strike"], spot)
    s_win = optmod.summarize(view, spot, vwap)
    s_all = optmod.summarize(full, spot, vwap)
    exp_range = optmod.weekly_range(full, spot, expiry, now, market)
    bias = optmod.options_bias(full, spot, exp_range["move"]["band"], vwap, market)
    s_win["bias_score"] = bias["score"]
    session_open = (optmod.nse_session_is_open(source_timestamp, now) if market == "India"
                    else optmod.us_session_is_open(now))
    plan = optmod.trade_plan(full, float(spot), expiry, now, bias, exp_range, vwap,
                             market, session_open)
    oi_ok = optmod.oi_is_reliable(chain, market)
    if log_it and market == "US" and oi_ok:
        # Only a chain with real OI may become tomorrow's change-in-OI baseline.
        optmod.save_strike_snapshot(snapshot_ticker, expiry, chain, now)
    if log_it and session_open:
        log = optmod.append_log(snapshot_ticker, expiry, s_win, now)
    else:
        log = optmod.load_log(snapshot_ticker, expiry)
        log = log[log["time"].astype(str).str.startswith(f"{now:%Y-%m-%d}")]

    zone = "IST" if market == "India" else "ET"
    source = (f"NSE as of {source_timestamp} IST" if source_timestamp else "NSE timestamp unavailable") \
        if market == "India" else "Yahoo Finance"
    st.markdown(f"#### {ticker} option data — expiry {expiry} · {source} · checked {now:%H:%M} {zone}")
    if market == "US" and not oi_ok:
        st.warning("Yahoo is reporting little or no open interest for this expiry "
                   "(common before the U.S. open or on expiry day). OI-based PCR, support/"
                   "resistance and max pain are unreliable until it refreshes, and this "
                   "chain is not saved as a change-in-OI baseline.")
    if not session_open:
        st.info("Market closed — price, VWAP and the option signal are from the last session, "
                "and no intraday snapshots are logged until the next session opens.")
    prox = optmod.vwap_proximity(spot, vwap, alert["pct"]) if alert else None
    at_vwap = bool(alert and alert["on"] and prox and prox["near"] and session_open)
    _browser_tab_alert({"ticker": ticker, "bias": s_win["bias"], "pcr": s_win["signal_pcr"],
                        "spot": spot, "vwap": vwap} if at_vwap else None)
    if market == "India" and vwap is None:
        st.caption("NSE VWAP is unavailable for this underlying. Indices are not traded, "
                   "and NSE cash quotes may be unavailable; the VWAP alert and option signal are disabled.")
    elif alert and alert["on"] and prox and not session_open:
        st.caption("VWAP alert suspended outside regular hours "
                   + ("(weekdays 09:15–15:30 IST, exchange timestamp under 15 minutes old)."
                      if market == "India" else "(weekdays 09:30–16:00 ET)."))
    elif alert and alert["on"] and prox and prox["near"]:
        _vwap_alert(prox, spot, vwap, s_win["signal"], alert["beep"])
    elif alert and alert["on"] and prox:
        st.caption(f"VWAP alert armed — price is {prox['gap_pct']:+.2f}% from VWAP "
                   f"(fires within ±{alert['pct']:.2f}%).")
    k = st.columns(7)
    k[0].metric("Spot", f"{spot:,.2f}")
    vwap_label = ("VWAP (latest NSE session)" if market == "India"
                  else "VWAP (today)" if session_open else "VWAP (last session)")
    k[1].metric(vwap_label, f"{vwap:,.2f}" if vwap else "—",
                f"{(spot / vwap - 1) * 100:+.2f}%" if vwap else None)
    def pcr_value(value):
        return f"{value:.2f}" if value is not None else "—"

    k[2].metric("PCR (OI)", pcr_value(s_win["pcr_oi"]),
                help=f"Whole chain: {pcr_value(s_all['pcr_oi'])}")
    k[3].metric("PCR (Volume)", pcr_value(s_win["pcr_vol"]),
                help=f"Whole chain: {pcr_value(s_all['pcr_vol'])}")
    k[4].metric("PCR (Δ OI)", s_win["chg_oi_label"] or "—",
                help="Put change in OI ÷ call change in OI vs the previous session. When one "
                     "side adds OI and the other cuts it, the ratio is undefined, so the "
                     "direction is shown instead: puts added · calls cut counts as bullish "
                     "(PCR above 1.2), calls added · puts cut as bearish (PCR below 0.8).")
    pain = optmod.max_pain(full)
    k[5].metric("Max pain", f"{pain:,.2f}" if pain else "—")
    k[6].metric("PCR signal", {"BUY": "🟢 BUY", "SELL": "🔴 SELL",
                               "NEUTRAL": "⚪ NEUTRAL"}.get(s_win["signal"], "—"),
                help=f"Quick read from {'change-in-OI' if s_win['signal_basis'] == 'ΔOI' else 'volume'} "
                     "PCR and price vs VWAP only. The Trade plan below combines all readings "
                     "with walls, expected move and time to expiry."
                     + ("" if session_open else " Market closed: last-session values."))
    _render_trade_plan(plan, ticker, expiry, market)
    atm_iv = optmod.atm_implied_volatility(full, spot)
    st.markdown("#### IV strategy guide")
    iv_cols = st.columns([1, 3])
    iv_value = f"{atm_iv:.1f}%" if atm_iv is not None and atm_iv >= 1 else "—"
    iv_cols[0].metric("ATM implied volatility", iv_value,
                      help="Annualized implied volatility averaged across the nearest-strike call and put.")
    iv_cols[1].info(
        "**IV high (relative to its own history):** consider a short put only if you "
        "understand the margin and settlement obligations; avoid paying a high premium to buy calls.\n\n"
        "**IV low (relative to its own history):** a long call may be cheaper in volatility terms.\n\n"
        "This feed provides current IV, not historical IV rank/percentile, so the displayed "
        "ATM IV alone cannot determine whether volatility is high or low. Short puts can "
        "incur substantial losses and assignment risk."
    )
    if atm_iv is not None and atm_iv < 1:
        st.warning(f"{'NSE' if market == 'India' else 'Yahoo'} returned near-zero ATM implied volatility for this chain; "
                   "treat the IV reading as unavailable and don't infer that IV is low.")
    st.caption(
        f"Largest call OI above spot: **{s_win['max_call_oi_strike'] or '—'}** · "
        f"Largest put OI below spot: **{s_win['max_put_oi_strike'] or '—'}** "
        "(see **Weekly range** above for the nearest walls) · "
        + ("Change in OI is provided by NSE." if market == "India" else
           f"Change in OI vs snapshot of **{base_date}**." if base_date else
           "Change in OI appears after a snapshot from an earlier session exists "
           "(open this tab on two different days).")
    )

    cols = st.columns(2)
    for col, side, title, color in ((cols[0], "c", "CALL OPTION", "#2e9e4f"),
                                    (cols[1], "p", "PUT OPTION", "#7a1f2b")):
        tbl = pd.DataFrame({
            "Strike": view["strike"], "Last": view[f"{side}_last"],
            "Open Int": view[f"{side}_oi"], "Change in OI": view[f"{side}_chg_oi"],
            "Volume": view[f"{side}_volume"], "IV %": view[f"{side}_iv"] * 100,
        }).sort_values("Strike", ascending=False)
        col.markdown(f"<div style='background:{color};color:white;text-align:center;"
                     f"font-weight:bold;padding:4px'>{ticker} {title}</div>",
                     unsafe_allow_html=True)
        col.dataframe(_opt_style(tbl, atm, side), hide_index=True, use_container_width=True,
                      height=min(38 + 35 * len(tbl), 640))
        chg = view[f"{side}_chg_oi"]
        col.markdown(
            f"**Total** — OI {view[f'{side}_oi'].sum():,.0f} · "
            f"ΔOI {('—' if chg.isna().all() else f'{chg.sum():+,.0f}')} · "
            f"Volume {view[f'{side}_volume'].sum():,.0f}")

    st.markdown("#### Intraday data")
    if log.empty:
        st.info("No snapshots yet today — turn on **Save snapshots** (and auto-refresh) "
                "to build the intraday PCR table and chart.")
    else:
        lg = log.copy()
        for c in ("call_vol", "put_vol", "pcr_vol", "pcr_oi", "pcr_chg_oi", "vwap", "spot"):
            lg[c] = pd.to_numeric(lg[c], errors="coerce")
        lg["Time"] = lg["time"].astype(str).str[-5:]
        intraday = pd.DataFrame({
            "Time": lg["Time"], "Call Vol": lg["call_vol"], "Put Vol": lg["put_vol"],
            "Diff (P−C vol)": lg["put_vol"] - lg["call_vol"], "PCR (Vol)": lg["pcr_vol"],
            "PCR (OI)": lg["pcr_oi"], "PCR (ΔOI)": lg["pcr_chg_oi"],
            "Option Signal": lg["signal"],
            "Bias": pd.to_numeric(lg["bias_score"], errors="coerce") if "bias_score" in lg
            else float("nan"),
            "VWAP": lg["vwap"], "Price": lg["spot"],
            "Price vs VWAP": [("Above" if p >= v else "Below") if pd.notna(v) else "—"
                              for p, v in zip(lg["spot"], lg["vwap"])],
        }).iloc[::-1]
        st.dataframe(
            intraday.style.map(
                lambda v: ("background-color:#2e9e4f;color:white" if v == "BUY" else
                           "background-color:#d9412b;color:white" if v == "SELL" else ""),
                subset=["Option Signal"]).format(
                {"Call Vol": "{:,.0f}", "Put Vol": "{:,.0f}", "Diff (P−C vol)": "{:+,.0f}",
                 "PCR (Vol)": "{:.2f}", "PCR (OI)": "{:.2f}", "PCR (ΔOI)": "{:.2f}", "Bias": "{:+.0f}",
                 "VWAP": "{:,.2f}", "Price": "{:,.2f}"}, na_rep="—"),
            hide_index=True, use_container_width=True)

    st.markdown("#### PCR charts")
    ch = st.columns(2)
    if len(log) >= 1:
        lg = log.copy()
        lg["time"] = pd.to_datetime(lg["time"])
        for c in ("pcr_vol", "pcr_oi", "pcr_chg_oi", "spot"):
            lg[c] = pd.to_numeric(lg[c], errors="coerce")
        pcr_long = lg.melt("time", ["pcr_vol", "pcr_oi", "pcr_chg_oi"], "PCR", "value").dropna()
        pcr_long["PCR"] = pcr_long["PCR"].map(
            {"pcr_vol": "PCR (Volume)", "pcr_oi": "PCR (OI)", "pcr_chg_oi": "PCR (ΔOI)"})
        base = alt.Chart(pcr_long).encode(x=alt.X("time:T", title=f"Time ({zone})"))
        lines = base.mark_line(point=True).encode(
            y=alt.Y("value:Q", title="PCR"), color="PCR:N",
            tooltip=["time:T", "PCR:N", alt.Tooltip("value:Q", format=".2f")])
        rules = alt.Chart(pd.DataFrame({"y": [optmod.BEAR_PCR, 1.0, optmod.BULL_PCR]})).mark_rule(
            strokeDash=[4, 4], color="gray").encode(y="y:Q")
        price = alt.Chart(lg).mark_line(color="#f2a900", strokeWidth=2).encode(
            x="time:T", y=alt.Y("spot:Q", title="Price", scale=alt.Scale(zero=False)),
            tooltip=["time:T", alt.Tooltip("spot:Q", format=",.2f")])
        ch[0].markdown("**Intraday PCR vs price** (dashed: 0.8 / 1.0 / 1.2)")
        ch[0].altair_chart(alt.layer(lines + rules, price).resolve_scale(y="independent"),
                           use_container_width=True)
    else:
        ch[0].info("Intraday PCR chart appears after the first saved snapshot.")

    sw = view.assign(
        **{"PCR (OI)": view["p_oi"] / view["c_oi"].where(view["c_oi"] > 0),
           "PCR (Volume)": view["p_volume"] / view["c_volume"].where(view["c_volume"] > 0)})
    sw_long = sw.melt("strike", ["PCR (OI)", "PCR (Volume)"], "PCR", "value").dropna()
    ch[1].markdown("**Strike-wise PCR** (put ÷ call; > 1 = put-heavy support)")
    ch[1].altair_chart(
        alt.Chart(sw_long).mark_bar().encode(
            x=alt.X("strike:O", title="Strike"), xOffset="PCR:N",
            y=alt.Y("value:Q", title="PCR"), color="PCR:N",
            tooltip=["strike", "PCR", alt.Tooltip("value:Q", format=".2f")])
        + alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[4, 4], color="gray")
        .encode(y="y:Q"),
        use_container_width=True)

    # Without reported OI the OI bars are all zero; show volume so the chart still
    # says where trading is concentrated. The column stays named "OI" for the chart.
    measure = "oi" if oi_ok else "volume"
    cols = {"oi": ["c_oi", "p_oi"], "volume": ["c_volume", "p_volume"]}[measure]
    oi_long = view.melt("strike", cols, "side", "OI")
    oi_long["side"] = oi_long["side"].map(dict(zip(
        cols, ["Call OI", "Put OI"] if measure == "oi" else ["Call volume", "Put volume"])))
    st.markdown(f"#### 🧭 Options bias — expiry {expiry}")
    _render_bias(bias, spot)
    if measure == "oi":
        st.markdown(f"**Open interest by strike** (ATM {atm:,.2f})")
    else:
        st.markdown(f"**Volume by strike** (ATM {atm:,.2f}) — open interest isn't reported "
                    "yet, so walls and pins can't be marked; volume shows where trading was.")
    st.altair_chart(_oi_chart(view, full, spot, atm, oi_long, measure),
                    use_container_width=True)
    st.markdown(
        "<span style='background:rgba(224,168,0,.35);padding:1px 6px;border-radius:4px'>"
        "<b>PIN</b></span> matched call and put OI — a magnet near expiry, not a wall &nbsp;·&nbsp; "
        "<span style='background:rgba(46,158,79,.30);padding:1px 6px;border-radius:4px'>"
        "<b>R</b></span> nearest resistance (call wall above spot) &nbsp;·&nbsp; "
        "<span style='background:rgba(217,65,43,.30);padding:1px 6px;border-radius:4px'>"
        "<b>S</b></span> nearest support (put wall below spot) &nbsp;·&nbsp; "
        "<b>R largest / S largest</b> lighter band: biggest wall on that side, often a distant "
        "hedge &nbsp;·&nbsp; <span style='color:#1f5fbf'><b>│ Spot</b></span> at-the-money strike. "
        "In-the-money bars are older positions, not walls.",
        unsafe_allow_html=True)
    sessions = len(pd.bdate_range(now.date(), expiry))
    st.markdown(f"#### 📐 Range to expiry {expiry}")
    st.caption(f"Same method as the weekly range, on the expiry selected above "
               f"(about {sessions} trading session{'s' if sessions != 1 else ''} to go).")
    _illiquid_range_warning(full, float(spot), exp_range, market)
    _range_view(exp_range, float(spot), "by this expiry", key="expiry")


@st.cache_data(ttl=300, show_spinner=False)
def cached_pcr_by_expiry(ticker: str, expiries: tuple[str, ...], market: str = "US") -> pd.DataFrame:
    rows = []
    for e in expiries:
        try:
            chain, spot, _ = cached_option_chain(ticker, e, market)
        except Exception:
            continue
        s = optmod.summarize(chain, spot or 0, None)
        rows.append({"Expiry": e, "PCR (OI)": s["pcr_oi"], "PCR (Volume)": s["pcr_vol"],
                     "Call OI": s["call_oi"], "Put OI": s["put_oi"],
                     "Call Vol": s["call_vol"], "Put Vol": s["put_vol"],
                     "Max pain": optmod.max_pain(chain)})
    return pd.DataFrame(rows)


with tab_opt:
    st.subheader("📊 Option Chain & PCR")
    st.caption(
        "Calls and puts around the at-the-money strike with open interest, change in OI, "
        "volume and IV, plus **PCR by OI, by volume and by change in OI**. Signal: "
        f"**BUY** when PCR ≥ {optmod.BULL_PCR} and price ≥ VWAP · **SELL** when PCR ≤ "
        f"{optmod.BEAR_PCR} and price < VWAP (uses ΔOI PCR when available, else volume PCR). "
        "Sources: NSE for India and Yahoo Finance for US options."
    )
    opt_choice = st.radio("Options market", ["Auto", "India (NSE)", "US (Yahoo)"],
                          horizontal=True, key="opt_market")
    st.caption("For NSE enter an F&O symbol such as NIFTY, BANKNIFTY or RELIANCE.NS. "
               "Auto recognizes NSE index names and .NS symbols; select India for other NSE symbols.")
    oc_c = st.columns([2, 1, 2, 1, 1, 1])
    opt_ticker = oc_c[0].text_input("Ticker", value="SMH", key="opt_ticker").strip().upper()
    opt_n = oc_c[1].number_input("Number of strikes", min_value=5, max_value=80, value=70,
                                 step=1, key="opt_n")
    opt_market = ("India" if opt_choice == "India (NSE)" or
                  (opt_choice == "Auto" and optmod.is_nse_ticker(opt_ticker)) else "US")
    opt_expiries, opt_error = (), None
    if opt_ticker:
        try:
            opt_expiries = cached_option_expiries(opt_ticker, opt_market)
        except Exception as exc:
            opt_error = str(exc)
        if opt_choice == "Auto" and opt_market == "US" and not opt_expiries:
            try:
                india_expiries = cached_option_expiries(opt_ticker, "India")
                if india_expiries:
                    opt_market, opt_expiries, opt_error = "India", india_expiries, None
            except Exception as exc:
                opt_error = opt_error or str(exc)
    if not opt_ticker:
        _browser_tab_alert(None)
        st.info("Enter a ticker to load its option chain.")
    elif not opt_expiries:
        _browser_tab_alert(None)
        st.warning(f"No option expiries available for **{opt_ticker}**. The symbol may not "
                   "have listed options, or the data source may be unavailable.")
        if opt_error:
            st.caption(f"Data source: {opt_error}")
    else:
        st.caption("Source: NSE · OI changes from the exchange · times in IST." if opt_market == "India"
                   else "Source: Yahoo Finance · US option data may be delayed · times in ET.")
        _today = f"{optmod.now_market(opt_market):%Y-%m-%d}"
        _default_exp = next((i for i, e in enumerate(opt_expiries)
                             if (e >= _today if opt_market == "India" else e > _today)), 0)
        opt_exp = oc_c[2].selectbox("Expiry", opt_expiries, index=_default_exp,
                                    key=f"opt_exp_{opt_market}_{opt_ticker}",
                                    help="Defaults to the nearest eligible expiry.")
        opt_log = oc_c[3].toggle("Save snapshots", value=True, key="opt_log",
                                 help="Stores local PCR history. Yahoo OI changes use earlier "
                                      "snapshots; NSE provides its own OI changes.")
        opt_auto = oc_c[4].radio("Auto-refresh", ["Off", "1 min", "5 min", "15 min"],
                                 key="opt_auto")
        if oc_c[5].button("🔄 Refresh", key="opt_refresh"):
            cached_option_expiries.clear()
            cached_option_chain.clear()
            cached_underlying_vwap.clear()
            cached_pcr_by_expiry.clear()

        every = {"Off": None, "1 min": "1m", "5 min": "5m", "15 min": "15m"}[opt_auto]
        al_c = st.columns([1, 1, 2, 3])
        opt_alert = {
            "on": al_c[0].toggle("🔔 VWAP alert", value=True, key="opt_vwap_alert",
                                 help="Blinking banner when price comes close to VWAP. The "
                                      "browser tab also blinks: red when options positioning is "
                                      "bearish (PCR ≤ 0.8), green when bullish (PCR ≥ 1.2), "
                                      "yellow when sideways."),
            "beep": al_c[1].toggle("🔊 Beep", value=True, key="opt_vwap_beep",
                                   help="Plays a beep in the browser when the alert fires."),
            "pct": al_c[2].number_input("Alert when within ± % of VWAP", min_value=0.01,
                                        max_value=2.0, value=0.15, step=0.05, format="%.2f",
                                        key="opt_vwap_pct"),
        }
        if opt_alert["on"] and not every:
            al_c[3].caption("Turn on **Auto-refresh** so the alert re-checks price on its own.")

        @st.fragment(run_every=every)
        def _opt_fragment():
            if every:
                cached_option_chain.clear()
                cached_underlying_vwap.clear()
            _render_weekly_range(opt_ticker, opt_expiries, opt_market, opt_log)
            _render_option_chain(opt_ticker, opt_exp, int(opt_n), opt_log, opt_alert, opt_market)

        _opt_fragment()

        with st.expander("PCR across expiries"):
            n_exp = (st.slider("Expiries", 2, min(16, len(opt_expiries)),
                               min(8, len(opt_expiries)), key="opt_n_exp")
                     if len(opt_expiries) > 2 else len(opt_expiries))
            load_expiries = (st.checkbox("Load NSE expiry comparison", key="opt_nse_compare")
                             if opt_market == "India" else True)
            by_exp = (cached_pcr_by_expiry(opt_ticker, tuple(opt_expiries[:n_exp]), opt_market)
                      if load_expiries else pd.DataFrame())
            if not by_exp.empty:
                import altair as alt
                long = by_exp.melt("Expiry", ["PCR (OI)", "PCR (Volume)"], "PCR", "value").dropna()
                st.altair_chart(
                    alt.Chart(long).mark_line(point=True).encode(
                        x=alt.X("Expiry:O"), y=alt.Y("value:Q", title="PCR"), color="PCR:N",
                        tooltip=["Expiry", "PCR", alt.Tooltip("value:Q", format=".2f")]),
                    use_container_width=True)
                st.dataframe(by_exp, hide_index=True, use_container_width=True)
    st.caption("PCR compares put and call activity; it does not identify buyers versus sellers "
               "or guarantee support or resistance. Not investment advice.")


with tab_trend_entry:
    st.subheader("🛡️ Trend Entry — weighted multi-timeframe, with exits & sizing")
    st.caption(
        "Weekly = direction (must: Supertrend bull + a fresh bullish MACD crossover + above "
        "the 30/40-week MA). Daily = setup (must: Supertrend bull + above 50-DMA). 4h = entry "
        "timing (Supertrend + MACD). 2h = fine timing. Weights W 40 · D 30 · 4h 20 · 2h 10; "
        "BUY needs score ≥ 70 plus every filter below. Scans every ETF in your config "
        "files (single stocks excluded)."
    )
    te_c = st.columns(4)
    te_markets = te_c[0].multiselect("Markets", ["India", "US"], default=["India", "US"],
                                     key="te_markets")
    te_wsma = te_c[1].radio("Weekly trend filter", [30, 40], horizontal=True,
                            format_func=lambda n: f"{n}-week MA", key="te_wsma")
    te_max = te_c[2].radio("Max positions per market", [2, 3], index=1, horizontal=True,
                           key="te_max")
    te_use_rs = te_c[3].toggle("Require weekly RS vs Nifty / S&P 500", value=True,
                               key="te_use_rs")
    te_c2 = st.columns(4)
    te_acct = {
        "India": te_c2[0].number_input("India account (₹)", min_value=0.0,
                                       value=1_000_000.0, step=50_000.0, key="te_acct_in"),
        "US": te_c2[1].number_input("US account ($)", min_value=0.0, value=50_000.0,
                                    step=5_000.0, key="te_acct_us"),
    }
    te_risk = te_c2[2].slider("Risk per trade (% of account)", 1.0, 2.0, 1.0, 0.25,
                              key="te_risk")
    te_blackout = te_c2[3].number_input("Event blackout (days ahead)", 0, 10, 2,
                                        key="te_blackout")
    te_cross_weeks = st.slider(
        "Weekly MACD crossover must be within the last N weeks", 1, 26,
        trend_entry.MACD_CROSS_WEEKS, key="te_cross_weeks",
        help="Older crossovers are treated as an established trend, not a fresh entry "
             "signal (WATCH).",
    )
    with st.expander("Event calendar (Fed / CPI / PCE) and extra dates"):
        te_extra_text = st.text_area(
            "Extra blackout dates, one per line as YYYY-MM-DD label "
            "(e.g. RBI policy, Union Budget, big Indian earnings)",
            key="te_extra_events", height=90,
        )
        te_check_earnings = st.toggle("Check earnings of top-5 holdings (India & US BUYs)",
                                      value=True, key="te_check_earnings")
        te_holdings_text = st.text_area(
            "India top-holdings (edit to match the latest factsheet; one ETF per line as "
            "ETF = SYM1, SYM2, …). US holdings come from Yahoo; add a US line to override.",
            value="\n".join(f"{etf} = {', '.join(syms)}"
                            for etf, syms in trend_entry.TOP_HOLDINGS["India"].items()),
            key="te_holdings", height=160,
        )
        st.caption("Gold/silver ETFs are skipped (no earnings). Broad index ETFs "
                   "(Next 50, Midcap 150, Smallcap 250, Momentum 100) are skipped unless "
                   "listed above.")
        st.caption(
            "Built-in dates: [FOMC](https://www.federalreserve.gov/monetarypolicy/"
            "fomccalendars.htm) · [CPI](https://www.bls.gov/schedule/news_release/cpi.htm) · "
            "[PCE](https://www.bea.gov/news/schedule). Verify near each release — "
            "agencies occasionally reschedule."
        )
    te_extra = []
    for line in (te_extra_text or "").splitlines():
        parts = line.strip().split(maxsplit=1)
        if parts:
            te_extra.append((parts[0], parts[1] if len(parts) > 1 else "Custom event"))
    today = _dt.date.today()
    te_events = trend_entry.upcoming_events(today, int(te_blackout), te_extra)
    if te_events:
        st.warning("⏸️ Entry blackout — " + "; ".join(
            f"{label} on {d:%a %b %d}" for d, label in te_events)
            + ". New entries are held until after the release.")
    nxt = trend_entry.upcoming_events(today, 45, te_extra)[:4]
    if nxt:
        st.caption("Next events: " + " · ".join(f"{label} {d:%b %d}" for d, label in nxt))

    if st.button("🔍 Scan all config ETFs", type="primary", key="te_scan"):
        results, notes = [], []
        with st.spinner("Downloading weekly / daily / 4h / 2h data…"):
            for m in te_markets:
                tickers, note = _trend_entry_universe(m)
                if note:
                    notes.append(f"{m}: {note}")
                bench = load_frames(MARKETS[m]["benchmark"]).get("1wk")

                def _one(t, m=m, bench=bench):
                    try:
                        return trend_entry.evaluate(t, m, load_frames(t), bench, int(te_wsma))
                    except Exception as exc:
                        return {"ticker": t, "market": m, "error": str(exc)[:80]}

                with ThreadPoolExecutor(max_workers=SCAN_MAX_WORKERS) as pool:
                    for row in pool.map(_one, tickers):
                        if not row.get("error"):
                            try:
                                row["levels"] = rotation._levels(
                                    load_frames(row["ticker"])["1d"], row["price"],
                                    "INR" if m == "India" else "USD")
                            except Exception:
                                row["levels"] = None
                        results.append(row)
        st.session_state["te_results"] = {"rows": results, "notes": notes,
                                          "wsma": int(te_wsma)}

    te_state = st.session_state.get("te_results")
    if not te_state:
        st.info("Click **Scan all config ETFs** to run the screen.")
    else:
        if te_state["wsma"] != int(te_wsma):
            st.caption("Weekly MA setting changed — rescan to apply it.")
        for note in te_state["notes"]:
            st.warning(note)
        rows = [dict(r) for r in te_state["rows"] if r["market"] in te_markets]
        for r in rows:
            r["gate"], r["reasons"] = trend_entry.entry_gate(r, te_use_rs, int(te_cross_weeks))
            r["reasons"] = list(r["reasons"])
            if r["gate"] == "BUY" and te_events:
                r["gate"] = "WAIT"
                r["reasons"].append("event blackout: " + ", ".join(l for _, l in te_events))
        te_overrides = trend_entry.parse_holdings_overrides(te_holdings_text)
        for m in te_markets:
            m_rows = [r for r in rows if r["market"] == m]
            for r in m_rows:
                if r["gate"] != "BUY" or not te_check_earnings:
                    continue
                holdings = trend_entry.holdings_for(r["ticker"], m, te_overrides)
                if holdings is None and m == "US":
                    holdings = list(cached_us_top_holdings(r["ticker"])) or None
                if holdings is None:
                    r["earnings"] = "⚠️ holdings unknown"
                    r["reasons"].append("top-holding earnings not checked (add holdings)")
                    continue
                if not holdings:
                    r["earnings"] = "n/a"
                    continue
                hits = cached_holding_earnings(tuple(holdings), int(te_blackout) + 3,
                                               ".NS" if m == "India" else "")
                r["earnings"] = "⏸️ " + ", ".join(hits) if hits else "✅ clear"
                if hits:
                    r["gate"] = "WAIT"
                    r["reasons"].append("top-holding earnings: " + ", ".join(hits))
            trend_entry.select_positions(m_rows, int(te_max))

        icon = {"BUY": "🟢 BUY", "WAIT": "🟡 WAIT", "WATCH": "👀 WATCH", "SKIP": "⚪ SKIP",
                "AVOID": "🔴 AVOID", "N/A": "— N/A"}
        order = {"BUY": 0, "WAIT": 1, "SKIP": 2, "WATCH": 3, "AVOID": 4, "N/A": 5}
        tf_icon = {1: "🟢", -1: "🔴", None: "—"}
        for m in te_markets:
            m_rows = sorted((r for r in rows if r["market"] == m),
                            key=lambda r: (order[r["final"]], -(r.get("score") or 0)))
            if not m_rows:
                continue
            sym = CCY_SYM[m]
            st.markdown(f"### {'🇮🇳 India' if m == 'India' else '🇺🇸 US'} "
                        f"(benchmark {MARKETS[m]['benchmark']})")
            picks = [r for r in m_rows if r["final"] == "BUY"]
            if picks:
                lines = []
                for r in picks:
                    plan = trend_entry.position_plan(r, te_acct[m], te_risk, int(te_max),
                                                     r.get("levels"))
                    r["plan"] = plan
                    if plan["units"]:
                        lines.append(
                            f"**{trend_entry.base_symbol(r['ticker'])}** — buy {plan['units']:,} "
                            f"@ ~{sym}{plan['entry']:,.2f} ({sym}{plan['value']:,.0f}), stop "
                            f"{sym}{plan['stop']:,.2f} (daily close), risk {sym}"
                            f"{plan['risk_amt']:,.0f}; "
                            + (f"sell ⅓ at {sym}{plan['t1']:,.2f}" if plan["t1"]
                               else "no resistance overhead")
                            + (f", ⅓ at {sym}{plan['t2']:,.2f}" if plan["t2"] else "")
                            + ", trail the rest on the daily Supertrend.")
                st.success("**Position plan**\n\n" + "\n\n".join(f"- {l}" for l in lines)
                           if lines else "BUY signals found, but sizing needs a valid stop.")
            else:
                st.info("No BUY today — all ETFs fail at least one filter. Cash is a position.")

            table = []
            for r in m_rows:
                lv = r.get("levels") or {}
                plan = r.get("plan") or trend_entry.position_plan(
                    r, te_acct[m], te_risk, int(te_max), lv) if not r.get("error") else {}
                table.append({
                    "Signal": icon[r["final"]],
                    "ETF": tradingview_url(r["ticker"]),
                    "Sector": MARKETS[m]["etfs"].get(r["ticker"], ""),
                    "Score": r.get("score"),
                    "W": tf_icon[r.get("weekly_st")] + (
                        (f" MACD↑ {r['weekly_macd_bars_since_cross']}w ago"
                         if r.get("weekly_macd_bars_since_cross") is not None else " MACD↑")
                        if r.get("weekly_macd_bull")
                        else " MACD↓" if r.get("weekly_macd_bull") is False else ""),
                    f"> {te_state['wsma']}W MA": "✅" if r.get("above_weekly_sma") else "❌" if r.get("above_weekly_sma") is False else "—",
                    "D": tf_icon[r.get("daily_st")] + (" >50DMA" if r.get("above_daily_sma50") else " <50DMA" if r.get("above_daily_sma50") is False else "")
                         + (" ✅" if r.get("daily_st") == 1 and r.get("above_daily_sma50") else ""),
                    "4h": tf_icon[r.get("h4_st")] + (" MACD↑" if r.get("h4_macd_bull") else " MACD↓" if r.get("h4_macd_bull") is False else ""),
                    "2h": tf_icon[r.get("h2_st")],
                    "RS vs mkt": ("= mkt" if r.get("is_benchmark") else
                                  f"{(r['rs_ratio'] - 1) * 100:+.1f}%" if r.get("rs_ratio") else "—"),
                    "ATR above 20DMA": round(r["ext_atr"], 1) if r.get("ext_atr") is not None else None,
                    "Weekly MACD cross": r.get("weekly_macd_zone") or "—",
                    "Price": r.get("price"),
                    "Entry": plan.get("entry") if plan else None,
                    "Stop (daily ST)": plan.get("stop") if plan else None,
                    "T1 (⅓)": plan.get("t1") if plan else None,
                    "T2 (⅓)": plan.get("t2") if plan else None,
                    "Earnings check": r.get("earnings", "—"),
                    "If held": trend_entry.exit_signal(r) or ("HOLD" if not r.get("error") else "—"),
                    "Why / notes": "; ".join(r.get("reasons") or []),
                })
            st.dataframe(
                pd.DataFrame(table), hide_index=True, use_container_width=True,
                column_config={
                    "ETF": st.column_config.LinkColumn("ETF", display_text=r"symbol=(?:NSE:)?(.+)$",
                                                       help="Open on TradingView"),
                    "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100,
                                                             format="%.0f"),
                    "Price": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                    "Entry": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                    "Stop (daily ST)": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                    "T1 (⅓)": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                    "T2 (⅓)": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                },
            )
        st.caption(
            "**Exits:** stop = daily close below the daily Supertrend · trend exit = weekly "
            "Supertrend turns bearish or weekly MACD crosses down · sell ⅓ ~1% below each "
            "resistance. **Sizing:** units = account × risk% ÷ (entry − stop), capped at "
            "account ÷ max positions; one ETF per correlated group (e.g. QQQ/XLK/SMH = one "
            "bet). WATCH = weekly trend intact but the MACD crossover is stale, the daily "
            "setup isn't ready, score < 70 or RS weak. WAIT = setup valid but chasing (>3 ATR "
            "above 20-DMA → entry shown is the 4h/daily Supertrend pullback level) or an "
            "event/earnings blackout. Trend "
            "following typically wins only 35–45% of trades; profits come from a few big "
            "winners. Data from Yahoo Finance; latest bars may still be forming. "
            "Not investment advice."
        )

with tab_rotation:
    st.subheader("🧭 Sector rotation — India & U.S.")
    st.caption(
        "A live, source-linked ETF rotation screen. The largest qualifying ETF in each "
        "bucket is the signal ETF; alternatives are ordered by reported AUM, then "
        "three-month average daily traded value. The Y/M/W/D scores follow the "
        "specified 2-of-3 rules and are not forecasts."
    )
    filter_cols = st.columns(2)
    use_inav_check = filter_cols[0].toggle(
        "Require India iNAV within 0.5%", value=True, key="rotation_use_inav_check",
    )
    use_turnover_filter = filter_cols[1].toggle(
        "Filter by 3-month traded value", value=True, key="rotation_use_turnover_filter",
    )
    if use_inav_check:
        st.info(
            "NSE's ETF feed does not provide live iNAV. Indian entry actions stay "
            "blocked until you enter iNAV from your ETF issuer/broker and the price "
            "is within 0.5%. Published NAV is not a substitute for live iNAV."
        )
    else:
        st.caption(
            "India iNAV check is off; entry actions are not checked against iNAV. "
            "Published NAV is not a substitute for live iNAV."
        )
    if not use_turnover_filter:
        st.warning("Traded-value filtering is off; thinly traded ETFs may have wider spreads.")
    setting_cols = st.columns(2)
    us_min_turnover = setting_cols[0].number_input(
        "U.S. minimum 3-month average traded value (USD/day)",
        min_value=0.0, value=1_000_000.0, step=250_000.0,
        key="rotation_us_min_turnover", disabled=not use_turnover_filter,
    )
    india_min_turnover_cr = setting_cols[1].number_input(
        "India minimum 3-month average traded value (₹ crore/day)",
        min_value=0.0, value=1.0, step=0.25,
        key="rotation_india_min_turnover_cr", disabled=not use_turnover_filter,
    )
    st.caption(
        "Minimum AUM is fixed to your rule: US ≥ $250M; India ≥ ₹100 crore. "
        "When enabled, default traded-value cutoffs are $1M/day and ₹1 crore/day. "
        "Filter changes update the results using cached data; refresh fetches new data. "
        "The sector buckets and candidate ETF symbols follow your supplied India/U.S. "
        "mapping. India candidates must also appear in NSE's live ETF market feed."
    )

    def _rotation_value(value, currency):
        if value is None or pd.isna(value):
            return "—"
        symbol = "₹" if str(currency).startswith("INR") else "$"
        if str(currency).startswith("INR"):
            if value < 0.1:
                return f"{symbol}{value * 10_000_000:,.0f}"
            if value < 1:
                return f"{symbol}{value:,.2f} cr"
            return f"{symbol}{value:,.1f} cr"
        if value >= 1e9:
            return f"{symbol}{value / 1e9:.2f}B"
        if value >= 1e6:
            return f"{symbol}{value / 1e6:.0f}M"
        if value >= 1e3:
            return f"{symbol}{value / 1e3:,.1f}K"
        return f"{symbol}{value:,.2f}"

    def _rotation_chart_url(ticker, market):
        return tradingview_url(rotation.history_symbol(ticker, market))

    def _rotation_chart_column(label):
        return st.column_config.LinkColumn(
            label, help="Open the ETF chart on TradingView",
            display_text=r"symbol=(?:NSE:)?(.+)$",
        )

    def _rotation_buy_gate(row, inav):
        action = row["Model action"]
        needs_buy = action.startswith(("OVERWEIGHT", "ACCUMULATE", "WATCHLIST"))
        if row["Market"] != "India" or not needs_buy:
            return action, None
        if inav is None or pd.isna(inav) or float(inav) <= 0:
            return "BLOCKED — enter live iNAV (≤0.5% rule)", None
        deviation = (row["Price"] / float(inav) - 1) * 100
        if abs(deviation) > 0.5:
            return f"WAIT — {deviation:+.2f}% from iNAV (>0.5%)", deviation
        return f"{action} · iNAV ✓ ({deviation:+.2f}%)", deviation

    minimum_turnover = {
        "US": float(us_min_turnover),
        "India": float(india_min_turnover_cr) * 10_000_000.0,
    }
    previous_report = st.session_state.get("sector_rotation_results")
    turnover_changed = bool(previous_report) and (
        "scan_id" not in previous_report
        or previous_report.get("traded_value_filter") != use_turnover_filter
        or (use_turnover_filter and previous_report.get("min_turnover") != minimum_turnover)
    )
    rotation_clicked = st.button(
        "🔄 Refresh live sector rotation", type="primary", key="rotation_refresh")
    if rotation_clicked or turnover_changed:
        st.session_state.pop("sector_rotation_results", None)
        if rotation_clicked:
            cached_rotation_nse_snapshot.clear()
            cached_rotation_amfi_aum.clear()
            cached_rotation_us_funds.clear()
            cached_rotation_histories.clear()
        try:
            rotation_rows_by_market = {}
            rotation_missing_by_market = {}
            source_meta = {}
            india_quotes = pd.DataFrame()
            india_aum = {}
            amfi_report = None
            if "India" in selected_markets:
                with st.spinner("Loading NSE ETF quotes and AMFI quarterly AUM…"):
                    nse_snapshot = cached_rotation_nse_snapshot()
                    india_quotes = nse_snapshot["frame"].set_index("symbol", drop=False)
                    amfi_report = cached_rotation_amfi_aum()
                    india_aum = amfi_report["aum_crore"]
                source_meta["India"] = {
                    "quote_time": nse_snapshot.get("timestamp"),
                    "nav_date": nse_snapshot.get("nav_date"),
                    "aum_quarter": amfi_report.get("quarter"),
                    "aum_url": amfi_report.get("url"),
                }

            specs_by_market = {}
            us_fund_snapshots = {}
            for market in selected_markets:
                if market == "US":
                    specs = rotation.us_universe(etfs.MARKETS["US"]["etfs"])
                    us_fund_snapshots = cached_rotation_us_funds(
                        tuple(sorted({spec.symbol for spec in specs})))
                    source_meta["US"] = {"aum_quarter": None}
                else:
                    specs = rotation.india_universe(india_quotes.reset_index(drop=True))
                specs_by_market[market] = specs

            minimum_aum = {"US": 250_000_000.0, "India": 100.0}
            candidate_data = {"US": {}, "India": {}}
            eligible_tickers = set()
            benchmark_by_market = {"US": "SPY", "India": "NIFTYBEES"}
            missing_by_market = {market: [] for market in selected_markets}
            if "India" in selected_markets:
                missing_by_market["India"].extend(
                    f"{symbol} ({bucket}): not present in the NSE ETF quote feed"
                    for bucket, symbol in rotation.missing_india_symbols(
                        india_quotes.reset_index(drop=True))
                )

            for market, specs in specs_by_market.items():
                for spec in specs:
                    if market == "US":
                        fund = us_fund_snapshots.get(spec.symbol, {})
                        aum_value = fund.get("aum")
                        aum_name = "Yahoo Finance"
                    else:
                        aum_value, aum_name = rotation.india_aum_for(spec, india_aum)
                        fund = {}
                    if aum_value is None or not math.isfinite(float(aum_value)):
                        missing_by_market[market].append(
                            f"{spec.symbol}: AUM not matched in latest source report")
                        continue
                    if float(aum_value) < minimum_aum[market]:
                        continue
                    candidate_data[market][(spec.bucket, spec.symbol)] = {
                        "spec": spec, "aum": float(aum_value),
                        "aum_name": aum_name, "fund": fund,
                    }
                    eligible_tickers.add(rotation.history_symbol(spec.symbol, market))
                eligible_tickers.add(rotation.history_symbol(benchmark_by_market[market], market))

            with st.spinner(
                f"Downloading five years of daily history for {len(eligible_tickers)} ETFs…"):
                histories = cached_rotation_histories(tuple(sorted(eligible_tickers)))

            for market, candidates in candidate_data.items():
                if market not in selected_markets:
                    continue
                benchmark = benchmark_by_market[market]
                benchmark_history = histories.get(rotation.history_symbol(benchmark, market))
                bench_up = (rotation.benchmark_uptrend(benchmark_history)
                            if benchmark_history is not None and not benchmark_history.empty
                            else None)
                quote_records = (india_quotes.to_dict("index") if market == "India" else {})
                eligible_by_bucket = {}
                for candidate in candidates.values():
                    ticker = candidate["spec"].symbol
                    frame = histories.get(rotation.history_symbol(ticker, market))
                    if frame is None or frame.empty:
                        missing_by_market[market].append(
                            f"{ticker}: Yahoo history unavailable for "
                            f"{rotation.history_symbol(ticker, market)}; skipped")
                        continue
                    if len(frame) < 260:
                        missing_by_market[market].append(
                            f"{ticker}: less than one year of daily price history")
                        continue
                    recent = frame.tail(63)
                    traded_value = (
                        (recent["Close"].astype(float) * recent["Volume"].astype(float))
                        .replace([math.inf, -math.inf], float("nan")).dropna()
                        if "Volume" in recent else pd.Series(dtype=float)
                    )
                    average_traded_value = (
                        float(traded_value.mean()) if len(traded_value) >= 40 else None)
                    if average_traded_value is None:
                        missing_by_market[market].append(
                            f"{ticker}: insufficient 3-month volume history"
                            + ("; skipped" if use_turnover_filter else "; traded value unavailable"))
                    if use_turnover_filter and (
                        average_traded_value is None
                        or average_traded_value < minimum_turnover[market]
                    ):
                        continue
                    quote = quote_records.get(ticker, {})
                    current_price = (quote.get("ltP") if market == "India"
                                     else candidate["fund"].get("price"))
                    if current_price is None or pd.isna(current_price) or float(current_price) <= 0:
                        current_price = float(frame["Close"].iloc[-1])
                    candidate["price"] = float(current_price)
                    candidate["published_nav"] = (
                        quote.get("nav") if market == "India" else None)
                    candidate["average_traded_value"] = average_traded_value
                    candidate["history"] = frame
                    eligible_by_bucket.setdefault(candidate["spec"].bucket, []).append(candidate)

                output_rows = []
                for bucket, group in eligible_by_bucket.items():
                    group.sort(key=lambda item: (
                        item["aum"], item["average_traded_value"]
                        if item["average_traded_value"] is not None else -1), reverse=True)
                    leader, alternatives = group[0], group[1:4]
                    spec = leader["spec"]
                    broad_kind = "broad" if bucket == "Large cap" else spec.kind
                    current = rotation.analyze_etf(
                        leader["history"], benchmark_history, leader["price"],
                        kind=broad_kind, market=market)
                    if not current:
                        missing_by_market[market].append(
                            f"{spec.symbol}: technical score unavailable")
                        continue
                    last_price = float(leader["history"]["Close"].iloc[-6])
                    previous = rotation.analyze_etf(
                        leader["history"], benchmark_history, last_price,
                        kind=broad_kind, market=market, end_offset=5)
                    latest_close = float(leader["history"]["Close"].iloc[-1])
                    sma20 = float(leader["history"]["Close"].astype(float).tail(20).mean())
                    on_dip = current["stretch"] == "DEEP DIP" or latest_close < sma20
                    holdings_delivery = (
                        "Unavailable — current top-5 holdings not in NSE ETF feed"
                        if market == "India" and on_dip else
                        "No dip detected" if market == "India" else "—")
                    if market == "India" and on_dip:
                        missing_by_market[market].append(
                            f"{spec.symbol}: top-5 holdings delivery confirmation unavailable; "
                            "the NSE ETF feed does not include ETF constituents")
                    currency = "INR" if market == "India" else "USD"
                    source_url = (rotation.NSE_ETF_PAGE if market == "India" else
                                  rotation.YAHOO_QUOTE.format(spec.symbol))
                    alternate_text = " · ".join(
                        f"{alt['spec'].symbol} ({_rotation_value(alt['aum'], currency)})"
                        for alt in alternatives) or "—"
                    action_data = {**current, "Market": market}
                    trend = rotation.trend_change(
                        leader["history"], benchmark_history, current["composite"])
                    model_action = rotation.rotation_action(action_data)
                    if trend["change"].startswith(("🟢", "↗")):
                        context = ("With the yearly uptrend" if current["yearly"] == 1 else
                                   "Against the yearly downtrend — bounce, size small"
                                   if current["yearly"] == -1 else "Yearly trend flat")
                    elif trend["change"].startswith(("🔴", "↘")):
                        context = ("With the yearly downtrend" if current["yearly"] == -1 else
                                   "Pullback inside a yearly uptrend"
                                   if current["yearly"] == 1 else "Yearly trend flat")
                    else:
                        context = ""
                    row = {
                        "Market": market, "Bucket": bucket,
                        "Signal ETF": spec.symbol,
                        "Trend change": trend["change"] or "— no change",
                        "Entry status": rotation.entry_status(
                            trend["change"], trend["sessions_ago"], bench_up, benchmark),
                        "Flipped (sessions ago)": trend["sessions_ago"],
                        "Composite 1W ago": trend["composite_week_ago"],
                        "_composite_before_flip": trend["composite_before"],
                        "Composite": current["composite"],
                        "Trend label": current["label"],
                        "Entry context": context,
                        "Action": model_action,
                        "Model action": model_action,
                        "Y": current["yearly"], "M": current["monthly"],
                        "W": current["weekly"], "D": current["daily"],
                        "Quadrant": current["quadrant"],
                        "Stretch": current["stretch"],
                        "Price": leader["price"],
                        "Buy (~1% above S1)": current["buy"],
                        "Target (~1% below R1)": current["target"],
                        "Stop (daily close < S2)": current["stop"],
                        "ETF name": spec.description,
                        "Alternatives (AUM order)": alternate_text,
                        "AUM": _rotation_value(leader["aum"], currency),
                        "3M avg traded value": _rotation_value(
                            leader["average_traded_value"] / (10_000_000 if market == "India" else 1)
                            if leader["average_traded_value"] is not None else None,
                            "INR crore" if market == "India" else "USD"),
                        "NSE NAV (not iNAV)": leader["published_nav"],
                        "India top-5 delivery": holdings_delivery,
                        "RS-Ratio": current["rs_ratio"],
                        "RS-Momentum 4W %": (
                            current["rs_momentum"] * 100
                            if current["rs_momentum"] is not None else None),
                        "Gap Z": current["z"],
                        "% from 52W high": current["from_high_pct"],
                        "Weekly RSI": current["weekly_rsi"],
                        "Support 1": current["support1"],
                        "Support 2": current["support2"],
                        "Resistance 1": current["resistance1"],
                        "Resistance 2": current["resistance2"],
                        "Data as of": current["as_of"],
                        "Quote source": source_url,
                        "_kind": spec.kind,
                        "_alternative_symbols": [alt["spec"].symbol for alt in alternatives],
                        "_quadrant_last_week": previous.get("quadrant", "Unavailable"),
                        "_stretch_last_week": previous.get("stretch", "Unavailable"),
                        "_signal_rank": leader["aum"],
                        "_trend_rank": trend["rank"],
                    }
                    output_rows.append(row)
                # Fresh trend flips first (bullish, then bearish, then into neutral),
                # newest flip first; everything else by composite, strongest first.
                rotation_rows_by_market[market] = sorted(
                    output_rows, key=lambda row: (
                        row["_trend_rank"],
                        row["Flipped (sessions ago)"]
                        if row["Flipped (sessions ago)"] is not None else 99,
                        -row["Composite"]))
                rotation_missing_by_market[market] = missing_by_market[market]

            st.session_state["sector_rotation_results"] = {
                "rows": rotation_rows_by_market,
                "missing": rotation_missing_by_market,
                "sources": source_meta,
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "scan_id": pd.Timestamp.now().value,
                "min_turnover": minimum_turnover,
                "traded_value_filter": use_turnover_filter,
            }
        except rotation.RotationDataError as exc:
            st.error(str(exc))
        except (KeyError, ValueError, TypeError, requests.RequestException) as exc:
            st.error(f"Rotation scan failed: {exc}")

    rotation_report = st.session_state.get("sector_rotation_results")
    if rotation_report:
        source_links = (
            '[NSE live ETF quotes/volume/NAV](https://www.nseindia.com/market-data/exchange-traded-funds-etf) '
            '· [AMFI AUM overview](https://www.amfiindia.com/research-information) '
            '· Yahoo Finance daily history'
        )
        india_source = rotation_report["sources"].get("India", {})
        if india_source.get("aum_url"):
            source_links += f" · [Current AMFI quarterly report]({india_source['aum_url']})"
        if "US" in rotation_report["rows"]:
            source_links += ' · [Yahoo Finance U.S. ETF quote and AUM pages](https://finance.yahoo.com/)'
        st.caption(
            f"Data fetched {rotation_report['timestamp']} local time. Price/volume and "
            f"AUM source links: {source_links}. U.S. AUM is Yahoo-reported; India AUM "
            "is the latest available AMFI quarterly average AUM. Historical signals use "
            "Yahoo Finance adjusted daily bars."
        )
        for market in selected_markets:
            rows = rotation_report["rows"].get(market, [])
            currency = "INR" if market == "India" else "USD"
            symbol = "₹" if market == "India" else "$"
            st.markdown(f"### {market} — {len(rows)} qualifying signal ETFs")
            if market == "India":
                source = rotation_report["sources"].get("India", {})
                st.caption(
                    f"NSE quote timestamp: {source.get('quote_time') or 'not supplied'} · "
                    f"published NAV date: {source.get('nav_date') or 'not supplied'} · "
                    f"AMFI AUM report: {source.get('aum_quarter') or 'unavailable'}"
                )
            if not rows:
                st.warning(
                    "No signal ETFs passed the active AUM, price-history, and "
                    "traded-value filters." if use_turnover_filter else
                    "No signal ETFs passed the AUM and price-history filters."
                )
                missing = rotation_report["missing"].get(market, [])
                if missing:
                    with st.expander(f"Missing or excluded ETF data ({len(missing)})"):
                        st.write("\n".join(missing[:60]))
                        if len(missing) > 60:
                            st.caption(f"Showing first 60 of {len(missing)} entries.")
                continue

            if market == "India":
                inav_by_chart = {}
                if use_inav_check:
                    st.caption(
                        "Enter live iNAV from your ETF issuer/broker. Any action that could "
                        "start a position stays blocked unless the NSE price is within 0.5%. "
                        "Values reset when the scan or traded-value filter changes."
                    )
                    editor_rows = list({row["Signal ETF"]: {
                        "Signal ETF": _rotation_chart_url(row["Signal ETF"], market),
                        "NSE price (₹)": row["Price"],
                        "Live iNAV (₹) — enter from issuer/broker": None,
                    } for row in rows}.values())
                    edited_inav = st.data_editor(
                        pd.DataFrame(editor_rows), hide_index=True, num_rows="fixed",
                        disabled=["Signal ETF", "NSE price (₹)"],
                        column_config={
                            "Signal ETF": _rotation_chart_column("Signal ETF"),
                            "NSE price (₹)": st.column_config.NumberColumn(format="%.2f"),
                            "Live iNAV (₹) — enter from issuer/broker":
                                st.column_config.NumberColumn(min_value=0.01, format="%.4f"),
                        }, key=f"rotation_india_inav_editor_{rotation_report['scan_id']}",
                    )
                    inav_by_chart = dict(zip(
                        edited_inav["Signal ETF"],
                        edited_inav["Live iNAV (₹) — enter from issuer/broker"],
                    ))
                for row in rows:
                    if use_inav_check:
                        inav = inav_by_chart.get(_rotation_chart_url(row["Signal ETF"], market))
                        row["Action"], row["iNAV deviation %"] = _rotation_buy_gate(row, inav)
                    else:
                        row["Action"], row["iNAV deviation %"] = row["Model action"], None

            display = pd.DataFrame(rows).drop(
                columns=["Market", "_kind", "_quadrant_last_week", "_stretch_last_week",
                         "_signal_rank", "_alternative_symbols", "_trend_rank",
                         "_composite_before_flip"],
                errors="ignore")
            # "Model action" only differs from "Action" when the India iNAV gate
            # changed it; otherwise it is a duplicate column.
            if (display["Model action"] == display["Action"]).all():
                display = display.drop(columns=["Model action"])
            if "iNAV deviation %" in display:
                deviation = display.pop("iNAV deviation %")
                display.insert(display.columns.get_loc("Action") + 1,
                               "iNAV deviation %", deviation)

            flips = [row for row in rows
                     if row["Trend change"].startswith(("🟢", "🔴", "↗", "↘"))]
            st.markdown(f"#### 🔄 Trend changes in the last {rotation.TREND_LOOKBACK} sessions")
            if flips:
                st.dataframe(
                    pd.DataFrame([{
                        "Bucket": row["Bucket"],
                        "ETF": _rotation_chart_url(row["Signal ETF"], market),
                        "Change": row["Trend change"],
                        "Entry status": row["Entry status"],
                        "Flipped": ("—" if row["Flipped (sessions ago)"] is None else
                                    "today" if row["Flipped (sessions ago)"] == 0 else
                                    f"{row['Flipped (sessions ago)']} sessions ago"),
                        "Composite": (
                            f"{row['_composite_before_flip']:+.2f} → {row['Composite']:+.2f}"
                            if row["_composite_before_flip"] is not None else
                            f"{row['Composite 1W ago']:+.2f} (1W ago) → {row['Composite']:+.2f}"),
                        "Y M W D": " ".join(f"{row[k]:+d}" for k in ("Y", "M", "W", "D")),
                        "Entry context": row["Entry context"],
                        "Stretch": row["Stretch"],
                        "Action": row["Action"],
                        "Buy": row["Buy (~1% above S1)"],
                        "Stop": row["Stop (daily close < S2)"],
                    } for row in flips]),
                    hide_index=True, use_container_width=True,
                    height=38 + 35 * len(flips),
                    column_config={
                        "ETF": _rotation_chart_column("ETF"),
                        "Composite": st.column_config.TextColumn(
                            "Composite before flip → now"),
                        "Buy": st.column_config.NumberColumn(format=f"{symbol}%.2f"),
                        "Stop": st.column_config.NumberColumn(format=f"{symbol}%.2f"),
                    },
                    key=f"rotation_flips_{market}",
                )
                st.caption(
                    "🟢 = the composite crossed into bullish (≥ +0.20), 🔴 = into bearish "
                    "(≤ −0.20). Bearish → Bullish means it was bearish before any neutral "
                    "pause. ↗/↘ = composite moved ≥ 0.40 in a week without flipping yet — "
                    "an early warning, not an entry. **Entry status** follows a one-year "
                    "backtest of every flip: about a third of Bearish → Bullish flips "
                    "reverse the next day, so the entry is the close one session after the "
                    "flip (✅); waiting longer gave up more than it saved (🕒). The edge is "
                    "small — 54% of confirmed flips were up 10 sessions later, +0.6% on "
                    "average vs +0.3% for any day — so treat it as a filter, not a "
                    "standalone trade. US bullish flips with SPY below its 50-day average "
                    "lost money (⛔). Bearish flips only worked as exits when the benchmark "
                    "was below its 50-day average. Use the stop.")
            else:
                st.caption("No ETF crossed between bullish and bearish in this window.")

            st.markdown("#### All signal ETFs")
            st.caption("Ordered: bullish flips, bearish flips, moves into neutral, "
                       "improving, weakening, then the rest by composite (strongest first). "
                       "Within a group, the newest flip comes first.")
            chart_display = display.copy()
            chart_display["Signal ETF"] = [
                _rotation_chart_url(row["Signal ETF"], market) for row in rows]
            chart_columns = {"Signal ETF": _rotation_chart_column("Signal ETF")}
            alt_position = chart_display.columns.get_loc("Alternatives (AUM order)") + 1
            alternative_count = max(len(row.get("_alternative_symbols", [])) for row in rows)
            for index in range(alternative_count):
                label = f"Alternative {index + 1}"
                chart_display.insert(alt_position + index, label, [
                    _rotation_chart_url(row["_alternative_symbols"][index], market)
                    if index < len(row.get("_alternative_symbols", [])) else None
                    for row in rows
                ])
                chart_columns[label] = _rotation_chart_column(label)
            st.dataframe(
                chart_display, use_container_width=True, hide_index=True,
                column_config={
                    **chart_columns,
                    "Quote source": st.column_config.LinkColumn(
                        "Quote source", display_text="Source"),
                    "Price": st.column_config.NumberColumn(
                        "Price", format=f"{symbol}%.2f"),
                    "NSE NAV (not iNAV)": st.column_config.NumberColumn(
                        "NSE NAV (not iNAV)", format="₹%.4f"),
                    "Composite": st.column_config.NumberColumn(
                        "Composite", format="%+.2f",
                        help="0.2×Y + 0.3×M + 0.3×W + 0.2×D. ≥ +0.20 bullish, "
                             "≤ −0.20 bearish."),
                    "Composite 1W ago": st.column_config.NumberColumn(
                        "Composite 1W ago", format="%+.2f"),
                    "Flipped (sessions ago)": st.column_config.NumberColumn(
                        "Flipped (sessions ago)", format="%d",
                        help="0 = the composite changed side today."),
                    "Y": st.column_config.NumberColumn(
                        "Y", help="Yearly trend: monthly bars vs 12-month average, 12-month "
                                  "return vs the benchmark, and the average's slope."),
                    "M": st.column_config.NumberColumn(
                        "M", help="Monthly: 10-month average, 3-month return vs the "
                                  "benchmark, monthly MACD."),
                    "W": st.column_config.NumberColumn(
                        "W", help="Weekly: price vs 10/30-week averages, weekly MACD, "
                                  "relative strength vs its 10-week average."),
                    "D": st.column_config.NumberColumn(
                        "D", help="Daily: price vs 20/50-day averages, daily MACD, RSI vs 50."),
                    "Action": st.column_config.TextColumn(
                        "Action", help="Rule matrix from trend label, RRG quadrant and "
                                       "stretch. India: then gated by your live iNAV."),
                    "Model action": st.column_config.TextColumn(
                        "Model action", help="The rule-matrix action before the India "
                                             "iNAV gate."),
                    "RS-Ratio": st.column_config.NumberColumn("RS-Ratio", format="%.3f"),
                    "RS-Momentum 4W %": st.column_config.NumberColumn(
                        "RS-Momentum 4W %", format="%.2f%%"),
                    "Gap Z": st.column_config.NumberColumn("Gap Z", format="%.2f"),
                    "% from 52W high": st.column_config.NumberColumn(
                        "% from 52W high", format="%.1f%%"),
                    "Weekly RSI": st.column_config.NumberColumn("Weekly RSI", format="%.1f"),
                    "iNAV deviation %": st.column_config.NumberColumn(
                        "iNAV deviation %", format="%.2f%%"),
                    "Buy (~1% above S1)": st.column_config.NumberColumn(format=f"{symbol}%.2f"),
                    "Target (~1% below R1)": st.column_config.NumberColumn(format=f"{symbol}%.2f"),
                    "Stop (daily close < S2)": st.column_config.NumberColumn(format=f"{symbol}%.2f"),
                },
            )
            st.download_button(
                f"⬇️ Download {market} rotation table",
                display.to_csv(index=False).encode(),
                file_name=f"sector_rotation_{market.lower()}.csv",
                mime="text/csv", key=f"rotation_download_{market}",
            )

            sector_rows = [row for row in rows if row["_kind"] == "sector"]
            into = sorted(sector_rows, key=lambda row: row["Composite"], reverse=True)[:3]
            out_of = sorted(sector_rows, key=lambda row: row["Composite"])[:3]
            st.markdown("**Top sectors by composite:** " + (
                " · ".join(f"{row['Bucket']} ({row['Composite']:+.2f})" for row in into)
                if into else "No qualifying sector ETFs."))
            st.markdown("**Weakest sectors by composite:** " + (
                " · ".join(f"{row['Bucket']} ({row['Composite']:+.2f})" for row in out_of)
                if out_of else "No qualifying sector ETFs."))

            changes = []
            for row in rows:
                quadrant_change = (
                    row["_quadrant_last_week"] != row["Quadrant"]
                    and row["_quadrant_last_week"] != "Unavailable")
                stretch_change = row["_stretch_last_week"] != row["Stretch"]
                became_extreme = (row["Stretch"] in ("OVER-EXTENDED", "DEEP DIP")
                                  and row["_stretch_last_week"] != row["Stretch"])
                if quadrant_change or became_extreme:
                    changes.append({
                        "Bucket": row["Bucket"],
                        "ETF": _rotation_chart_url(row["Signal ETF"], market),
                        "Quadrant": (f"{row['_quadrant_last_week']} → {row['Quadrant']}"
                                     if quadrant_change else "No change"),
                        "Stretch": (f"{row['_stretch_last_week']} → {row['Stretch']}"
                                    if stretch_change else row["Stretch"]),
                    })
            with st.expander("Changes since last week", expanded=True):
                st.caption("Compared with five trading sessions earlier using the same indicators.")
                if changes:
                    st.dataframe(
                        pd.DataFrame(changes), hide_index=True, use_container_width=True,
                        column_config={"ETF": _rotation_chart_column("ETF")},
                    )
                else:
                    st.caption("No quadrant moves or new over-extended/deep-dip flags.")

            gold = next((row for row in rows if row["Bucket"] == "Gold"), None)
            benchmark = "SPY" if market == "US" else "NIFTYBEES"
            if gold:
                strength = "above" if gold["Quadrant"] in ("LEADING", "WEAKENING") else "below"
                momentum = "improving" if gold["Quadrant"] in ("LEADING", "IMPROVING") else "fading"
                st.markdown(
                    f"**Gold vs [{benchmark}]({_rotation_chart_url(benchmark, market)}):** "
                    f"[{gold['Signal ETF']}]({_rotation_chart_url(gold['Signal ETF'], market)}) "
                    f"is {strength} its "
                    f"10-week relative-strength average and {momentum} vs the benchmark "
                    f"(weekly quadrant: {gold['Quadrant']})."
                )
            else:
                st.markdown(f"**Gold vs {benchmark}:** no qualifying gold ETF/data available.")

            missing = rotation_report["missing"].get(market, [])
            if missing:
                with st.expander(f"Missing or excluded ETF data ({len(missing)})"):
                    st.write("\n".join(missing[:60]))
                    if len(missing) > 60:
                        st.caption(f"Showing first 60 of {len(missing)} entries.")

        st.caption(
            "Support/resistance levels use daily swing highs/lows, 50/200-DMA and "
            "nearby round numbers. Buy = 1% above S1; target = 1% below R1; stop = "
            "daily close below S2. Scale exits in thirds. India: use GTT and consider "
            "live iNAV; U.S.: use GTC/OCO. The India top-5 delivery column is explicitly "
            "unavailable on dips because the NSE ETF feed does not provide constituent "
            "holdings; it is not inferred. "
            "ETFs below AUM limits or with missing price history are excluded; traded-value "
            "limits apply only when enabled. "
            "Not investment advice."
        )

with tab_swp:
    # ===== SWP Exit — mirror of the Supertrend SIP-entry logic =====
    st.markdown("### 🏧 SWP Exit — systematic withdrawal on Supertrend reversal")
    st.info(
        f"⏱️ **Active stack: {tf_choice}** — the exit is scored on the MTF Supertrend "
        "reversal of the timeframe stack selected in the sidebar (anchor = the largest "
        "timeframe in the stack). Switch to an **MTF** stack for a true multi-timeframe "
        "read."
    )
    st.caption(
        "The **mirror of the Supertrend SIP entry**: on the entry side you SIP most "
        "when the trend is **Bullish and the reversal score is low** (uptrend firmly "
        "intact). Here, on the **exit** side, you run a **SWP (systematic withdrawal)** "
        "when the trend is **Bearish and the reversal score is low** — a downtrend "
        "firmly locked in with little chance of a near-term bounce. The withdrawal % "
        "is largest at the lowest scores and tapers to *Hold* as the score rises (a "
        "bull flip becomes more likely). A **Bullish** holding with a **very high** "
        "score (a top building) also starts a smaller, anticipatory SWP. Upload the "
        "**same** positions / order-history files as the Exit-plan tab."
    )

    swp_downloads_dir = Path(os.environ.get("SCANNER_DOWNLOADS_DIR", Path.home() / "Downloads"))

    swp_up = st.file_uploader("Upload positions CSV", type=["csv"], key="swp_pos_upload")
    swp_sample_files = {"— none —": None}
    if swp_downloads_dir.is_dir():
        for fp in sorted(swp_downloads_dir.glob("*.csv")):
            swp_sample_files[fp.name] = str(fp)
    swp_sample_choice = st.selectbox(
        f"…or load a CSV from your Downloads folder ({swp_downloads_dir})",
        list(swp_sample_files.keys()), index=0, key="swp_pos_sample")

    st.markdown("**➕ Order history (optional)** — avoids re-selling what you just sold")
    swp_order_ups = st.file_uploader(
        "Upload order history (tradebook / transactions)",
        type=["csv", "xlsx", "xls"], accept_multiple_files=True, key="swp_orders_upload")
    swp_hist_pick_files = {}
    if swp_downloads_dir.is_dir():
        for fp in sorted(list(swp_downloads_dir.glob("*.csv")) + list(swp_downloads_dir.glob("*.xlsx"))):
            swp_hist_pick_files[fp.name] = str(fp)
    swp_hist_picks = st.multiselect(
        "…or pick order-history files from Downloads",
        list(swp_hist_pick_files.keys()), key="swp_orders_pick")

    def _st_swp_exit(trend, score):
        """Exit / SWP guidance — the mirror of the Supertrend SIP entry.

        * **Bearish** anchor trend + **low** reversal score = downtrend firmly
          intact, little near-term bounce → withdraw the largest tranche; the %
          tapers as the score rises (a bull flip grows more likely), then Hold.
        * **Bullish** anchor trend + **very high** reversal score = a top is
          building → start a smaller, anticipatory SWP that scales with the score.

        Returns ``{'pct': int, 'label': str}``."""
        if score is None:
            return {"pct": 0, "label": "—"}
        is_bull = isinstance(trend, str) and "Bull" in trend
        if not is_bull:
            if score < 20:
                return {"pct": 30, "label": "🔴 Strong SWP — downtrend locked"}
            if score < 40:
                return {"pct": 20, "label": "🔴 SWP — downtrend"}
            if score < 55:
                return {"pct": 10, "label": "🟠 Light SWP — weak trend"}
            return {"pct": 0, "label": "⏸️ Hold — bull flip building"}
        # Bullish anchor — a high reversal score = top building → begin exiting.
        if score >= 80:
            return {"pct": 20, "label": "🔴 Reversal SWP — top imminent"}
        if score >= 65:
            return {"pct": 12, "label": "🟠 Starter SWP — top building"}
        if score >= 55:
            return {"pct": 6, "label": "🟡 Early trim — topping early"}
        return {"pct": 0, "label": "🟢 Hold — uptrend intact"}

    swp_raw = None
    if swp_up is not None:
        swp_raw = swp_up.getvalue().decode("utf-8", errors="ignore")
    elif swp_sample_files.get(swp_sample_choice):
        try:
            with open(swp_sample_files[swp_sample_choice], "r", encoding="utf-8", errors="ignore") as fh:
                swp_raw = fh.read()
        except Exception as exc:
            st.error(f"Couldn't read the file: {exc}")

    if not swp_raw:
        st.info("👆 Upload a positions CSV (or pick a Downloads sample) to see the SWP exit plan.")
    else:
        # ---- Order-history enrichment (optional) ----
        swp_orders_all, swp_srcs = [], []
        for f in (swp_order_ups or []):
            try:
                o, ofmt = parse_orders_bytes(f.getvalue(), f.name)
            except Exception:
                o, ofmt = [], None
            if o:
                swp_orders_all += o
                swp_srcs.append(f"{f.name} ({ofmt}, {len(o)})")
        for nm in (swp_hist_picks or []):
            path = swp_hist_pick_files.get(nm)
            if not path:
                continue
            try:
                with open(path, "rb") as fh:
                    o, ofmt = parse_orders_bytes(fh.read(), nm)
            except Exception:
                o, ofmt = [], None
            if o:
                swp_orders_all += o
                swp_srcs.append(f"{nm} ({ofmt}, {len(o)})")
        swp_orders_summary = summarize_orders(swp_orders_all) if swp_orders_all else {}
        if swp_orders_summary:
            st.caption(
                f"📗 Order history loaded: {len(swp_orders_all)} trades across "
                f"{len(swp_orders_summary)} symbols — {', '.join(swp_srcs)}.")

        swp_positions, swp_fmt = parse_positions_text(swp_raw)
        if not swp_positions:
            st.error(
                "Couldn't recognise this CSV. Expected a Schwab positions export "
                "(has 'Symbol' + 'Asset Type') or a Zerodha holdings export "
                "(has 'Instrument' + 'LTP')."
            )
        else:
            st.caption(f"Detected **{swp_fmt.upper()}** format — {len(swp_positions)} holdings.")

            # ---- Portfolio sizing inputs per market (for the SIP-entry side) ----
            swp_markets = sorted({p["market"] for p in swp_positions})
            swp_cash = {}
            swp_total_capital = {}
            for _i, _mk in enumerate(swp_markets):
                st.markdown(f"#### {_mk} SIP sizing")
                capital_col, cash_col = st.columns(2)
                with capital_col:
                    swp_total_capital[_mk] = st.number_input(
                        f"Total portfolio capital ({_mk}, {CCY_SYM.get(_mk, '')})",
                        min_value=0.0, value=0.0, step=1000.0,
                        key=f"swp_sip_total_capital_{_mk}",
                        help="Each actionable SIP entry is sized at 4% of this total "
                        "portfolio capital.")
                with cash_col:
                    swp_cash[_mk] = st.number_input(
                        f"💵 Cash in hand ({_mk}, {CCY_SYM.get(_mk, '')})",
                        min_value=0.0, value=0.0, step=1000.0,
                        key=f"swp_sip_cash_{_mk}",
                        help="Cash available for SIP entries. The plan marks an entry "
                        "actionable only when remaining cash covers its full 4% "
                        "allocation.")

            swp_bb_timeframe, swp_bb_label = bollinger_entry_timeframe_selector(
                "swp_bollinger_entry_timeframe")
            SWP_T1_PCT = 40
            SWP_T2_PCT = 30
            SWP_CORE_PCT = 30
            exit_col, t2_col = st.columns(2)
            with exit_col:
                swp_use_ce = st.checkbox(
                    "Use Chandelier Exit stop-loss", value=True,
                    key="swp_use_ce",
                    help="If price breaches the CE stop before T1, exit the whole "
                    "position. After T1, CE protects the remaining shares.")
            with t2_col:
                swp_use_t2 = st.checkbox(
                    "Use T2 + core runner plan", value=True,
                    key="swp_use_t2",
                    help="When enabled, sell 40% at T1, 30% at T2, and protect the "
                    "final 30% core/runner with the Chandelier Exit stop.")
            swp_rows = []
            ce_rows = []
            target_rows = []
            sip_candidates = []
            target_tf = next((tf for tf in PRIMARY_ORDER if tf in selected_tf),
                             _primary_tf(selected_tf))
            ST_BULL_SIP_MAX = 15
            ST_REV_SIP_MIN = 90
            SIP_MIN_DRAWDOWN_PCT = -1.0
            with st.spinner("Scoring your holdings on the Supertrend reversal…"):
                for p in swp_positions:
                    try:
                        sc = score_holding_cached(p["yf"], p["market"], tuple(selected_tf))
                    except Exception:
                        sc = None
                    sym = CCY_SYM.get(p["market"], "")
                    if sc is None:
                        swp_rows.append({
                            "_amt": -1.0, "_color": "",
                            "Ticker": tradingview_url(p["yf"]), "Symbol": p["symbol"],
                            "Market": p["market"], "Qty": p["qty"],
                            "Trend": "❔", "Reversal Score": None,
                            "SWP action": "❔ No data", "SWP %": 0,
                            "Shares to sell": None, f"Value freed {sym}": None,
                        })
                        ce_rows.append({
                            "_amt": -1.0, "_color": "",
                            "Ticker": tradingview_url(p["yf"]), "Symbol": p["symbol"],
                            "Market": p["market"], "Qty": p["qty"],
                            "CE action": "❔ No data", "SWP %": 0,
                            "Shares to sell": None, f"Value freed {sym}": None,
                        })
                        target_rows.append({
                            "_target": float("inf"), "_color": "",
                            "Ticker": tradingview_url(p["yf"]), "Symbol": p["symbol"],
                            "Market": p["market"], "Target": "—",
                            "Target action": "❔ No target data",
                            "Shares to sell": None, "Target price": None,
                        })
                        continue
                    trend = sc.get("st_trend")
                    score = sc.get("st_reversal")
                    price = sc.get("price") or p.get("ltp")
                    qty = p.get("qty") or 0
                    swp = _st_swp_exit(trend, score)

                    # Order-history guard: don't re-sell what you already sold this
                    # bar. Reuse the quantity-aware dedup from the Exit-plan tab.
                    hist = swp_orders_summary.get(f"{p['market']}:{p['symbol']}")
                    held_days = _days_held(hist)
                    act = {"side": "trim" if swp["pct"] > 0 else "hold",
                           "label": swp["label"], "pct": swp["pct"],
                           "act_price": price, "day_target": None}
                    act, hist_note = apply_order_history(act, hist, selected_tf, qty)
                    final_pct = act["pct"] if act["side"] != "hold" else 0
                    action_label = act["label"] if act["side"] != "hold" else swp["label"]
                    if act["side"] == "hold" and swp["pct"] > 0:
                        action_label = act["label"]  # downgraded by history

                    shares = int(round(qty * final_pct / 100)) if qty else None
                    value = round(shares * price, 2) if (shares and price) else None
                    # Deeper red for a bigger withdrawal.
                    color = ("#7f1d1d" if final_pct >= 25 else
                             "#b91c1c" if final_pct >= 15 else
                             "#c2410c" if final_pct >= 6 else "")

                    # ---- SIP-entry candidacy ----
                    # Only average a holding at least 1% below its average cost when
                    # its Supertrend setup is exceptionally favorable.
                    is_bull = isinstance(trend, str) and "Bull" in trend
                    is_bear = isinstance(trend, str) and "Bear" in trend
                    avg_cost = p.get("avg")
                    holding_change = (
                        round((price / avg_cost - 1) * 100, 2)
                        if price and avg_cost and avg_cost > 0 else None)
                    bull_sip = (is_bull and score is not None
                                and score < ST_BULL_SIP_MAX)
                    rev_sip = (is_bear and score is not None
                               and score > ST_REV_SIP_MIN)
                    if ((bull_sip or rev_sip) and price
                            and holding_change is not None
                            and holding_change <= SIP_MIN_DRAWDOWN_PCT):
                        if bull_sip:
                            tier_lbl = "🟢 Strong SIP"
                        else:
                            tier_lbl = "🔵 Reversal starter"
                        ema_dist = sc.get("ema10_dist_pct")
                        recent_buy = False
                        _ld = hist.get("last_date") if hist else None
                        if (hist and hist.get("last_side") == "buy"
                                and _ld is not None and pd.notna(_ld)):
                            _ds = (pd.Timestamp.now(tz=None).normalize()
                                   - pd.Timestamp(_ld).normalize()).days
                            recent_buy = _ds <= _bar_window_days(selected_tf)
                        # ---- Protective stop-loss (capital protection) ----
                        # Derive the anchor-timeframe ATR from the Supertrend fields:
                        # dist_atr = |price − flip| in ATR multiples ⇒ ATR = that ÷ dist.
                        flip = sc.get("st_flip_price")
                        dist_atr = sc.get("st_dist_atr")
                        atr = (abs(price - flip) / dist_atr
                               if (flip and dist_atr and dist_atr > 0) else None)
                        if bull_sip:
                            # Bullish → trail the Supertrend flip line (trend stop);
                            # fall back to a 1.5×ATR / structure stop if it sits above.
                            if flip and flip < price:
                                stop_px, stop_basis = flip, "ST flip"
                            elif atr:
                                stop_px, stop_basis = price - 1.5 * atr, "1.5×ATR"
                            else:
                                stop_px, stop_basis = sc.get("stop"), "structure"
                        else:
                            # Reversal starter (bearish) → tighter 1.5×ATR invalidation
                            # (catching a falling knife: cut it if it keeps dropping).
                            if atr:
                                stop_px, stop_basis = price - 1.5 * atr, "1.5×ATR"
                            else:
                                stop_px, stop_basis = sc.get("stop"), "structure"
                        risk_pct = (round((price - stop_px) / price * 100, 1)
                                    if (stop_px and price and stop_px < price) else None)
                        sip_candidates.append({
                            "yf": p["yf"], "Symbol": p["symbol"], "Market": p["market"],
                            "price": price, "score": score, "ema_dist": ema_dist,
                            "trend": trend, "reversal_starter": rev_sip,
                            "vs_avg_buy_pct": holding_change,
                            "existing_value": round((qty or 0) * price, 2),
                            "tier": tier_lbl, "fresh": not recent_buy,
                            "stop_px": stop_px, "stop_basis": stop_basis,
                            "risk_pct": risk_pct,
                        })

                    swp_rows.append({
                        "_amt": float(value) if value else 0.0,
                        "_color": color,
                        "Ticker": tradingview_url(p["yf"]),
                        "Symbol": p["symbol"],
                        "Market": p["market"],
                        "Qty": qty,
                        "Held days": held_days,
                        "Gain %": p.get("gain_pct"),
                        "Trend": trend,
                        "Reversal Score": score,
                        "Score 1w ago": sc.get("st_reversal_1w"),
                        "SWP action": action_label,
                        "SWP %": final_pct,
                        "Shares to sell": shares,
                        f"Value freed {sym}": value,
                        "Price": price,
                        "ST flip/stop": sc.get("st_flip_price"),
                        "History note": hist_note or None,
                    })

                    # ---- Chandelier Exit SWP (independent trailing-stop read) ----
                    # A completed close below the 22-bar / 3x ATR long stop is the
                    # exit trigger. Being within one ATR is only a warning, not a sale.
                    ce_stop = sc.get("ce_stop")
                    ce_dist_atr = sc.get("ce_dist_atr")
                    if ce_stop is None or price is None:
                        ce_swp = {"pct": 0, "label": "❔ No Chandelier data"}
                    elif price < ce_stop:
                        ce_swp = {"pct": 30, "label": "🔴 Strong SWP — CE stop breached"}
                    elif ce_dist_atr is not None and ce_dist_atr <= 1:
                        ce_swp = {"pct": 0, "label": "🟡 Watch — within 1 ATR of CE stop"}
                    else:
                        ce_swp = {"pct": 0, "label": "🟢 Hold — CE stop intact"}

                    ce_act = {
                        "side": "trim" if ce_swp["pct"] > 0 else "hold",
                        "label": ce_swp["label"], "pct": ce_swp["pct"],
                        "act_price": price, "day_target": None,
                    }
                    ce_act, ce_hist_note = apply_order_history(
                        ce_act, hist, selected_tf, qty)
                    ce_final_pct = ce_act["pct"] if ce_act["side"] != "hold" else 0
                    ce_label = ce_act["label"] if ce_act["side"] != "hold" else ce_swp["label"]
                    if ce_act["side"] == "hold" and ce_swp["pct"] > 0:
                        ce_label = ce_act["label"]
                    ce_shares = int(round(qty * ce_final_pct / 100)) if qty else None
                    ce_value = (round(ce_shares * price, 2)
                                if (ce_shares and price) else None)
                    ce_color = "#7f1d1d" if ce_final_pct else (
                        "#b45309" if "Watch" in ce_label else "")
                    ce_dist_pct = (round((price / ce_stop - 1) * 100, 1)
                                   if (price and ce_stop) else None)
                    ce_rows.append({
                        "_amt": float(ce_value) if ce_value else 0.0,
                        "_color": ce_color,
                        "Ticker": tradingview_url(p["yf"]),
                        "Symbol": p["symbol"],
                        "Market": p["market"],
                        "Qty": qty,
                        "Held days": held_days,
                        "Gain %": p.get("gain_pct"),
                        "CE action": ce_label,
                        "SWP %": ce_final_pct,
                        "Shares to sell": ce_shares,
                        f"Value freed {sym}": ce_value,
                        "Price": price,
                        "CE long stop": ce_stop,
                        "Distance to CE %": ce_dist_pct,
                        "Distance to CE (ATR)": ce_dist_atr,
                        "CE anchor": sc.get("ce_anchor"),
                        "History note": ce_hist_note or None,
                    })

                    # ---- T1 / T2 / core-runner CE staged exit plan ----
                    # T1 is the app's first resistance / partial scale-out target;
                    # T2 is the second scale-out target; CE protects the final
                    # core/runner tranche using the selected stack's Chandelier
                    # long stop.
                    t1 = sc.get("target1")
                    t2 = sc.get("target")
                    ce_target = sc.get("ce_stop")
                    t1_pct = SWP_T1_PCT if swp_use_t2 else 100
                    t2_pct = SWP_T2_PCT if swp_use_t2 else 0
                    core_pct = SWP_CORE_PCT if swp_use_t2 else 0
                    avg_buy = ((hist or {}).get("avg_buy") or p.get("avg"))
                    # Partition whole shares once so rounding staged tranches can
                    # never recommend more shares than the uploaded position.
                    t1_shares = min(int(round(qty * t1_pct / 100)), int(qty))
                    t2_shares = min(int(round(qty * t2_pct / 100)),
                                    max(0, int(qty) - t1_shares))
                    ce_breached = bool(ce_target and price and price <= ce_target)
                    ce_pct = 100 if ce_breached else core_pct
                    ce_shares = (
                        int(qty) if ce_breached
                        else max(0, int(qty) - t1_shares - t2_shares))
                    target_stages = [
                        ("T1 · scale-out", t1, t1_pct, t1_shares, False, target_tf),
                    ]
                    if swp_use_t2:
                        target_stages.append(
                            ("T2 · scale-out", t2, t2_pct, t2_shares, False, target_tf))
                    if swp_use_ce:
                        target_stages.append(
                            ("CE · core/runner stop", ce_target, ce_pct, ce_shares, True,
                             sc.get("ce_anchor") or target_tf))
                    for (target_name, target_price, planned_pct, max_stage_shares,
                         is_stop, stage_tf) in target_stages:
                        if target_price is None or price is None:
                            continue
                        planned_label = (
                            "🛡️ Monitor CE stop"
                            if is_stop else f"📌 Limit sell at {target_name}")
                        target_act = {
                            "side": "trim", "pct": planned_pct,
                            "label": planned_label,
                            "act_price": target_price, "day_target": target_price,
                        }
                        target_act, target_hist_note = apply_order_history(
                            target_act, hist, selected_tf, qty)
                        target_pct = (target_act["pct"]
                                      if target_act["side"] != "hold" else 0)
                        target_shares = (min(
                            max_stage_shares,
                            int(round(qty * target_pct / 100)))
                            if qty else None)
                        expected = (round(target_shares * target_price, 2)
                                    if (target_shares and target_price) else None)
                        reached = price <= target_price if is_stop else price >= target_price
                        target_label = (
                            (f"🔴 Sell now — {target_name} breached"
                             if is_stop else f"🔴 Sell now — {target_name} reached")
                            if reached else target_act["label"])
                        if target_act["side"] == "hold" and planned_pct > 0:
                            target_label = target_act["label"]
                        upside = (round((target_price / price - 1) * 100, 1)
                                  if price else None)
                        gain_at_target = (
                            round((target_price / avg_buy - 1) * 100, 1)
                            if avg_buy else None)
                        target_rows.append({
                            "_target": float(target_price),
                            "_color": "#b91c1c" if reached and target_pct else "",
                            "Ticker": tradingview_url(p["yf"]),
                            "Symbol": p["symbol"],
                            "Market": p["market"],
                            "Qty": qty,
                            "Held days": held_days,
                            "Avg buy": avg_buy,
                            "Current price": price,
                            "Target": target_name,
                            "Target timeframe": stage_tf,
                            "Target price": target_price,
                            "Upside to target %": upside,
                            "Gain at target %": gain_at_target,
                            "Target action": target_label,
                            "Sell %": target_pct,
                            "Shares to sell": target_shares,
                            "Currency": sym,
                            "Expected proceeds": expected,
                            "History note": target_hist_note or None,
                        })

            if not swp_rows:
                st.info("No holdings could be scored yet.")
            else:
                # Currency of the majority market (for the headline banner).
                mkts = [r["Market"] for r in swp_rows]
                hsym = CCY_SYM.get(max(set(mkts), key=mkts.count), "")
                total = sum(r["_amt"] for r in swp_rows if r["_amt"] > 0)
                n_exit = sum(1 for r in swp_rows if r["SWP %"] > 0)
                swp_df = (pd.DataFrame(swp_rows)
                          .sort_values(["_amt", "Reversal Score"],
                                       ascending=[False, True])
                          .reset_index(drop=True))

                def _swp_row_color(row):
                    c = row["_color"]
                    style = (f"background-color: {c}; color: #ffffff; font-weight: 600"
                             if c else "")
                    return [style] * len(row)

                def _render_swp_reversal_table():
                    """Render the score-driven SWP plan after other exit tables."""
                    st.divider()
                    st.markdown("#### 🔀 Supertrend reversal-score SWP plan")
                    if n_exit:
                        top_bits = " · ".join(
                            f"**{r['Symbol']}** {r['SWP action']} "
                            f"({CCY_SYM.get(r['Market'],'')}{r['_amt']:,.0f})"
                            for r in sorted(
                                swp_rows, key=lambda x: x["_amt"], reverse=True)[:6]
                            if r["_amt"] > 0)
                        st.error(
                            f"🔻 **SWP now — withdraw ~{hsym}{total:,.0f} across "
                            f"{n_exit} holding(s):** {top_bits}")
                    else:
                        st.success(
                            "✅ No SWP exits right now — no holding is in a locked "
                            "downtrend or topping on this stack.")

                    st.dataframe(
                        swp_df.style.apply(_swp_row_color, axis=1),
                        use_container_width=True, hide_index=True,
                        column_config={
                            "_amt": None, "_color": None,
                            "Ticker": st.column_config.LinkColumn(
                                "Ticker", display_text=r"symbol=(.+)$"),
                            "Gain %": st.column_config.NumberColumn(
                                "Gain %", format="%.1f%%"),
                            "Trend": st.column_config.TextColumn(
                                "Trend", help="Current Supertrend direction of the anchor "
                                "(largest) timeframe in the selected stack"),
                            "Reversal Score": st.column_config.ProgressColumn(
                                "Reversal Score", help="0–100. On the exit side a Bearish "
                                "trend with a LOW score = downtrend locked (SWP hardest); "
                                "a Bullish trend with a HIGH score = topping (start SWP)",
                                min_value=0, max_value=100, format="%d"),
                            "Score 1w ago": st.column_config.NumberColumn(
                                "Score 1w ago", help="Reversal score ~1 week ago",
                                format="%d"),
                            "SWP %": st.column_config.NumberColumn(
                                "SWP %", help="% of this holding to withdraw now",
                                format="%d%%"),
                            "ST flip/stop": st.column_config.NumberColumn(
                                "ST flip/stop", help="Anchor Supertrend line — the level "
                                "price must reclaim to flip bullish (a close back above it "
                                "stops the SWP)", format="%.2f"),
                            "Price": st.column_config.NumberColumn("Price", format="%.2f"),
                        },
                    )
                    st.download_button(
                        "⬇️ Download SWP exit plan",
                        swp_df.drop(columns=["_amt", "_color"]).to_csv(
                            index=False).encode(),
                        file_name=f"swp_exit_{'-'.join(selected_tf)}.csv",
                        mime="text/csv", key="swp_dl")
                    st.caption(
                        "**SWP %** scales with how *locked* the reversal is: a Bearish "
                        "holding withdraws 30/20/10% as the score sits below 20/40/55, then "
                        "Holds once ≥55 (a bull flip is building). A Bullish holding starts "
                        "a 6/12/20% SWP as the score climbs through 55/65/80 (a top "
                        "building). **Shares to sell** = SWP % × quantity; rows are ordered "
                        "by **Value freed**, largest exit first. Order history nets down or "
                        "cancels a tranche you've already sold this bar. Educational "
                        "info, not investment advice."
                    )

                # =============== T1 / T2 / CE staged-exit plan ================
                st.divider()
                st.markdown("#### 🎯 Profit targets — T1/T2/core runner plan")
                st.caption(
                    f"Targets use the sidebar-selected stack (**{' + '.join(selected_tf)}**) "
                    f"and its primary target timeframe (**{target_tf}**). **T1 sells 100%** "
                    f"when the core-runner plan is disabled; when enabled, it sells "
                    f"**{SWP_T1_PCT}%** at first resistance, **{SWP_T2_PCT}%** at T2, "
                    f"and keeps the final **{SWP_CORE_PCT}%** as a core/runner "
                    "position. When CE is enabled, a stop "
                    "breach before T1 exits the full position; otherwise it protects "
                    "only the remaining core/runner shares. A red row means its sale "
                    "condition is met."
                )
                if not target_rows:
                    st.info("No profit-target data is available for the uploaded holdings.")
                else:
                    target_df = (pd.DataFrame(target_rows)
                                 .sort_values(["_target", "Symbol", "Target"],
                                              ascending=[True, True, True])
                                 .reset_index(drop=True))
                    target_ready = target_df[
                        target_df["Target action"].str.startswith("🔴", na=False)]
                    if not target_ready.empty:
                        proceeds = target_ready["Expected proceeds"].fillna(0).sum()
                        st.warning(
                            f"🎯 **{len(target_ready)} target tranche(s) are at or above "
                            f"their sell level:** planned proceeds ~{hsym}{proceeds:,.0f}.")
                    else:
                        st.success(
                            "✅ No staged-exit tranche is due now — use T1/T2 as limit-sale "
                            "plans and monitor the CE stop for the core/runner tranche.")

                    def _target_row_color(row):
                        c = row["_color"]
                        style = (f"background-color: {c}; color: #ffffff; font-weight: 600"
                                 if c else "")
                        return [style] * len(row)

                    st.dataframe(
                        target_df.style.apply(_target_row_color, axis=1),
                        use_container_width=True, hide_index=True,
                        column_config={
                            "_target": None, "_color": None,
                            "Ticker": st.column_config.LinkColumn(
                                "Ticker", display_text=r"symbol=(.+)$"),
                            "Avg buy": st.column_config.NumberColumn(
                                "Avg buy", format="%.2f"),
                            "Current price": st.column_config.NumberColumn(
                                "Current price", format="%.2f"),
                            "Target price": st.column_config.NumberColumn(
                                "Target price", format="%.2f"),
                            "Upside to target %": st.column_config.NumberColumn(
                                "Upside to target %", format="%.1f%%"),
                            "Gain at target %": st.column_config.NumberColumn(
                                "Gain at target %", format="%.1f%%"),
                            "Sell %": st.column_config.NumberColumn(
                                "Sell %", format="%d%%"),
                            "Expected proceeds": st.column_config.NumberColumn(
                                "Expected proceeds", format="%.2f"),
                        },
                    )
                    st.download_button(
                        "⬇️ Download T1/T2/CE exit plan",
                        target_df.drop(columns=["_target", "_color"]).to_csv(
                            index=False).encode(),
                        file_name=f"profit_targets_{'-'.join(selected_tf)}.csv",
                        mime="text/csv", key="profit_targets_dl")
                    st.caption(
                        "**T1** sells 100% when the core-runner plan is disabled. When "
                        "enabled, "
                        f"**T1** sells {SWP_T1_PCT}%, **T2** sells {SWP_T2_PCT}%, and "
                        f"the remaining {SWP_CORE_PCT}% is the core/runner tranche; "
                        "when enabled, a **CE stop-loss** sells 100% if breached before "
                        "T1, otherwise only the core/runner balance. The uploaded transaction "
                        "history reduces "
                        "or suppresses a tranche already sold during the current target "
                        "bar. Confirm prices, share quantities, taxes, and order type "
                        "before placing trades. Educational info, not investment advice.")

                # ============== Chandelier Exit SWP (independent) ===============
                st.divider()
                st.markdown("#### 🕯️ Chandelier Exit SWP — independent trailing-stop plan")
                st.caption(
                    "Uses the **selected timeframe's anchor** (largest timeframe) with "
                    "a standard **22-bar highest high − 3×ATR(22)** long stop. This is "
                    "an independent profit-protection read: a completed close below the "
                    "stop triggers a 30% SWP; being within 1 ATR is a warning only."
                )
                ce_total = sum(r["_amt"] for r in ce_rows if r["_amt"] > 0)
                ce_n_exit = sum(1 for r in ce_rows if r["SWP %"] > 0)
                if ce_n_exit:
                    ce_top = " · ".join(
                        f"**{r['Symbol']}** {r['CE action']} "
                        f"({CCY_SYM.get(r['Market'], '')}{r['_amt']:,.0f})"
                        for r in sorted(ce_rows, key=lambda x: x["_amt"], reverse=True)[:6]
                        if r["_amt"] > 0)
                    st.error(
                        f"🔻 **Chandelier SWP now — withdraw ~{hsym}{ce_total:,.0f} "
                        f"across {ce_n_exit} holding(s):** {ce_top}")
                else:
                    st.success("✅ No Chandelier stop breaches right now — hold, while "
                               "monitoring any yellow watch rows.")

                ce_df = (pd.DataFrame(ce_rows)
                         .sort_values(["_amt", "Distance to CE %"],
                                      ascending=[False, True])
                         .reset_index(drop=True))

                def _ce_row_color(row):
                    c = row["_color"]
                    style = (f"background-color: {c}; color: #ffffff; font-weight: 600"
                             if c else "")
                    return [style] * len(row)

                st.dataframe(
                    ce_df.style.apply(_ce_row_color, axis=1),
                    use_container_width=True, hide_index=True,
                    column_config={
                        "_amt": None, "_color": None,
                        "Ticker": st.column_config.LinkColumn(
                            "Ticker", display_text=r"symbol=(.+)$"),
                        "Gain %": st.column_config.NumberColumn("Gain %", format="%.1f%%"),
                        "SWP %": st.column_config.NumberColumn(
                            "SWP %", help="30% only after a completed close below the "
                            "Chandelier long stop.", format="%d%%"),
                        "CE long stop": st.column_config.NumberColumn(
                            "CE long stop", help="Highest high over 22 anchor bars minus "
                            "3×ATR(22). A completed close below this level breaches the "
                            "long trailing stop.", format="%.2f"),
                        "Distance to CE %": st.column_config.NumberColumn(
                            "Distance to CE %", help="Price above/below the Chandelier "
                            "long stop. Negative = breached.", format="%.1f%%"),
                        "Distance to CE (ATR)": st.column_config.NumberColumn(
                            "Distance to CE (ATR)", help="Price distance above/below the "
                            "long stop in 22-period ATRs. ≤1 = warning zone.",
                            format="%.2f"),
                        "Price": st.column_config.NumberColumn("Price", format="%.2f"),
                    },
                )
                st.download_button(
                    "⬇️ Download Chandelier SWP plan",
                    ce_df.drop(columns=["_amt", "_color"]).to_csv(index=False).encode(),
                    file_name=f"chandelier_swp_{'-'.join(selected_tf)}.csv",
                    mime="text/csv", key="ce_swp_dl")
                st.caption(
                    "**CE long stop** trails below the highest high of the last 22 "
                    "anchor bars by 3×ATR(22). **Distance to CE %** below zero means "
                    "the exit level has been breached. Order history nets down or "
                    "cancels a tranche already sold this bar. Educational info, not "
                    "investment advice.")

                # ================= SIP deployment (entry side) =================
                st.divider()
                st.markdown(
                    "#### 💧 SIP deployment — extreme Supertrend pullback entries")
                st.caption(
                    "SIP only when the current holding is at least **1% below average "
                    "cost**, and either the trend is **Bullish with reversal score <15** "
                    "or **Bearish with reversal score >90**.")
                if not any(
                    (swp_total_capital.get(m) or 0) > 0 and
                    (swp_cash.get(m) or 0) > 0
                    for m in swp_markets
                ):
                    st.caption(
                        "Enter both **total portfolio capital** and **cash in hand** "
                        "above to size each actionable SIP at **4% of capital** using "
                        f"the latest **{swp_bb_label} Bollinger midpoint**.")
                else:
                    for _mk in swp_markets:
                        cash = swp_cash.get(_mk) or 0.0
                        total_capital = swp_total_capital.get(_mk) or 0.0
                        entry_budget = round(total_capital * 0.04, 2)
                        if cash <= 0 or total_capital <= 0:
                            continue
                        msym = CCY_SYM.get(_mk, "")
                        cands = [c for c in sip_candidates
                                 if c["Market"] == _mk and c["price"]]
                        if not cands:
                            st.info(
                                f"**{_mk}:** no holding meets the extreme Supertrend "
                                "and at-least-1%-below-average-cost SIP rule right now.")
                            continue

                        sip_rows = []
                        cash_remaining = cash
                        for c in cands:
                            bb_entry = bollinger_midpoint_cached(
                                c["yf"], swp_bb_timeframe)
                            entry_price = (
                                bb_entry.get("midpoint") if bb_entry else None)
                            if entry_price is None:
                                sh = 0
                                spend = 0.0
                                sip_instruction = (
                                    f"❔ {swp_bb_label} Bollinger midpoint unavailable")
                            elif cash_remaining < entry_budget:
                                sh = 0
                                spend = 0.0
                                sip_instruction = "⚠ Remaining cash below required 4%"
                            else:
                                sh = int(entry_budget // entry_price)
                                spend = round(sh * entry_price, 2)
                                sip_instruction = (
                                    f"📌 SIP 4% at {swp_bb_label} BB midpoint"
                                    if sh else "⚠ 4% allocation cannot buy one unit")
                                if sh:
                                    cash_remaining -= spend
                            add_pct = (round(spend / c["existing_value"] * 100, 1)
                                       if c.get("existing_value") else None)
                            stop_px = c.get("stop_px")
                            # Capital at risk on this entry = shares × (entry − stop).
                            risk_amt = (round(sh * (entry_price - stop_px), 2)
                                        if (sh and stop_px and stop_px < entry_price)
                                        else None)
                            risk_pct = (
                                round((entry_price - stop_px) / entry_price * 100, 2)
                                if entry_price and stop_px and stop_px < entry_price
                                else None)
                            stop_lbl = (round(stop_px, 2) if stop_px else None)
                            sip_rows.append({
                                "_spend": spend,
                                "_risk": risk_amt or 0.0,
                                "Ticker": tradingview_url(c["yf"]),
                                "Symbol": c["Symbol"],
                                "Trend": c.get("trend"),
                                "Reversal Score": c["score"],
                                "Vs avg buy %": c["vs_avg_buy_pct"],
                                "10-EMA dist %": c["ema_dist"],
                                "SIP tier": c["tier"] + ("" if c["fresh"]
                                                         else " · recent buy"),
                                f"Existing {msym}": c.get("existing_value"),
                                "Add %": add_pct,
                                "Buy shares": sh,
                                "4% SIP capital": entry_budget,
                                f"Deploy {msym}": spend,
                                "BB midpoint entry": entry_price,
                                "SIP instruction": sip_instruction,
                                "Stop @": stop_lbl,
                                "Stop basis": c.get("stop_basis"),
                                "Risk %": risk_pct,
                                f"Risk {msym}": risk_amt,
                            })
                        deployed = sum(r["_spend"] for r in sip_rows)
                        risk_tot = sum(r["_risk"] for r in sip_rows)
                        n_dep = sum(1 for r in sip_rows if r["_spend"] > 0)
                        top = " · ".join(
                            f"**{r['Symbol']}** {msym}{r['_spend']:,.0f}"
                            for r in sorted(sip_rows, key=lambda x: x["_spend"],
                                            reverse=True)[:6] if r["_spend"] > 0)
                        if n_dep:
                            rk = (f" · max risk to stops **{msym}{risk_tot:,.0f}** "
                                  f"({risk_tot / deployed * 100:.0f}% of deployed)"
                                  if deployed else "")
                            st.success(
                                f"💧 **{_mk} — SIP {msym}{deployed:,.0f} across "
                                f"{n_dep} holding(s), each up to 4% of "
                                f"{msym}{total_capital:,.0f}:** {top}{rk}")
                        else:
                            st.info(
                                f"**{_mk}:** no SIP entry is actionable with the "
                                "available 4%-of-capital allocation and cash.")
                        sip_df = (pd.DataFrame(sip_rows)
                                  .sort_values("_spend", ascending=False)
                                  .drop(columns=["_spend", "_risk"])
                                  .reset_index(drop=True))
                        st.dataframe(
                            sip_df, use_container_width=True, hide_index=True,
                            column_config={
                                "Ticker": st.column_config.LinkColumn(
                                    "Ticker", display_text=r"symbol=(.+)$"),
                                "Reversal Score": st.column_config.ProgressColumn(
                                    "Reversal Score", help="Eligible only when Bullish "
                                    "is below 15 or Bearish is above 90.", min_value=0,
                                    max_value=100, format="%d"),
                                "Vs avg buy %": st.column_config.NumberColumn(
                                    "Vs avg buy %", help="Current price relative to "
                                    "average holding cost. SIP requires ≤ -1.0%.",
                                    format="%.2f%%"),
                                "10-EMA dist %": st.column_config.NumberColumn(
                                    "10-EMA dist %", help="Price vs the 10-day EMA. "
                                    "≤ 0 = at/below the EMA (best pullback entry, "
                                    "boosted); the more extended above it, the smaller "
                                    "the SIP.", format="%.2f%%"),
                                "Add %": st.column_config.NumberColumn(
                                    "Add %", help="Deploy amount as a % of your existing "
                                    "position value in this name", format="%.1f%%"),
                                "4% SIP capital": st.column_config.NumberColumn(
                                    "4% SIP capital", help="Standalone SIP allocation: "
                                    "4% of the total portfolio capital entered above.",
                                    format="%.2f"),
                                "Buy shares": st.column_config.NumberColumn(
                                    "Buy shares", help="Whole units purchasable at the "
                                    "selected Bollinger midpoint.", format="%d"),
                                f"Deploy {msym}": st.column_config.NumberColumn(
                                    f"Deploy {msym}", help="Amount used for whole units "
                                    "at the selected Bollinger midpoint.", format="%.0f"),
                                f"Existing {msym}": st.column_config.NumberColumn(
                                    f"Existing {msym}", format="%.0f"),
                                "BB midpoint entry": st.column_config.NumberColumn(
                                    "BB midpoint entry", help="Latest 20-period "
                                    "Bollinger middle band on the selected timeframe.",
                                    format="%.2f"),
                                "SIP instruction": st.column_config.TextColumn(
                                    "SIP instruction", help="A SIP is actionable only "
                                    "when cash in hand covers its full 4% allocation."),
                                "Stop @": st.column_config.NumberColumn(
                                    "Stop @", help="Protective stop-loss for this entry. "
                                    "Bullish → the Supertrend flip line (trailing trend "
                                    "stop); reversal starter → entry − 1.5×ATR.",
                                    format="%.2f"),
                                "Risk %": st.column_config.NumberColumn(
                                    "Risk %", help="Downside from entry to the protective "
                                    "stop (bullish: Supertrend flip / trend stop; "
                                    "reversal starter: entry − 1.5×ATR).",
                                    format="%.1f%%"),
                                f"Risk {msym}": st.column_config.NumberColumn(
                                    f"Risk {msym}", help="Capital at risk on this entry "
                                    "if the stop is hit = shares × (entry − stop).",
                                    format="%.0f"),
                            },
                        )
                        st.download_button(
                            f"⬇️ Download {_mk} SIP plan",
                            sip_df.to_csv(index=False).encode(),
                            file_name=f"swp_sip_{_mk}_{'-'.join(selected_tf)}.csv",
                            mime="text/csv", key=f"swp_sip_dl_{_mk}")
                    st.caption(
                        "**SIP eligibility:** a holding must be at least **1% below "
                        "average cost** and either **Bullish with reversal score <15** "
                        "or **Bearish with reversal score >90**. **How the SIP is "
                        "sized:** every qualifying holding gets a "
                        "standalone allocation of **4% of your total portfolio capital**. "
                        "The number of units and deployment amount use the latest "
                        "**20-period Bollinger midpoint on 30-minute candles**. Rows "
                        "become actionable in their displayed order only while remaining "
                        "cash covers the full 4% allocation. "
                        "**Add %** = deployment ÷ your existing position. **Capital "
                        "protection:** every entry carries a stop-loss — bullish names "
                        "trail the Supertrend flip line; reversal starters use entry − "
                        "1.5×ATR. The **Risk %** and **Risk** columns show the downside "
                        "and cash at risk if the stop is hit. Educational info, not "
                        "investment advice."
                    )

                _render_swp_reversal_table()


with tab_exit:
    # ============ SECTION B — Exit plan for uploaded positions ============
    st.markdown("### 🎯 Exit plan — your holdings")
    st.info(
        f"⏱️ **Active timeframe: {tf_choice}** — every add/trim/exit call, target, "
        "stop and breakout level below is computed on this timeframe. Change it from "
        "the sidebar (weekly-inclusive blends give slower, higher-timeframe signals)."
    )
    st.caption(
        "Upload your positions CSV (Schwab US *Individual-Positions…* or Zerodha "
        "India *holdings…*) and act **near each bar close of the selected timeframe** "
        "(4h / daily / weekly — set it in the sidebar). For each holding you get a "
        "**two-sided action** — 🟢 add more (with %) while the setup is still building, "
        "or 🟠/🔴 trim/exit (with %) at that bar's target — plus a detailed targets & "
        "stops reference below."
    )

    up = st.file_uploader("Upload positions CSV", type=["csv"], key="pos_upload")

    # Cross-platform (Windows / macOS / Linux): offer any CSV files found in the
    # current user's Downloads folder instead of hardcoding a path.
    downloads_dir = Path(os.environ.get("SCANNER_DOWNLOADS_DIR", Path.home() / "Downloads"))
    sample_files = {"— none —": None}
    if downloads_dir.is_dir():
        for fp in sorted(downloads_dir.glob("*.csv")):
            sample_files[fp.name] = str(fp)
    sample_choice = st.selectbox(
        f"…or load a CSV from your Downloads folder ({downloads_dir})",
        list(sample_files.keys()), index=0)

    # ---- Optional order history (tradebook / transactions) ----
    st.markdown("**➕ Order history (optional)** — refines add/trim/exit calls")
    st.caption(
        "Add your **Zerodha tradebook** (India, `.xlsx`/`.csv`) and/or **Schwab "
        "transactions** (US, `.csv`). Used for true average cost, holding age, and "
        "to avoid telling you to re-add / re-trim a name you already traded this bar."
    )
    order_ups = st.file_uploader(
        "Upload order history (tradebook / transactions)",
        type=["csv", "xlsx", "xls"], accept_multiple_files=True, key="orders_upload")
    hist_pick_files = {}
    if downloads_dir.is_dir():
        for fp in sorted(list(downloads_dir.glob("*.csv")) + list(downloads_dir.glob("*.xlsx"))):
            hist_pick_files[fp.name] = str(fp)
    hist_picks = st.multiselect(
        "…or pick order-history files from Downloads",
        list(hist_pick_files.keys()), key="orders_pick")

    raw_text = None
    if up is not None:
        raw_text = up.getvalue().decode("utf-8", errors="ignore")
    elif sample_files.get(sample_choice):
        try:
            with open(sample_files[sample_choice], "r", encoding="utf-8", errors="ignore") as fh:
                raw_text = fh.read()
        except Exception as exc:
            st.error(f"Couldn't read the file: {exc}")

    if not raw_text:
        st.info("👆 Upload a positions CSV (or pick a Downloads sample) to see an exit plan.")
    else:
        # ---- Build order-history summary (optional enrichment layer) ----
        orders_all = []
        order_srcs = []
        for f in (order_ups or []):
            try:
                o, ofmt = parse_orders_bytes(f.getvalue(), f.name)
            except Exception:
                o, ofmt = [], None
            if o:
                orders_all += o
                order_srcs.append(f"{f.name} ({ofmt}, {len(o)})")
        for nm in (hist_picks or []):
            path = hist_pick_files.get(nm)
            if not path:
                continue
            try:
                with open(path, "rb") as fh:
                    o, ofmt = parse_orders_bytes(fh.read(), nm)
            except Exception:
                o, ofmt = [], None
            if o:
                orders_all += o
                order_srcs.append(f"{nm} ({ofmt}, {len(o)})")
        orders_summary = summarize_orders(orders_all) if orders_all else {}
        if orders_summary:
            st.caption(
                f"📗 Order history loaded: {len(orders_all)} trades across "
                f"{len(orders_summary)} symbols — {', '.join(order_srcs)}.")

        positions, fmt = parse_positions_text(raw_text)
        if not positions:
            st.error(
                "Couldn't recognise this CSV. Expected a Schwab positions export "
                "(has 'Symbol' + 'Asset Type') or a Zerodha holdings export "
                "(has 'Instrument' + 'LTP')."
            )
        else:
            st.caption(f"Detected **{fmt.upper()}** format — {len(positions)} holdings.")
            exit_rows = []
            action_rows = []
            with st.spinner("Scoring your holdings…"):
                for p in positions:
                    try:
                        sc = score_holding_cached(p["yf"], p["market"], tuple(selected_tf))
                    except Exception:
                        sc = None
                    if sc is None:
                        exit_rows.append({
                            "Ticker": tradingview_url(p["yf"]), "Symbol": p["symbol"],
                            "Market": p["market"], "Qty": p["qty"],
                            "Exit score": None, "Action": "❔ No data",
                            "Exit %": None, "Sell @": p.get("ltp"),
                        })
                        action_rows.append({
                            "Symbol": p["symbol"], "Market": p["market"],
                            "Action": "❔ No data", "_side": "hold",
                        })
                        continue
                    pct, label = exit_tier(sc["exit_score"])
                    price = sc["price"] or p.get("ltp")
                    qty = p["qty"] or 0
                    exit_qty = int(round(qty * pct / 100)) if qty else None
                    sym = CCY_SYM.get(p["market"], "")
                    free_val = round(exit_qty * price, 2) if (exit_qty and price) else None

                    # ---- Order history + breakout watch (feeds the decision) ----
                    hist = orders_summary.get(f"{p['market']}:{p['symbol']}")
                    held_days = _days_held(hist)
                    hist_avg = hist.get("avg_buy") if hist else None
                    n_trades = hist.get("n_trades") if hist else None
                    # Days waited for the breakout: how long you've held it (from
                    # order history) if known, else how long it has been coiling.
                    days_waited = held_days if held_days is not None else sc.get("cons_days")
                    bw = breakout_watch(sc, days_waited, breakout_patience)

                    # ---- Two-sided action (add / trim / exit / hold) ----
                    act = daily_action(sc)
                    # Stale-breakout rule: still coiling below the trigger past the
                    # patience window → trim dead money instead of holding/adding.
                    if bw["stale"] and act["side"] in ("hold", "add"):
                        act = {"side": "trim",
                               "label": "⌛ TRIM — breakout not happening",
                               "pct": 25, "act_price": price,
                               "day_target": sc.get("target1")}
                    act, hist_note = apply_order_history(act, hist, selected_tf, qty)
                    # ---- MTF Supertrend overlay (trend stop + reversal timing) ----
                    act, st_note = apply_supertrend(act, sc)
                    a_price = act["act_price"] or price
                    shares = int(round(qty * act["pct"] / 100)) if qty else None
                    if act["side"] == "add":
                        shares_delta = shares                       # buy more
                        cash_delta = -round(shares * a_price, 2) if (shares and a_price) else None
                    elif act["side"] in ("trim", "exit"):
                        shares_delta = -shares if shares else None   # sell
                        cash_delta = round(shares * a_price, 2) if (shares and a_price) else None
                    else:
                        shares_delta, cash_delta = 0, 0
                    action_rows.append({
                        "Ticker": tradingview_url(p["yf"]),
                        "Symbol": p["symbol"],
                        "Market": p["market"],
                        "Qty held": qty,
                        "Gain %": p.get("gain_pct"),
                        "Action": act["label"],
                        "Adjust %": act["pct"] if act["side"] != "hold" else 0,
                        "Shares Δ": shares_delta,
                        "At price": a_price,
                        "Bar target": act["day_target"],
                        "Breakout above": bw["trigger"],
                        "Breakout watch": bw["status"],
                        "Trigger": sc.get("imminence_label"),
                        "Imminence": sc.get("imminence"),
                        "Imm 1w ago": sc.get("imminence_1w_ago"),
                        "% to line": sc.get("dist_to_breakout_pct"),
                        "Breakdown": sc.get("exit_imminence_label"),
                        "Breakdown score": sc.get("exit_imminence"),
                        "Bkdn 1w ago": sc.get("exit_imminence_1w_ago"),
                        "ST trend": sc.get("st_trend"),
                        "ST reversal": sc.get("st_reversal"),
                        "ST rev 1w": sc.get("st_reversal_1w"),
                        "ST flip/stop": sc.get("st_flip_price"),
                        "ST signal": st_note,
                        f"Cash Δ {sym}": cash_delta,
                        "Held days": held_days,
                        "Trades": n_trades,
                        "History note": hist_note or None,
                        "Breakout": sc.get("breakout"),
                        "Exit score": sc.get("exit_score"),
                        "RSI": sc.get("rsi"),
                        "_side": act["side"],
                    })
                    exit_rows.append({
                        "Ticker": tradingview_url(p["yf"]),
                        "Symbol": p["symbol"],
                        "Market": p["market"],
                        "Qty": qty,
                        "Avg cost": p.get("avg"),
                        "Book avg (hist)": round(hist_avg, 2) if hist_avg else None,
                        "Held days": held_days,
                        "Gain %": p.get("gain_pct"),
                        "Exit score": sc["exit_score"],
                        "RSI": sc.get("rsi"),
                        "Action": label,
                        "Exit %": pct,
                        "Exit qty": exit_qty,
                        "Sell @": price,
                        "Breakout above": bw["trigger"],
                        "Breakout watch": bw["status"],
                        f"Frees {sym}": free_val,
                        "ST trend": sc.get("st_trend"),
                        "ST reversal": sc.get("st_reversal"),
                        "ST stop (flip)": sc.get("st_flip_price"),
                        f"T1 (scale ~{SCALE_OUT_T1_PCT}%)": sc.get("target1"),
                        "T1 %": sc.get("target1_pct"),
                        "T2 (runner)": sc.get("target"),
                        "Trail stop @": sc.get("stop"),
                    })

            # ===== Timeframe-based action plan (cadence = selected timeframe) ===
            _tf_lbl = {"4h": "4-hour", "1d": "daily", "1wk": "weekly"}[_primary_tf(selected_tf)]
            st.markdown(f"#### 🕒 {_tf_lbl.capitalize()} action plan — add / trim / exit")
            markets_held = sorted({r["Market"] for r in action_rows})
            close_bits = []
            in_window = False
            for mk in markets_held:
                msg, win = bar_close_status(mk, selected_tf)
                close_bits.append(msg)
                in_window = in_window or win
            if close_bits:
                (st.success if in_window else st.info)(
                    " · ".join(close_bits)
                    + (f"  — ✅ you're in the last-{ACTION_WINDOW_MIN}-min action window."
                       if in_window else
                       f"  — act within {ACTION_WINDOW_MIN} min of the {_tf_lbl} bar close.")
                )

            act_df = pd.DataFrame(action_rows)
            side_order = {"exit": 0, "trim": 1, "add": 2, "hold": 3}
            act_df["_o"] = act_df["_side"].map(side_order).fillna(3)
            act_df = act_df.sort_values("_o").drop(columns=["_o", "_side"]).reset_index(drop=True)
            todo = [r for r in action_rows if r["_side"] in ("add", "trim", "exit")]
            n_add = sum(1 for r in todo if r["_side"] == "add")
            n_out = sum(1 for r in todo if r["_side"] in ("trim", "exit"))
            st.caption(
                f"**{len(todo)} action(s)** — 🟢 {n_add} to add, 🔴/🟠 {n_out} to "
                f"trim/exit; the rest are HOLD. **Adjust %** = how much of the position "
                "to add (buy a ~1% dip) or trim (sell at price). **Bar target** = the "
                f"level you're playing for over this {_tf_lbl} bar. **Breakout "
                "above** = the price that must be crossed to confirm the breakout; "
                "**Breakout watch** shows ✅ once it clears, or ⏳/⌛ how long it's "
                f"been coiling (a name still stuck after {breakout_patience}d is "
                "flagged stale and trimmed). **Trigger / Imminence** apply the "
                "Breakout-Trigger algorithm to your holdings: an **ADD** only fires "
                "when the base is *ready AND the trigger is firing* — a ready-but-"
                "dormant name shows *⏳ HOLD — ready, no trigger yet* instead of "
                "adding, so you don't pile into something quietly coiling. "
                "**Breakdown / Breakdown score** are the downside mirror: a **TRIM/"
                "EXIT** scales with whether a *top is actually firing now* — an "
                "extended-but-still-trending winner is trimmed lightly (or held to "
                "let it run), and only a real roll-over is cut hard. **Cash Δ** "
                "is negative when you deploy cash, positive when you free it. "
                "**ST trend / ST reversal / ST flip-stop** apply the MTF Supertrend "
                "model: the anchor is the largest timeframe in the selected stack. A "
                "**Bull** holding with a high **ST reversal** score is topping — the "
                "overlay escalates a hold/add into a TRIM; once the anchor actually "
                "flips **Bear**, the **ST flip/stop** line is the trailing-stop EXIT. "
                "A **Bear** holding with a very high reversal score (imminent bull "
                "flip — the backtest's best long trigger) becomes a small anticipatory "
                "starter ADD. **ST signal** explains any such override."
                + (" **Held days / Trades / History note** come from your order "
                   "history — a repeat ADD (just bought) or repeat TRIM (just sold) "
                   "is held back to HOLD this bar; a true over-extended EXIT still "
                   "comes through." if orders_summary else "")
            )
            st.dataframe(
                act_df, use_container_width=True, hide_index=True,
                column_config={
                    "Ticker": st.column_config.LinkColumn(
                        "Ticker", display_text=r"symbol=(.+)$"),
                    "Adjust %": st.column_config.NumberColumn("Adjust %", format="%d%%"),
                    "Gain %": st.column_config.NumberColumn("Gain %", format="%.1f%%"),
                    "Breakout": st.column_config.ProgressColumn(
                        "Breakout", min_value=0, max_value=100, format="%d"),
                    "Imminence": st.column_config.ProgressColumn(
                        "Imminence", help="Breakout-trigger score — is the breakout "
                        "firing NOW (price at the line, volume expanding, ADX rising, "
                        "squeeze firing, MACD growing). ADD calls require this, not "
                        "just a strong base", min_value=0, max_value=100, format="%d"),
                    "Imm 1w ago": st.column_config.NumberColumn(
                        "Imm 1w ago", help="Trigger score ~1 week ago — compare with "
                        "Imminence to see if the trigger is building or fading",
                        format="%d"),
                    "% to line": st.column_config.NumberColumn(
                        "% to line", help="Distance from price to the breakout line "
                        "(+ = still below, − = already above)", format="%.1f%%"),
                    "Breakdown score": st.column_config.ProgressColumn(
                        "Breakdown score", help="Breakdown-trigger score — is a TOP "
                        "firing NOW (price losing support, selling volume expanding, "
                        "momentum rolling over, %B falling, money flowing out). TRIM/"
                        "EXIT size scales with this — extended-but-holding winners are "
                        "trimmed lightly, only real roll-overs are cut hard",
                        min_value=0, max_value=100, format="%d"),
                    "Bkdn 1w ago": st.column_config.NumberColumn(
                        "Bkdn 1w ago", help="Breakdown-trigger score ~1 week ago — "
                        "compare with Breakdown score to see if the roll-over is "
                        "building or easing", format="%d"),
                    "ST reversal": st.column_config.ProgressColumn(
                        "ST reversal", help="MTF Supertrend reversal score (0–100). "
                        "Higher = the anchor trend (largest TF in the selected stack) "
                        "is more likely to flip soon. A BULL holding with a high score "
                        "is topping (trim); a BEAR holding with a high score is a "
                        "bull flip imminent (starter add).", min_value=0, max_value=100,
                        format="%d"),
                    "ST rev 1w": st.column_config.NumberColumn(
                        "ST rev 1w", help="Supertrend reversal score ~1 week ago — "
                        "compare with ST reversal to see if flip pressure is building",
                        format="%d"),
                    "ST flip/stop": st.column_config.NumberColumn(
                        "ST flip/stop", help="The anchor Supertrend line. In a BULL "
                        "trend it is the trailing stop (exit on a close below it); in "
                        "a BEAR trend it is the level price must reclaim to flip "
                        "bullish.", format="%.2f"),
                    "ST signal": st.column_config.TextColumn(
                        "ST signal", help="How the Supertrend overlay changed the call "
                        "(topping trim, trend-stop exit, or bull-flip starter add)"),
                    "Exit score": st.column_config.ProgressColumn(
                        "Exit score", min_value=0, max_value=100, format="%d"),
                },
            )
            ac_dl, ac_email = st.columns([1, 1])
            ac_dl.download_button(
                "⬇️ Download this action plan",
                act_df.to_csv(index=False).encode(),
                file_name=f"{_primary_tf(selected_tf)}_action_plan.csv", mime="text/csv",
            )
            _cfg = alertmod.load_config()
            if ac_email.button("📧 Email me this plan", disabled=not alertmod.config_ready(_cfg)):
                if not todo:
                    lines = ["No actions — everything is HOLD."]
                else:
                    lines = []
                    for r in todo:
                        sym = CCY_SYM.get(r["Market"], "")
                        cash = r.get(f"Cash Δ {sym}")
                        sd = r.get("Shares Δ")
                        sd_str = f"{sd:+}" if isinstance(sd, (int, float)) and sd is not None else "?"
                        lines.append(
                            f"{r['Action']}  {r['Symbol']} ({r['Market']}): "
                            f"{r['Adjust %']}%  {sd_str} sh @ {r['At price']} "
                            f"→ target {r['Bar target']}"
                            + (f"  |  breakout above {r.get('Breakout above')}"
                               if r.get("Breakout above") else "")
                            + (f"  cash {sym}{cash:+}" if isinstance(cash, (int, float)) else "")
                        )
                body = (
                    f"{_tf_lbl.capitalize()} action plan "
                    f"(act near the {_tf_lbl} bar close)\n\n"
                    + "\n".join(lines)
                    + "\n\nEducational info, not investment advice."
                )
                try:
                    alertmod.send_email(
                        _cfg, f"📈 {_tf_lbl.capitalize()} action plan — {len(todo)} action(s)", body)
                    st.success("Emailed your action plan.")
                except Exception as exc:
                    st.error(f"Couldn't send email: {exc}")
            if not alertmod.config_ready(_cfg):
                st.caption("ℹ️ Set up email in the 🔔 Alerts tab to enable emailing this plan.")

            st.divider()
            st.markdown("#### 📋 Detailed exit reference (targets & stops)")
            exit_df = pd.DataFrame(exit_rows).sort_values(
                "Exit score", ascending=False, na_position="last").reset_index(drop=True)
            st.dataframe(
                exit_df, use_container_width=True, hide_index=True,
                column_config={
                    "Ticker": st.column_config.LinkColumn(
                        "Ticker", display_text=r"symbol=(.+)$"),
                    "Exit score": st.column_config.ProgressColumn(
                        "Exit score", min_value=0, max_value=100, format="%d"),
                    "Exit %": st.column_config.NumberColumn("Exit %", format="%d%%"),
                    "T1 %": st.column_config.NumberColumn("T1 %", format="%.1f%%"),
                    "Gain %": st.column_config.NumberColumn("Gain %", format="%.1f%%"),
                    "ST reversal": st.column_config.ProgressColumn(
                        "ST reversal", help="MTF Supertrend reversal score (0–100). "
                        "Higher = the anchor trend is closer to flipping.",
                        min_value=0, max_value=100, format="%d"),
                    "ST stop (flip)": st.column_config.NumberColumn(
                        "ST stop (flip)", help="Anchor Supertrend line — the trailing "
                        "stop while the trend is Bull (exit on a close below it).",
                        format="%.2f"),
                },
            )
            st.download_button(
                "⬇️ Download exit plan CSV",
                exit_df.to_csv(index=False).encode(),
                file_name="exit_plan.csv", mime="text/csv",
            )
            st.caption(
                "**Exit %** scales with the exit score: ≥65 exit fully, ≥50 trim half, "
                "≥40 trim a quarter, else hold. **Sell @** = current price (place the "
                "scale-out limit at/above it). **Breakout above** = the price that must "
                "cross for the breakout to trigger; **Breakout watch** flags a position "
                f"stale (⌛) if it's still coiling below that trigger after "
                f"{breakout_patience} days. **T1 (scale ~{SCALE_OUT_T1_PCT}%)** = first "
                "resistance — book the first tranche here; **T2 (runner)** = the nearer "
                "upper-Bollinger or half-ATR target for the remainder; **Trail stop @** = exit the "
                "rest if it breaks below. Educational info, not investment advice."
            )



# ============ Stock-list Supertrend screeners (Dump / Watchlist tabs) ============
# These two tabs screen an arbitrary NSE stock list from an Excel/CSV export and
# rank every name by the SAME MTF Supertrend reversal-score algorithm the
# "Supertrend Reversal" tab uses. They are independent of the ETF scan, so they
# live before the scan-ready gate below.

def _st_score_color(score):
    if score is None:
        return ""
    if score >= 70:
        return "#1e7d46"
    if score >= 50:
        return "#3f7d46"
    if score >= 30:
        return "#b3952f"
    return "#5a5f64"


def _st_entry_guidance(trend, score):
    """Entry/SIP guidance from anchor trend + reversal score (mirrors the
    Supertrend Reversal tab). Returns ``{'pct': int, 'label': str}``."""
    if score is None:
        return {"pct": 0, "label": "—"}
    is_bull = isinstance(trend, str) and "Bull" in trend
    if is_bull:
        if score < 20:
            return {"pct": 30, "label": "🟢 Strong SIP"}
        if score < 40:
            return {"pct": 20, "label": "🟢 SIP"}
        if score < 55:
            return {"pct": 10, "label": "🟡 Light SIP"}
        return {"pct": 0, "label": "⏸️ Hold — reversal risk"}
    if score >= 80:
        return {"pct": 20, "label": "🟢 Reversal SIP — bull flip imminent"}
    if score >= 65:
        return {"pct": 12, "label": "🟡 Starter SIP — reversal building"}
    if score >= 55:
        return {"pct": 6, "label": "🟠 Early nibble — reversal early"}
    return {"pct": 0, "label": "🚫 Avoid — downtrend"}


@st.cache_data(ttl=900, show_spinner=False)
def _ipo_ath_stats(ticker: str):
    """All-time-high stats from full daily history: ``(ath, current, pct_from_ath)``
    where ``pct_from_ath`` is (current/ATH − 1)·100 (≤0 = below the ATH). ATH uses
    the daily **High** series when present, else Close. Returns ``None`` on no data."""
    try:
        d = cached_ohlcv(ticker).get("1d", pd.DataFrame())
    except Exception:
        return None
    if d is None or d.empty or "Close" not in d:
        return None
    close = d["Close"].dropna()
    if close.empty:
        return None
    high = d["High"].dropna() if "High" in d.columns else close
    ath = float(max(high.max(), close.max()))
    current = float(close.iloc[-1])
    if ath <= 0:
        return None
    return ath, current, (current / ath - 1.0) * 100.0


def _resolve_default_file(path, folder_glob):
    """Use ``path`` if it exists; otherwise fall back to the newest file matching
    ``folder_glob`` in the same folder (handles weekly-dated exports)."""
    if path and os.path.exists(path):
        return path
    try:
        import glob
        folder = os.path.dirname(path) if path else ""
        if folder and os.path.isdir(folder) and folder_glob:
            cands = sorted(glob.glob(os.path.join(folder, folder_glob)),
                           key=os.path.getmtime, reverse=True)
            if cands:
                return cands[0]
    except Exception:
        pass
    return path


def _extract_stock_symbols(src):
    """Read an Excel/CSV export and return the NSE symbols from the sheet whose
    'Symbol' column has the most entries. Returns ``(symbols, error)``."""
    try:
        name = src if isinstance(src, str) else getattr(src, "name", "")
        if str(name).lower().endswith(".csv"):
            book = {"_": pd.read_csv(src)}
        else:
            book = pd.read_excel(src, sheet_name=None)
    except Exception as exc:
        return [], str(exc)
    best = []
    best_pri = -1
    for _sh, df in book.items():
        if df is None or df.empty:
            continue
        symcol = None
        for c in df.columns:
            k = str(c).strip().lower().replace("\n", "")
            if k == "symbol" or k.startswith("symbol"):
                symcol = c
                break
        if symcol is None:
            continue
        vals = []
        for v in df[symcol].dropna().astype(str):
            v = v.strip().upper().replace("\n", "")
            if v and v not in ("SYMBOL", "NAN"):
                vals.append(v)
        # Prefer the main TradingView export sheet ("Dump of stocks_<date>") over
        # the auxiliary corporate-action sheets; break ties by symbol count.
        pri = 1 if str(_sh).strip().lower().startswith("dump of stocks") else 0
        if (pri, len(vals)) > (best_pri, len(best)):
            best, best_pri = vals, pri
    seen, out = set(), []
    for v in best:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out, None


def render_stock_screen(default_path, folder_glob, key_prefix, heading, blurb):
    st.subheader(heading)
    st.caption(blurb)
    tf_stack = tuple(selected_tf)
    st_combo = _tf_stack_label(tf_stack)
    anchor_tf = _tf_stack_label((tf_stack[-1],))
    st.info(
        f"⏱️ Ranking on the sidebar timeframe stack **{st_combo}** (anchor "
        f"**{anchor_tf}**) — the same Supertrend reversal-score algorithm as the "
        "**Supertrend Reversal** tab. Change the stack from the sidebar **Timeframe** "
        "control. **Higher score = the anchor trend is more likely to reverse soon.**"
    )
    resolved = _resolve_default_file(default_path, folder_glob)
    up = st.file_uploader("Upload the stock list (Excel / CSV)",
                          type=["xlsx", "xls", "csv"], key=f"{key_prefix}_upl")
    path = st.text_input("…or read from this path", value=resolved,
                         key=f"{key_prefix}_path")
    src = up if up is not None else (path if (path and os.path.exists(path)) else None)
    if src is None:
        st.warning("Upload a file, or enter a valid path above, to screen the list.")
        return
    symbols, err = _extract_stock_symbols(src)
    if err:
        st.error(f"Could not read the file: {err}")
        return
    if not symbols:
        st.error("No **Symbol** column found in the file.")
        return
    src_label = getattr(up, "name", None) or os.path.basename(path)
    st.caption(f"📄 **{src_label}** — found **{len(symbols)}** NSE symbols.")
    c1, c2, c3 = st.columns([3, 1, 1])
    n = c1.slider("Symbols to screen (from the top of the list)", 5,
                  int(min(len(symbols), 200)), int(min(30, len(symbols))),
                  key=f"{key_prefix}_n",
                  help="Each symbol needs multi-timeframe data (~1–2s each). Start "
                  "small, then increase. Results are cached 15 min.")
    only_actionable = c2.checkbox("Actionable only", value=False,
                                  key=f"{key_prefix}_act",
                                  help="Hide Hold / Avoid rows (show only SIP names).")
    run = c3.button("▶️ Run screen", key=f"{key_prefix}_run", type="primary")

    rows_key, sig_key, fails_key = (f"{key_prefix}_rows", f"{key_prefix}_sig",
                                    f"{key_prefix}_fails")
    sig = f"{src_label}|{st_combo}|{n}"
    if run:
        rows, fails = [], 0
        subset = symbols[:n]
        prog = st.progress(0.0, text="Scoring…")
        for i, sy in enumerate(subset):
            tk = sy if sy.upper().endswith(".NS") else f"{sy}.NS"
            data = st_reversal_tf_cached(tk, tf_stack)
            if data and data.get("score") is not None:
                score = data.get("score")
                da = data.get("dist_atr")
                entry = _st_entry_guidance(data.get("trend"), score)
                rows.append({
                    "_score": score, "_color": _st_score_color(score),
                    "_pct": entry["pct"],
                    "Ticker": tradingview_url(tk), "Symbol": sy,
                    "Trend": data.get("trend"),
                    "SIP action": entry["label"], "SIP %": entry["pct"],
                    "Reversal Score": score,
                    "Reversal to": data.get("reversal_to"),
                    "Score 1w ago": data.get("score_1w"),
                    "Score 2w ago": data.get("score_2w"),
                    "Stack": data.get("stack"),
                    "Dist-to-flip (ATR)": round(da, 2) if da is not None else None,
                    "Flip price": data.get("flip_price"),
                })
            else:
                fails += 1
            prog.progress((i + 1) / len(subset),
                          text=f"Scored {i + 1}/{len(subset)}  ·  {sy}")
        prog.empty()
        st.session_state[rows_key] = rows
        st.session_state[sig_key] = sig
        st.session_state[fails_key] = fails

    rows = st.session_state.get(rows_key)
    if rows is None:
        st.info("Click **▶️ Run screen** to score and rank the list.")
        return
    if st.session_state.get(sig_key) != sig:
        st.warning("Settings changed since the last run — click **▶️ Run screen** "
                   "to refresh.")
    fails = st.session_state.get(fails_key, 0)
    if not rows:
        st.error(f"No Supertrend data returned for the screened symbols "
                 f"({fails} had no data — check the symbols are valid NSE tickers).")
        return
    if only_actionable:
        rows = [r for r in rows if r["_pct"] > 0]
    st.success(
        f"✅ Ranked **{len(rows)}** symbols on the {st_combo} Supertrend reversal "
        f"score" + (f" · {fails} skipped (no data)" if fails else ""))

    colcfg = {
        "_score": None, "_color": None, "_pct": None,
        "Ticker": st.column_config.LinkColumn(
            "Ticker", display_text=r"symbol=(.+)$"),
        "Reversal Score": st.column_config.ProgressColumn(
            "Reversal Score", help="0–100. Higher = the anchor trend is more "
            "likely to reverse soon (weighted lower-TF flip cascade + ATR "
            "proximity).", min_value=0, max_value=100, format="%d"),
        "SIP action": st.column_config.TextColumn(
            "SIP action", help="Entry guidance: bullish + low score (uptrend "
            "intact) or bearish + very-high score (bull flip imminent)."),
        "SIP %": st.column_config.NumberColumn("SIP %", format="%d%%"),
        "Score 1w ago": st.column_config.NumberColumn("Score 1w ago", format="%d"),
        "Score 2w ago": st.column_config.NumberColumn("Score 2w ago", format="%d"),
        "Dist-to-flip (ATR)": st.column_config.NumberColumn(
            "Dist-to-flip (ATR)", help="How far the anchor price is from its "
            "Supertrend flip line, in ATRs. Smaller = riper for a flip.",
            format="%.2f"),
        "Flip price": st.column_config.NumberColumn(
            "Flip price", help="Exact anchor Supertrend line. A completed close "
            "across this price flips the anchor trend.", format="%.2f"),
    }

    def _color_rows(row):
        c = row["_color"]
        s = (f"background-color: {c}; color: #ffffff; font-weight: 600"
             if c else "")
        return [s] * len(row)

    def _tbl(group, title, cap, ascending, suffix):
        st.markdown(f"#### {title}")
        if not group:
            st.caption("_None in this group._")
            return
        st.caption(cap)
        g = (pd.DataFrame(group).sort_values("_score", ascending=ascending)
             .reset_index(drop=True))
        g.insert(0, "Rank", range(1, len(g) + 1))
        st.dataframe(g.style.apply(_color_rows, axis=1), use_container_width=True,
                     hide_index=True, column_config=colcfg)
        st.download_button(
            "⬇️ Download CSV",
            g.drop(columns=["_score", "_color", "_pct"]).to_csv(index=False).encode(),
            file_name=f"{key_prefix}_{suffix}_{st_combo.replace('+', '-')}.csv",
            mime="text/csv", key=f"{key_prefix}_dl_{suffix}")

    bull = [r for r in rows if "Bull" in (r["Trend"] or "")]
    bear = [r for r in rows if "Bull" not in (r["Trend"] or "")]
    _tbl(bull, f"🟢 Bullish trend ({len(bull)})",
         "Uptrend intact — **ascending** by reversal score: lowest reversal risk "
         "(strongest SIP) first.", True, "bull")
    _tbl(bear, f"🔴 Bearish trend ({len(bear)})",
         "Downtrend — **descending** by reversal score: closest to a bull flip "
         "(reversal-starter candidates) first.", False, "bear")
    st.caption("Educational info, not investment advice.")


with tab_dump:
    render_stock_screen(
        r"C:\Users\ajaysingla\OneDrive\msft_backup\AJAY\stocks\InHouse_Stock_Screener\Dump of stocks_8th August 2026.xlsx",
        "Dump of stocks_*.xlsx", "dump",
        "📥 Dump Screen — Supertrend ranking",
        "Screen a full **stock dump** (e.g. a TradingView export) and rank every "
        "name by the MTF Supertrend reversal score — the same algorithm as the "
        "**Supertrend Reversal** tab.")

with tab_watch:
    render_stock_screen(
        r"C:\Users\ajaysingla\OneDrive\msft_backup\AJAY\stocks\InHouse_Stock_Screener\Watchlist Friendship Day 2026.xlsx",
        "Watchlist*.xlsx", "watch",
        "⭐ Watchlist — Supertrend ranking",
        "Screen your **curated watchlist** and rank names by the MTF Supertrend "
        "reversal score — the same algorithm as the **Supertrend Reversal** tab.")


with tab_ipo_ath:
    st.subheader("🏆 Recent IPOs trading near their all-time high — Supertrend rank")
    st.caption(
        "Screens **NSE IPOs listed within your chosen window** (fetched live from the "
        "official NSE past-issues API), keeps only those trading **close to their "
        "all-time high** (within the ± band you set), and rates each by the **MTF "
        "Supertrend reversal score** — the same algorithm as the **Supertrend "
        "Reversal** tab. A young stock riding near its ATH with a **low** reversal "
        "score is a fresh leader whose uptrend is still intact; the **% from ATH** "
        "column shows exactly how far below its peak each name is trading."
    )
    tf_stack = tuple(selected_tf)
    st_combo = _tf_stack_label(tf_stack)
    anchor_tf = _tf_stack_label((tf_stack[-1],))
    st.info(
        f"⏱️ Ranking on the sidebar timeframe stack **{st_combo}** (anchor "
        f"**{anchor_tf}**). Change it from the sidebar **Timeframe** control. "
        "**Higher reversal score = the anchor trend is more likely to reverse soon** "
        "(i.e. a near-ATH name with a **high** score may be topping)."
    )

    ia = st.columns([1.2, 1.5, 1.1])
    _ipo_ath_ranges = {"6 months": 180, "1 year": 365, "2 years": 730}
    with ia[0]:
        ipoath_win = st.selectbox("IPO listed within", list(_ipo_ath_ranges.keys()),
                                  index=1, key="ipoath_win")
    with ia[1]:
        ipoath_band = st.slider("Near ATH — within ± % of all-time high", 1, 30, 10, 1,
                                key="ipoath_band",
                                help="Keep names whose current price is within this "
                                "percent of their all-time high.")
    with ia[2]:
        ipoath_board = st.selectbox("Board", ["All", "Mainboard", "SME"],
                                    key="ipoath_board")

    run_ipoath = st.button("▶️ Fetch & rank near-ATH IPOs", type="primary",
                           key="ipoath_run")

    if run_ipoath:
        within_days = _ipo_ath_ranges[ipoath_win]
        try:
            with st.spinner("Fetching recent IPOs from NSE…"):
                ipo_list = cached_recent_ipos(within_days)
        except Exception as exc:
            st.error(
                "Couldn't fetch the IPO list from NSE right now "
                f"({type(exc).__name__}). NSE may be rate-limiting — try again shortly."
            )
            ipo_list = None

        if ipo_list is not None:
            if ipoath_board != "All":
                ipo_list = [r for r in ipo_list if r.get("board") == ipoath_board]
            band = float(ipoath_band)
            rows, near, no_data = [], 0, 0
            total = max(1, len(ipo_list))
            prog = st.progress(0.0, text="Screening near-ATH IPOs…")
            for i, r in enumerate(ipo_list, start=1):
                sym = r["symbol"]
                prog.progress(i / total, text=f"Checking {sym} ({i}/{total})")
                tk = f"{sym}.NS"
                stats = _ipo_ath_stats(tk)
                if stats is None:
                    no_data += 1
                    continue
                ath, current, pct_from_ath = stats
                if abs(pct_from_ath) > band:
                    continue
                near += 1
                data = st_reversal_tf_cached(tk, tf_stack)
                if not data or data.get("score") is None:
                    no_data += 1
                    continue
                score = data.get("score")
                da = data.get("dist_atr")
                entry = _st_entry_guidance(data.get("trend"), score)
                rows.append({
                    "_score": score, "_color": _st_score_color(score),
                    "_pct": entry["pct"],
                    "Ticker": tradingview_url(tk), "Symbol": sym,
                    "Company": r.get("company", ""),
                    "Board": r.get("board", ""),
                    "Listed": str(r["listing_date"]), "Days": r["days_since"],
                    "Trend": data.get("trend"),
                    "SIP action": entry["label"], "SIP %": entry["pct"],
                    "Reversal Score": score,
                    "Reversal to": data.get("reversal_to"),
                    "ATH ₹": round(ath, 2), "Now ₹": round(current, 2),
                    "% from ATH": round(pct_from_ath, 1),
                    "Score 1w ago": data.get("score_1w"),
                    "Score 2w ago": data.get("score_2w"),
                    "Stack": data.get("stack"),
                    "Dist-to-flip (ATR)": round(da, 2) if da is not None else None,
                    "Flip price": data.get("flip_price"),
                })
            prog.empty()
            st.session_state["ipoath_rows"] = rows
            st.session_state["ipoath_sig"] = f"{ipoath_win}|{band}|{ipoath_board}|{st_combo}"
            st.session_state["ipoath_meta"] = {
                "total": len(ipo_list), "near": near, "no_data": no_data,
                "win": ipoath_win, "band": band, "combo": st_combo,
            }

    ath_rows = st.session_state.get("ipoath_rows")
    if ath_rows is None:
        st.info("👆 Click **Fetch & rank near-ATH IPOs** to pull the NSE IPO list, "
                "keep the ones trading near their all-time high, and score them.")
    elif not ath_rows:
        m = st.session_state.get("ipoath_meta", {})
        st.warning(
            f"Scanned **{m.get('total', 0)}** IPOs from the last **{m.get('win', '')}** — "
            f"none are trading within **±{int(m.get('band', ipoath_band))}%** of their "
            "all-time high with Supertrend data. Widen the band or the listing window."
        )
    else:
        m = st.session_state.get("ipoath_meta", {})
        cur_sig = f"{ipoath_win}|{float(ipoath_band)}|{ipoath_board}|{st_combo}"
        if st.session_state.get("ipoath_sig") != cur_sig:
            st.warning("Settings changed since the last run — click **Fetch & rank "
                       "near-ATH IPOs** to refresh.")
        st.success(
            f"✅ **{len(ath_rows)}** IPOs from the last **{m.get('win', '')}** are within "
            f"**±{int(m.get('band', ipoath_band))}%** of their all-time high, ranked on "
            f"the **{m.get('combo', st_combo)}** Supertrend reversal score "
            f"(scanned {m.get('total', 0)}, {m.get('near', 0)} near ATH)."
        )

        ath_colcfg = {
            "_score": None, "_color": None, "_pct": None,
            "Ticker": st.column_config.LinkColumn(
                "Ticker", display_text=r"symbol=(.+)$"),
            "Reversal Score": st.column_config.ProgressColumn(
                "Reversal Score", help="0–100. Higher = the anchor trend is more "
                "likely to reverse soon.", min_value=0, max_value=100, format="%d"),
            "% from ATH": st.column_config.NumberColumn(
                "% from ATH", help="Current price vs all-time high "
                "(0% = at the high, −5% = 5% below it).", format="%.1f%%"),
            "ATH ₹": st.column_config.NumberColumn("ATH ₹", format="%.2f"),
            "Now ₹": st.column_config.NumberColumn("Now ₹", format="%.2f"),
            "SIP action": st.column_config.TextColumn(
                "SIP action", help="Entry guidance from anchor trend + reversal score."),
            "SIP %": st.column_config.NumberColumn("SIP %", format="%d%%"),
            "Score 1w ago": st.column_config.NumberColumn("Score 1w ago", format="%d"),
            "Score 2w ago": st.column_config.NumberColumn("Score 2w ago", format="%d"),
            "Dist-to-flip (ATR)": st.column_config.NumberColumn(
                "Dist-to-flip (ATR)", help="Distance of the anchor price from its "
                "Supertrend flip line, in ATRs. Smaller = riper for a flip.",
                format="%.2f"),
            "Flip price": st.column_config.NumberColumn(
                "Flip price", help="Exact anchor Supertrend line. A completed close "
                "across this price flips the anchor trend.", format="%.2f"),
        }

        def _ath_color_rows(row):
            c = row["_color"]
            s = (f"background-color: {c}; color: #ffffff; font-weight: 600"
                 if c else "")
            return [s] * len(row)

        def _ath_tbl(group, title, cap, ascending, suffix):
            st.markdown(f"#### {title}")
            if not group:
                st.caption("_None in this group._")
                return
            st.caption(cap)
            g = (pd.DataFrame(group).sort_values("_score", ascending=ascending)
                 .reset_index(drop=True))
            g.insert(0, "Rank", range(1, len(g) + 1))
            st.dataframe(g.style.apply(_ath_color_rows, axis=1),
                         use_container_width=True, hide_index=True,
                         column_config=ath_colcfg)
            st.download_button(
                "⬇️ Download CSV",
                g.drop(columns=["_score", "_color", "_pct"]).to_csv(index=False).encode(),
                file_name=f"ipo_near_ath_{suffix}_{st_combo.replace('+', '-')}.csv",
                mime="text/csv", key=f"ipoath_dl_{suffix}")

        bull = [r for r in ath_rows if "Bull" in (r["Trend"] or "")]
        bear = [r for r in ath_rows if "Bull" not in (r["Trend"] or "")]
        _ath_tbl(bull, f"🟢 Bullish trend ({len(bull)})",
                 "Uptrend intact near the ATH — **ascending** by reversal score: "
                 "lowest reversal risk (strongest fresh leader) first.", True, "bull")
        _ath_tbl(bear, f"🔴 Bearish trend ({len(bear)})",
                 "Rolling over near the highs — **descending** by reversal score: "
                 "closest to a bull flip first.", False, "bear")
        st.caption(
            "ATH = highest daily high in the available history (recent IPOs, so this "
            "is effectively the post-listing peak). Very new IPOs without yfinance "
            "history are skipped. Educational info, not investment advice.")


# --- ETF buying & selling instructions: standalone from sector scan ---
with tab_etf_trade:
    st.subheader("🛒 ETF Buying & Selling Instructions")
    st.info(
        f"⏱️ **Supertrend timeframe: {tf_choice}** — Trend, Reversal Score, and "
        "confirmed-bottom checks in this tab use this exact sidebar-selected stack."
    )
    etf_market = st.selectbox(
        "Market", ["India", "US"], key="etf_trade_market",
        help="Selects the ETF universe, market timezone, currency, and close window.")
    etf_data_path = ETF_BUY_DATA_PATHS[etf_market]
    etf_currency = CCY_SYM.get(etf_market, "$")
    close_window_label = "3:15–3:30 PM IST" if etf_market == "India" else (
        "3:45–4:00 PM ET")
    enforce_close_window = st.checkbox(
        f"Require final 15-minute market-close window ({close_window_label})",
        value=True, key="etf_trade_enforce_close_window",
        help="When enabled, purchase instructions are limited to the final 15 minutes "
        "of the selected market's regular session. It also limits US sell instructions "
        "to that window.")
    rule_col1, rule_col2 = st.columns(2)
    with rule_col1:
        enforce_one_buy = st.checkbox(
            "Enforce one ETF buy per day", value=True,
            key="etf_trade_enforce_one_buy",
            help="Blocks a new ETF purchase when uploaded order history contains an ETF "
            "buy in the selected market today.")
    with rule_col2:
        enforce_category_rotation = st.checkbox(
            "Enforce category rotation", value=True,
            key="etf_trade_enforce_category_rotation",
            help="Excludes ETFs in the category of the most recently bought ETF in the "
            "selected market.")
    st.caption(
        f"{etf_market} ETF pullback plan from `{etf_data_path.name}`: buy at most one ETF "
        f"{'during the final 15 minutes of regular trading (**' + close_window_label + '**) '
          if enforce_close_window else 'at any time during the regular session '} "
        "when its one-day change is **≤−1%**, "
        "its 30-calendar-day change is **>−2.5%**, and its latest daily volume is "
        "above **500,000**. Eligible ETFs are ranked by the largest daily loss, then "
        "the largest 30-day loss. All configured ETFs are shown in the ranking. A held "
        "ETF below its average cost with a daily change **>−1%** is prioritized for a "
        "confirmed-bottom add-on: a bearish daily anchor, reversal score **≥65**, at "
        "least two bullish lower timeframes, and price reclaiming its daily 20-EMA or "
        "AVWAP. One-buy-per-day and category-rotation safeguards apply only when their "
        "settings above are enabled."
    )
    buy_window_text, buy_window_open = market_last_15_window_status(etf_market)
    action_window_open = buy_window_open or not enforce_close_window
    if not enforce_close_window:
        st.info(
            f"🕒 {buy_window_text} — close-window timing is **disabled** for this tab.")
    elif buy_window_open:
        st.success(f"🟢 {buy_window_text}")
    else:
        st.warning(f"🕒 {buy_window_text} — no new purchase instruction will be issued.")

    etf_universe = load_etf_buy_universe(etf_market)
    if not etf_universe:
        st.error(
            f"Couldn't load a valid Symbol/Category ETF list from `{etf_data_path}`.")
    else:
        col_cash, col_pos, col_orders = st.columns([1, 1.25, 1.25])
        with col_cash:
            etf_cash = st.number_input(
                f"Available cash ({etf_currency})", min_value=0.0, value=0.0, step=1000.0,
                key="etf_trade_cash",
                help="The selected buy receives exactly 10% of this cash balance.")
            etf_total_capital = st.number_input(
                f"Total capital ({etf_currency})", min_value=0.0, value=0.0, step=1000.0,
                key="etf_trade_total_capital",
                help="A confirmed-bottom ETF below its average cost receives a staged "
                "add-on: 2% starter, then 3% after the 4h Supertrend turns bullish "
                "(5% maximum total allocation).")
        with col_pos:
            etf_pos_upload = st.file_uploader(
                "Positions CSV", type=["csv"], key="etf_trade_positions",
                help="Optional broker holdings export. It is used for the ≥3% "
                "target-return sell instructions below.")
        with col_orders:
            etf_order_uploads = st.file_uploader(
                "Order history", type=["csv", "xlsx", "xls"],
                accept_multiple_files=True, key="etf_trade_orders",
                help="Required only when enforcing one buy per day and/or category "
                "rotation.")

        order_rows = []
        for order_file in etf_order_uploads or []:
            orders, _ = parse_orders_bytes(order_file.getvalue(), order_file.name)
            order_rows.extend(orders)
        order_summary = summarize_orders(order_rows) if order_rows else {}
        category_by_yf = {item["yf"]: item["category"] for item in etf_universe}
        etf_positions_by_yf = {}
        if etf_pos_upload is not None:
            uploaded_positions, _ = parse_positions_text(
                etf_pos_upload.getvalue().decode("utf-8", errors="ignore"))
            for position in uploaded_positions:
                if position.get("market") != etf_market:
                    continue
                yf = _etf_trade_symbol(position.get("symbol"), etf_market)
                if yf not in category_by_yf:
                    continue
                order_symbol = yf[:-3] if etf_market == "India" else yf
                hist = order_summary.get(f"{etf_market}:{order_symbol}")
                avg_cost = (hist or {}).get("avg_buy") or position.get("avg")
                etf_positions_by_yf[yf] = {
                    "position": position, "avg_cost": avg_cost,
                }
        try:
            from datetime import datetime
            from zoneinfo import ZoneInfo
            market_today = datetime.now(ZoneInfo(MARKET_HOURS[etf_market][0])).date()
        except Exception:
            market_today = pd.Timestamp.now().date()

        etf_buys = [
            order for order in order_rows
            if order.get("market") == etf_market and order.get("side") == "buy"
            and _etf_trade_symbol(order.get("symbol"), etf_market) in category_by_yf
            and pd.notna(order.get("date"))
        ]
        etf_buys.sort(key=lambda order: pd.Timestamp(order["date"]), reverse=True)
        last_etf_buy = etf_buys[0] if etf_buys else None
        previous_category = (
            category_by_yf.get(_etf_trade_symbol(last_etf_buy["symbol"], etf_market))
            if last_etf_buy else None)
        bought_today = any(
            pd.Timestamp(order["date"]).date() == market_today for order in etf_buys)

        history_needed = enforce_one_buy or enforce_category_rotation
        if enforce_category_rotation and last_etf_buy:
            st.info(
                f"Last recorded ETF buy: **{last_etf_buy['symbol']}** "
                f"({previous_category}) on **{pd.Timestamp(last_etf_buy['date']).date()}**. "
                f"That category is excluded from the next purchase.")
        elif history_needed and not order_rows:
            st.info(
                "Upload order history to enforce the selected one-buy-per-day and/or "
                "category-rotation safeguard.")
        elif enforce_category_rotation:
            st.caption(
                "No previous ETF purchase was found in the uploaded order history, so "
                "no category is currently excluded.")

        run_etf_screen = st.button(
            "▶️ Screen ETF pullbacks", type="primary", key="etf_trade_screen",
            help=f"Fetch daily performance and selected-stack Supertrend data for ETFs in "
            f"{etf_data_path.name}.")
        if run_etf_screen:
            rows, skipped = [], 0
            progress = st.progress(
                0.0, text="Checking ETF performance and Supertrend reversal data…")
            for index, item in enumerate(etf_universe, start=1):
                progress.progress(
                    index / len(etf_universe),
                    text=f"Checking {item['symbol']} ({index}/{len(etf_universe)})…")
                stats = etf_buy_stats_cached(item["yf"])
                if stats is None:
                    skipped += 1
                    continue
                reversal = st_reversal_tf_cached(item["yf"], tuple(selected_tf))
                rows.append({
                    "Ticker": tradingview_url(item["yf"]),
                    "ETF": item["symbol"],
                    "Category": item["category"],
                    "1D change %": stats["daily_change"],
                    "30D change %": stats["monthly_change"],
                    "Trend": reversal.get("trend") if reversal else "—",
                    "Reversal Score": reversal.get("score") if reversal else None,
                    "Daily volume": int(stats["volume"]),
                    "Price": stats["price"],
                    "As of": stats["as_of"],
                })
            progress.empty()
            st.session_state["etf_trade_rows"] = rows
            st.session_state["etf_trade_skipped"] = skipped
            st.session_state["etf_trade_scan_market"] = etf_market
            st.session_state["etf_trade_scan_tf"] = tuple(selected_tf)

        screen_rows = (
            st.session_state.get("etf_trade_rows")
            if (st.session_state.get("etf_trade_scan_market") == etf_market
                and st.session_state.get("etf_trade_scan_tf") == tuple(selected_tf))
            else None)
        if screen_rows is None:
            st.info(
                "👆 Click **Screen ETF pullbacks** to generate the ranked ETF list "
                "for the currently selected market and timeframe stack.")
        else:
            def _etf_trend_priority(row):
                """Prioritize reversal setups before daily/monthly pullback depth."""
                score = row.get("Reversal Score")
                trend = row.get("Trend") or ""
                daily = row["1D change %"]
                monthly = row["30D change %"]
                if score is None:
                    return (4, 0, daily, monthly, row["ETF"])
                bullish = "Bull" in trend
                high_reversal = score >= 55
                if not bullish and high_reversal:
                    # Bearish but reversal pressure is high: a bull flip may be near.
                    return (0, -score, daily, monthly, row["ETF"])
                if bullish and not high_reversal:
                    # Bullish and low reversal pressure: strongest intact trend.
                    return (1, score, daily, monthly, row["ETF"])
                if bullish:
                    # Bullish but high reversal pressure: potential topping risk.
                    return (2, -score, daily, monthly, row["ETF"])
                # Bearish and low reversal pressure: downtrend remains locked.
                return (3, score, daily, monthly, row["ETF"])

            ranked = sorted(
                screen_rows,
                key=_etf_trend_priority,
            )
            pullback_qualified = [
                row for row in screen_rows
                if row["1D change %"] <= -1
                and row["30D change %"] > -2.5
                and row["Daily volume"] > 500_000
            ]
            pullback_qualified = sorted(
                pullback_qualified,
                key=_etf_trend_priority,
            )
            pullback_available = [
                row for row in pullback_qualified
                if (not enforce_category_rotation
                    or row["Category"] != previous_category)]

            st.markdown("#### 📉 Ranked ETFs — all configured symbols")
            if not ranked:
                st.info("No ETF daily data is available from the selected universe.")
            else:
                # Supertrend priority defines the group order; daily and monthly
                # change are tie-breakers within the group.
                ranking_df = pd.DataFrame(ranked)[[
                    "Ticker", "1D change %", "30D change %", "Trend", "Reversal Score"]]
                st.dataframe(
                    ranking_df, use_container_width=True, hide_index=True,
                    column_config={
                        "Ticker": st.column_config.LinkColumn(
                            "Ticker", display_text=r"symbol=(.+)$"),
                        "1D change %": st.column_config.NumberColumn(
                            "1D change %", format="%.2f%%"),
                        "30D change %": st.column_config.NumberColumn(
                            "30D change %", format="%.2f%%"),
                        "Trend": st.column_config.TextColumn(
                            "Trend", help="Anchor Supertrend direction from the "
                            "sidebar-selected timeframe stack."),
                        "Reversal Score": st.column_config.ProgressColumn(
                            "Reversal Score", help="Same 0–100 Supertrend reversal "
                            "score as the Supertrend Reversal tab. Higher = the "
                            "current anchor trend is more likely to reverse soon.",
                            min_value=0, max_value=100, format="%d"),
                    },
                )
                st.caption(
                    "**Order:** bearish + score ≥55, bullish + score <55, bullish + "
                    "score ≥55, then bearish + score <55. Within each group, 1D and "
                    "30D change are ascending. "
                    f"{len(ranked)} ETF(s) ranked; {len(pullback_qualified)} meet the "
                    "10%-cash new-purchase filters; "
                    f"{st.session_state.get('etf_trade_skipped', 0)} skipped for insufficient data.")

            bottom_checks = {}
            for yf in etf_positions_by_yf:
                bottom = etf_bottom_confirmation_cached(yf, tuple(selected_tf))
                if bottom is not None:
                    bottom_checks[yf] = bottom

            add_on_candidates = []
            for row in ranked:
                yf = _etf_trade_symbol(row["ETF"], etf_market)
                holding = etf_positions_by_yf.get(yf)
                avg_cost = holding.get("avg_cost") if holding else None
                bottom = bottom_checks.get(yf)
                if (avg_cost and row["Price"] < avg_cost
                        and row["1D change %"] > -1
                        and row["30D change %"] > -2.5
                        and row["Daily volume"] > 500_000
                        and bottom
                        and bottom["daily_bear"]
                        and (bottom["reversal_score"] or 0) >= 65
                        and bottom["lower_bulls"] >= 2
                        and bottom["support_reclaimed"]):
                    stage_pct = 3 if bottom["four_hour_bull"] else 2
                    add_on_candidates.append(dict(
                        row, _stage_pct=stage_pct, _bottom=bottom))
            add_on_available = [
                row for row in add_on_candidates
                if (not enforce_category_rotation
                    or row["Category"] != previous_category)]
            add_on_pick = add_on_available[0] if add_on_available else None
            pullback_pick = pullback_available[0] if pullback_available else None
            pick = add_on_pick or pullback_pick
            is_add_on = add_on_pick is not None
            if history_needed and not order_rows:
                st.warning(
                    "✋ **Buy blocked:** upload order history to enforce the selected "
                    "buy safeguard(s), or disable those settings.")
            elif enforce_one_buy and bought_today:
                st.warning(
                    "✋ **No buy today:** uploaded order history already records an ETF "
                    "purchase today. This strategy permits only one ETF buy per day.")
            elif not pick:
                if ranked:
                    if enforce_category_rotation and previous_category:
                        st.warning(
                            f"✋ **No buy:** no qualifying ETF is outside the previously "
                            f"bought **{previous_category}** category.")
                    else:
                        st.warning("✋ **No buy:** no ETF meets the active purchase rules.")
            elif not action_window_open:
                st.info(
                    f"⏳ Top eligible ETF is **{pick['ETF']}** ({pick['Category']}); "
                    "the purchase window is closed, so do not place the order yet.")
            elif is_add_on and etf_total_capital <= 0:
                st.info(
                    f"Top confirmed-bottom ETF below average cost is **{pick['ETF']}** "
                    f"({pick['Category']}). Enter total capital to calculate the "
                    "staged add-on allocation.")
            elif not is_add_on and etf_cash <= 0:
                st.info(
                    f"Top eligible ETF is **{pick['ETF']}** ({pick['Category']}). "
                    "Enter available cash to calculate the 10% allocation.")
            else:
                allocation = round(
                    etf_total_capital * pick["_stage_pct"] / 100
                    if is_add_on else etf_cash * 0.10, 2)
                shares = int(allocation // pick["Price"]) if pick["Price"] else 0
                spend = round(shares * pick["Price"], 2)
                if is_add_on:
                    avg_cost = etf_positions_by_yf[
                        _etf_trade_symbol(pick["ETF"], etf_market)]["avg_cost"]
                    bottom = pick["_bottom"]
                    stage = (
                        "3% confirmation add"
                        if pick["_stage_pct"] == 3 else "2% starter")
                    st.success(
                        f"🟢 **INVEST MORE in {pick['ETF']} — {pick['Category']}:** "
                        f"latest price {etf_currency}{pick['Price']:,.2f} is below your "
                        f"average cost of {etf_currency}{avg_cost:,.2f}. **{stage}:** "
                        f"reversal score {bottom['reversal_score']:.0f}, "
                        f"{bottom['lower_bulls']} bullish lower timeframe(s), and "
                        f"price reclaimed the daily "
                        f"{'20-EMA' if pick['Price'] >= bottom['ema20'] else 'AVWAP'}. "
                        f"Allocate up to {etf_currency}{allocation:,.2f} "
                        f"({pick['_stage_pct']}% of total capital), approximately "
                        f"**{shares} units**; estimated spend {etf_currency}{spend:,.2f}.")
                else:
                    st.success(
                        f"🟢 **BUY {pick['ETF']} — {pick['Category']}:** allocate up to "
                        f"{etf_currency}{allocation:,.2f} (10% of cash), approximately "
                        f"**{shares} units** at {etf_currency}{pick['Price']:,.2f}; "
                        f"estimated spend {etf_currency}{spend:,.2f}. "
                        f"Today: {pick['1D change %']:.2f}% · 30D: {pick['30D change %']:.2f}%.")

        st.divider()
        sell_heading = (
            "#### 💰 US sell instructions — final 15 minutes, ≥3% return"
            if etf_market == "US" and enforce_close_window else
            "#### 💰 US sell instructions — ≥3% return"
            if etf_market == "US" else
            "#### 💰 Flexible sell instructions — ≥3% return")
        st.markdown(sell_heading)
        if etf_market == "US" and enforce_close_window:
            st.caption(
                "US sales are issued only during the final 15 minutes of regular "
                "trading. Positions from the uploaded CSV are matched to the configured "
                "ETF list; a sell is shown only when the latest price is more than 3% "
                "above your recorded average cost.")
        elif etf_market == "US":
            st.caption(
                "US close-window timing is disabled. Positions from the uploaded CSV "
                "are matched to the configured ETF list; a sell is shown only when the "
                "latest price is more than 3% above your recorded average cost.")
        else:
            st.caption(
                "India sales have no time-window restriction. Positions from the uploaded "
                "CSV are matched to the configured ETF list; a sell is shown only when "
                "the latest price is more than 3% above your recorded average cost.")
        sell_rows = []
        if etf_pos_upload is None:
            st.info("Upload a positions CSV to see ETF positions eligible for the ≥3% sell rule.")
        else:
            positions, position_format = parse_positions_text(
                etf_pos_upload.getvalue().decode("utf-8", errors="ignore"))
            for position in positions:
                if position.get("market") != etf_market:
                    continue
                yf = _etf_trade_symbol(position.get("symbol"), etf_market)
                if yf not in category_by_yf:
                    continue
                stats = etf_buy_stats_cached(yf)
                price = (stats or {}).get("price") or position.get("ltp")
                order_symbol = yf[:-3] if etf_market == "India" else yf
                hist = order_summary.get(f"{etf_market}:{order_symbol}")
                avg_cost = (hist or {}).get("avg_buy") or position.get("avg")
                if not price or not avg_cost:
                    continue
                return_pct = round((price / avg_cost - 1) * 100, 2)
                if return_pct <= 3:
                    continue
                qty = position.get("qty") or 0
                sell_rows.append({
                    "Ticker": tradingview_url(yf),
                    "ETF": yf[:-3],
                    "Category": category_by_yf[yf],
                    "Qty": qty,
                    "Avg cost": avg_cost,
                    "Latest price": price,
                    "Return %": return_pct,
                    "Sell instruction": (
                        "🟢 SELL — return above 3%"
                        if etf_market != "US" or action_window_open
                        else "🕒 SELL window closed — wait for final 15 min"),
                    f"Estimated value {etf_currency}": round(qty * price, 2),
                })
            if not sell_rows:
                st.info("No uploaded ETF position is currently above the 3% return threshold.")
            else:
                sell_df = (pd.DataFrame(sell_rows)
                           .sort_values("Return %", ascending=False)
                           .reset_index(drop=True))
                st.dataframe(
                    sell_df, use_container_width=True, hide_index=True,
                    column_config={
                        "Ticker": st.column_config.LinkColumn(
                            "Ticker", display_text=r"symbol=(.+)$"),
                        "Avg cost": st.column_config.NumberColumn("Avg cost", format="%.2f"),
                        "Latest price": st.column_config.NumberColumn(
                            "Latest price", format="%.2f"),
                        "Return %": st.column_config.NumberColumn("Return %", format="%.2f%%"),
                        f"Estimated value {etf_currency}": st.column_config.NumberColumn(
                            f"Estimated value {etf_currency}", format="%.2f"),
                    },
                )

    st.caption(
        "The daily bar and volume can still be forming during the final 15 minutes. "
        "When enabled, the final-15-minute setting gates US buys and sells and India "
        "buys; India sell timing remains flexible. This tab produces instructions only; "
        "it does not place broker orders. Educational information, not investment advice.")


# --- Gate: scanner tabs need a scan; the tabs above do not ---
if not scan_ready:
    st.stop()


with tab_st:
    st.subheader("🔀 Supertrend Reversal — MTF trend-reversal probability")
    st.caption(
        "Lower timeframes flip **before** the higher one, so a pending reversal of "
        "the anchor trend shows up as a **bottom-up cascade** of Supertrend flips. "
        "The **Reversal Score** (0–100) blends that weighted cascade with how close "
        "the anchor's price sits to its own Supertrend flip line (in ATRs). "
        "**Higher = the current trend is more likely to reverse soon.** The **Trend** "
        "column is the anchor timeframe's *current* Supertrend direction; **Stack** "
        "shows each timeframe's direction (🟢 up / 🔴 down), smallest→largest. "
        "**SIP action / % / amount**: deploy when the setup favours an uptrend — a "
        "**bullish** anchor trend with a **low** reversal score (uptrend intact), *or* "
        "a **bearish** trend with a **very high** reversal score (bull flip imminent → "
        "smaller anticipatory starter SIP). Set your **investable cash** below each "
        "market — rows are ordered by entry size (largest SIP first)."
    )
    st_combo = ST_STACK_MAP.get(tuple(selected_tf), "1h+2h+4h+1d")
    anchor_tf = ST_COMBOS[st_combo][-1]
    lower_tf = ST_COMBOS[st_combo][-2] if len(ST_COMBOS[st_combo]) > 1 else None
    st.info(
        f"⏱️ Timeframe stack **{st_combo}** — set it from the sidebar **Timeframe** "
        f"control (pick an **MTF …** option). Predicting a reversal of the "
        f"**{anchor_tf}** Supertrend (the largest timeframe in the stack) using the "
        "lower-timeframe flip cascade + ATR proximity. **Score 1w / 2w ago** let you "
        "see whether the reversal pressure is **building** (rising) or **fading** "
        "(falling)."
    )

    def _st_color(score):
        if score is None:
            return ""
        if score >= 70:
            return "#1e7d46"
        if score >= 50:
            return "#3f7d46"
        if score >= 30:
            return "#b3952f"
        return "#5a5f64"

    def _st_sip_entry(trend, score):
        """Entry / SIP guidance from the anchor trend + reversal score.

        Two entry cases:
        * **Bullish** anchor trend with a **low** reversal score = uptrend intact,
          little near-term top risk → deploy the most cash; the % tapers as the
          reversal score climbs, then stops (Hold).
        * **Bearish** anchor trend with a **very high** reversal score = a bull
          flip is imminent → start a (more conservative, anticipatory) SIP that
          scales up with the score.

        Returns ``{'pct': int, 'label': str}``."""
        if score is None:
            return {"pct": 0, "label": "—"}
        is_bull = isinstance(trend, str) and "Bull" in trend
        if is_bull:
            if score < 20:
                return {"pct": 30, "label": "🟢 Strong SIP"}
            if score < 40:
                return {"pct": 20, "label": "🟢 SIP"}
            if score < 55:
                return {"pct": 10, "label": "🟡 Light SIP"}
            return {"pct": 0, "label": "⏸️ Hold — reversal risk"}
        # Bearish anchor trend — a high reversal score = bull flip building.
        if score >= 80:
            return {"pct": 20, "label": "🟢 Reversal SIP — bull flip imminent"}
        if score >= 65:
            return {"pct": 12, "label": "🟡 Starter SIP — reversal building"}
        if score >= 55:
            return {"pct": 6, "label": "🟠 Early nibble — reversal early"}
        return {"pct": 0, "label": "🚫 Avoid — downtrend"}

    def _st_row_color(row):
        c = row["_color"]
        style = (f"background-color: {c}; color: #ffffff; font-weight: 600"
                 if c else "")
        styles = [style] * len(row)
        if row.get("_score_fallback"):
            score_col = row.index.get_loc("Reversal Score")
            styles[score_col] = (
                "background-color: #f9a8d4; color: #831843; font-weight: 700")
        return styles

    st_colcfg = {
        "_score": None, "_macd_score": None, "_macd_status_rank": None,
        "_macd_overlap": None,
        "_color": None, "_amt": None, "_score_fallback": None,
        "Ticker": st.column_config.LinkColumn(
            "Ticker", display_text=r"symbol=(.+)$"),
        "Trend": st.column_config.TextColumn(
            "Trend", help=f"Current Supertrend direction of the anchor "
            f"({anchor_tf}) timeframe"),
        "1D change %": st.column_config.NumberColumn(
            "1D change %", help="Latest Yahoo market quote versus the prior regular-"
            "session close; falls back to daily OHLCV if the quote is unavailable.",
            format="%.2f%%"),
        "1M change %": st.column_config.NumberColumn(
            "1M change %", help="Latest Yahoo market quote versus the most recent "
            "daily close at least one calendar month earlier.", format="%.2f%%"),
        f"RSI ({anchor_tf})": st.column_config.NumberColumn(
            f"RSI ({anchor_tf})", help=f"Latest 14-period RSI on the Supertrend "
            f"anchor timeframe ({anchor_tf}).", format="%.1f"),
        f"MACD score ({anchor_tf})": st.column_config.NumberColumn(
            f"MACD score ({anchor_tf})",
            help="0-100 MACD confirmation score. Click this numeric column to sort "
            "the table by the score rather than the confirmation text.",
            min_value=0, max_value=100, format="%d"),
        f"MACD confirmation ({anchor_tf})": st.column_config.TextColumn(
            f"MACD confirmation ({anchor_tf})",
            help="Confirmation detail. The preceding 8 anchor bars form the base: "
            "both MACD and signal must stay within 0.35 ATR of zero and within "
            "0.12 ATR of each other. The setup is confirmed by an up-cross within "
            "the latest 3 bars plus a positive, rising histogram."),
        "MACD overlap (8)": st.column_config.NumberColumn(
            "MACD overlap (8)",
            help="Number of the preceding eight anchor bars where MACD and signal "
            "were within 0.12 ATR of each other. A higher count indicates a tighter "
            "MACD base before the potential bullish continuation or reversal.",
            min_value=0, max_value=8, format="%d/8"),
        "Preferred buy zone": st.column_config.TextColumn(
            "Preferred buy zone",
            help="Normal-pullback limit-buy band: the recent five-day daily support "
            "low through the nearest valid daily/4-hour EMA20, capped at half a "
            "daily ATR. 🟢 Within = price is in the band; 🟡 Near = up to half an "
            "ATR above it; 🔴 Far = more than half an ATR above it; 🔵 Below = "
            "price is below support."),
        "4% capital": st.column_config.NumberColumn(
            "4% capital", help="Standalone position size: 4% of the total portfolio "
            "capital entered above.", format="%.2f"),
        "Entry units": st.column_config.NumberColumn(
            "Entry units", help="Whole units purchasable at the upper edge of the "
            "preferred buy zone, only when cash in hand covers the full 4% "
            "allocation.", format="%d"),
        "Entry instruction": st.column_config.TextColumn(
            "Entry instruction", help="Place a limit buy within the preferred "
            "pullback zone."),
        "SIP action": st.column_config.TextColumn(
            "SIP action", help="Entry guidance. Deploy when the setup favours "
            "an uptrend: (a) a BULLISH anchor trend with a LOW reversal score "
            "(uptrend intact) — size tapers as reversal risk rises, then Hold; "
            "or (b) a BEARISH anchor trend with a VERY HIGH reversal score "
            "(bull flip imminent) — a smaller, anticipatory starter SIP that "
            "scales up with the score. Otherwise avoid."),
        "SIP %": st.column_config.NumberColumn(
            "SIP %", help="Suggested % of this market's investable cash to "
            "deploy now", format="%d%%"),
        "SIP amount": st.column_config.TextColumn(
            "SIP amount", help="SIP % × investable cash."),
        "Reversal Score": st.column_config.ProgressColumn(
            "Reversal Score", help="0–100. Higher = the anchor trend is more "
            "likely to reverse soon (weighted lower-TF flip cascade + ATR "
            "proximity of the anchor to its own flip line)",
            min_value=0, max_value=100, format="%d"),
        "Score 1w ago": st.column_config.NumberColumn(
            "Score 1w ago", help="Reversal score ~1 week ago — compare with "
            "today to see if reversal pressure is building or fading",
            format="%d"),
        "Score 2w ago": st.column_config.NumberColumn(
            "Score 2w ago", help="Reversal score ~2 weeks ago", format="%d"),
        "Reversal to": st.column_config.TextColumn(
            "Reversal to", help="Direction the trend would flip TO if it "
            "reverses"),
        "Stack": st.column_config.TextColumn(
            "Stack", help="Per-timeframe Supertrend direction "
            "(🟢 up / 🔴 down), ordered smallest→largest timeframe"),
        "Dist-to-flip (ATR)": st.column_config.NumberColumn(
            "Dist-to-flip (ATR)", help="How far the anchor's price is from its "
            "Supertrend flip line, in ATRs. Smaller = riper for a flip",
            format="%.2f"),
        "Flip price": st.column_config.NumberColumn(
            "Flip price", help="Exact anchor Supertrend line. A completed close "
            "across this price flips the anchor trend.", format="%.2f"),
    }

    # Bearish rows score MACD as reversal confirmation, so their help differs.
    st_bear_colcfg = {
        **st_colcfg,
        f"MACD score ({anchor_tf})": st.column_config.NumberColumn(
            f"MACD score ({anchor_tf})",
            help="0-100 MACD reversal-confirmation score for a bearish anchor: "
            "MACD above signal after an up-cross within the latest 3 bars (30) or "
            "11 bars (20), histogram positive and rising "
            "(20; 10 for one of the two), histogram rising 3+ bars (15), "
            f"{lower_tf or 'lower-timeframe'} MACD above its signal (10), the "
            "cross happening below zero (10), and up to 15 points for the "
            "eight-bar MACD/signal overlap. Click to sort by the score.",
            min_value=0, max_value=100, format="%d"),
        f"MACD confirmation ({anchor_tf})": st.column_config.TextColumn(
            f"MACD confirmation ({anchor_tf})",
            help="Reversal detail. A bullish cross below the zero line is the early "
            "sign a downtrend is ending, so distance below zero is not penalised. "
            "Treat it as confirmation of the reversal score, not a trigger on its "
            "own: the anchor Supertrend has not flipped until a close crosses the "
            "Flip price."),
        "MACD overlap (8)": st.column_config.NumberColumn(
            "MACD overlap (8)",
            help="Number of the preceding eight anchor bars where MACD and signal "
            "were within 0.12 ATR of each other. A higher count indicates a tighter "
            "base before the bearish-trend reversal attempt.",
            min_value=0, max_value=8, format="%d/8"),
    }

    def _render_st_group(group_rows, title, caption, ascending, mkt, suffix,
                         colcfg=st_colcfg):
        st.markdown(f"#### {title}")
        if not group_rows:
            st.caption("_None in this group right now._")
            return
        if caption:
            st.caption(caption)
        gdf = (pd.DataFrame(group_rows)
               .sort_values(
                   ["_macd_score", "_macd_status_rank", "_macd_overlap", "_score"],
                   ascending=[False, False, False, ascending],
                   na_position="last")
               .reset_index(drop=True))
        styler = gdf.style.apply(_st_row_color, axis=1)
        st.dataframe(styler, use_container_width=True, hide_index=True,
                     column_config=colcfg)
        st.download_button(
            "⬇️ Download CSV",
            gdf.drop(columns=[
                "_score", "_macd_score", "_macd_status_rank", "_macd_overlap",
                "_color", "_amt",
            ]).to_csv(index=False).encode(),
            file_name=f"supertrend_reversal_{mkt}_{suffix}_{st_combo.replace('+', '-')}.csv",
            mime="text/csv", key=f"st_dl_{mkt}_{suffix}",
        )

    for mkt in scan_markets:
        pool = [s for m, s in results if m == mkt]
        if not pool:
            st.info(f"No {mkt} sectors scanned yet.")
            continue

        sym = CCY_SYM.get(mkt, "$")
        st.markdown(f"### {mkt} market")
        capital_col, cash_col = st.columns(2)
        with capital_col:
            total_capital = st.number_input(
                f"Total portfolio capital ({mkt}, {sym})",
                min_value=0.0, value=0.0, step=1000.0,
                key=f"st_total_capital_{mkt}",
                help="Each table row shows a standalone entry plan sized at 4% of "
                "this total portfolio capital.")
        with cash_col:
            cash = st.number_input(
                f"💵 Cash in hand ({mkt}, {sym})",
                min_value=0.0, value=100000.0, step=1000.0,
                key=f"st_cash_{mkt}",
                help="Cash available for the existing SIP plan. It must also cover "
                "the 4% total-capital entry amount before an entry is actionable.",
            )
        entry_budget = round(total_capital * 0.04, 2)
        if total_capital:
            st.caption(
                f"**4% entry size:** {sym}{entry_budget:,.2f} per selected position. "
                "The table uses each row's preferred pullback buy zone; "
                "choose one candidate rather than treating every row as a simultaneous "
                "4% allocation.")

        rows, ripe = [], []
        for s in pool:
            data = (getattr(s, "st_mtf", {}) or {}).get(st_combo)
            if not data:
                continue
            score = data.get("score")
            da = data.get("dist_atr")
            anchor_rsi = rsi_cached(s.ticker, anchor_tf)
            if "Bull" in (data.get("trend") or ""):
                # Uptrend: confirm with a near-zero MACD coil and up-cross.
                macd_coil = macd_coil_cached(s.ticker, anchor_tf)
                macd_status_rank = {
                    "Confirmed up-cross": 4,
                    "Coiling - await cross": 3,
                    "Up-cross - weak base": 2,
                    "No confirmation": 1,
                }.get(macd_coil.get("status") if macd_coil else None, 0)
                macd_overlap = macd_coil.get("overlap_bars") if macd_coil else None
            else:
                # Downtrend: an up-cross below zero confirms the reversal.
                macd_coil = macd_reversal_cached(s.ticker, anchor_tf, lower_tf)
                macd_status_rank = MACD_REVERSAL_STATUS_RANK.get(
                    macd_coil.get("status") if macd_coil else None, 0)
                macd_overlap = macd_coil.get("overlap_bars") if macd_coil else None
            entry = _st_sip_entry(data.get("trend"), score)
            amt = round(cash * entry["pct"] / 100.0)
            performance = supertrend_performance_cached(s.ticker)
            buy_zone = preferred_buy_zone_cached(s.ticker)
            entry_price = buy_zone.get("sizing_price") if buy_zone else None
            entry_units = (
                int(entry_budget // entry_price)
                if entry_budget and entry_price and cash >= entry_budget else None)
            if buy_zone is None:
                entry_instruction = (
                    "❔ Preferred buy zone unavailable")
            elif not total_capital:
                entry_instruction = "Enter total capital"
            elif cash < entry_budget:
                entry_instruction = "⚠ Cash below required 4%"
            else:
                entry_instruction = "📌 Buy-limit within preferred buy zone"
            rows.append({
                "_score": score if score is not None else -1,
                "_macd_score": macd_coil.get("score") if macd_coil else -1,
                "_macd_status_rank": macd_status_rank,
                "_macd_overlap": macd_overlap if macd_overlap is not None else -1,
                "_amt": amt,
                "_color": _st_color(score),
                "_score_fallback": data.get("score_fallback", True),
                "Ticker": tradingview_url(s.ticker),
                "Symbol": s.ticker,
                "Sector": s.name,
                "Trend": data.get("trend"),
                f"MACD score ({anchor_tf})": (
                    macd_coil.get("score") if macd_coil else None),
                f"MACD confirmation ({anchor_tf})": (
                    macd_coil.get("detail") if macd_coil else "Unavailable"),
                "MACD overlap (8)": macd_overlap,
                "Reversal Score": score,
                "1D change %": (
                    performance.get("daily_change") if performance else None),
                "1M change %": (
                    performance.get("monthly_change") if performance else None),
                f"RSI ({anchor_tf})": anchor_rsi,
                "Preferred buy zone": (
                    f"{buy_zone['position']} · {sym}{buy_zone['lower']:,.2f}–"
                    f"{sym}{buy_zone['upper']:,.2f}"
                    if buy_zone else "Unavailable"),
                "4% capital": entry_budget if total_capital else None,
                "Entry units": entry_units,
                "Entry instruction": entry_instruction,
                "SIP action": entry["label"],
                "SIP %": entry["pct"],
                "SIP amount": f"{sym}{amt:,.0f}" if entry["pct"] > 0 else "—",
                "Score 1w ago": data.get("score_1w"),
                "Score 2w ago": data.get("score_2w"),
                "Reversal to": data.get("reversal_to"),
                "Stack": data.get("stack"),
                "Dist-to-flip (ATR)": round(da, 2) if da is not None else None,
                "Flip price": data.get("flip_price"),
            })
            if score is not None and score >= 60 and "Bull" in (data.get("trend") or ""):
                ripe.append((s, data))

        if not rows:
            st.info(f"No Supertrend data available for {mkt} yet.")
            continue

        deploy_total = sum(r["_amt"] for r in rows)
        n_entries = sum(1 for r in rows if r["_amt"] > 0)
        if n_entries:
            top_bits = " · ".join(
                f"**{r['Symbol']}** {r['SIP action']} {r['SIP amount']}"
                for r in sorted(rows, key=lambda x: x["_amt"], reverse=True)[:6]
                if r["_amt"] > 0
            )
            st.success(
                f"💧 **SIP now — {sym}{deploy_total:,.0f} of {sym}{cash:,.0f} "
                f"({(deploy_total / cash * 100) if cash else 0:.0f}% of cash) across "
                f"{n_entries} name(s):** {top_bits}"
            )
        else:
            st.caption("No names to SIP into right now on this stack.")

        if ripe:
            ripe.sort(key=lambda x: x[1]["score"], reverse=True)
            picks = " · ".join(
                f"**{s.ticker}** ({s.name}, score {d['score']:.0f}, {d['reversal_to']})"
                for s, d in ripe[:8]
            )
            st.warning(
                f"🔺 **Bullish names with high reversal pressure (topping — caution "
                f"on adds):** {picks}"
            )

        # Split into two tables by current anchor trend.
        bull_rows = [r for r in rows if "Bull" in (r["Trend"] or "")]
        bear_rows = [r for r in rows if "Bull" not in (r["Trend"] or "")]
        # Bullish → ascending by reversal score (lowest reversal risk / strongest
        # SIP first). Bearish → descending (closest to a bull flip first).
        _render_st_group(
            bull_rows, f"🟢 Bullish trend ({len(bull_rows)})",
            "Uptrend intact — sorted by **MACD confirmation score** (highest first); "
            "ties use ascending reversal score.", True, mkt, "bull")
        _render_st_group(
            bear_rows, f"🔴 Bearish trend ({len(bear_rows)})",
            "Downtrend — sorted by **MACD reversal-confirmation score** (highest "
            "first): an up-cross below zero with a rising histogram confirms the "
            "reversal score. Ties use descending reversal score.",
            False, mkt, "bear", st_bear_colcfg)

    st.caption(
        "**How to read it:** a rising score across *Score 2w ago → 1w ago → now* means "
        "the lower timeframes are flipping one-by-one against the anchor trend and the "
        "anchor price is closing in on its Supertrend line — a reversal is building. "
        "Use it as an **early lead** on daily/weekly Supertrend flips, then confirm on "
        "the anchor timeframe itself. A **pink Reversal Score** means its anchor input "
        "was unavailable for the latest session and the score is using older data. "
        "Educational info, not investment advice."
    )


with tab1:
    st.subheader("Ranked by breakout readiness + imminence")
    st.caption(
        "🟢 green = score rising fast (demand building / tightening) · "
        "🔴 red = score falling fast · **Score** = 60% readiness + 40% imminence "
        "(is it firing now) · **Action** column suggests staged SIP / "
        "profit-booking · click a **Ticker** to open its TradingView chart."
    )
    ranked = (df.sort_values("Score", ascending=False).reset_index(drop=True)
              if "Score" in df.columns else df)
    render_table(ranked)
    st.download_button(
        "⬇️ Download CSV",
        ranked.drop(columns=["_delta"], errors="ignore").to_csv(index=False).encode(),
        file_name="breakout_scan.csv", mime="text/csv",
    )

    # -------- Today's SIP entry plan (position- & history-aware) --------
    st.divider()
    st.markdown("#### 📅 Today's SIP entry plan (position- & history-aware)")
    st.caption(
        "Clear per-candidate **buy-today** calls: the laddered entry prices for "
        "today, gated by the **breakout trigger** (imminence) and adjusted for what "
        "you **already hold** and what you **just bought**. Upload your broker "
        "**positions** and **transactions** CSVs (Schwab / Zerodha) — a name you "
        "already added this bar shows *✋ Just bought — skip*, an already-core "
        "position adds *on dips only*, and only names whose trigger is firing get a "
        "full *🟢 BUY today* ladder."
    )
    sc1, sc2 = st.columns(2)
    sip_pos_up = sc1.file_uploader(
        "Positions CSV", type=["csv"], key="sip_pos_upload",
        help="Your current holdings export — used to avoid over-adding to names you "
        "already own a lot of.")
    sip_ord_up = sc2.file_uploader(
        "Transactions CSV", type=["csv", "xlsx", "xls"], key="sip_ord_upload",
        help="Your order history — used to skip names you already bought this bar.")
    sip_cash = st.number_input(
        f"Cash to deploy per BUY name today ({CCY_SYM.get(selected_markets[0], '$') if selected_markets else '$'})",
        min_value=0.0, value=0.0, step=500.0, key="sip_entry_cash",
        help="Optional — sizes the ladder into approximate units per rung.")

    sip_positions, sip_pos_lookup, sip_port_total = [], {}, 0.0
    if sip_pos_up is not None:
        try:
            sip_positions, _ = parse_positions_text(sip_pos_up.getvalue().decode("utf-8", "ignore"))
        except Exception:
            sip_positions = []
        for p in sip_positions:
            val = (p.get("qty") or 0) * (p.get("ltp") or p.get("avg") or 0)
            sip_port_total += val
            sip_pos_lookup[(p["market"], p["symbol"])] = {"qty": p.get("qty"), "val": val}

    sip_orders_sum = {}
    if sip_ord_up is not None:
        try:
            _o, _f = parse_orders_bytes(sip_ord_up.getvalue(), sip_ord_up.name)
            sip_orders_sum = summarize_orders(_o) if _o else {}
        except Exception:
            sip_orders_sum = {}

    bar_days = _bar_window_days(selected_tf)
    now_ts = pd.Timestamp.today().normalize()
    sip_entry_rows = []
    for mkt, s in sorted(results, key=lambda ms: 0.6 * ms[1].breakout_score + 0.4 * ms[1].imminence, reverse=True):
        base_sym = s.ticker.replace(".NS", "").upper()
        price = (s.targets or {}).get("entry")
        pos = sip_pos_lookup.get((mkt, base_sym))
        held_qty = pos["qty"] if pos else None
        held_pct = (pos["val"] / sip_port_total) if (pos and sip_port_total) else None
        osum = sip_orders_sum.get(f"{mkt}:{base_sym}")
        recently_bought = False
        if osum and osum.get("last_side") == "buy" and osum.get("last_date") is not None:
            try:
                recently_bought = (now_ts - pd.Timestamp(osum["last_date"]).normalize()).days <= bar_days
            except Exception:
                recently_bought = False
        plan = todays_sip_entry(
            s, price, held_qty, held_pct, recently_bought,
            cash=sip_cash, sym=CCY_SYM.get(mkt, "$"))
        sip_entry_rows.append({
            "Ticker": tradingview_url(s.ticker),
            "Symbol": s.ticker,
            "Market": mkt,
            "Score": round(0.6 * s.breakout_score + 0.4 * s.imminence, 1),
            "Imminence": s.imminence,
            "Trigger": s.imminence_label,
            "Price": price,
            "Held qty": held_qty,
            "Held %": round(held_pct * 100, 1) if held_pct is not None else None,
            "SIP action": plan["action"],
            "Buy today @": plan["entries"],
            f"Chunk": plan["chunk"],
            "≈ Units": plan["units"],
        })

    sip_entry_df = pd.DataFrame(sip_entry_rows)
    if sip_entry_df.empty:
        st.info("No scanned candidates yet — run a scan from the sidebar to build "
                "today's SIP entry plan.")
    else:
        # Surface the actionable BUY names first.
        _buy = sip_entry_df[sip_entry_df["SIP action"].str.startswith("🟢")]
        _other = sip_entry_df[~sip_entry_df["SIP action"].str.startswith("🟢")]
        sip_entry_df = pd.concat([_buy, _other]).reset_index(drop=True)
        if not sip_cash:
            sip_entry_df = sip_entry_df.drop(columns=["Chunk", "≈ Units"])
        st.dataframe(
            sip_entry_df, use_container_width=True, hide_index=True,
            column_config={
                "Ticker": st.column_config.LinkColumn("Ticker", display_text=r"symbol=(.+)$"),
                "Score": st.column_config.ProgressColumn(
                    "Score", min_value=0, max_value=100, format="%d"),
                "Imminence": st.column_config.ProgressColumn(
                    "Imminence", min_value=0, max_value=100, format="%d"),
                "Held %": st.column_config.NumberColumn(
                    "Held %", help="This holding's share of your uploaded portfolio value",
                    format="%.1f%%"),
                "Buy today @": st.column_config.TextColumn(
                    "Buy today @", help="Laddered limit prices to place today (market + dip "
                    "rungs, or dip-only rungs when adding to a core position)"),
            },
        )
    if not sip_positions and sip_pos_up is not None:
        st.warning("Couldn't parse that positions CSV — expected a Schwab or Zerodha export.")
    st.caption(
        "**How to read it:** 🟢 = place the laddered limit orders shown under *Buy "
        "today @* · ⏳ = base is coiling, wait for the trigger · ✋ = you already added "
        "this bar · ⚠️ = extended, book don't add. Upload the **transactions** CSV to "
        "enable the *just-bought* guard and the **positions** CSV for the *core "
        "holding* / *Held %* awareness."
    )

    # -------- Score an uploaded watchlist (India stocks) --------
    st.divider()
    st.markdown("#### 📄 Score an uploaded watchlist (India)")
    st.caption(
        "Upload a TradingView watchlist export (`.xlsx`/`.csv`) with a **Symbol** or "
        "**TV Code** column. Each symbol is treated as an NSE stock (`.NS`), scored "
        "against the India benchmark using the sidebar timeframe."
    )
    wl = st.file_uploader(
        "Upload watchlist", type=["xlsx", "xls", "csv"], key="wl_upload")
    if wl is not None and st.button("▶️ Score watchlist"):
        pairs = parse_watchlist(wl)
        if not pairs:
            st.error(
                "Couldn't find any symbols. Expected a 'Symbol' or 'TV Code' column.")
        else:
            st.session_state["wl_results"] = run_list_scan(pairs, "India", selected_tf)
            st.session_state["wl_count"] = len(pairs)

    wl_results = st.session_state.get("wl_results")
    if wl_results:
        st.caption(
            f"Scored **{len(wl_results)}** of "
            f"{st.session_state.get('wl_count', len(wl_results))} watchlist symbols "
            "— ranked by breakout readiness.")
        wdf = build_score_df(wl_results, False).sort_values(
            "Score", ascending=False).reset_index(drop=True)
        render_table(wdf)
        st.download_button(
            "⬇️ Download watchlist scores CSV",
            wdf.drop(columns=["_delta"]).to_csv(index=False).encode(),
            file_name="watchlist_scores.csv", mime="text/csv", key="wl_dl",
        )

with tab2:
    st.subheader("Suggested allocation across top consolidating ETFs")
    st.caption(
        f"Distributes **{ccy}{invest_amount:,.0f}** across the top {top_n} breakout "
        f"candidates (breakout ≥ {min_breakout}, and not over-extended), weighted by "
        "each ETF's breakout score."
    )

    # Qualify: strong breakout readiness and not already extended (exit < 50).
    qualified = [
        (mkt, s) for mkt, s in results
        if s.breakout_score >= min_breakout and s.exit_score < 50
    ]
    qualified.sort(key=lambda x: x[1].breakout_score, reverse=True)
    picks = qualified[:top_n]

    if invest_amount <= 0:
        st.info("Enter an amount to invest in the sidebar to see a suggested split.")
    elif not picks:
        st.warning(
            "No ETFs currently qualify (none are both breakout-ready and not "
            "over-extended). Lower the 'Min breakout score' or wait for a better setup."
        )
    else:
        weight_total = sum(s.breakout_score for _, s in picks)
        alloc_rows = []
        for mkt, s in picks:
            weight = s.breakout_score / weight_total
            amount = invest_amount * weight
            price = s.tf["1d"].raw.get("price") if s.tf["1d"].ok else None
            valid_price = price is not None and pd.notna(price) and price > 0
            units = int(amount // price) if valid_price else None
            alloc_rows.append(
                {
                    "Market": mkt,
                    "Ticker": s.ticker,
                    "Sector": s.name,
                    "Breakout": s.breakout_score,
                    "Weight %": round(weight * 100, 1),
                    f"Allocation ({ccy})": round(amount, 2),
                    "Price": round(price, 2) if valid_price else None,
                    "Approx Units": units,
                    "Signal": s.signal,
                }
            )
        alloc_df = pd.DataFrame(alloc_rows)
        st.dataframe(
            alloc_df, use_container_width=True, hide_index=True,
            column_config={
                "Weight %": st.column_config.ProgressColumn(
                    "Weight %", min_value=0, max_value=100, format="%.1f%%"
                ),
                "Breakout": st.column_config.ProgressColumn(
                    "Breakout", min_value=0, max_value=100, format="%d"
                ),
            },
        )
        invested = sum(r[f"Allocation ({ccy})"] for r in alloc_rows)
        m1, m2 = st.columns(2)
        m1.metric("Total to invest", f"{ccy}{invest_amount:,.0f}")
        m2.metric("Across", f"{len(picks)} ETFs")
        st.caption(
            "Units are whole-share estimates using the latest daily close; residual "
            "cash from rounding is not reinvested. Weights are proportional to "
            "breakout score — higher-conviction setups get more capital."
        )
        st.download_button(
            "⬇️ Download allocation CSV", alloc_df.to_csv(index=False).encode(),
            file_name="allocation.csv", mime="text/csv",
        )

with tab3:
    st.subheader("Sectors getting over-extended (consider trimming / exiting)")
    exit_df = df[df["Exit"] >= 50].sort_values("Exit", ascending=False).reset_index(drop=True)
    if exit_df.empty:
        st.success("No sectors are over-extended right now. ✅")
    else:
        render_table(exit_df)

with tab_rate:
    st.subheader("⭐ Rate my list — score an uploaded file")
    st.caption(
        "Upload an Excel/CSV file (e.g. a TradingView screener dump or watchlist) "
        "with a **Symbol** or **TV Code** column. Every symbol is scored with the "
        "same screener algorithm (MACD@0, RSI, ADX, relative strength, volume, "
        "consolidation, patterns) across the sidebar timeframe and ranked by "
        "breakout readiness."
    )

    rate_market = st.radio(
        "Treat symbols as", ["India", "US"], horizontal=True, key="rate_market",
        help="India symbols are scored as NSE (.NS) against ^NSEI; US symbols "
             "against SPY.",
    )
    rate_file = st.file_uploader(
        "Upload file to rate", type=["xlsx", "xls", "csv"], key="rate_upload")

    if rate_file is not None and st.button("▶️ Rate these stocks", key="rate_btn"):
        pairs = parse_watchlist(rate_file)
        if rate_market == "US":
            # parse_watchlist forces a .NS suffix; strip it back for US symbols.
            for p in pairs:
                if p["yf"].endswith(".NS"):
                    p["yf"] = p["yf"][:-3]
        if not pairs:
            st.error(
                "Couldn't find any symbols. Expected a 'Symbol' or 'TV Code' column.")
        else:
            st.session_state["rate_results"] = run_list_scan(
                pairs, rate_market, selected_tf)
            st.session_state["rate_count"] = len(pairs)

    rate_results = st.session_state.get("rate_results")
    if rate_results:
        st.caption(
            f"Scored **{len(rate_results)}** of "
            f"{st.session_state.get('rate_count', len(rate_results))} symbols "
            "— ranked by breakout readiness. 🟢 rising fast · 🔴 falling fast · "
            "click a **Ticker** for its TradingView chart.")
        rdf = build_score_df(rate_results, False).sort_values(
            "Breakout", ascending=False).reset_index(drop=True)
        render_table(rdf)
        st.download_button(
            "⬇️ Download rated list CSV",
            rdf.drop(columns=["_delta"]).to_csv(index=False).encode(),
            file_name="rated_list.csv", mime="text/csv", key="rate_dl",
        )
    else:
        st.info("Upload a file and press **Rate these stocks** to see scores.")

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fii_dii():
    return flows.fii_dii()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_large_deals():
    return flows.large_deals()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_delivery():
    return flows.delivery_data()


with tab_flows:
    st.subheader("🏦 Institutional Flows — FII/DII, big-money deals & delivery (NSE)")
    st.caption(
        "See whether **big money is adding or pulling out** — sourced live from "
        "NSE. **FII/DII** shows market-wide net cash flow; **bulk & block deals** "
        "name the *fund house / HNI / broker* on each large trade with an "
        "approximate **₹ value**; **delivery %** flags genuine accumulation vs "
        "intraday churn. 🇮🇳 India only — NSE publishes these; the US equivalent "
        "(quarterly 13F / ETF creation-redemption) isn't a daily feed."
    )
    if st.button("🔄 Refresh institutional data (clears cache)", key="flows_refresh"):
        fetch_fii_dii.clear()
        fetch_large_deals.clear()
        fetch_delivery.clear()
        st.rerun()
    st.caption("Data is cached ~30 min. Figures are provisional and update after "
               "market close on trading days.")

    # -------------------- 1) FII / DII net cash flow --------------------
    st.markdown("### 1️⃣ FII/DII net cash flow (market-wide)")
    try:
        fd = fetch_fii_dii()
        date_str = fd["Date"].iloc[0] if not fd.empty else ""
        cols = st.columns(len(fd))
        for col, (_, r) in zip(cols, fd.iterrows()):
            net = r["Net ₹cr"] or 0
            col.metric(
                f"{r['Category']} net",
                f"₹{net:,.0f} cr",
                delta=("Buying" if net >= 0 else "Selling"),
                delta_color=("normal" if net >= 0 else "inverse"),
            )
        st.caption(f"Provisional cash-market figures for **{date_str}**. "
                   "Positive net = institutions are net buyers that day.")
        st.dataframe(
            fd, use_container_width=True, hide_index=True,
            column_config={
                "Buy ₹cr": st.column_config.NumberColumn("Buy ₹cr", format="%.0f"),
                "Sell ₹cr": st.column_config.NumberColumn("Sell ₹cr", format="%.0f"),
                "Net ₹cr": st.column_config.NumberColumn("Net ₹cr", format="%.0f"),
            },
        )
    except Exception as exc:
        st.warning(f"⚠️ Couldn't load FII/DII data right now: {exc}")

    # -------------------- 2) Bulk & block deals --------------------
    st.markdown("### 2️⃣ Bulk & block deals — who added / trimmed money")
    st.caption(
        "Each row is a **large trade reported to NSE** with the counterparty "
        "named. **Value ₹cr ≈ Qty × avg price.** Bulk = ≥0.5% of shares on the "
        "exchange; block = negotiated large trades. Use *Net by client* to see "
        "which fund house/HNI added the most money today."
    )
    try:
        ld = fetch_large_deals()
        st.caption(f"As on **{ld['as_on']}** · {len(ld['bulk'])} bulk · "
                   f"{len(ld['block'])} block deals.")
        which = st.radio("Deal type", ["Bulk deals", "Block deals"],
                         horizontal=True, key="deal_type")
        deals = ld["bulk"] if which == "Bulk deals" else ld["block"]

        if deals is None or deals.empty:
            st.info(f"No {which.lower()} reported for this session.")
        else:
            side = st.radio("Show", ["All", "Buys only", "Sells only"],
                            horizontal=True, key="deal_side")
            view = deals
            if side == "Buys only":
                view = deals[deals["Side"].str.upper() == "BUY"]
            elif side == "Sells only":
                view = deals[deals["Side"].str.upper() == "SELL"]

            a, b = st.columns(2)
            with a:
                st.markdown("**💰 Net by client (fund/HNI) — ₹cr**")
                nbc = flows.net_by_client(deals, 15)
                st.dataframe(
                    nbc, use_container_width=True, hide_index=True,
                    column_config={"Net ₹cr": st.column_config.NumberColumn(
                        "Net ₹cr", format="%.2f")},
                )
            with b:
                st.markdown("**🏷️ Net by stock — ₹cr**")
                nbs = flows.net_by_symbol(deals, 15)
                st.dataframe(
                    nbs, use_container_width=True, hide_index=True,
                    column_config={"Net ₹cr": st.column_config.NumberColumn(
                        "Net ₹cr", format="%.2f")},
                )

            st.markdown("**📋 All deals**")
            st.dataframe(
                view.sort_values("Value ₹cr", ascending=False),
                use_container_width=True, hide_index=True,
                column_config={
                    "Qty": st.column_config.NumberColumn("Qty", format="%d"),
                    "Avg price": st.column_config.NumberColumn(
                        "Avg price", format="%.2f"),
                    "Value ₹cr": st.column_config.NumberColumn(
                        "Value ₹cr", format="%.2f"),
                },
            )
            st.download_button(
                "⬇️ Download deals CSV",
                view.to_csv(index=False).encode(),
                file_name=f"{which.replace(' ', '_').lower()}.csv",
                mime="text/csv", key="deals_dl",
            )
    except Exception as exc:
        st.warning(f"⚠️ Couldn't load bulk/block deals right now: {exc}")

    # -------------------- 3) Delivery % --------------------
    st.markdown("### 3️⃣ Delivery % — accumulation conviction")
    st.caption(
        "**Delivery %** = shares actually taken into demat vs total traded. "
        "A high and rising delivery % on an up day means buyers are *holding*, "
        "not day-trading — a sign of real accumulation. Enter NSE symbols "
        "(comma-separated) to check."
    )
    try:
        dv_all, dv_date = fetch_delivery()
        default_syms = "RELIANCE, HDFCBANK, NIFTYBEES, TCS, INFY"
        syms_txt = st.text_input(
            "NSE symbols", value=default_syms, key="deliv_syms",
            help="Equity or ETF symbols, e.g. RELIANCE, NIFTYBEES.",
        )
        wanted = [t.strip().upper().replace(".NS", "")
                  for t in syms_txt.split(",") if t.strip()]
        sub = dv_all[dv_all["SYMBOL"].str.upper().isin(wanted)].copy()
        st.caption(f"Bhavcopy dated **{dv_date}** (latest available).")
        if sub.empty:
            st.info("None of those symbols found in the latest bhavcopy "
                    "(check spelling; ETFs like NIFTYBEES work).")
        else:
            sub = sub.rename(columns={
                "SYMBOL": "Symbol", "CLOSE_PRICE": "Close",
                "TTL_TRD_QNTY": "Traded qty", "DELIV_QTY": "Delivered qty",
                "DELIV_PER": "Delivery %"})
            st.dataframe(
                sub.sort_values("Delivery %", ascending=False),
                use_container_width=True, hide_index=True,
                column_config={
                    "Close": st.column_config.NumberColumn("Close", format="%.2f"),
                    "Traded qty": st.column_config.NumberColumn(
                        "Traded qty", format="%d"),
                    "Delivered qty": st.column_config.NumberColumn(
                        "Delivered qty", format="%d"),
                    "Delivery %": st.column_config.ProgressColumn(
                        "Delivery %", min_value=0, max_value=100, format="%.1f%%"),
                },
            )
        with st.expander("🏆 Top delivery % across NSE (liquid names)"):
            liquid = dv_all[dv_all["TTL_TRD_QNTY"] > 100000].copy()
            top = liquid.sort_values("DELIV_PER", ascending=False).head(25).rename(
                columns={"SYMBOL": "Symbol", "CLOSE_PRICE": "Close",
                         "DELIV_PER": "Delivery %"})
            st.dataframe(
                top[["Symbol", "Close", "Delivery %"]],
                use_container_width=True, hide_index=True,
                column_config={
                    "Close": st.column_config.NumberColumn("Close", format="%.2f"),
                    "Delivery %": st.column_config.ProgressColumn(
                        "Delivery %", min_value=0, max_value=100, format="%.1f%%"),
                },
            )
    except Exception as exc:
        st.warning(f"⚠️ Couldn't load delivery data right now: {exc}")

    st.caption(
        "**How to read it:** FII/DII net positive + bulk/block *buys* from fund "
        "houses + high delivery % on the same names = strong institutional "
        "accumulation. Persistent net selling + low delivery = money leaving "
        "(pair with the Distribution score on the Sector Lifecycle tab). "
        "Educational info, not investment advice."
    )

with tab_trigger:
    st.subheader("⚡ Breakout Trigger — readiness vs imminence")
    st.caption(
        "The **Breakout Candidates** tab ranks by **readiness** — how *well-formed* "
        "the coiled base is (MACD@0, tight squeeze, positive RS, above the 200-DMA). "
        "But a textbook base can sit coiled for **weeks**. This tab adds a separate "
        "**Imminence / trigger score** that measures whether the spring is actually "
        "*releasing right now*: price pushing the **breakout line**, **volume "
        "expanding**, **ADX ticking up**, the **squeeze firing** (bandwidth expanding) "
        "and the **MACD histogram** growing off zero. A name is only **actionable now** "
        "when it is **ready AND firing** — a high readiness score with low imminence "
        "means *'good base, no trigger — watchlist'*, not *'buy today'*."
    )
    st.info(
        f"⏱️ Scores use the active timeframe **{tf_choice}** (set in the sidebar). "
        "**Readiness** = setup quality (the old breakout score). **Imminence** = is it "
        "firing now. Rows are sorted by **Imminence** (most imminent first)."
    )

    if not scan_ready:
        st.info("Run a scan from the sidebar to populate the trigger view.")
    else:
        def _verdict(readiness, imm):
            if readiness < 45:
                return "⚪ No setup"
            if readiness >= 55 and imm >= 55:
                return "🟢 BUY — ready + firing"
            if readiness >= 55 and imm >= 35:
                return "🟡 Almost — trigger building"
            if readiness >= 55:
                return "⏳ Watchlist — ready, no trigger"
            if imm >= 55:
                return "🔶 Moving — base still thin"
            return "😴 Coiling — wait"

        def _imm_color(imm):
            if imm >= 75:
                return "#1e7d46"
            if imm >= 55:
                return "#3f7d46"
            if imm >= 35:
                return "#b3952f"
            return "#5a5f64"

        for mkt in selected_markets:
            pool = [s for m, s in results if m == mkt]
            if not pool:
                st.info(f"No {mkt} sectors scanned yet.")
                continue

            rows, firing = [], []
            for s in pool:
                parts = s.imminence_parts or {}
                verdict = _verdict(s.breakout_score, s.imminence)
                rows.append({
                    "_imm": s.imminence,
                    "_color": _imm_color(s.imminence),
                    "Ticker": tradingview_url(s.ticker),
                    "Symbol": s.ticker,
                    "Sector": s.name,
                    "Readiness": s.breakout_score,
                    "Imminence": s.imminence,
                    "Imm 1w ago": s.imminence_1w_ago,
                    "Trigger": s.imminence_label,
                    "% to line": s.dist_to_breakout_pct,
                    "Box pos": s.range_position,
                    "Range": parts.get("range_position"),
                    "Volume": parts.get("volume_thrust"),
                    "ADX↑": parts.get("adx_rising"),
                    "Squeeze": parts.get("squeeze_firing"),
                    "AVWAP": parts.get("avwap"),
                    "Verdict": verdict,
                })
                if s.breakout_score >= 55 and s.imminence >= 55:
                    firing.append(s)

            trig_df = (pd.DataFrame(rows)
                       .sort_values(["_imm", "Readiness"], ascending=[False, False])
                       .reset_index(drop=True))

            st.markdown(f"### {mkt} market")

            if firing:
                firing.sort(key=lambda x: x.imminence, reverse=True)
                picks = " · ".join(
                    f"**{s.ticker}** ({s.name}, readiness {s.breakout_score:.0f}, "
                    f"imminence {s.imminence:.0f})"
                    for s in firing[:8]
                )
                st.success(f"🟢 **Ready AND firing — actionable now:** {picks}")
            else:
                # Surface the ITB-type case: well-formed bases with no trigger.
                waiting = sorted(
                    [s for s in pool if s.breakout_score >= 58 and s.imminence < 35],
                    key=lambda x: x.breakout_score, reverse=True)
                if waiting:
                    wp = " · ".join(
                        f"**{s.ticker}** (readiness {s.breakout_score:.0f}, "
                        f"{s.dist_to_breakout_pct:+.1f}% to line)"
                        for s in waiting[:8] if s.dist_to_breakout_pct is not None)
                    st.warning(
                        "⏳ **Ready but no trigger yet — high-quality bases that are "
                        f"*coiling*, not firing (watchlist):** {wp}"
                    )
                else:
                    st.caption("No breakout firing right now — wait for a trigger.")

            def _trig_color(row):
                c = row["_color"]
                style = (f"background-color: {c}; color: #ffffff; font-weight: 600"
                         if c else "")
                return [style] * len(row)

            styler = trig_df.style.apply(_trig_color, axis=1)
            st.dataframe(
                styler, use_container_width=True, hide_index=True,
                column_config={
                    "_imm": None, "_color": None,
                    "Ticker": st.column_config.LinkColumn(
                        "Ticker", display_text=r"symbol=(.+)$"),
                    "Readiness": st.column_config.ProgressColumn(
                        "Readiness", help="Setup quality — how well-formed the base is "
                        "(the original breakout score)", min_value=0, max_value=100,
                        format="%d"),
                    "Imminence": st.column_config.ProgressColumn(
                        "Imminence", help="Is the breakout firing NOW — price at line, "
                        "volume expanding, ADX rising, squeeze firing, MACD growing",
                        min_value=0, max_value=100, format="%d"),
                    "Imm 1w ago": st.column_config.NumberColumn(
                        "Imm 1w ago", help="Imminence/trigger score as of ~1 week ago "
                        "— compare with today's Imminence to see if the trigger is "
                        "building (rising) or fading (falling)", format="%d"),
                    "% to line": st.column_config.NumberColumn(
                        "% to line", help="Distance from price to the breakout line "
                        "(20-bar high). + = still below it, − = already above",
                        format="%.1f%%"),
                    "Box pos": st.column_config.NumberColumn(
                        "Box pos", help="Where price sits in its range (0 = bottom, "
                        "1 = top of the box)", format="%.2f"),
                    "Range": st.column_config.NumberColumn(
                        "Range", help="Range-position sub-score (near line = high)",
                        format="%d"),
                    "Volume": st.column_config.NumberColumn(
                        "Volume", help="Volume-thrust sub-score (expanding = high)",
                        format="%d"),
                    "ADX↑": st.column_config.NumberColumn(
                        "ADX↑", help="ADX-rising sub-score (trend waking = high)",
                        format="%d"),
                    "Squeeze": st.column_config.NumberColumn(
                        "Squeeze", help="Squeeze-firing sub-score (bandwidth expanding "
                        "= high; still contracting = 0)", format="%d"),
                    "AVWAP": st.column_config.NumberColumn(
                        "AVWAP", help="Anchored-VWAP sub-score — price above the base's "
                        "anchored VWAP (buyers since the base low in control) = high; "
                        "below it = 0", format="%d"),
                },
            )
            st.download_button(
                "⬇️ Download trigger CSV",
                trig_df.drop(columns=["_imm", "_color"]).to_csv(index=False).encode(),
                file_name=f"breakout_trigger_{mkt}.csv", mime="text/csv",
                key=f"trig_dl_{mkt}",
            )
        st.caption(
            "**Why this tab exists:** the top *readiness* name can stay #1 for weeks "
            "while it quietly coils (e.g. price sitting mid-range, ADX falling, squeeze "
            "still tightening). **Imminence** separates *'well-formed base'* from "
            "*'breaking out now'* so the actionable pick is the one actually firing — "
                "not merely the one with the prettiest base. **Imm 1w ago** shows the "
                "trigger score a week back — compare it with today's Imminence to see if "
                "the trigger is **building** (rising) or **fading** (falling). Educational "
                "info, not investment advice."
        )

with tab_life:
    st.subheader("🔄 Sector Lifecycle — basing → breakout → stretched → distribution")
    st.caption(
        "Every scanned sector/ETF placed on the **market lifecycle**: 🟡 Stage 1 "
        "*basing/consolidating* → 🟢 Stage 2 *breakout/markup* → 🟠 Stage 3 "
        "*stretched* → 🔴 Stage 4 *distribution (money leaving)* → ⚫ Stage 5 "
        "*decline*. Distribution is detected from **OBV/price divergence, Chaikin "
        "Money Flow, down-day volume, relative-strength roll-over and high-volume "
        "down days** — the footprint of investors pulling money out even while "
        "price still holds. Rows are colour-coded and sorted Stage 1→5."
    )
    st.info(
        f"⏱️ Scores use the active timeframe **{tf_choice}** (set in the sidebar). "
        "Pair **Blend (1D + 1W)** for steadier stage reads."
    )

    if not scan_ready:
        st.info("Run a scan from the sidebar to populate the lifecycle view.")
    else:
        def _primary_raw(s):
            """Raw indicators from the primary timeframe of the active blend."""
            key = next((k for k in PRIMARY_ORDER
                        if k in selected_tf and s.tf.get(k) and s.tf[k].ok),
                       next((k for k in PRIMARY_ORDER
                             if s.tf.get(k) and s.tf[k].ok), None))
            return s.tf[key].raw if key else {}

        def _fmt_vol(v):
            if not v:
                return "—"
            v = float(v)
            for unit, div in (("M", 1e6), ("K", 1e3)):
                if v >= div:
                    return f"{v/div:.1f}{unit}"
            return f"{v:.0f}"

        VOL_SIGNIF = 1.3   # recent volume ≥1.3× its baseline = "significant"

        for mkt in selected_markets:
            pool = [s for m, s in results if m == mkt]
            if not pool:
                st.info(f"No {mkt} sectors scanned yet.")
                continue

            rows, actionable, dist_warn = [], [], []
            for s in pool:
                raw = _primary_raw(s)
                dist_200 = raw.get("dist_200dma_pct")
                dma_falling = dist_200 is not None and dist_200 < 0
                stg = lifecycle_stage(
                    s.breakout_score, s.exit_score, s.distribution_score, dma_falling)
                vol_ratio = raw.get("vol_ratio")
                signif = bool(vol_ratio and vol_ratio >= VOL_SIGNIF)
                rows.append({
                    "_order": stg["order"],
                    "_break": s.breakout_score,
                    "_color": stg["color"],
                    "Stage": stg["stage"],
                    "Ticker": tradingview_url(s.ticker),
                    "Symbol": s.ticker,
                    "Sector": s.name,
                    "Breakout": s.breakout_score,
                    "Exit": s.exit_score,
                    "Distribution": s.distribution_score,
                    "RS %": raw.get("rel_strength_pct"),
                    "CMF": raw.get("cmf"),
                    "Vol ×": round(vol_ratio, 2) if vol_ratio else None,
                    "Avg vol": _fmt_vol(raw.get("avg_vol")),
                    "Big vol?": "✅" if signif else "",
                    "What to do": stg["action"],
                })
                if stg["order"] in (1, 2) and signif:
                    actionable.append((s, stg, vol_ratio))
                if stg["order"] == 4 and signif:
                    dist_warn.append((s, vol_ratio))

            life_df = (pd.DataFrame(rows)
                       .sort_values(["_order", "_break"], ascending=[True, False])
                       .reset_index(drop=True))

            def _stage_color(row):
                c = row["_color"]
                style = (f"background-color: {c}; color: #ffffff; font-weight: 600"
                         if c else "")
                return [style] * len(row)

            st.markdown(f"### {mkt} market")

            # -------- Suggested ETFs with significant volume --------
            if actionable:
                actionable.sort(key=lambda x: x[0].breakout_score, reverse=True)
                picks = " · ".join(
                    f"**{s.ticker}** ({s.name}, {stg['stage'].split(' · ')[1]}, "
                    f"{vr:.1f}× vol)"
                    for s, stg, vr in actionable[:8]
                )
                st.success(
                    "✅ **Actionable now — basing/breakout sectors backed by "
                    f"significant volume:** {picks}"
                )
            else:
                st.caption(
                    "No basing/breakout sectors with significant volume right now — "
                    "wait for a volume-backed setup."
                )
            if dist_warn:
                dist_warn.sort(key=lambda x: x[0].distribution_score, reverse=True)
                dpicks = " · ".join(
                    f"**{s.ticker}** ({s.name}, {vr:.1f}× vol)" for s, vr in dist_warn[:8])
                st.error(
                    "🔴 **Distribution on heavy volume — investors exiting, "
                    f"reduce/avoid:** {dpicks}"
                )

            styler = life_df.style.apply(_stage_color, axis=1)
            st.dataframe(
                styler, use_container_width=True, hide_index=True,
                column_config={
                    "_order": None, "_break": None, "_color": None,
                    "Ticker": st.column_config.LinkColumn(
                        "Ticker", display_text=r"symbol=(.+)$"),
                    "Breakout": st.column_config.ProgressColumn(
                        "Breakout", min_value=0, max_value=100, format="%d"),
                    "Exit": st.column_config.ProgressColumn(
                        "Exit", min_value=0, max_value=100, format="%d"),
                    "Distribution": st.column_config.ProgressColumn(
                        "Distribution", help="Money-leaving pressure (OBV/CMF/"
                        "down-volume/RS)", min_value=0, max_value=100, format="%d"),
                    "RS %": st.column_config.NumberColumn(
                        "RS %", help="Relative strength vs benchmark", format="%.1f%%"),
                    "CMF": st.column_config.NumberColumn(
                        "CMF", help="Chaikin Money Flow (+ in / − out)", format="%.2f"),
                    "Vol ×": st.column_config.NumberColumn(
                        "Vol ×", help="Recent vs baseline volume", format="%.2f×"),
                    "Big vol?": st.column_config.TextColumn(
                        "Big vol?", help=f"Recent volume ≥ {VOL_SIGNIF}× baseline"),
                },
            )
            st.download_button(
                "⬇️ Download lifecycle CSV",
                life_df.drop(columns=["_order", "_break", "_color"]).to_csv(
                    index=False).encode(),
                file_name=f"sector_lifecycle_{mkt}.csv", mime="text/csv",
                key=f"life_dl_{mkt}",
            )
        st.caption(
            "**Distribution score** rises when smart money is leaving: OBV falling "
            "while price holds, negative/declining Chaikin Money Flow, down-day "
            "volume dominance, relative strength rolling over, and clusters of "
            "high-volume down days. **Big vol? ✅** marks ETFs whose recent volume "
            f"is ≥ {VOL_SIGNIF}× their baseline — the liquid, tradeable names. "
            "Educational info, not investment advice."
        )

with tab4:
    st.subheader("Per-sector breakdown")
    labels = {f"{s.ticker} — {s.name} [{mkt}]": (mkt, s) for mkt, s in results}
    pick = st.selectbox("Select a sector", list(labels.keys()))
    mkt, s = labels[pick]

    st.markdown(f"🔗 [Open {s.ticker} on TradingView]({tradingview_url(s.ticker)})")
    if show_aum:
        fi = cached_fund_info(s.ticker)
        aum_str = format_aum(fi.get("aum"), fi.get("currency"))
        if aum_str:
            st.markdown(f"**Fund size (AUM):** {aum_str}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Breakout Score", f"{s.breakout_score:.0f}/100",
              delta=f"{s.breakout_delta:+.1f} ({s.breakout_trend})")
    c2.metric("Exit Score", f"{s.exit_score:.0f}/100", delta=f"{s.exit_delta:+.1f}")
    if s.targets:
        c3.metric("T2 target", f"{s.targets['target']:.2f}",
                  delta=f"{s.targets['upside_pct']:+.1f}% upside")
    st.markdown(f"**Signal:** {s.signal}")
    st.markdown(f"### 👉 Action: {s.action}")

    if s.patterns and s.patterns.get("all"):
        st.markdown("#### 📐 Chart patterns detected")
        for p in s.patterns["all"]:
            st.write(f"**{p['name']}** — confidence {p['confidence']:.0f}/100 · {p['note']}")
        st.caption("Heuristic pattern flags — confirm visually on the TradingView chart.")

    if s.consolidation:
        cons = s.consolidation
        st.info(
            f"📦 **Consolidating since {cons['start']}** — "
            f"{cons['bars']} {cons['unit']} (~{cons['days']} calendar days) on the "
            f"**{cons['interval']}** interval. Range {cons['range_low']}–{cons['range_high']} "
            f"({cons['range_pct']}% wide)."
        )
        if s.maturity and s.maturity != "—":
            mat_msg = (
                f"⏳ **Base maturity: {s.maturity}** — {s.maturity_note} "
                f"(breakout score ×{s.readiness_factor:.2f}; raw setup quality {s.setup_quality:.0f})."
            )
            if s.readiness_factor < 0.85:
                st.warning(mat_msg)
            else:
                st.caption(mat_msg)

        st.markdown("#### 🎯 Realistic short-swing trade plan")
        t = s.targets
        tcols = st.columns(6)
        tcols[0].metric("Entry", f"{t['entry']:.2f}")
        tcols[1].metric("Breakout level", f"{t['breakout_level']:.2f}")
        tcols[2].metric(
            f"T1 · scale ~{t.get('scale_out_pct', SCALE_OUT_T1_PCT)}%", f"{t['target1']:.2f}",
            delta=f"{t['target1_pct']:+.1f}%")
        tcols[3].metric("T2 · runner", f"{t['target']:.2f}", delta=f"{t['upside_pct']:+.1f}%")
        tcols[4].metric("Stop", f"{t['stop']:.2f}", delta=f"{t['downside_pct']:+.1f}%")
        tcols[5].metric("Risk : Reward", f"1 : {t['risk_reward']}" if t['risk_reward'] else "—")
        st.caption(
            f"**T1** = first resistance — book ~{t.get('scale_out_pct', SCALE_OUT_T1_PCT)}% "
            "there. **T2** = the nearer upper-Bollinger or half-ATR runner, capped by "
            "the full measured move. **Stop** = below the range low (or 1.5×ATR). "
            "Educational estimate, not advice."
        )

    for key in ("1wk", "1d", "4h", "2h", "1h"):
        if key not in s.tf:
            continue
        tfr = s.tf[key]
        st.markdown(f"#### {key} timeframe")
        if not tfr.ok:
            st.warning(f"Not enough {key} data to score.")
            continue
        cc = st.columns(2)
        with cc[0]:
            st.markdown("**Breakout sub-scores**")
            st.dataframe(
                pd.DataFrame(tfr.breakout_parts.items(), columns=["Component", "Score"]),
                hide_index=True, use_container_width=True,
            )
        with cc[1]:
            st.markdown("**Exit sub-scores**")
            st.dataframe(
                pd.DataFrame(tfr.exit_parts.items(), columns=["Component", "Score"]),
                hide_index=True, use_container_width=True,
            )
        st.markdown("**Raw indicators**")
        st.dataframe(
            pd.DataFrame(tfr.raw.items(), columns=["Indicator", "Value"]),
            hide_index=True, use_container_width=True,
        )


with tab5:
    st.subheader("52-week-high breakout → retest")
    st.caption(
        "Scans the **large-cap stock universes** (`config/stocks_us.json` & "
        "`config/stocks_india.json`) for names that broke out to a fresh **52-week "
        "high** and are now **retesting** the breakout level (old resistance turning "
        "into support) — the classic continuation entry. Click a **Ticker** for the chart."
    )

    if stocks.STOCK_LOAD_ERRORS:
        for mkt_err, msg in stocks.STOCK_LOAD_ERRORS.items():
            st.error(f"⚠️ {mkt_err} stock config not loaded (using defaults): {msg}")

    ctrl = st.columns([1.2, 1.2, 1, 1])
    with ctrl[0]:
        rt_markets = st.multiselect(
            "Markets", ["US", "India"], default=["US", "India"], key="rt_markets"
        )
    with ctrl[1]:
        rt_min_conf = st.slider("Min confidence", 40, 90, 55, 5, key="rt_conf")
    with ctrl[2]:
        n_us = len(stocks.STOCK_MARKETS.get("US", {}))
        n_in = len(stocks.STOCK_MARKETS.get("India", {}))
        st.metric("Universe", f"{n_us + n_in} stocks")
    with ctrl[3]:
        if st.button("🔄 Reload stock lists"):
            stocks.reload()
            st.rerun()

    total_sel = sum(len(stocks.STOCK_MARKETS.get(m, {})) for m in rt_markets)
    st.caption(
        f"⏳ Scans **{total_sel}** stocks live from yfinance — the first run may take "
        "a minute; results are cached for 15 min."
    )

    if st.button("▶️ Run 52W-High Retest scan", type="primary"):
        if not rt_markets:
            st.warning("Select at least one market.")
        else:
            with st.spinner("Scanning for breakout retests…"):
                st.session_state["retest_hits"] = run_retest_scan(rt_markets, rt_min_conf)

    hits = st.session_state.get("retest_hits")
    if hits is None:
        st.info("👆 Click **Run 52W-High Retest scan** to search the stock universe.")
    elif not hits:
        st.warning("No breakout-retest setups found right now. Try lowering the min confidence.")
    else:
        rt_df = pd.DataFrame(hits)
        st.success(f"Found **{len(rt_df)}** breakout-retest setup(s).")
        st.dataframe(
            rt_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ticker": st.column_config.LinkColumn(
                    "Ticker", help="Opens the TradingView chart",
                    display_text=r"symbol=(.+)$",
                ),
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=100, format="%d"
                ),
            },
        )
        st.download_button(
            "⬇️ Download CSV",
            rt_df.to_csv(index=False).encode(),
            file_name="breakout_retest.csv", mime="text/csv",
        )
        st.caption(
            "Heuristic setup: price cleared a prior base top (breakout) to a new 52w "
            "high, then pulled back to within a few % of that level. **Confirm visually** "
            "— a valid retest should *hold* the level on light volume, not slice through it."
        )


with tab6:
    st.subheader("NSE IPOs forming a post-launch CUP (dip → recovery to launch)")
    st.caption(
        "IPO list is fetched live from the **official NSE India** past-issues API. This "
        "scan looks for the **first cup / cup-with-handle in the timeline since listing**: "
        "the price fell meaningfully below its launch (issue) price — a **20-40% dip** — "
        "and has now climbed **back to (±band of) the launch value**. That U-shape signals "
        "the market re-rating a fundamentally-growing company back to its debut price, a "
        "classic base from which the next leg can begin. Click a **Ticker** for the chart."
    )

    ic = st.columns([1.15, 1.35, 1, 1])
    with ic[0]:
        ipo_days = st.slider("Listed within (days)", 90, 500, 365, 15, key="ipo_days")
    with ic[1]:
        ipo_dip = st.slider(
            "Cup depth — dip below launch (%)", 10, 70, (20, 40), 5, key="ipo_dip",
            help="How far the price fell below its launch price at the bottom of the cup.",
        )
    with ic[2]:
        ipo_band = st.slider("Back-to-launch ± (%)", 1, 20, 5, 1, key="ipo_band")
    with ic[3]:
        ipo_board = st.selectbox("Board", ["All", "Mainboard", "SME"], key="ipo_board")

    run_ipo = st.button("▶️ Fetch & scan IPO cups", type="primary")

    if run_ipo:
        try:
            with st.spinner("Fetching recent IPOs from NSE…"):
                ipo_list = cached_recent_ipos(ipo_days)
        except Exception as exc:
            st.error(
                "Couldn't fetch the IPO list from NSE right now "
                f"({type(exc).__name__}). NSE may be rate-limiting — try again shortly."
            )
            ipo_list = None

        if ipo_list is not None:
            if ipo_board != "All":
                ipo_list = [r for r in ipo_list if r.get("board") == ipo_board]
            dip_min, dip_max = float(ipo_dip[0]), float(ipo_dip[1])
            rows = []
            prog = st.progress(0.0, text="Analysing IPO cups…")
            total = max(1, len(ipo_list))
            for i, r in enumerate(ipo_list, start=1):
                prog.progress(i / total, text=f"Analysing {r['symbol']} ({i}/{total})")
                ticker = f"{r['symbol']}.NS"
                closes = ipo_closes_since(ticker, r["listing_date"])
                if closes is None or r["issue_price"] <= 0:
                    continue
                cup = ipos.analyze_cup(
                    closes, r["issue_price"],
                    dip_min=dip_min, dip_max=dip_max, recover_band=float(ipo_band),
                )
                if cup is None:
                    continue
                drop = -cup["depth_pct"]  # positive dip magnitude
                # Cup qualifies: it dipped into the chosen depth band AND has climbed
                # back to within ±band of the launch price (the rim).
                if not (dip_min <= drop <= dip_max):
                    continue
                if abs(cup["now_vs_launch"]) > ipo_band:
                    continue
                rows.append(
                    {
                        "Ticker": tradingview_url(ticker),
                        "Symbol": r["symbol"],
                        "Company": r["company"],
                        "Shape": cup["shape"],
                        "Board": r.get("board", ""),
                        "Listed": str(r["listing_date"]),
                        "Days": r["days_since"],
                        "Issue ₹": r["issue_price"],
                        "Low ₹": cup["trough_price"],
                        "Dip %": cup["depth_pct"],
                        "Now ₹": cup["current"],
                        "% vs launch": cup["now_vs_launch"],
                        "Rebound %": cup["rebound_pct"],
                        "Confidence": cup["confidence"],
                    }
                )
            prog.empty()
            st.session_state["ipo_rows"] = rows
            st.session_state["ipo_scanned_total"] = len(ipo_list)
            st.session_state["ipo_dip_used"] = (dip_min, dip_max)
            st.session_state["ipo_band_used"] = ipo_band

    ipo_rows = st.session_state.get("ipo_rows")
    if ipo_rows is None:
        st.info("👆 Click **Fetch & scan IPO cups** to pull the latest NSE IPO list.")
    elif not ipo_rows:
        dmn, dmx = st.session_state.get("ipo_dip_used", (20, 40))
        st.warning(
            f"Scanned {st.session_state.get('ipo_scanned_total', 0)} IPOs — none have "
            f"formed a {int(dmn)}-{int(dmx)}% cup that's back within "
            f"±{st.session_state.get('ipo_band_used', ipo_band)}% of launch. "
            "Widen the depth range, the band, or the listing window."
        )
    else:
        ipo_df = (
            pd.DataFrame(ipo_rows)
            .sort_values("Confidence", ascending=False)
            .reset_index(drop=True)
        )
        dmn, dmx = st.session_state.get("ipo_dip_used", (20, 40))
        st.success(
            f"**{len(ipo_df)}** of {st.session_state.get('ipo_scanned_total', 0)} recent "
            f"NSE IPOs dipped {int(dmn)}-{int(dmx)}% and have recovered back to their "
            "launch price — a post-IPO cup."
        )
        st.dataframe(
            ipo_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ticker": st.column_config.LinkColumn(
                    "Ticker", help="Opens the TradingView chart",
                    display_text=r"symbol=(.+)$",
                ),
                "Dip %": st.column_config.NumberColumn("Dip %", format="%.1f%%"),
                "% vs launch": st.column_config.NumberColumn("% vs launch", format="%.1f%%"),
                "Rebound %": st.column_config.NumberColumn("Rebound %", format="%.1f%%"),
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=100, format="%d"
                ),
            },
        )
        st.download_button(
            "⬇️ Download CSV",
            ipo_df.to_csv(index=False).encode(),
            file_name="nse_ipo_cups.csv", mime="text/csv",
        )
        st.caption(
            "**Cup** = fell into the chosen dip range then recovered to the launch rim; "
            "**Cup w/ Handle** = a small pullback is now forming just under the rim. "
            "Launch price = NSE **issue price**; **Low ₹** is the trough since listing. "
            "Some very recent IPOs lack yfinance history and are skipped. "
            "Educational info, not investment advice."
        )

# ---------------------- Near-Zero MACD Coil (tab7) ---------------------
# Model basket: ETFs whose MACD *and* signal line have reset back to the zero
# line and are hovering there, while RSI cools into the 40-55 zone and the
# Bollinger bands squeeze — the classic "coil before the bull leg" fingerprint.
COIL_MODELS = ["VB", "XLRE", "XLI", "VGT", "XLU", "VUG"]


def _coil_gauss(x, center, width):
    return math.exp(-((x - center) ** 2) / (2 * width ** 2))


def _coil_primary(s):
    """Raw indicators + breakout parts from the first usable primary timeframe."""
    for k in ("1d", "1wk", "4h"):
        r = s.tf.get(k)
        if r is not None and r.ok:
            return r.raw, r.breakout_parts, k
    return {}, {}, None


def _rsi_band(rsi, lo=40.0, hi=55.0, taper=8.0):
    """100 inside the 40-55 band, tapering to 0 within ``taper`` points either side."""
    if lo <= rsi <= hi:
        return 100.0
    if rsi < lo:
        return max(0.0, 100.0 * (1 - (lo - rsi) / taper))
    return max(0.0, 100.0 * (1 - (rsi - hi) / taper))


def coil_match(s):
    """0-100 score built on exactly three criteria:
      1. MACD *and* its signal line hugging the zero line (momentum reset).
      2. RSI in the 40-55 band (cooling off a low, room to run).
      3. Bollinger squeeze (tight range).
    """
    raw, _parts, _tf = _coil_primary(s)
    if not raw:
        return None
    macd_pct = raw.get("macd_pct", 9.0)
    signal_pct = raw.get("signal_pct", 9.0)
    rsi = raw.get("rsi", 0.0)
    bw_rank = raw.get("bandwidth_pct_rank", 100.0)

    # 1) MACD + signal both hugging zero (average of the two zero-line fits).
    macd_zero_c = (_coil_gauss(macd_pct, 0.0, 0.7)
                   + _coil_gauss(signal_pct, 0.0, 0.8)) / 2 * 100
    # 2) RSI parked in the 40-55 band.
    rsi_c = _rsi_band(rsi)
    # 3) Bollinger squeeze — tighter band vs history = higher.
    squeeze_c = max(0.0, 100.0 - bw_rank)

    score = 0.40 * macd_zero_c + 0.30 * rsi_c + 0.30 * squeeze_c
    return round(score, 1)


def coil_stage(s):
    """Where price sits vs the breakout trigger: coiling / breaking out / gone."""
    t = s.targets or {}
    price = t.get("entry")
    lvl = t.get("breakout_level")
    if not price or not lvl:
        return "—", None
    gap = (lvl / price - 1) * 100          # +ve => price still below the trigger
    if gap > 2:
        return "🔩 Coiling", gap
    if gap >= -2:
        return "🚀 Breakout starting", gap
    return "📈 Broke out", gap


with tab7:
    st.subheader("Near-zero MACD coil — models: VB · XLRE · XLI · VGT · XLU · VUG")
    st.caption(
        "Screens the scanned ETFs on **three criteria** (same setup as the model "
        "basket): **① MACD and its signal line hugging the zero line** (momentum "
        "reset, breakout loading), **② RSI in the 40-55 band** (cooling off a low, "
        "room to run) and **③ a Bollinger squeeze** (tight range). The **Entry** is "
        "the breakout trigger (top of the range); **Entry %** is how far price must "
        "still travel to it. **T1/T2** are the measured-move and extension exit targets."
    )

    min_match = st.slider("Minimum coil match %", 0, 100, 55, 5, key="coil_min")

    coil_rows = []
    for mkt, s in results:
        m = coil_match(s)
        if m is None:
            continue
        raw, _parts, _tf = _coil_primary(s)
        stage, gap = coil_stage(s)
        t = s.targets or {}
        price = t.get("entry")
        entry = t.get("breakout_level")
        target1 = t.get("target")
        stop = t.get("stop")

        # T2 = 1.618 extension of the measured move beyond the trigger.
        target2 = None
        if entry is not None and target1 is not None:
            target2 = round(entry + 1.618 * (target1 - entry), 2)

        def _pct(to, frm):
            return round((to / frm - 1) * 100, 1) if (to and frm) else None

        coil_rows.append(
            {
                "Market": mkt,
                "Ticker": tradingview_url(s.ticker),
                "Symbol": s.ticker,
                "Sector": s.name,
                "Model?": "★" if s.ticker in COIL_MODELS else "",
                "Match": m,
                "MACD%": raw.get("macd_pct"),
                "Signal%": raw.get("signal_pct"),
                "Near-0 bars": raw.get("near_zero_bars"),
                "RSI": raw.get("rsi"),
                "BB squeeze": (
                    round(100 - raw.get("bandwidth_pct_rank"), 0)
                    if raw.get("bandwidth_pct_rank") is not None else None
                ),
                "Stage": stage,
                "Price": price,
                "Entry (trigger)": entry,
                "Entry %": (round(gap, 1) if gap is not None else None),
                "T1": target1,
                "T1 %": _pct(target1, price),
                "T2": target2,
                "T2 %": _pct(target2, price),
                "Stop": stop,
                "Stop %": _pct(stop, price),
                "R:R": t.get("risk_reward"),
                "Signal": s.signal,
            }
        )

    if not coil_rows:
        st.info("No scanned ETFs yet — run a scan from the sidebar first.")
    else:
        coil_df = pd.DataFrame(coil_rows)
        shown = coil_df[coil_df["Match"] >= min_match].sort_values(
            "Match", ascending=False
        ).reset_index(drop=True)

        # Model-basket fingerprint reference.
        models_in = coil_df[coil_df["Model?"] == "★"]
        if not models_in.empty:
            avg = models_in["Match"].mean()
            st.caption(
                f"📌 Model basket in this scan: "
                + " · ".join(
                    f"{r.Symbol} {r.Match:.0f}" for r in models_in.itertuples()
                )
                + f"  (avg match {avg:.0f})"
            )
        else:
            st.caption(
                "📌 Model ETFs (VB/XLRE/XLI/VGT/XLU/VUG) aren't in the current scan — "
                "enable the US market and include them to see their reference scores."
            )

        if shown.empty:
            st.warning(
                f"No ETFs currently match the coil model at ≥ {min_match}%. "
                "Lower the threshold or wait for setups to tighten."
            )
        else:
            st.dataframe(
                shown,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Ticker": st.column_config.LinkColumn(
                        "Ticker", help="Opens the TradingView chart",
                        display_text=r"symbol=(.+)$",
                    ),
                    "Match": st.column_config.ProgressColumn(
                        "Match", help="How closely it matches the coil model",
                        min_value=0, max_value=100, format="%d",
                    ),
                    "MACD%": st.column_config.NumberColumn("MACD%", format="%.2f"),
                    "Signal%": st.column_config.NumberColumn("Signal%", format="%.2f"),
                    "RSI": st.column_config.NumberColumn("RSI", format="%.0f"),
                    "BB squeeze": st.column_config.NumberColumn(
                        "BB squeeze", help="100 = tightest band (max squeeze)",
                        format="%d",
                    ),
                    "Entry %": st.column_config.NumberColumn(
                        "Entry %", help="% price must rise to hit the breakout trigger",
                        format="%.1f%%",
                    ),
                    "T1 %": st.column_config.NumberColumn("T1 %", format="%.1f%%"),
                    "T2 %": st.column_config.NumberColumn("T2 %", format="%.1f%%"),
                    "Stop %": st.column_config.NumberColumn("Stop %", format="%.1f%%"),
                },
            )
            st.download_button(
                "⬇️ Download CSV",
                shown.to_csv(index=False).encode(),
                file_name="near_zero_macd_coil.csv", mime="text/csv",
            )
            st.caption(
                "**Entry (trigger)** = top of the consolidation; buy the break above it. "
                "**T1** = measured-move target, **T2** = 1.618 extension, **Stop** = "
                "range low / 1.5·ATR. Educational info, not investment advice."
            )

if SHOW_SIP_TAB:
  with tab_sip:
    st.subheader("📅 SIP & Exit Plan — weekly-primary rotation (~5%/month)")
    st.caption(
        "Built for a steady ~5%/month rotation: **accumulate (SIP)** into the top-3 "
        "coiling leaders of the selected market, and **scale out** of holdings as they "
        "get over-extended. Best paired with the **Blend (1D + 1W)** timeframe "
        "(weekly decides *what* to own, daily times the buy)."
    )

    # ============ SECTION A — Staggered daily deployment (SIP) ============
    st.markdown("### 1️⃣ Deploy your cash in daily chunks — top 3 ETFs")
    st.caption(
        "Enter your **total cash**; instead of a lump sum, it's split into **equal "
        "daily chunks** across the top-3 leaders, and each chunk is placed as a "
        "**dip-buying ladder** (part at market, more queued lower). If the price "
        "falls, the lower rungs fill and your **average cost drops** — so a modest "
        "recovery puts you back in profit. Every scanned ETF is listed below with "
        "the same row colours as the Breakout tab (green = momentum rising, red = "
        "falling), but **only the top-3 leaders receive a cash allocation**."
    )
    for mkt in selected_markets:
        sym = CCY_SYM.get(mkt, "")
        # Qualify: breakout-ready and not already extended; else best available.
        pool = [s for m, s in results if m == mkt]
        qualified = [s for s in pool if s.breakout_score >= 45 and s.exit_score < 50]
        qualified.sort(key=lambda s: s.breakout_score, reverse=True)
        top3 = (qualified or sorted(pool, key=lambda s: s.breakout_score, reverse=True))[:3]

        st.markdown(f"**{mkt} market**")
        if not top3:
            st.info(f"No {mkt} ETFs scanned yet — run a scan from the sidebar.")
            continue

        c1, c2, c3 = st.columns(3)
        total_cash = c1.number_input(
            f"Total cash to deploy ({sym})", min_value=0.0, value=0.0, step=1000.0,
            key=f"sip_total_{mkt}",
            help="Your entire amount for this market — deployed gradually, not at once.",
        )
        deploy_days = c2.number_input(
            "Spread over N trading days", min_value=1, max_value=120, value=20, step=1,
            key=f"sip_days_{mkt}",
            help="e.g. 20 ≈ one month of trading days. More days = smaller, safer chunks.",
        )
        style = c3.radio(
            "Deployment style", ["Dip ladder (recommended)", "Equal daily"],
            key=f"sip_style_{mkt}",
            help="Dip ladder queues more cash at lower prices to average down.",
        )
        use_ladder = style.startswith("Dip")
        # Blended fill factor if every ladder rung fills (≈0.98 => ~2% below market).
        ladder_factor = sum(w * (1 + off) for off, w in SIP_LADDER)

        daily_total = round(total_cash / deploy_days, 2) if total_cash else 0.0
        wsum = sum(s.breakout_score for s in top3) or 1.0
        top3_syms = {s.ticker for s in top3}

        # Show ALL scanned stocks/ETFs (sorted by breakout score), but only the
        # top-3 leaders receive a cash allocation.
        display_pool = sorted(pool, key=lambda s: s.breakout_score, reverse=True)
        sip_rows, ladder_rows = [], []
        for s in display_pool:
            t = s.targets or {}
            price = t.get("entry")
            in_top3 = s.ticker in top3_syms
            if in_top3:
                pct = round(s.breakout_score / wsum * 100, 1)
                alloc = round(total_cash * pct / 100, 2) if total_cash else None
                daily_chunk = round(daily_total * pct / 100, 2) if daily_total else None
                units_day = int(daily_chunk // price) if (daily_chunk and price and price > 0) else None
                avg_ladder = round(price * ladder_factor, 2) if (price and use_ladder) else None
            else:
                pct = alloc = daily_chunk = units_day = avg_ladder = None
            sip_rows.append({
                "Ticker": tradingview_url(s.ticker),
                "Symbol": s.ticker,
                "Sector": s.name,
                "Breakout": s.breakout_score,
                "1W ago": s.breakout_1w_ago,
                "2W ago": s.breakout_2w_ago,
                "Signal": s.signal,
                "SIP %": pct,
                f"Total {sym}": alloc,
                f"Daily {sym}": daily_chunk,
                "≈ Units/day": units_day,
                "Buy @ (now)": price,
                "Avg if laddered": avg_ladder,
                f"T1 (scale ~{SCALE_OUT_T1_PCT}%)": t.get("target1"),
                "T2 (runner)": t.get("target"),
                "Stop": t.get("stop"),
                "_delta": s.breakout_delta,
            })
            if in_top3 and use_ladder and daily_chunk and price:
                for off, w in SIP_LADDER:
                    rung_amt = round(daily_chunk * w, 2)
                    rung_px = round(price * (1 + off), 2)
                    ladder_rows.append({
                        "Symbol": s.ticker,
                        "Rung": "Market" if off == 0 else f"{off*100:.0f}%",
                        "Limit price": rung_px,
                        f"Amount {sym}": rung_amt,
                        "≈ Units": int(rung_amt // rung_px) if rung_px > 0 else None,
                    })

        sip_df = pd.DataFrame(sip_rows)
        if not use_ladder:
            sip_df = sip_df.drop(columns=["Avg if laddered"])
        styler = sip_df.style.apply(_style_by_trend, axis=1)
        st.dataframe(
            styler, use_container_width=True, hide_index=True,
            column_config={
                "Ticker": st.column_config.LinkColumn(
                    "Ticker", display_text=r"symbol=(.+)$"),
                "_delta": None,  # hide helper column used for row colouring
                "Breakout": st.column_config.ProgressColumn(
                    "Breakout", min_value=0, max_value=100, format="%d"),
                "1W ago": st.column_config.NumberColumn(
                    "1W ago", help="Breakout score ~1 week ago", format="%d"),
                "2W ago": st.column_config.NumberColumn(
                    "2W ago", help="Breakout score ~2 weeks ago", format="%d"),
                "SIP %": st.column_config.NumberColumn("SIP %", format="%.1f%%"),
            },
        )

        if total_cash:
            st.caption(
                f"Plan: deploy **{sym}{daily_total:,.0f}/day for {int(deploy_days)} "
                f"trading days** (≈ {int(deploy_days)//5 or 1} weeks) — total "
                f"**{sym}{total_cash:,.0f}**."
                + (f" With the dip ladder, if all rungs fill your average cost is "
                   f"≈ **{(1-ladder_factor)*100:.1f}% below** today's price."
                   if use_ladder else "")
            )
            if use_ladder and ladder_rows:
                with st.expander("📉 Today's dip-ladder limit orders (per ETF)"):
                    st.caption(
                        "Place these as **limit / GTC orders** for today's chunk. The "
                        "**Market** rung buys now; lower rungs fill only if price dips, "
                        "pulling your average cost down. Any rung that doesn't fill "
                        "today simply rolls into tomorrow's chunk."
                    )
                    st.dataframe(
                        pd.DataFrame(ladder_rows), use_container_width=True,
                        hide_index=True,
                        column_config={
                            f"Amount {sym}": st.column_config.NumberColumn(
                                f"Amount {sym}", format="%.0f"),
                        },
                    )
    st.caption(
        "SIP % is weighted by each ETF's breakout score. **Breakout / 1W ago / 2W ago** "
        "show the score trend — rising left-to-right means demand is building. "
        "**Buy @ (now)** = today's close; **Avg if laddered** = your cost basis if the "
        "whole dip ladder fills (lower = safer). Skip a day if a name is already "
        "extended (see the Exit plan below or the Exit Watch tab)."
    )

# ---------------------------- Alerts (tab_alerts) ----------------------------
# TradingView has no public API to create alerts programmatically, so we hand
# the user everything to make them in a couple of clicks: a levels table + a
# generated Pine study whose alertcondition()s become ready-made alerts.
def tv_symbol(ticker: str) -> str:
    """TradingView symbol notation, e.g. VGT or NSE:BANKBEES."""
    t = ticker.upper()
    return f"NSE:{t[:-3]}" if t.endswith(".NS") else t


def build_pine_alert_script(ticker, buy, target, stop, want_buy, want_target, want_stop):
    """Pine v5 study: plots the chosen levels and defines an alertcondition for
    each, so TradingView 'Create Alert' can fire on a Buy/Target/Stop cross."""
    tv = tv_symbol(ticker)
    lines = [
        "//@version=5",
        f'indicator("Breakout Alerts — {tv}", overlay=true)',
    ]
    conds = []
    if want_buy and buy is not None:
        lines.append(f'buy = input.float({buy}, "Buy trigger")')
        lines.append('plot(buy, "Buy trigger", color=color.green, linewidth=2)')
        conds.append(('ta.crossover(close, buy)', "Buy trigger hit",
                      f"{tv} crossed BUY trigger"))
    if want_target and target is not None:
        lines.append(f'target = input.float({target}, "Target")')
        lines.append('plot(target, "Target", color=color.blue, linewidth=2)')
        conds.append(('ta.crossover(close, target)', "Target reached",
                      f"{tv} reached TARGET"))
    if want_stop and stop is not None:
        lines.append(f'stop = input.float({stop}, "Stop")')
        lines.append('plot(stop, "Stop", color=color.red, linewidth=2)')
        conds.append(('ta.crossunder(close, stop)', "Stop hit",
                      f"{tv} broke STOP"))
    for expr, title, msg in conds:
        lines.append(f'alertcondition({expr}, "{title}", "{msg}")')
    return "\n".join(lines)


with tab_alerts:
    st.subheader("🔔 Alerts — buy-trigger & target levels for TradingView")
    st.info(
        "⚠️ TradingView has **no public API** to add alerts automatically, so this "
        "app can't push them into your account directly. Use the **built-in email "
        "alerts** below (recommended), or the Pine script for TradingView."
    )

    # ---------------- Built-in email alert settings ----------------
    with st.expander("📧 Email alert settings (one-time setup)", expanded=False):
        cfg = alertmod.load_config()
        st.caption(
            "For Gmail, use an **App Password** (Google Account → Security → "
            "2-Step Verification → App passwords), not your normal password. "
            "Settings are saved locally to `alert_config.json` (git-ignored)."
        )
        e1, e2, e3 = st.columns(3)
        host = e1.text_input("SMTP host", value=str(cfg.get("host", "smtp.gmail.com")))
        port = e2.number_input("Port", value=int(cfg.get("port", 465)), step=1)
        use_ssl = e3.checkbox("Use SSL (465)", value=bool(cfg.get("use_ssl", True)))
        username = st.text_input("SMTP username (your email)",
                                 value=str(cfg.get("username", "")))
        password = st.text_input("SMTP password / app password", type="password",
                                  value=str(cfg.get("password", "")))
        sender = st.text_input("From (optional, defaults to username)",
                               value=str(cfg.get("sender", "")))
        to_addr = st.text_input("Send alerts to", value=str(cfg.get("to", "")))
        s1, s2 = st.columns(2)
        if s1.button("💾 Save email settings"):
            alertmod.save_config({
                "host": host, "port": int(port), "use_ssl": bool(use_ssl),
                "username": username, "password": password,
                "sender": sender, "to": to_addr,
            })
            st.success("Saved. Send a test email to confirm it works.")
        if s2.button("✉️ Send test email"):
            ok, msg = alertmod.send_test_email({
                "host": host, "port": int(port), "use_ssl": bool(use_ssl),
                "username": username, "password": password,
                "sender": sender, "to": to_addr,
            })
            (st.success if ok else st.error)(msg)

    if not results:
        st.info("Run a scan from the sidebar first to get alert levels.")
    else:
        by_sym = {s.ticker: (mkt, s) for mkt, s in results}
        all_syms = list(by_sym.keys())
        default = [t for t in sorted(
            all_syms, key=lambda x: by_sym[x][1].breakout_score, reverse=True)][:3]

        picks = st.multiselect(
            "ETFs to build alerts for", all_syms, default=default, key="alert_syms")

        c1, c2, c3 = st.columns(3)
        want_buy = c1.checkbox("Buy trigger (breakout)", value=True, key="al_buy")
        want_target = c2.checkbox("Target reached", value=True, key="al_tgt")
        want_stop = c3.checkbox("Stop hit", value=False, key="al_stop")

        if not picks:
            st.info("Pick at least one ETF above.")
        else:
            alert_rows = []
            for tk in picks:
                mkt, s = by_sym[tk]
                t = s.targets or {}
                sym = CCY_SYM.get(mkt, "")
                row = {
                    "Ticker": tradingview_url(tk),
                    "Symbol": tk,
                    "TV symbol": tv_symbol(tk),
                    "Price": t.get("entry"),
                }
                if want_buy:
                    lvl = t.get("breakout_level")
                    row["🟢 Buy @"] = lvl
                    row["Buy Δ%"] = (
                        round((lvl / t["entry"] - 1) * 100, 1)
                        if (lvl and t.get("entry")) else None)
                if want_target:
                    tg = t.get("target")
                    row["🎯 Target @"] = tg
                    row["Target Δ%"] = (
                        round((tg / t["entry"] - 1) * 100, 1)
                        if (tg and t.get("entry")) else None)
                if want_stop:
                    row["🛑 Stop @"] = t.get("stop")
                alert_rows.append(row)

            adf = pd.DataFrame(alert_rows)
            st.dataframe(
                adf, use_container_width=True, hide_index=True,
                column_config={
                    "Ticker": st.column_config.LinkColumn(
                        "Ticker", display_text=r"symbol=(.+)$"),
                    "Buy Δ%": st.column_config.NumberColumn("Buy Δ%", format="%.1f%%"),
                    "Target Δ%": st.column_config.NumberColumn(
                        "Target Δ%", format="%.1f%%"),
                },
            )
            st.download_button(
                "⬇️ Download alert levels CSV",
                adf.to_csv(index=False).encode(),
                file_name="alert_levels.csv", mime="text/csv",
            )
            st.caption(
                "**Buy Δ% / Target Δ%** = distance from today's price to that level. "
                "**Manual route:** open the chart, click **Create Alert**, set "
                "*Condition → Price → Crossing Up* and type the level."
            )

            # -------- Create built-in email alerts from these levels --------
            st.markdown("#### 📧 Create email alerts from the levels above")
            if st.button("➕ Create email alerts for selected ETFs"):
                new = []
                for tk in picks:
                    mkt, s = by_sym[tk]
                    t = s.targets or {}
                    tv = tv_symbol(tk)
                    if want_buy and t.get("breakout_level"):
                        new.append(alertmod.make_alert(
                            tk, "buy", t["breakout_level"], tv=tv,
                            note=f"{tv} breakout BUY trigger"))
                    if want_target and t.get("target"):
                        new.append(alertmod.make_alert(
                            tk, "target", t["target"], tv=tv,
                            note=f"{tv} TARGET reached"))
                    if want_stop and t.get("stop"):
                        new.append(alertmod.make_alert(
                            tk, "stop", t["stop"], tv=tv, note=f"{tv} STOP hit"))
                added = alertmod.add_alerts(new)
                if added:
                    st.success(
                        f"Created {len(added)} alert(s). Manage them in "
                        "**🔔 Active alerts** below and run the watcher to get emails."
                    )
                else:
                    st.info("No new alerts (they may already exist).")

            st.markdown("#### 📜 Pine scripts (copy → Pine Editor → Add to chart)")
            for tk in picks:
                _, s = by_sym[tk]
                t = s.targets or {}
                code = build_pine_alert_script(
                    tk, t.get("breakout_level"), t.get("target"), t.get("stop"),
                    want_buy, want_target, want_stop)
                with st.expander(f"{tv_symbol(tk)} — Pine alert script"):
                    st.code(code, language="python")
                    st.caption(
                        f"Open the **{tv_symbol(tk)}** chart → Pine Editor → paste → "
                        "**Add to chart** → **Create Alert** → Condition = this "
                        "indicator → choose the trigger. Levels are pre-filled as "
                        "inputs you can fine-tune."
                    )

    # ---------------- Active alerts management (always shown) ----------------
    st.divider()
    st.markdown("### 🔔 Active email alerts")
    all_alerts = alertmod.load_alerts()
    if not all_alerts:
        st.caption("No alerts yet — create some from the levels above.")
    else:
        adf = pd.DataFrame([
            {
                "id": a["id"],
                "Symbol": a["tv"],
                "Type": a["kind"],
                "Fires when": f"price {'▲ ≥' if a['direction'] == 'above' else '▼ ≤'} {a['level']}",
                "Level": a["level"],
                "Status": a["status"],
                "Triggered @": a.get("triggered_price"),
                "When": a.get("triggered_at"),
            }
            for a in all_alerts
        ])
        st.dataframe(
            adf.drop(columns=["id"]), use_container_width=True, hide_index=True,
            column_config={
                "Status": st.column_config.TextColumn("Status"),
            },
        )
        m1, m2, m3 = st.columns(3)
        if m1.button("🔍 Check alerts now"):
            fired = alertmod.check_alerts(price_lookup=cached_last_price)
            if fired:
                st.success(
                    "Fired: " + ", ".join(
                        f"{a['tv']} {a['kind']} @ {a['triggered_price']}" for a in fired)
                    + ("" if alertmod.config_ready() else
                       " (email not configured — set it up above to receive mail)")
                )
            else:
                st.info("Checked — nothing triggered yet.")
        to_del = m2.multiselect(
            "Delete alerts", options=adf["id"].tolist(),
            format_func=lambda i: next(
                (f"{a['tv']} {a['kind']} @ {a['level']}" for a in all_alerts
                 if a["id"] == i), i))
        if m2.button("🗑️ Delete selected") and to_del:
            alertmod.remove_alerts(to_del)
            st.rerun()
        if m3.button("🧹 Clear triggered"):
            alertmod.clear_triggered()
            st.rerun()

    st.caption(
        "**Get emails in the background** — run the watcher so alerts fire even with "
        "the browser closed:\n\n"
        "```\ncd sector-breakout-scanner\n"
        "python alert_watcher.py --loop 900   # checks every 15 min\n```\n"
        "Or schedule `python alert_watcher.py` (single check) via Windows Task "
        "Scheduler. Educational info, not investment advice."
    )
