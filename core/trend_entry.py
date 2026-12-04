"""Weighted multi-timeframe trend-entry model.

Each timeframe has a distinct job instead of an equal vote:

* Weekly (40%) - direction. Supertrend bullish AND a bullish MACD crossover
  (MACD crossed above its signal within the last ``macd_cross_weeks`` weeks
  and is still above it) are mandatory, plus a trend filter (close above the
  30- or 40-week SMA).
* Daily (30%)  - setup. Supertrend bullish and close above the 50-day SMA are
  both mandatory for a BUY.
* 4h (20%)     - entry timing. Supertrend bullish and MACD above signal.
* 2h (10%)     - fine entry timing. Supertrend bullish.

A BUY additionally needs: score >= 70, weekly relative strength vs the market,
no chasing (<= 3 ATR above the 20-day SMA), no macro event / top-holding
earnings inside the blackout window, and room within the max-positions and
correlation-group limits.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd

from core import indicators as ind

WEIGHTS = {"1wk": 40.0, "1d": 30.0, "4h": 20.0, "2h": 10.0}
BUY_SCORE = 70.0
MACD_CROSS_WEEKS = 8
ST_PERIOD, ST_MULT = 10, 3.0

# Top-5 holdings used for the earnings blackout when the data provider has none
# (Yahoo has no holdings for NSE ETFs). Index heavyweights; editable in the app.
TOP_HOLDINGS = {
    "India": {
        "NIFTYBEES": ["HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "BHARTIARTL"],
        "BANKBEES": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK"],
        "PVTBANIETF": ["HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "INDUSINDBK"],
        "PSUBNKBEES": ["SBIN", "BANKBARODA", "CANBK", "PNB", "UNIONBANK"],
        "BFSI": ["HDFCBANK", "ICICIBANK", "SBIN", "BAJFINANCE", "AXISBANK"],
        "ITBEES": ["INFY", "TCS", "HCLTECH", "TECHM", "WIPRO"],
        "PHARMABEES": ["SUNPHARMA", "DIVISLAB", "CIPLA", "DRREDDY", "LUPIN"],
        "HEALTHIETF": ["SUNPHARMA", "DIVISLAB", "CIPLA", "DRREDDY", "APOLLOHOSP"],
        "AUTOBEES": ["M&M", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "TVSMOTOR"],
        "FMCGIETF": ["HINDUNILVR", "ITC", "NESTLEIND", "TATACONSUM", "BRITANNIA"],
        "CONSUMBEES": ["BHARTIARTL", "ITC", "HINDUNILVR", "M&M", "MARUTI"],
        "OILIETF": ["RELIANCE", "ONGC", "IOC", "BPCL", "GAIL"],
        "METALIETF": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "ADANIENT", "VEDL"],
        "INFRABEES": ["RELIANCE", "BHARTIARTL", "LT", "NTPC", "ULTRACEMCO"],
        "CPSEETF": ["NTPC", "POWERGRID", "ONGC", "BEL", "COALINDIA"],
        "ICICIB22": ["NTPC", "LT", "ITC", "SBIN", "POWERGRID"],
        "MOREALTY": ["DLF", "GODREJPROP", "LODHA", "PHOENIXLTD", "PRESTIGE"],
        "MODEFENCE": ["HAL", "BEL", "MAZDOCK", "BDL", "SOLARINDS"],
    },
    "US": {},
}
# Physical-commodity ETFs hold no companies, so there are no earnings to avoid.
COMMODITY_ETFS = {"GOLDBEES", "SILVERBEES", "SBIGOLD", "HDFCGOLD", "GOLDIETF",
                  "SILVERIETF", "AAAU", "GLD", "IAU", "GLDM", "SGOL", "SLV", "SIVR"}
# Broad indices where no single holding is large enough to move the ETF on
# its own results; checked only if the user supplies holdings in the app.
DIVERSIFIED_ETFS = {"JUNIORBEES", "MOM100", "MID150BEES", "HDFCMID150", "MOSMALL250",
                    "SMALLCAP", "HDFCSML250"}

# Tickers that ARE the market benchmark: relative strength is not meaningful.
BENCHMARK_PROXIES = {
    "US": {"SPY", "VOO", "IVV", "SPYM", "SPLG"},
    "India": {"NIFTYBEES", "SBINIFTY50", "SETFNIF50", "NIFTYBETA", "HDFCNIFTY"},
}

# ETFs that are effectively the same bet. Anything not listed is its own group.
CORRELATION_GROUPS = {
    "US": {
        "US tech / growth": ["QQQ", "QQQM", "XLK", "VGT", "SMH", "SOXX", "IGV",
                             "IYW", "FTEC", "VUG", "SPMO", "XLC", "VOX"],
        "US broad large cap": ["SPY", "VOO", "IVV", "SPYM", "SPLG"],
        "US small / mid cap": ["VO", "VB", "AVUV", "IWM", "IJR", "IJH", "MDY"],
        "US financials": ["XLF", "VFH", "KRE", "KBE"],
        "US energy": ["XLE", "VDE", "XOP"],
        "US precious metals": ["AAAU", "GLD", "IAU", "GLDM", "GDX", "SLV"],
        "US healthcare": ["XLV", "VHT", "XBI", "IBB"],
        "US housing": ["ITB", "XHB"],
        "US real estate": ["XLRE", "VNQ"],
        "US industrials / materials": ["XLI", "VIS", "XLB", "VAW"],
    },
    "India": {
        "India broad equity": ["NIFTYBEES", "JUNIORBEES", "MID150BEES", "MOM100",
                               "MOSMALL250", "SMALLCAP", "HDFCMID150", "HDFCSML250"],
        "India financials": ["BANKBEES", "PVTBANIETF", "PSUBNKBEES", "BFSI"],
        "India PSU / CPSE": ["CPSEETF", "ICICIB22"],
        "India pharma / health": ["PHARMABEES", "HEALTHIETF"],
        "India precious metals": ["GOLDBEES", "SILVERBEES"],
    },
}

# Official schedules: FOMC decision day (federalreserve.gov/monetarypolicy/
# fomccalendars.htm), CPI (bls.gov/schedule/news_release/cpi.htm) and PCE =
# BEA "Personal Income and Outlays" (bea.gov/news/schedule). Fetched 2026-11-28.
MACRO_EVENTS: list[tuple[str, str]] = [
    ("2026-12-09", "FOMC decision"), ("2027-01-27", "FOMC decision"),
    ("2027-03-17", "FOMC decision"), ("2027-04-28", "FOMC decision"),
    ("2027-06-09", "FOMC decision"), ("2027-07-28", "FOMC decision"),
    ("2027-09-15", "FOMC decision"), ("2027-10-27", "FOMC decision"),
    ("2027-11-17", "FOMC meeting"),
    ("2026-12-10", "CPI"), ("2027-01-13", "CPI"), ("2027-02-11", "CPI"),
    ("2027-03-10", "CPI"), ("2027-04-13", "CPI"), ("2027-05-12", "CPI"),
    ("2027-06-10", "CPI"), ("2027-07-14", "CPI"), ("2027-08-11", "CPI"),
    ("2027-09-14", "CPI"), ("2027-10-14", "CPI"), ("2027-11-10", "CPI"),
    ("2027-12-10", "CPI"),
    ("2026-12-23", "PCE"), ("2027-01-28", "PCE"), ("2027-02-25", "PCE"),
    ("2027-03-31", "PCE"), ("2027-04-29", "PCE"), ("2027-05-27", "PCE"),
    ("2027-06-25", "PCE"), ("2027-07-29", "PCE"), ("2027-08-25", "PCE"),
    ("2027-09-30", "PCE"), ("2027-10-28", "PCE"), ("2027-11-24", "PCE"),
    ("2027-12-22", "PCE"),
]


def base_symbol(ticker: str) -> str:
    return ticker.upper().removesuffix(".NS")


def correlation_group(ticker: str, market: str) -> str:
    sym = base_symbol(ticker)
    for group, members in CORRELATION_GROUPS.get(market, {}).items():
        if sym in members:
            return group
    return sym


def holdings_for(ticker: str, market: str,
                 overrides: dict[str, list[str]] | None = None) -> list[str] | None:
    """Top holdings to check for earnings; [] = no check needed, None = unknown."""
    sym = base_symbol(ticker)
    if overrides and sym in overrides:
        return overrides[sym]
    if sym in COMMODITY_ETFS or sym in DIVERSIFIED_ETFS:
        return []
    return TOP_HOLDINGS.get(market, {}).get(sym)


def parse_holdings_overrides(text: str) -> dict[str, list[str]]:
    """Parse lines like 'BANKBEES = HDFCBANK, ICICIBANK' into a dict."""
    out = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        etf, syms = line.split("=", 1)
        etf = base_symbol(etf.strip())
        if etf:
            out[etf] = [s.strip().upper() for s in syms.split(",") if s.strip()]
    return out


def _supertrend(df: pd.DataFrame) -> tuple[float | None, int | None]:
    if df is None or len(df) < ST_PERIOD + 5:
        return None, None
    line, direction = ind.supertrend(df["High"].astype(float), df["Low"].astype(float),
                                     df["Close"].astype(float), ST_PERIOD, ST_MULT)
    if pd.isna(direction.iloc[-1]) or pd.isna(line.iloc[-1]):
        return None, None
    return float(line.iloc[-1]), int(direction.iloc[-1])


def _macd(close: pd.Series) -> dict | None:
    if close is None or len(close) < 35:
        return None
    macd_line, signal, hist = ind.macd(close.astype(float))
    bull = bool(macd_line.iloc[-1] > signal.iloc[-1])
    above = (hist > 0).to_numpy()
    # Bar index where MACD crossed ABOVE its signal (histogram turned positive).
    up_crosses = [i for i in range(1, len(above)) if above[i] and not above[i - 1]]
    cross_at = up_crosses[-1] if (bull and up_crosses) else None
    return {
        "bull": bull,
        "macd": float(macd_line.iloc[-1]),
        "bars_since_cross": (len(close) - 1 - cross_at) if cross_at is not None else None,
        "cross_below_zero": (bool(macd_line.iloc[cross_at] < 0)
                             if cross_at is not None else None),
    }


def _frac(checks: list[bool | None]) -> float:
    valid = [c for c in checks if c is not None]
    return sum(valid) / len(checks) if valid else 0.0


def relative_strength(weekly: pd.DataFrame, bench_weekly: pd.DataFrame) -> dict:
    """RS line = ETF / benchmark on weekly closes; strong when above its 10-week SMA."""
    if weekly is None or bench_weekly is None or weekly.empty or bench_weekly.empty:
        return {"rs_ratio": None, "rs_strong": None}
    etf = weekly["Close"].astype(float).copy()
    bench = bench_weekly["Close"].astype(float).copy()
    etf.index = pd.DatetimeIndex(etf.index).tz_localize(None).normalize() \
        if getattr(etf.index, "tz", None) else pd.DatetimeIndex(etf.index).normalize()
    bench.index = pd.DatetimeIndex(bench.index).tz_localize(None).normalize() \
        if getattr(bench.index, "tz", None) else pd.DatetimeIndex(bench.index).normalize()
    joined = pd.concat([etf.rename("e"), bench.rename("b")], axis=1).dropna()
    joined = joined[joined["b"] > 0]
    if len(joined) < 12:
        return {"rs_ratio": None, "rs_strong": None}
    rs = joined["e"] / joined["b"]
    ratio = float(rs.iloc[-1] / rs.rolling(10).mean().iloc[-1])
    return {"rs_ratio": ratio, "rs_strong": ratio > 1.0}


def evaluate(ticker: str, market: str, frames: dict, bench_weekly: pd.DataFrame | None,
             weekly_sma: int = 30, chase_atr: float = 3.0) -> dict:
    """Score one ETF. ``frames`` holds '1wk', '1d', '4h', '2h' OHLC DataFrames."""
    wk = frames.get("1wk", pd.DataFrame())
    d = frames.get("1d", pd.DataFrame())
    h4 = frames.get("4h", pd.DataFrame())
    h2 = frames.get("2h", pd.DataFrame())
    out = {"ticker": ticker, "market": market, "error": None}
    if wk is None or len(wk) < max(weekly_sma, 35) or d is None or len(d) < 60:
        out["error"] = "Not enough weekly/daily history"
        return out

    price = float(d["Close"].iloc[-1])
    w_line, w_dir = _supertrend(wk)
    w_macd = _macd(wk["Close"])
    w_sma = float(wk["Close"].astype(float).rolling(weekly_sma).mean().iloc[-1])
    d_line, d_dir = _supertrend(d)
    d_sma50 = float(d["Close"].astype(float).rolling(50).mean().iloc[-1])
    h4_line, h4_dir = _supertrend(h4)
    h4_macd = _macd(h4["Close"]) if h4 is not None and not h4.empty else None
    h2_line, h2_dir = _supertrend(h2)

    w_checks = [w_dir == 1 if w_dir else None,
                w_macd["bull"] if w_macd else None,
                price > w_sma]
    d_checks = [d_dir == 1 if d_dir else None, price > d_sma50]
    h4_checks = [h4_dir == 1 if h4_dir else None, h4_macd["bull"] if h4_macd else None]
    h2_checks = [h2_dir == 1 if h2_dir else None]
    parts = {"1wk": _frac(w_checks), "1d": _frac(d_checks),
             "4h": _frac(h4_checks), "2h": _frac(h2_checks)}
    score = round(sum(WEIGHTS[tf] * parts[tf] for tf in WEIGHTS), 1)

    close_d = d["Close"].astype(float)
    sma20 = float(close_d.rolling(20).mean().iloc[-1])
    atr14 = float(ind.atr(d["High"].astype(float), d["Low"].astype(float), close_d, 14).iloc[-1])
    ext_atr = (price - sma20) / atr14 if atr14 > 0 else None

    rs = ({"rs_ratio": None, "rs_strong": None}
          if base_symbol(ticker) in BENCHMARK_PROXIES.get(market, set())
          else relative_strength(wk, bench_weekly))
    is_benchmark = base_symbol(ticker) in BENCHMARK_PROXIES.get(market, set())

    pullback_lines = [x for x, dr in ((h4_line, h4_dir), (d_line, d_dir))
                      if x is not None and dr == 1 and x < price]
    out.update({
        "price": price, "score": score, "parts": parts,
        "weekly_st": w_dir, "weekly_st_line": w_line,
        "weekly_macd_bull": w_macd["bull"] if w_macd else None,
        "weekly_macd_zone": (None if not w_macd or w_macd["cross_below_zero"] is None
                             else "below 0 (early, riskier)" if w_macd["cross_below_zero"]
                             else "above 0 (safer continuation)"),
        "weekly_macd_bars_since_cross": w_macd["bars_since_cross"] if w_macd else None,
        "weekly_sma": w_sma, "above_weekly_sma": price > w_sma,
        "daily_st": d_dir, "daily_st_line": d_line, "daily_sma50": d_sma50,
        "above_daily_sma50": price > d_sma50,
        "h4_st": h4_dir, "h4_st_line": h4_line,
        "h4_macd_bull": h4_macd["bull"] if h4_macd else None,
        "h2_st": h2_dir,
        "ext_atr": ext_atr, "atr14": atr14, "sma20": sma20,
        "rs_ratio": rs["rs_ratio"], "rs_strong": True if is_benchmark else rs["rs_strong"],
        "is_benchmark": is_benchmark,
        "pullback_to": max(pullback_lines) if pullback_lines else None,
        "chasing": ext_atr is not None and ext_atr > chase_atr,
        "as_of": str(pd.Timestamp(d.index[-1]).date()),
    })
    return out


def exit_signal(row: dict) -> str | None:
    """Exit rules for an existing position (None = hold)."""
    if row.get("weekly_st") == -1:
        return "TREND EXIT — weekly Supertrend bearish"
    if row.get("weekly_macd_bull") is False:
        return "TREND EXIT — weekly MACD crossed down"
    if row.get("daily_st") == -1:
        return "STOP — daily close below daily Supertrend"
    return None


def upcoming_events(today: date, days: int, extra: list[tuple[str, str]] | None = None
                    ) -> list[tuple[date, str]]:
    """Macro events from ``today`` through ``today + days`` (inclusive)."""
    end = today + timedelta(days=days)
    found = []
    for when, label in list(MACRO_EVENTS) + list(extra or []):
        try:
            d = date.fromisoformat(str(when).strip())
        except ValueError:
            continue
        if today <= d <= end:
            found.append((d, label))
    return sorted(found)


def entry_gate(row: dict, use_rs: bool = True,
               macd_cross_weeks: int = MACD_CROSS_WEEKS) -> tuple[str, list[str]]:
    """Return ('BUY'|'WAIT'|'WATCH'|'AVOID', reasons) before portfolio limits."""
    if row.get("error"):
        return "N/A", [row["error"]]
    reasons = []
    exit_reason = exit_signal(row)
    if row.get("weekly_st") != 1 or not row.get("weekly_macd_bull"):
        reasons.append("weekly direction not bullish (needs ST + MACD)")
        return "AVOID", reasons + ([exit_reason] if exit_reason else [])
    if not row.get("above_weekly_sma"):
        reasons.append("below weekly trend-filter SMA")
        return "AVOID", reasons
    bars = row.get("weekly_macd_bars_since_cross")
    if bars is None or bars > macd_cross_weeks:
        reasons.append("no fresh weekly MACD crossover"
                       + (f" (last up-cross {bars} weeks ago, limit {macd_cross_weeks})"
                          if bars is not None else ""))
        return "WATCH", reasons
    if row.get("daily_st") != 1 or not row.get("above_daily_sma50"):
        if row.get("daily_st") != 1:
            reasons.append("daily setup: Supertrend not bullish")
        if not row.get("above_daily_sma50"):
            reasons.append("daily setup: price below 50-DMA")
        return "WATCH", reasons
    if row.get("score", 0) < BUY_SCORE:
        reasons.append(f"score {row['score']:.0f} < {BUY_SCORE:.0f}")
        return "WATCH", reasons
    if use_rs and row.get("rs_strong") is False:
        reasons.append("underperforming benchmark (weekly RS)")
        return "WATCH", reasons
    if row.get("chasing"):
        lvl = row.get("pullback_to")
        reasons.append(f"{row['ext_atr']:.1f} ATR above 20-DMA — wait for pullback"
                       + (f" to {lvl:,.2f}" if lvl else ""))
        return "WAIT", reasons
    return "BUY", reasons


def position_plan(row: dict, account: float, risk_pct: float, max_positions: int,
                  levels: dict | None) -> dict:
    """Risk-based sizing: risk ``risk_pct`` of account between entry and daily-ST stop."""
    entry = row.get("pullback_to") if row.get("chasing") else row.get("price")
    stop = row.get("daily_st_line") if row.get("daily_st") == 1 else None
    plan = {"entry": entry, "stop": stop, "units": None, "value": None,
            "risk_amt": None, "risk_pct_price": None, "t1": None, "t2": None}
    if levels and entry:
        targets = sorted(round(r * 0.99, 2) for r in
                         (levels.get("resistance1"), levels.get("resistance2"))
                         if r and r * 0.99 > entry)
        plan["t1"] = targets[0] if targets else None
        plan["t2"] = targets[1] if len(targets) > 1 else None
    if not entry or not stop or stop >= entry or account <= 0:
        return plan
    per_unit = entry - stop
    risk_budget = account * risk_pct / 100.0
    cap_value = account / max(1, max_positions)
    units = int(min(risk_budget / per_unit, cap_value / entry))
    plan.update({"units": units, "value": units * entry, "risk_amt": units * per_unit,
                 "risk_pct_price": per_unit / entry * 100})
    return plan


def select_positions(rows: list[dict], max_positions: int) -> None:
    """Keep the best BUYs: one per correlation group, at most ``max_positions``.

    Mutates rows: sets 'final' and appends skip reasons. Rows must have 'gate',
    'market', 'ticker', 'score', 'rs_ratio'.
    """
    buys = sorted((r for r in rows if r["gate"] == "BUY"),
                  key=lambda r: (r["score"], r.get("rs_ratio") or 0), reverse=True)
    taken: dict[str, str] = {}
    for r in rows:
        r["final"] = r["gate"]
    for r in buys:
        group = correlation_group(r["ticker"], r["market"])
        if group in taken:
            r["final"] = "SKIP"
            r["reasons"].append(f"same bet as {taken[group]} ({group})")
        elif len(taken) >= max_positions:
            r["final"] = "SKIP"
            r["reasons"].append(f"max {max_positions} positions reached")
        else:
            taken[group] = base_symbol(r["ticker"])
