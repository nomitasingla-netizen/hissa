"""Option-chain analytics: strike window, change in OI, PCR (OI & volume) and
an intraday snapshot log.

Yahoo Finance has no change-in-OI field, so it is computed from saved snapshots.
NSE supplies its own change in OI. Intraday history uses local snapshots.
"""

from __future__ import annotations

import math
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "option_snapshots"
MARKET_TZ = ZoneInfo("America/New_York")
NSE_TZ = ZoneInfo("Asia/Kolkata")
NSE_HOME = "https://www.nseindia.com"
NSE_INDEX_ALIASES = {
    "NIFTY": "NIFTY", "NIFTY50": "NIFTY", "NIFTY 50": "NIFTY", "^NSEI": "NIFTY",
    "BANKNIFTY": "BANKNIFTY", "NIFTY BANK": "BANKNIFTY", "^NSEBANK": "BANKNIFTY",
    "FINNIFTY": "FINNIFTY", "MIDCPNIFTY": "MIDCPNIFTY", "NIFTYNXT50": "NIFTYNXT50",
}
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_HOME + "/option-chain",
}
BULL_PCR, BEAR_PCR = 1.2, 0.8
LOG_COLUMNS = ["time", "spot", "vwap", "call_oi", "put_oi", "call_chg_oi", "put_chg_oi",
               "call_vol", "put_vol", "pcr_oi", "pcr_vol", "pcr_chg_oi", "signal"]


class NSEOptionsError(RuntimeError):
    """NSE option data is unavailable or malformed."""


def nse_symbol(ticker: str) -> str:
    symbol = ticker.strip().upper().removeprefix("NSE:").removesuffix(".NS")
    return NSE_INDEX_ALIASES.get(symbol, symbol)


def is_nse_ticker(ticker: str) -> bool:
    symbol = ticker.strip().upper()
    return (symbol.startswith("NSE:") or symbol.endswith(".NS")
            or nse_symbol(symbol) in NSE_INDEX_ALIASES.values())


def is_nse_index(ticker: str) -> bool:
    return nse_symbol(ticker) in NSE_INDEX_ALIASES.values()


def _nse_json(path: str, params: dict) -> dict:
    try:
        with requests.Session() as session:
            session.headers.update(NSE_HEADERS)
            session.get(NSE_HOME + "/option-chain", timeout=15)
            response = session.get(NSE_HOME + path, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise NSEOptionsError(f"NSE request failed: {exc}") from exc
    if not isinstance(payload, dict):
        raise NSEOptionsError("NSE returned an unexpected response")
    return payload


def _nse_date(value: str) -> str | None:
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except (TypeError, ValueError):
            pass
    return None


def _nse_expiry(value: str) -> str:
    date = datetime.strptime(value, "%Y-%m-%d")
    months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    return f"{date.day:02d}-{months[date.month - 1]}-{date.year}"


def _nse_timestamp(value: str | None) -> datetime | None:
    try:
        return datetime.strptime(value, "%d-%b-%Y %H:%M:%S")
    except (TypeError, ValueError):
        return None


def _nse_number(value) -> float | None:
    try:
        number = float(str(value).replace(",", ""))
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def nse_expiries(ticker: str) -> tuple[str, ...]:
    payload = _nse_json("/api/option-chain-contract-info", {"symbol": nse_symbol(ticker)})
    return tuple(sorted({date for value in payload.get("expiryDates", [])
                         if (date := _nse_date(value)) is not None}))


def parse_nse_option_chain(payload: dict, expiry: str) -> tuple[pd.DataFrame, float | None, str | None]:
    records = payload.get("records") or {}
    contracts = records.get("data") or []
    rows = []
    for item in contracts:
        row_expiry = item.get("expiryDates") or item.get("expiryDate")
        if row_expiry and _nse_date(row_expiry) != expiry:
            continue
        strike = _nse_number(item.get("strikePrice"))
        if strike is None:
            continue
        row = {"strike": strike}
        for prefix, side in (("c", item.get("CE") or {}), ("p", item.get("PE") or {})):
            iv = _nse_number(side.get("impliedVolatility"))
            row.update({
                f"{prefix}_last": _nse_number(side.get("lastPrice")),
                f"{prefix}_oi": _nse_number(side.get("openInterest")) or 0,
                f"{prefix}_volume": _nse_number(side.get("totalTradedVolume")) or 0,
                f"{prefix}_iv": iv / 100 if iv is not None and iv > 0 else None,
                f"{prefix}_chg_oi": _nse_number(side.get("changeinOpenInterest")),
            })
        rows.append(row)
    if not rows:
        raise NSEOptionsError("NSE returned no option contracts for this expiry")
    chain = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    for column in ("c_oi", "p_oi", "c_volume", "p_volume"):
        chain[column] = chain[column].astype(int)
    spot = _nse_number(records.get("underlyingValue"))
    if spot is None or spot <= 0:
        spot = None
        for item in contracts:
            for side in (item.get("CE") or {}, item.get("PE") or {}):
                spot = _nse_number(side.get("underlyingValue"))
                if spot and spot > 0:
                    break
            if spot and spot > 0:
                break
    return chain, spot if spot and spot > 0 else None, records.get("timestamp")


def nse_option_chain(ticker: str, expiry: str) -> tuple[pd.DataFrame, float | None, str | None]:
    symbol = nse_symbol(ticker)
    payload = _nse_json("/api/option-chain-v3", {
        "type": "Indices" if is_nse_index(symbol) else "Equity",
        "symbol": symbol,
        "expiry": _nse_expiry(expiry),
    })
    return parse_nse_option_chain(payload, expiry)


def nse_underlying_vwap(ticker: str, chain_timestamp: str | None = None
                        ) -> tuple[float | None, float | None]:
    if is_nse_index(ticker):
        return None, None
    symbol = nse_symbol(ticker)
    try:
        payload = _nse_json("/api/quote-equity", {"symbol": symbol})
    except NSEOptionsError:
        payload = {}
    price = payload.get("priceInfo") or {}
    vwap = _nse_number(price.get("vwap"))
    last = _nse_number(price.get("lastPrice"))
    if vwap and vwap > 0:
        return vwap, last if last and last > 0 else None
    chain_time = _nse_timestamp(chain_timestamp)
    if chain_time:
        for ranking in ("value", "volume"):
            try:
                active = _nse_json("/api/live-analysis-most-active-securities", {"index": ranking})
            except NSEOptionsError:
                continue
            active_time = _nse_timestamp(active.get("timestamp"))
            if not active_time or active_time.date() != chain_time.date():
                continue
            if (time(9, 15) <= chain_time.time() <= time(15, 30)
                    and abs((active_time - chain_time).total_seconds()) > 15 * 60):
                continue
            for row in active.get("data", []):
                if row.get("symbol") != symbol:
                    continue
                volume = _nse_number(row.get("totalTradedVolumecsv"))
                value = _nse_number(row.get("totalTradedValuecsv"))
                if volume and volume > 0 and value and value > 0:
                    return value / volume, _nse_number(row.get("lastPrice")) or last
    return None, last if last and last > 0 else None


def nse_session_is_open(timestamp: str | None, now: datetime) -> bool:
    data_time = _nse_timestamp(timestamp)
    if data_time is None:
        return False
    local = now.astimezone(NSE_TZ).replace(tzinfo=None) if now.tzinfo else now
    age = (local - data_time).total_seconds()
    return (local.weekday() < 5 and -60 <= age <= 15 * 60
            and time(9, 15) <= local.time() <= time(15, 30))


def _ratio(num: float, den: float) -> float | None:
    if num is None or den is None or not math.isfinite(num) or not math.isfinite(den) or den <= 0:
        return None
    return round(num / den, 2)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "strike": df["strike"].astype(float),
        "last": pd.to_numeric(df.get("lastPrice"), errors="coerce"),
        "oi": pd.to_numeric(df.get("openInterest"), errors="coerce").fillna(0).astype(int),
        "volume": pd.to_numeric(df.get("volume"), errors="coerce").fillna(0).astype(int),
        "iv": pd.to_numeric(df.get("impliedVolatility"), errors="coerce"),
    })
    return out.sort_values("strike").reset_index(drop=True)


def merge_chain(calls: pd.DataFrame, puts: pd.DataFrame) -> pd.DataFrame:
    """One row per strike with c_* (call) and p_* (put) columns."""
    c = _clean(calls).add_prefix("c_").rename(columns={"c_strike": "strike"})
    p = _clean(puts).add_prefix("p_").rename(columns={"p_strike": "strike"})
    m = c.merge(p, on="strike", how="outer").sort_values("strike").reset_index(drop=True)
    for col in ("c_oi", "c_volume", "p_oi", "p_volume"):
        m[col] = m[col].fillna(0).astype(int)
    return m


def atm_strike(strikes: pd.Series, spot: float) -> float:
    return float(strikes.iloc[(strikes - spot).abs().argmin()])


def atm_implied_volatility(chain: pd.DataFrame, spot: float) -> float | None:
    """Mean call/put IV at the nearest strike, as annualized percent."""
    if chain.empty:
        return None
    i = (chain["strike"] - spot).abs().idxmin()
    values = pd.to_numeric(pd.Series([chain.loc[i, "c_iv"], chain.loc[i, "p_iv"]]),
                           errors="coerce")
    values = values[values.notna() & (values > 0)]
    return round(float(values.mean()) * 100, 1) if not values.empty else None


def strike_window(chain: pd.DataFrame, spot: float, n: int) -> pd.DataFrame:
    """``n`` strikes centred on the at-the-money strike."""
    if chain.empty:
        return chain
    i = int((chain["strike"] - spot).abs().argmin())
    lo = max(0, i - n // 2)
    hi = min(len(chain), lo + n)
    lo = max(0, hi - n)
    return chain.iloc[lo:hi].reset_index(drop=True)


def add_change_in_oi(chain: pd.DataFrame, baseline: pd.DataFrame | None) -> pd.DataFrame:
    """Add c_chg_oi / p_chg_oi vs a previous-session snapshot (NaN if none)."""
    out = chain.copy()
    if baseline is None or baseline.empty:
        out["c_chg_oi"] = float("nan")
        out["p_chg_oi"] = float("nan")
        return out
    b = baseline[["strike", "c_oi", "p_oi"]].rename(columns={"c_oi": "c_oi0", "p_oi": "p_oi0"})
    out = out.merge(b, on="strike", how="left")
    out["c_chg_oi"] = out["c_oi"] - out["c_oi0"].fillna(0)
    out["p_chg_oi"] = out["p_oi"] - out["p_oi0"].fillna(0)
    return out.drop(columns=["c_oi0", "p_oi0"])


def chg_oi_view(put_chg: float | None, call_chg: float | None) -> tuple[float | None, str | None, str]:
    """Read the day's change in OI as (PCR used by the signal, display label, basis).

    A ratio only makes sense when both sides added OI. When one side added and the
    other unwound, the direction is clear even though the ratio is undefined:
    put writing + call unwinding is bullish (treated as an infinitely high PCR),
    call writing + put unwinding is bearish (treated as a PCR of zero). When both
    sides unwound, or the data is missing, the signal falls back to volume PCR.
    """
    if put_chg is None or call_chg is None:
        return None, None, "volume"
    if put_chg > 0 and call_chg > 0:
        ratio = _ratio(put_chg, call_chg)
        return ratio, f"{ratio:.2f}", "ΔOI"
    if put_chg > 0 >= call_chg:
        return math.inf, "Puts added · calls cut", "ΔOI"
    if call_chg > 0 >= put_chg:
        return 0.0, "Calls added · puts cut", "ΔOI"
    return None, "Both sides cut", "volume"


def us_session_is_open(now: datetime) -> bool:
    """Regular US session: weekdays 09:30–16:00 New York time (holidays not checked)."""
    local = now.astimezone(MARKET_TZ) if now.tzinfo else now
    return local.weekday() < 5 and time(9, 30) <= local.time() <= time(16, 0)


def oi_is_reliable(chain: pd.DataFrame) -> bool:
    """False when the feed reports less open interest than volume, e.g. Yahoo
    before the US open or on expiry day, when OI is often blank or zero."""
    oi = chain["c_oi"].sum() + chain["p_oi"].sum()
    return bool(oi > 0 and oi >= chain["c_volume"].sum() + chain["p_volume"].sum())


def signal(pcr: float | None, spot: float | None, vwap: float | None) -> str:
    """BUY when puts dominate (PCR >= 1.2) and price holds above VWAP; SELL when
    calls dominate (PCR <= 0.8) and price is below VWAP; else NEUTRAL."""
    if pcr is None or spot is None or vwap is None:
        return "—"
    above = spot >= vwap
    if pcr >= BULL_PCR and above:
        return "BUY"
    if pcr <= BEAR_PCR and not above:
        return "SELL"
    return "NEUTRAL"


def summarize(chain: pd.DataFrame, spot: float, vwap: float | None) -> dict:
    """Totals and PCRs for a (windowed or full) chain."""
    s = {
        "call_oi": int(chain["c_oi"].sum()), "put_oi": int(chain["p_oi"].sum()),
        "call_vol": int(chain["c_volume"].sum()), "put_vol": int(chain["p_volume"].sum()),
        "call_chg_oi": (float(chain["c_chg_oi"].sum())
                        if "c_chg_oi" in chain and chain["c_chg_oi"].notna().any() else None),
        "put_chg_oi": (float(chain["p_chg_oi"].sum())
                       if "p_chg_oi" in chain and chain["p_chg_oi"].notna().any() else None),
        "spot": spot, "vwap": vwap,
    }
    s["pcr_oi"] = _ratio(s["put_oi"], s["call_oi"])
    s["pcr_vol"] = _ratio(s["put_vol"], s["call_vol"])
    chg_pcr, s["chg_oi_label"], s["signal_basis"] = chg_oi_view(s["put_chg_oi"], s["call_chg_oi"])
    s["pcr_chg_oi"] = chg_pcr if chg_pcr is not None and math.isfinite(chg_pcr) and chg_pcr > 0 else None
    s["max_call_oi_strike"] = (float(chain.loc[chain["c_oi"].idxmax(), "strike"])
                               if s["call_oi"] else None)
    s["max_put_oi_strike"] = (float(chain.loc[chain["p_oi"].idxmax(), "strike"])
                              if s["put_oi"] else None)
    s["signal"] = signal(chg_pcr if chg_pcr is not None else s["pcr_vol"], spot, vwap)
    return s


def max_pain(chain: pd.DataFrame) -> float | None:
    """Strike where option holders' total intrinsic value at expiry is lowest."""
    if chain.empty or (chain["c_oi"].sum() + chain["p_oi"].sum()) == 0:
        return None
    k = chain["strike"].to_numpy()
    pain = [((x - k).clip(min=0) * chain["c_oi"]).sum()
            + ((k - x).clip(min=0) * chain["p_oi"]).sum() for x in k]
    return float(k[int(pd.Series(pain).idxmin())])


def vwap_proximity(spot: float | None, vwap: float | None, threshold_pct: float) -> dict | None:
    """Distance of price from VWAP; ``near`` when within ``threshold_pct`` %."""
    if not spot or not vwap:
        return None
    gap = (spot - vwap) / vwap * 100
    return {"gap_pct": gap, "near": abs(gap) <= threshold_pct,
            "side": "above" if gap >= 0 else "below"}


def vwap_today(intraday: pd.DataFrame) -> float | None:
    """VWAP of the latest session in an intraday OHLCV frame."""
    if intraday is None or intraday.empty or "Volume" not in intraday:
        return None
    idx = intraday.index
    last_day = idx[-1].date()
    day = intraday[[d.date() == last_day for d in idx]]
    vol = day["Volume"].astype(float)
    if vol.sum() <= 0:
        return None
    tp = (day["High"] + day["Low"] + day["Close"]).astype(float) / 3
    return float((tp * vol).sum() / vol.sum())


# ---------------------------------------------------------------- snapshots
def _key(ticker: str, expiry: str) -> str:
    return f"{ticker.upper().replace('^', '').replace('.', '_')}_{expiry}"


def now_market(market: str = "US") -> datetime:
    return datetime.now(NSE_TZ if market == "India" else MARKET_TZ)


def save_strike_snapshot(ticker: str, expiry: str, chain: pd.DataFrame,
                         when: datetime | None = None, root: Path = SNAPSHOT_DIR) -> None:
    """Keep the latest full-chain OI per market date (baseline for change in OI)."""
    when = when or now_market()
    root.mkdir(parents=True, exist_ok=True)
    chain[["strike", "c_oi", "p_oi"]].to_csv(
        root / f"{_key(ticker, expiry)}_{when:%Y-%m-%d}.csv", index=False)


def load_baseline(ticker: str, expiry: str, when: datetime | None = None,
                  root: Path = SNAPSHOT_DIR) -> tuple[pd.DataFrame | None, str | None]:
    """Most recent strike snapshot from a date BEFORE ``when`` (market time)."""
    when = when or now_market()
    today = f"{when:%Y-%m-%d}"
    files = sorted(p for p in root.glob(f"{_key(ticker, expiry)}_????-??-??.csv")
                   if p.stem[-10:] < today)
    if not files:
        return None, None
    return pd.read_csv(files[-1]), files[-1].stem[-10:]


def append_log(ticker: str, expiry: str, summary: dict, when: datetime | None = None,
               root: Path = SNAPSHOT_DIR) -> pd.DataFrame:
    """Append an intraday PCR row (deduplicated per minute) and return today's log."""
    when = when or now_market()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{_key(ticker, expiry)}_log.csv"
    row = {c: summary.get(c) for c in LOG_COLUMNS}
    row["time"] = when.strftime("%Y-%m-%d %H:%M")
    log = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.concat([log[log["time"] != row["time"]], pd.DataFrame([row])], ignore_index=True)
    log.to_csv(path, index=False)
    return log[log["time"].str.startswith(f"{when:%Y-%m-%d}")].reset_index(drop=True)


def load_log(ticker: str, expiry: str, root: Path = SNAPSHOT_DIR) -> pd.DataFrame:
    path = root / f"{_key(ticker, expiry)}_log.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=LOG_COLUMNS)
