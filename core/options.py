"""Option-chain analytics: strike window, change in OI, PCR (OI & volume) and
an intraday snapshot log.

Yahoo Finance has no change-in-OI field, so it is computed from saved snapshots.
NSE supplies its own change in OI. Intraday history uses local snapshots.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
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
               "call_vol", "put_vol", "pcr_oi", "pcr_vol", "pcr_chg_oi", "signal", "bias_score"]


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


def oi_wall(chain: pd.DataFrame, spot: float | None, side: str) -> float | None:
    """Strike with the most open interest on the side of spot where it can act as a wall.

    Resistance is the largest call OI at or above spot; support is the largest put
    OI at or below spot. In-the-money OI (calls below spot, puts above) was opened
    when price was elsewhere and is not a level price still has to get through.
    Returns None when that side has no open interest.
    """
    if chain.empty or not spot:
        return None
    col = f"{side}_oi"
    otm = chain[chain["strike"] >= spot] if side == "c" else chain[chain["strike"] <= spot]
    if otm.empty or otm[col].sum() <= 0:
        return None
    return float(otm.loc[otm[col].idxmax(), "strike"])


def pcr_bias(pcr: float | None) -> str:
    """Options positioning on its own, without the VWAP condition: bullish when
    puts dominate (PCR >= 1.2), bearish when calls dominate (PCR <= 0.8), else sideways.
    Used when price is sitting on VWAP, where the VWAP side flips back and forth."""
    if pcr is None:
        return "sideways"
    if pcr >= BULL_PCR:
        return "bullish"
    if pcr <= BEAR_PCR:
        return "bearish"
    return "sideways"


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
    s["max_call_oi_strike"] = oi_wall(chain, spot, "c")
    s["max_put_oi_strike"] = oi_wall(chain, spot, "p")
    s["signal_pcr"] = chg_pcr if chg_pcr is not None else s["pcr_vol"]
    s["signal"] = signal(s["signal_pcr"], spot, vwap)
    s["bias"] = pcr_bias(s["signal_pcr"])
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


# ---------------------------------------------------------------- weekly range
WALL_MULT = 2.0      # a wall needs at least 2x the median open interest on its side
WALL_SHARE = 0.15    # ...and at least 15% of that side's largest strike near spot
                     # (5% let 3k-contract strikes count on BANKNIFTY's 25k-60k chain)
WALL_MIN_GAP = 0.0025  # a wall must be more than 0.25% from spot, not the ATM strike
PIN_MULT = 4.0       # both legs of a pin strike need at least 4x the median leg OI,
PIN_BALANCE = 0.6    # call and put OI within 60% of each other,
PIN_SHARE = 0.25     # and a combined OI of at least 25% of the busiest strike near spot
WEEK_DAYS = 7
NEAR_WINDOW = 0.10   # size tests against strikes within +/-10% of spot, so one huge
                     # far-away hedge doesn't make every nearby strike look small


def weekly_expiry(expiries, today: date, market: str = "US") -> tuple[str | None, bool]:
    """The expiry that covers the coming week, and whether it is a weekly one.

    Picks the latest expiry within the next 7 days (for US, preferring a Friday,
    where most open interest sits). When there is none, as for NSE stocks with
    monthly options only, falls back to the nearest expiry and returns False.
    Today's expiry is skipped: it has no week left to cover.
    """
    today_s = today.isoformat()
    upcoming = sorted(e for e in expiries if e > today_s)
    if not upcoming:
        return None, False
    horizon = (today + timedelta(days=WEEK_DAYS)).isoformat()
    within = [e for e in upcoming if e <= horizon]
    if not within:
        return upcoming[0], False
    if market != "India":
        fridays = [e for e in within if date.fromisoformat(e).weekday() == 4]
        if fridays:
            return fridays[-1], True
    return within[-1], True


def _near(chain: pd.DataFrame, spot: float | None) -> pd.DataFrame:
    """Strikes within NEAR_WINDOW of spot (the whole chain when spot is unknown or none are)."""
    if not spot:
        return chain
    near = chain[(chain["strike"] - spot).abs() <= NEAR_WINDOW * spot]
    return near if not near.empty else chain


def pin_strikes(chain: pd.DataFrame, spot: float | None = None) -> list[float]:
    """Strikes with large, matched call and put OI: usually one combined position
    (straddle, conversion) that pulls price near expiry rather than walls on one side."""
    legs = pd.concat([chain["c_oi"], chain["p_oi"]])
    legs = legs[legs > 0]
    if chain.empty or legs.empty:
        return []
    floor = PIN_MULT * float(legs.median())
    lo = chain[["c_oi", "p_oi"]].min(axis=1)
    hi = chain[["c_oi", "p_oi"]].max(axis=1)
    total = chain["c_oi"] + chain["p_oi"]
    near = _near(chain, spot)
    busiest = float((near["c_oi"] + near["p_oi"]).max())
    hit = chain[(lo >= floor) & (lo >= PIN_BALANCE * hi) & (total >= PIN_SHARE * busiest)]
    return [float(s) for s in hit["strike"]]


def oi_walls(chain: pd.DataFrame, spot: float, side: str,
             exclude=()) -> tuple[float | None, float | None]:
    """(nearest significant wall, largest wall) on one side of spot.

    Calls above spot are resistance, puts below are support. The nearest wall is
    the first strike moving away from spot whose OI is at least WALL_MULT x the
    median non-zero OI on that side and WALL_SHARE of its largest strike within
    NEAR_WINDOW of spot; the largest wall is simply the biggest bar,
    which on a wide chain is often a distant hedge rather than this week's level.
    """
    if chain.empty or not spot:
        return None, None
    col = f"{side}_oi"
    otm = chain[chain["strike"] >= spot] if side == "c" else chain[chain["strike"] <= spot]
    otm = otm[~otm["strike"].isin(list(exclude))
              & ((otm["strike"] - spot).abs() > WALL_MIN_GAP * spot)]   # skip the ATM strike
    nonzero = otm[col][otm[col] > 0]
    if nonzero.empty:
        return None, None
    major = float(otm.loc[otm[col].idxmax(), "strike"])
    ordered = otm.sort_values("strike", ascending=(side == "c"))
    near = _near(otm, spot)[col]
    floor = max(WALL_MULT * float(nonzero.median()),
                WALL_SHARE * float(near.max() if near.max() > 0 else nonzero.max()))
    strong = ordered[ordered[col] >= floor]
    nearest = float(strong["strike"].iloc[0]) if not strong.empty else None
    return nearest, major


def expiry_close(expiry: str, market: str = "US") -> datetime:
    day = date.fromisoformat(expiry)
    if market == "India":
        return datetime.combine(day, time(15, 30), NSE_TZ)
    return datetime.combine(day, time(16, 0), MARKET_TZ)


def expected_move(chain: pd.DataFrame, spot: float, expiry: str, now: datetime,
                  market: str = "US") -> dict:
    """Options-implied move to expiry.

    * IV move: spot x ATM IV x sqrt(time to expiry), about one standard deviation,
      so roughly a 68% chance of finishing inside it.
    * Straddle: ATM call + put price, what the market charges for the move. It is
      about 0.8 of the one-standard-deviation move.
    The band uses the IV move, or the straddle scaled up by 1.25 when IV is missing.
    """
    seconds = (expiry_close(expiry, market) - now).total_seconds()
    years = max(seconds, 6 * 3600) / (365 * 86400)
    iv = atm_implied_volatility(chain, spot)
    iv = iv if iv is not None and iv >= 1 else None
    iv_move = spot * iv / 100 * math.sqrt(years) if iv else None
    straddle = None
    if not chain.empty:
        row = chain.loc[(chain["strike"] - spot).abs().idxmin()]
        c, p = row.get("c_last"), row.get("p_last")
        if pd.notna(c) and pd.notna(p) and c > 0 and p > 0:
            straddle = float(c + p)
    band = iv_move if iv_move else (straddle * 1.25 if straddle else None)
    return {"iv": iv, "iv_move": iv_move, "straddle": straddle, "band": band,
            "basis": "IV" if iv_move else "straddle" if straddle else None,
            "days": seconds / 86400}


def weekly_range(chain: pd.DataFrame, spot: float, expiry: str, now: datetime,
                 market: str = "US") -> dict:
    """Support, resistance, pins and expected move for one expiry."""
    pins = pin_strikes(chain, spot)
    near_pins = [p for p in pins if abs(p - spot) / spot <= 0.15]
    sup, sup_major = oi_walls(chain, spot, "p", exclude=pins)
    res, res_major = oi_walls(chain, spot, "c", exclude=pins)
    move = expected_move(chain, spot, expiry, now, market)
    band = move["band"]
    low, high = (spot - band, spot + band) if band else (None, None)

    def row(level: str, strike: float | None, side: str, note: str) -> dict | None:
        if strike is None:
            return None
        hit = chain[chain["strike"] == strike].iloc[0]
        oi = int(hit["c_oi"] + hit["p_oi"]) if side == "both" else int(hit[f"{side}_oi"])
        chg_cols = ["c_chg_oi", "p_chg_oi"] if side == "both" else [f"{side}_chg_oi"]
        chg = (float(sum(hit[c] for c in chg_cols))
               if all(c in hit and pd.notna(hit[c]) for c in chg_cols) else None)
        inside = None if band is None else bool(low <= strike <= high)
        return {"Level": level, "Strike": strike, "OI": oi, "Change in OI": chg,
                "From spot %": (strike / spot - 1) * 100, "Inside expected move": inside,
                "Note": note}

    rows = [
        row("Resistance", res, "c", "Nearest call wall above spot"),
        row("Major resistance", res_major, "c", "Largest call OI above spot")
        if res_major != res else None,
        row("Support", sup, "p", "Nearest put wall below spot"),
        row("Major support", sup_major, "p", "Largest put OI below spot")
        if sup_major != sup else None,
        *[row("Pin", p, "both", "Matched call and put OI — pulls price near expiry, "
                                "not a wall") for p in near_pins],
    ]
    rows = [r for r in rows if r]
    # Range to watch: a wall when the options market expects price to reach it this
    # week, otherwise the edge of the expected move.
    if band is None:
        range_low, low_basis = sup, "put wall"
        range_high, high_basis = res, "call wall"
    else:
        inside_low = sup is not None and sup >= low
        inside_high = res is not None and res <= high
        range_low, low_basis = (sup, "put wall") if inside_low else (low, "expected move")
        range_high, high_basis = (res, "call wall") if inside_high else (high, "expected move")
    position = ((spot - range_low) / (range_high - range_low) * 100
                if range_low is not None and range_high is not None and range_high > range_low
                else None)
    return {"support": sup, "resistance": res, "support_major": sup_major,
            "resistance_major": res_major, "pins": near_pins, "move": move,
            "low": low, "high": high, "range_low": range_low, "range_high": range_high,
            "low_basis": low_basis, "high_basis": high_basis,
            "position_pct": position, "rows": rows}


def strike_markers(chain: pd.DataFrame, spot: float) -> list[dict]:
    """Strikes to highlight on an OI chart: pins, nearest walls and largest walls.

    Each item is {"strike", "kind", "label"} with kind one of pin, resistance,
    support, resistance_major, support_major. A strike that is both the nearest and
    the largest wall on its side gets one marker.
    """
    pins = pin_strikes(chain, spot)
    out = [{"strike": p, "kind": "pin", "label": "PIN"} for p in pins]
    for side, name, short in (("c", "resistance", "R"), ("p", "support", "S")):
        nearest, major = oi_walls(chain, spot, side, exclude=pins)
        if nearest is not None:
            out.append({"strike": nearest, "kind": name,
                        "label": f"{short} · largest" if nearest == major else short})
        if major is not None and major != nearest:
            out.append({"strike": major, "kind": f"{name}_major", "label": f"{short} largest"})
    return out


# ---------------------------------------------------------------- options bias
BIAS_WEIGHTS = {"pcr_oi": 0.35, "pcr_vol": 0.25, "pcr_chg_oi": 0.25, "vwap": 0.15}
BIAS_CUTOFF = 25     # score at or beyond +/-25 reads as bullish / bearish
PCR_SPAN = 0.4       # PCR 1.4 or more scores +1, 0.6 or less scores -1
# Minimum contracts near spot before a PCR reading counts. Below these, a single
# trade swings the ratio (e.g. NIFTYNXT50 with single-digit OI per strike).
BIAS_MIN_OI = 500
BIAS_MIN_VOLUME = 200
BIAS_MIN_CHG_OI = 100
CHG_OI_SPAN = 0.10   # net put-minus-call OI added worth 10% of near-spot OI scores +/-1


def near_spot_liquidity(chain: pd.DataFrame, spot: float, width: float) -> dict:
    """Total call+put OI, volume and |change in OI| at strikes within `width` of spot."""
    near = chain[(chain["strike"] - spot).abs() <= width]
    chg = 0.0
    if {"c_chg_oi", "p_chg_oi"}.issubset(near.columns):
        chg = float(near["c_chg_oi"].abs().sum() + near["p_chg_oi"].abs().sum())
    return {"oi": float(near["c_oi"].sum() + near["p_oi"].sum()),
            "volume": float(near["c_volume"].sum() + near["p_volume"].sum()),
            "chg_oi": chg}


def is_illiquid(chain: pd.DataFrame, spot: float, width: float) -> bool:
    return near_spot_liquidity(chain, spot, width)["oi"] < BIAS_MIN_OI


def _pcr_score(pcr: float | None) -> float | None:
    if pcr is None:
        return None
    if math.isinf(pcr):
        return 1.0
    return max(-1.0, min(1.0, (pcr - 1.0) / PCR_SPAN))


def _chg_oi_score(near: pd.DataFrame, near_oi: float) -> float | None:
    """Size-aware change-in-OI score.

    Net bullish flow = puts added minus calls added (put writing and call unwinding
    are bullish; call writing and put unwinding bearish), measured against the OI
    already near spot. A ratio alone can't do this: "puts added, calls cut" is an
    infinite PCR whether 50 or 50,000 contracts moved.
    """
    if not {"c_chg_oi", "p_chg_oi"}.issubset(near.columns) or near_oi <= 0:
        return None
    if not near["c_chg_oi"].notna().any():
        return None
    net = float(near["p_chg_oi"].sum() - near["c_chg_oi"].sum())
    return max(-1.0, min(1.0, net / (CHG_OI_SPAN * near_oi)))


def options_bias(chain: pd.DataFrame, spot: float, band: float | None = None,
                 vwap: float | None = None) -> dict:
    """Combine PCR readings near spot into one bullish/bearish score (-100..+100).

    Only strikes within the expected move (at least +/-2%, +/-5% when the move is
    unknown) are used, so distant tail hedges don't swamp the reading. Following
    the tab's signal, a put-heavy PCR reads bullish (put writers defending below)
    and a call-heavy one bearish. Components and weights:

    * PCR by OI (35%): where positions sit.
    * PCR by volume (25%): today's flow.
    * Change in OI (25%): net puts added minus calls added, scaled by the OI near
      spot (CHG_OI_SPAN), so a tiny shift can't score fully bullish or bearish.
    * Price vs VWAP (15%): whether price action agrees.

    Missing components are dropped and the rest re-weighted. This is a reading
    of options positioning, not a validated forecast.
    """
    width = max(band if band else 0.05 * spot, 0.02 * spot)
    near = chain[(chain["strike"] - spot).abs() <= width]
    pcr_oi = _ratio(near["p_oi"].sum(), near["c_oi"].sum())
    pcr_vol = _ratio(near["p_volume"].sum(), near["c_volume"].sum())
    chg = None
    if {"c_chg_oi", "p_chg_oi"}.issubset(near.columns) and near["c_chg_oi"].notna().any():
        chg, _, _ = chg_oi_view(float(near["p_chg_oi"].sum()), float(near["c_chg_oi"].sum()))
    liq = near_spot_liquidity(chain, spot, width)
    scores = {
        "pcr_oi": _pcr_score(pcr_oi) if liq["oi"] >= BIAS_MIN_OI else None,
        "pcr_vol": _pcr_score(pcr_vol) if liq["volume"] >= BIAS_MIN_VOLUME else None,
        "pcr_chg_oi": (_chg_oi_score(near, liq["oi"])
                       if liq["chg_oi"] >= BIAS_MIN_CHG_OI else None),
        "vwap": None if not vwap else (1.0 if spot >= vwap else -1.0),
    }
    if scores["pcr_oi"] is None:
        # Without enough open interest the options reading is noise; don't let
        # a thin volume or VWAP reading stand in for it.
        return {"score": None, "label": "Illiquid", "agree": 0, "used": 0,
                "scores": scores, "pcr_oi": pcr_oi, "pcr_vol": pcr_vol,
                "pcr_chg_oi": chg, "width": width, "liquidity": liq}
    used = {k: v for k, v in scores.items() if v is not None}
    if not used:
        return {"score": None, "label": "No data", "agree": 0, "used": 0, "scores": scores,
                "pcr_oi": pcr_oi, "pcr_vol": pcr_vol, "pcr_chg_oi": chg, "width": width,
                "liquidity": liq}
    weight = sum(BIAS_WEIGHTS[k] for k in used)
    score = round(100 * sum(BIAS_WEIGHTS[k] * v for k, v in used.items()) / weight)
    label = ("Bullish" if score >= BIAS_CUTOFF else "Bearish" if score <= -BIAS_CUTOFF
             else "Sideways")
    if label == "Sideways":
        agree = sum(1 for v in used.values() if abs(v) < 0.5)
    else:
        agree = sum(1 for v in used.values() if v * score > 0)
    return {"score": score, "label": label, "agree": agree, "used": len(used),
            "scores": scores, "pcr_oi": pcr_oi, "pcr_vol": pcr_vol, "pcr_chg_oi": chg,
            "width": width, "liquidity": liq}
