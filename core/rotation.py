"""ETF universe data and multi-timeframe sector-rotation analytics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
import io
import math
import re
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from . import indicators as ind

NSE_HOME = "https://www.nseindia.com"
NSE_ETF_PAGE = f"{NSE_HOME}/market-data/exchange-traded-funds-etf"
NSE_ETF_API = f"{NSE_HOME}/api/etf"
AMFI_REPORT_ROOT = "https://portal.amfiindia.com/AUMReport_Rpt_Po.aspx"
YAHOO_QUOTE = "https://finance.yahoo.com/quote/{}"
AMFI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": NSE_HOME + "/",
}


@dataclass(frozen=True)
class ETFSpec:
    market: str
    symbol: str
    bucket: str
    kind: str
    description: str
    aum_aliases: tuple[str, ...] = ()


class RotationDataError(RuntimeError):
    """A required live market-data source could not be read."""


US_BUCKETS: dict[str, tuple[str, ...]] = {
    "Large cap": ("VOO", "IVV", "SPY", "SPLG"),
    "Large-mid / Nasdaq": ("QQQ", "QQQM"),
    "Mid cap": ("IJH", "VO", "MDY"),
    "Small cap": ("IWM", "IJR", "VB", "AVUV"),
    "Banks / financials": ("XLF", "VFH"),
    "PSU / regional banks": ("KRE",),
    "Private banks": (),
    "Technology / IT": ("VGT", "XLK", "IYW", "FTEC"),
    "Semiconductors": ("SMH", "SOXX"),
    "Software": ("IGV",),
    "Communication": ("XLC", "VOX"),
    "Pharma / healthcare": ("XLV", "VHT"),
    "Biotech": ("IBB", "XBI"),
    "Auto / consumer discretionary": ("XLY", "VCR"),
    "FMCG / consumer staples": ("XLP", "VDC"),
    "Consumption": (),
    "Industrials / infrastructure": ("XLI", "VIS"),
    "Defence / aerospace": ("ITA",),
    "Homebuilders / realty": ("ITB", "XHB"),
    "Real estate": ("VNQ", "XLRE"),
    "Energy / oil & gas": ("XLE", "VDE", "XOP"),
    "Metals / materials": ("XLB", "VAW"),
    "Utilities / power": ("XLU", "VPU"),
    "PSU / CPSE": (),
    "Gold": ("GLD", "IAU", "GLDM", "AAAU"),
    "Silver": ("SLV",),
}

INDIA_BUCKETS: dict[str, tuple[str, ...]] = {
    "Large cap": ("SETFNIF50", "NIFTYBEES", "UTINIFTETF", "HDFCNIFETF"),
    "Large-mid / Nasdaq": ("JUNIORBEES", "SETFNN50"),
    "Mid cap": ("MID150BEES", "MIDCAPETF", "HDFCMID150"),
    "Small cap": ("HDFCSML250", "SMALLCAP"),
    "Banks / financials": ("BANKBEES", "SETFNIFBK", "BANKIETF"),
    "PSU / regional banks": ("PSUBNKBEES",),
    "Private banks": ("PVTBANIETF",),
    "Technology / IT": ("ITBEES", "ITIETF", "HDFCNIFIT"),
    "Semiconductors": (),
    "Software": (),
    "Communication": (),
    "Pharma / healthcare": ("PHARMABEES", "HEALTHIETF"),
    "Biotech": (),
    "Auto / consumer discretionary": ("AUTOBEES", "AUTOIETF"),
    "FMCG / consumer staples": ("FMCGIETF",),
    "Consumption": ("CONSUMBEES",),
    "Industrials / infrastructure": ("INFRABEES", "INFRAIETF"),
    "Defence / aerospace": ("MODEFENCE", "GROWWDEFNC"),
    "Homebuilders / realty": (),
    "Real estate": (),
    "Energy / oil & gas": ("OILIETF",),
    "Metals / materials": ("METALIETF",),
    "Utilities / power": ("CPSEETF",),
    "PSU / CPSE": ("CPSEETF", "ICICIB22"),
    "Gold": ("GOLDBEES", "SETFGOLD", "HDFCGOLD", "GOLDIETF"),
    "Silver": ("SILVERBEES", "SILVERIETF"),
}

_CAP_BUCKETS = {"Large cap", "Large-mid / Nasdaq", "Mid cap", "Small cap"}

_US_NAMES = {
    "XLK": "Technology Select Sector SPDR", "VGT": "Vanguard Information Technology",
    "IYW": "iShares U.S. Technology", "FTEC": "Fidelity MSCI Information Technology",
    "XLF": "Financial Select Sector SPDR", "VFH": "Vanguard Financials",
    "IYF": "iShares U.S. Financials", "FNCL": "Fidelity MSCI Financials",
    "XLE": "Energy Select Sector SPDR", "VDE": "Vanguard Energy",
    "IYE": "iShares U.S. Energy", "FENY": "Fidelity MSCI Energy",
    "XLV": "Health Care Select Sector SPDR", "VHT": "Vanguard Health Care",
    "IYH": "iShares U.S. Healthcare", "FHLC": "Fidelity MSCI Health Care",
    "XLI": "Industrial Select Sector SPDR", "VIS": "Vanguard Industrials",
    "IYJ": "iShares U.S. Industrials", "FIDU": "Fidelity MSCI Industrials",
    "XLY": "Consumer Discretionary Select Sector SPDR", "VCR": "Vanguard Consumer Discretionary",
    "IYC": "iShares U.S. Consumer Discretionary", "FDIS": "Fidelity MSCI Consumer Discretionary",
    "XLP": "Consumer Staples Select Sector SPDR", "VDC": "Vanguard Consumer Staples",
    "IYK": "iShares U.S. Consumer Staples", "FSTA": "Fidelity MSCI Consumer Staples",
    "XLU": "Utilities Select Sector SPDR", "VPU": "Vanguard Utilities",
    "IDU": "iShares U.S. Utilities", "FUTY": "Fidelity MSCI Utilities",
    "XLB": "Materials Select Sector SPDR", "VAW": "Vanguard Materials",
    "IYM": "iShares U.S. Materials", "FMAT": "Fidelity MSCI Materials",
    "XLRE": "Real Estate Select Sector SPDR", "VNQ": "Vanguard Real Estate",
    "IYR": "iShares U.S. Real Estate", "FREL": "Fidelity MSCI Real Estate",
    "XLC": "Communication Services Select Sector SPDR", "VOX": "Vanguard Communication Services",
    "IYZ": "iShares U.S. Telecommunications", "FCOM": "Fidelity MSCI Communication Services",
    "SMH": "VanEck Semiconductor", "SOXX": "iShares Semiconductor",
    "XSD": "SPDR S&P Semiconductor", "XBI": "SPDR S&P Biotech", "IBB": "iShares Biotechnology",
    "KRE": "SPDR S&P Regional Banking", "KBE": "SPDR S&P Bank",
    "IGV": "iShares Expanded Tech-Software Sector",
    "ITA": "iShares U.S. Aerospace & Defense",
    "ITB": "iShares U.S. Home Construction", "XHB": "SPDR S&P Homebuilders",
    "XOP": "SPDR S&P Oil & Gas Exploration & Production",
    "SPY": "SPDR S&P 500", "IVV": "iShares Core S&P 500", "VOO": "Vanguard S&P 500",
    "SPLG": "SPDR Portfolio S&P 500", "QQQ": "Invesco QQQ", "QQQM": "Invesco Nasdaq 100",
    "SPMO": "Invesco S&P 500 Momentum", "SCHD": "Schwab U.S. Dividend Equity",
    "VO": "Vanguard Mid-Cap", "IJH": "iShares Core S&P Mid-Cap",
    "MDY": "SPDR S&P MidCap 400", "SCHM": "Schwab U.S. Mid-Cap",
    "VB": "Vanguard Small-Cap", "IWM": "iShares Russell 2000",
    "IJR": "iShares Core S&P Small-Cap", "SCHA": "Schwab U.S. Small-Cap",
    "AVUV": "Avantis U.S. Small Cap Value", "GLD": "SPDR Gold Shares",
    "IAU": "iShares Gold Trust", "GLDM": "SPDR Gold MiniShares",
    "AAAU": "Goldman Sachs Physical Gold ETF",
    "SGOL": "abrdn Physical Gold Shares", "SLV": "iShares Silver Trust",
    "SIVR": "abrdn Physical Silver Shares",
}

_INDIA_ALIAS: dict[str, tuple[str, ...]] = {
    "NIFTYBEES": ("Nippon India ETF Nifty 50 BeES",),
    "SETFNIF50": ("SBI ETF Nifty 50",),
    "UTINIFTETF": ("UTI Nifty 50 ETF",),
    "HDFCNIFETF": ("HDFC Nifty 50 ETF",),
    "JUNIORBEES": ("Nippon India ETF Nifty Next 50 BeES",),
    "SETFNN50": ("SBI ETF Nifty Next 50",),
    "HDFCMID150": ("HDFC Nifty Midcap 150 ETF",),
    "HDFCNIFIT": ("HDFC Nifty IT ETF",),
    "BANKBEES": ("Nippon India ETF Nifty Bank BeES",),
    "SETFNIFBK": ("SBI ETF Nifty Bank",),
    "PVTBANIETF": ("ICICI Prudential Nifty Private Bank ETF",),
    "ITBEES": ("Nippon India ETF Nifty IT BeES",),
    "ITIETF": ("ICICI Prudential Nifty IT ETF",),
    "PHARMABEES": ("Nippon India ETF Nifty Pharma BeES",),
    "SILVERIETF": ("ICICI Prudential Silver ETF",),
    "PSUBNKBEES": ("Nippon India ETF Nifty PSU Bank BeES",),
    "AUTOBEES": ("Nippon India ETF Nifty Auto BeES",),
    "INFRABEES": ("Nippon India ETF Nifty Infrastructure BeES",),
    "CONSUMBEES": ("Nippon India ETF Nifty Consumption BeES",),
    "MID150BEES": ("Nippon India ETF Nifty Midcap 150 BeES",),
    "GOLDBEES": ("Nippon India ETF Gold BeES",),
    "SILVERBEES": ("Nippon India ETF Silver BeES",),
    "CPSEETF": ("Nippon India ETF Nifty CPSE",),
    "ICICIB22": ("ICICI Prudential BHARAT 22 ETF",),
    "OILIETF": ("ICICI Prudential Nifty Oil & Gas ETF",),
    "GROWWDEFNC": ("Groww Nifty India Defence ETF",),
    "FMCGIETF": ("ICICI Prudential Nifty FMCG ETF",),
    "METALIETF": ("ICICI Prudential Nifty Metal ETF",),
    "HEALTHIETF": ("ICICI Prudential Nifty Healthcare ETF",),
    "BANKIETF": ("ICICI Prudential Nifty Bank ETF",),
    "ITAXIS": ("Axis Nifty IT ETF",),
    "PHARMAIETF": ("ICICI Prudential Nifty Pharma ETF",),
    "AUTOIETF": ("ICICI Prudential Nifty Auto ETF",),
    "MIDCAPIETF": ("ICICI Prudential Nifty Midcap 150 ETF",),
    "SMALLIETF": ("ICICI Prudential Nifty Smallcap 250 ETF",),
    "PSUBNKIETF": ("ICICI Prudential Nifty PSU Bank ETF",),
    "HDFCGOLD": ("HDFC Gold ETF - Growth Option",),
    "SETFGOLD": ("SBI ETF Gold",),
    "GOLDIETF": ("ICICI Prudential Gold ETF",),
    "HDFCNIFTY": ("HDFC NIFTY 50 ETF",),
    "HDFCNIFBAN": ("HDFC NIFTY Bank ETF",),
    "HDFCSML250": ("HDFC NIFTY Smallcap 250 ETF - Growth Option",),
    "SBIGOLD": ("SBI Gold ETF",),
    "SBISILVER": ("SBI Silver ETF",),
    "SBINIFTY50": ("SBI Nifty 50 ETF",),
    "SBIBANKNIF": ("SBI Nifty Bank ETF",),
    "SBIIT": ("SBI Nifty IT ETF",),
    "SBIMID150": ("SBI Nifty Midcap 150 ETF",),
    "SBISMLETF": ("SBI Nifty Smallcap 250 ETF",),
    "TATAGOLD": ("Tata Gold ETF",),
    "TATSILV": ("Tata Silver ETF",),
    "SILVER1": ("Kotak Silver ETF",),
    "GOLDETF": ("Mirae Asset Gold ETF",),
    "BANKETF": ("Mirae Asset Nifty Bank ETF",),
    "MOSMALL250": ("Motilal Oswal Nifty Smallcap 250 ETF",),
    "MIDCAPETF": ("Mirae Asset Nifty Midcap 150 ETF",),
    "MID150CASE": ("Zerodha CASE Nifty Midcap 150 ETF",),
    "GOLDCASE": ("Zerodha CASE Gold ETF",),
    "SILVERCASE": ("Zerodha CASE Silver ETF",),
    "MOGOLD": ("Motilal Oswal Gold ETF",),
    "MOSILVER": ("Motilal Oswal Silver ETF",),
    "GOLDAXIS": ("Axis Gold ETF",),
    "SILVERAXIS": ("Axis Silver ETF",),
    "HDFCSILVER": ("HDFC Silver ETF",),
    "SILVERAG": ("Mirae Asset Silver ETF",),
    "GOLDADD": ("DSP Gold ETF",),
    "SILVERADD": ("DSP Silver ETF",),
    "MOREALTY": ("Motilal Oswal Nifty Realty ETF",),
    "MODEFENCE": ("Motilal Oswal Nifty India Defence ETF",),
    "MOM100": ("Motilal Oswal Nifty Midcap 100 ETF",),
}

_PROVIDER_HINTS = (
    (("Nippon India",), ("BEES",)),
    (("HDFC",), ("HDFC",)),
    (("ICICI Prudential",), ("ICICI", "IETF")),
    (("SBI",), ("SBI",)),
    (("Tata",), ("TATA", "TATSILV")),
    (("Motilal Oswal",), ("MOTILAL", "MOM", "MOS", "MO")),
    (("Zerodha",), ("CASE",)),
    (("DSP",), ("ADD",)),
    (("Axis",), ("AXIS",)),
    (("Mirae Asset",), ("MIRAE", "GOLDETF", "BANKETF", "SILVERAG")),
    (("SBI",), ("SB",)),
    (("UTI",), ("UTI", "BETA")),
    (("Groww",), ("GROWW",)),
    (("360 ONE",), ("360",)),
    (("Kotak",), ("KOTAK", "SILVER1")),
    (("Aditya Birla",), ("ABSL", "BSL")),
)

_SECTOR_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Financials", ("financial services", "financial")),
    ("Banks", ("bank", "banking")),
    ("Information Technology", ("information technology", "nifty it", "it index")),
    ("Health Care", ("healthcare", "health care", "health care index")),
    ("Pharma", ("pharma", "pharmaceutical")),
    ("Auto", ("auto", "automobile", "automotive")),
    ("FMCG", ("fmcg", "consumer staples")),
    ("Consumption", ("consumption", "consumer")),
    ("Metals", ("metal", "metals")),
    ("Infrastructure", ("infrastructure", "infra")),
    ("Real Estate", ("realty", "real estate")),
    ("Defence", ("defence", "defense")),
    ("Energy", ("energy", "oil and gas")),
    ("Media", ("media",)),
    ("Services", ("services",)),
)

_EXCLUDED_ASSETS = (
    "bond", "gilt", "government security", "treasury", "liquid", "debt",
    "target maturity", "inverse", "bear ", "short ", "leveraged", "2x", "3x",
)


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def classify_india_etf(symbol: str, assets: str) -> tuple[str, str] | None:
    """Map an NSE-listed ETF description to the requested rotation bucket."""
    symbol, description = str(symbol).upper(), str(assets or "").strip()
    text = f"{symbol} {description}".lower()
    if any(term in text for term in _EXCLUDED_ASSETS):
        return None
    if "silver" in text:
        return "Silver", "commodity"
    if "gold" in text:
        return "Gold", "commodity"
    if any(term in text for term in ("smallcap", "small cap")):
        return "Small-cap", "cap"
    if any(term in text for term in ("midcap", "mid cap", "mid-small")):
        return "Mid-cap", "cap"
    if any(term in text for term in ("nifty 50", "nifty 100", "nifty 500", "sensex", "largecap")):
        return "Large-cap / broad", "cap"
    for bucket, terms in _SECTOR_RULES:
        if any(term in description.lower() for term in terms):
            return bucket, "sector"
    return None


def us_universe(extra_tickers: dict[str, str] | None = None) -> list[ETFSpec]:
    """Build the configured U.S. ETF universe, retaining bucket order."""
    specs = [
        ETFSpec("US", ticker, bucket, "commodity" if bucket in ("Gold", "Silver")
                else "cap" if bucket in _CAP_BUCKETS
                else "sector", _US_NAMES.get(ticker, ticker))
        for bucket, tickers in US_BUCKETS.items() for ticker in tickers
    ]
    if extra_tickers:
        known = {spec.symbol for spec in specs}
        for ticker, name in extra_tickers.items():
            ticker = str(ticker).strip().upper()
            if ticker in known:
                continue
            bucket = next((b for b, ts in US_BUCKETS.items() if ticker in ts), None)
            if bucket:
                specs.append(ETFSpec(
                    "US", ticker, bucket,
                    "commodity" if bucket in ("Gold", "Silver") else
                    "cap" if bucket in _CAP_BUCKETS else "sector",
                    str(name),
                ))
                known.add(ticker)
    return specs


def india_universe(snapshot: pd.DataFrame) -> list[ETFSpec]:
    """Match configured India ETFs to the live NSE ETF quote snapshot."""
    if snapshot is None or snapshot.empty:
        return []
    records = {
        str(row.get("symbol", "")).strip().upper(): row
        for row in snapshot.to_dict("records")
    }
    specs = []
    for bucket, symbols in INDIA_BUCKETS.items():
        for symbol in symbols:
            row = records.get(symbol)
            if row is None:
                continue
            description = str(row.get("assets", "")).strip()
            if not description:
                description = _INDIA_ALIAS.get(symbol, (symbol,))[0]
            kind = ("commodity" if bucket in ("Gold", "Silver") else
                    "cap" if bucket in _CAP_BUCKETS else "sector")
            specs.append(ETFSpec(
                "India", symbol, bucket, kind, description,
                _INDIA_ALIAS.get(symbol, ()),
            ))
    return specs


def missing_india_symbols(snapshot: pd.DataFrame) -> list[tuple[str, str]]:
    """List configured India symbols absent from the latest NSE ETF snapshot."""
    present = (set(snapshot["symbol"].astype(str).str.strip().str.upper())
               if snapshot is not None and "symbol" in snapshot else set())
    return [(bucket, symbol) for bucket, symbols in INDIA_BUCKETS.items()
            for symbol in symbols if symbol not in present]


def fetch_india_etf_snapshot() -> dict:
    """Fetch NSE's live ETF quote, traded value, volume and published NAV table."""
    session = requests.Session()
    session.headers.update(AMFI_HEADERS)
    try:
        session.get(NSE_HOME, timeout=15)
        session.get(f"{NSE_HOME}/market-data/live-equity-market", timeout=15)
        response = session.get(NSE_ETF_API, timeout=20)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RotationDataError(f"NSE ETF market data unavailable: {exc}") from exc
    records = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise RotationDataError("NSE ETF market data returned no ETF records")
    frame = pd.DataFrame(records)
    for column in ("symbol", "assets"):
        if column not in frame:
            frame[column] = ""
    for column in ("ltP", "qty", "trdVal", "nav", "wkhi", "wklo"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
    if "series" in frame:
        frame = frame[frame["series"].astype(str).str.upper().eq("EQ")]
    return {"frame": frame.reset_index(drop=True),
            "timestamp": str(payload.get("timestamp") or ""),
            "nav_date": str(payload.get("navDate") or "")}


class _AMFIRowParser(HTMLParser):
    """Collect table rows from AMFI's scheme-wise AAUM report without extra deps."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "tr":
            self._row = []
        elif tag.lower() in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


def _quarter_starts(today: date) -> list[date]:
    current_month = ((today.month - 1) // 3) * 3 + 1
    current = pd.Timestamp(year=today.year, month=current_month, day=1)
    return [(current - pd.DateOffset(months=3 * n)).date() for n in range(1, 5)]


def _parse_amfi_rows(html: str) -> dict[str, float]:
    parser = _AMFIRowParser()
    parser.feed(html)
    result: dict[str, float] = {}
    for cells in parser.rows:
        if len(cells) < 3:
            continue
        name = cells[0].strip()
        normalized = _norm(name)
        if ("etf" not in normalized and "bees" not in normalized) or any(
            term in normalized for term in ("fundoffund", "fof", "mutualfundtotal", "grandtotal")
        ):
            continue
        try:
            # Scheme-wise AAUM is reported in rupees lakhs; convert to rupees crore.
            aum_crore = float(cells[1].replace(",", "")) / 100.0
        except (ValueError, IndexError):
            continue
        if math.isfinite(aum_crore) and aum_crore > 0:
            result[normalized] = aum_crore
    return result


def fetch_amfi_scheme_aum(today: date | None = None) -> dict:
    """Fetch the latest available official AMFI quarterly ETF scheme AAUM report."""
    today = today or date.today()
    session = requests.Session()
    session.headers.update(AMFI_HEADERS)
    errors = []
    for start in _quarter_starts(today):
        end = (pd.Timestamp(start) + pd.DateOffset(months=2)).date()
        month_name = pd.Timestamp(start).strftime("%B")
        quarter_label = f"{month_name} - {end.strftime('%B')} {end.year}"
        url = (
            f"{AMFI_REPORT_ROOT}?dtAUM={start:%d-%b-%Y}&mf=0&"
            f"qt={quote_plus(quarter_label)}&rpt=scwise"
        )
        try:
            response = session.get(url, timeout=35)
            response.raise_for_status()
            aum = _parse_amfi_rows(response.text)
        except (requests.RequestException, ValueError) as exc:
            errors.append(str(exc))
            continue
        if aum:
            return {"aum_crore": aum, "quarter": quarter_label, "url": url,
                    "error": ""}
    detail = errors[-1] if errors else "No scheme-wise ETF rows found"
    raise RotationDataError(f"AMFI scheme-wise AUM unavailable: {detail}")


def _provider_for(symbol: str) -> str | None:
    symbol = symbol.upper()
    for (provider,), prefixes in _PROVIDER_HINTS:
        if any(symbol.endswith(prefix) if prefix in ("BEES", "ADD", "BETA", "CASE", "IETF")
               else symbol.startswith(prefix) for prefix in prefixes):
            return provider
    if symbol in ("GOLDETF", "BANKETF", "SILVERAG"):
        return "Mirae Asset"
    if symbol in ("SILVER1",):
        return "Kotak"
    return None


def india_aum_for(spec: ETFSpec, aum_rows: dict[str, float]) -> tuple[float | None, str | None]:
    """Find one scheme's AAUM from exact aliases or issuer+index name matching."""
    for alias in spec.aum_aliases:
        key = _norm(alias)
        for name, value in aum_rows.items():
            if key in name:
                return value, name
    symbol = spec.symbol.removesuffix(".NS")
    provider = _provider_for(symbol)
    description = re.sub(
        r"\b(TRI|Total Return Index|Index|based on|based|domestic price of|domestic price|price of|the)\b",
        " ", spec.description, flags=re.IGNORECASE,
    )
    terms = [term for term in re.findall(r"[A-Za-z0-9]+", description.lower())
             if term not in {"nifty", "bse", "lbma", "daily", "spot", "fixing"}]
    matches = []
    for name, value in aum_rows.items():
        if provider and _norm(provider) not in name:
            continue
        if terms and not all(_norm(term) in name for term in terms):
            continue
        matches.append((value, name))
    if len(matches) == 1:
        return matches[0]
    # A ticker word is a useful exact match for newer ETFs not in the aliases.
    normalized_symbol = _norm(symbol)
    exact = [(value, name) for name, value in aum_rows.items()
             if normalized_symbol in name]
    if len(exact) == 1:
        return exact[0]
    return None, None


def fetch_yahoo_fund_snapshot(ticker: str) -> dict:
    """Get current Yahoo Finance fund metadata and quote for a U.S. ETF."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:
        return {"aum": None, "price": None, "volume": None, "error": str(exc)}
    aum = info.get("totalAssets") or info.get("netAssets")
    price = info.get("regularMarketPrice") or info.get("currentPrice") or info.get("previousClose")
    volume = info.get("regularMarketVolume") or info.get("volume")
    return {
        "aum": float(aum) if aum is not None else None,
        "price": float(price) if price is not None else None,
        "volume": float(volume) if volume is not None else None,
        "as_of": info.get("regularMarketTime"),
        "currency": info.get("currency") or "USD",
        "error": "" if aum is not None else "Yahoo Finance did not report fund AUM",
    }


def fetch_yahoo_fund_snapshots(tickers: list[str], workers: int = 8) -> dict[str, dict]:
    """Fetch per-fund Yahoo snapshots concurrently; failures remain explicit."""
    symbols = list(dict.fromkeys(tickers))
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(symbols)))) as executor:
        values = list(executor.map(fetch_yahoo_fund_snapshot, symbols))
    return dict(zip(symbols, values))


def history_symbol(symbol: str, market: str) -> str:
    """Use Yahoo's NSE exchange suffix without changing displayed ETF symbols."""
    return symbol if market != "India" or symbol.endswith(".NS") else f"{symbol}.NS"


def fetch_rotation_histories(tickers: list[str], batch_size: int = 80) -> dict[str, pd.DataFrame]:
    """Fetch five years of split/dividend-adjusted daily bars in Yahoo batches."""
    symbols = list(dict.fromkeys(tickers))
    output: dict[str, pd.DataFrame] = {}
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]
        try:
            data = yf.download(
                tickers=batch, period="5y", interval="1d", auto_adjust=True,
                progress=False, threads=True, group_by="ticker",
            )
        except Exception:
            continue
        if data is None or data.empty:
            continue
        for ticker in batch:
            if isinstance(data.columns, pd.MultiIndex):
                try:
                    if ticker in data.columns.get_level_values(0):
                        frame = data[ticker].copy()
                    elif ticker in data.columns.get_level_values(1):
                        frame = data.xs(ticker, axis=1, level=1).copy()
                    else:
                        continue
                except (KeyError, ValueError):
                    continue
            elif len(batch) == 1:
                frame = data.copy()
            else:
                continue
            if not {"Open", "High", "Low", "Close"}.issubset(frame.columns):
                continue
            if "Volume" not in frame:
                frame["Volume"] = np.nan
            frame = frame.dropna(subset=["High", "Low", "Close"])
            if not frame.empty:
                output[ticker] = frame
    return output


def _monthly(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.resample(pd.offsets.MonthEnd()).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Close"])


def _weekly(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.resample("W-FRI").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Close"])


def _check_score(checks: list[bool | None]) -> int:
    bullish = sum(value is True for value in checks)
    bearish = sum(value is False for value in checks)
    if bullish >= 2:
        return 1
    if bearish >= 2:
        return -1
    return 0


def _direction(value: float | None, threshold: float = 0.0) -> bool | None:
    if value is None or not math.isfinite(value):
        return None
    if value > threshold:
        return True
    if value < threshold:
        return False
    return None


def _relative_series(etf: pd.Series, benchmark: pd.Series) -> pd.Series:
    aligned = pd.concat([etf.rename("etf"), benchmark.rename("benchmark")], axis=1).dropna()
    if aligned.empty or (aligned["benchmark"] == 0).any():
        return pd.Series(dtype=float)
    return aligned["etf"] / aligned["benchmark"]


def timeframe_scores(daily: pd.DataFrame, benchmark_daily: pd.DataFrame) -> dict:
    """Calculate Y/M/W/D scores using the requested three-check majority rule."""
    empty = {"yearly": 0, "monthly": 0, "weekly": 0, "daily": 0}
    if daily is None or benchmark_daily is None or daily.empty or benchmark_daily.empty:
        return {**empty, "checks": {}}
    close = daily["Close"].astype(float).dropna()
    bench_close = benchmark_daily["Close"].astype(float).dropna()
    monthly, bench_monthly = _monthly(daily), _monthly(benchmark_daily)
    weekly, bench_weekly = _weekly(daily), _weekly(benchmark_daily)
    checks: dict[str, list[bool | None]] = {}

    # YEARLY: monthly chart; long trend, relative annual return, and SMA slope.
    yrel = _relative_series(monthly["Close"], bench_monthly["Close"])
    yearly_checks: list[bool | None] = [None, None, None]
    if len(monthly) >= 13:
        sma12 = monthly["Close"].rolling(12).mean()
        yearly_checks[0] = _direction(float(monthly["Close"].iloc[-1] - sma12.iloc[-1]))
        if len(yrel) >= 13:
            yearly_checks[1] = _direction(float(yrel.iloc[-1] / yrel.iloc[-13] - 1))
        yearly_checks[2] = _direction(float(sma12.iloc[-1] - sma12.iloc[-2]))
    checks["yearly"] = yearly_checks

    # MONTHLY: 10-month trend, 3-month relative return and monthly MACD.
    monthly_checks: list[bool | None] = [None, None, None]
    if len(monthly) >= 10:
        sma10 = monthly["Close"].rolling(10).mean()
        monthly_checks[0] = _direction(float(monthly["Close"].iloc[-1] - sma10.iloc[-1]))
    if len(yrel) >= 4:
        monthly_checks[1] = _direction(float(yrel.iloc[-1] / yrel.iloc[-4] - 1))
    if len(monthly) >= 35:
        line, signal, _ = ind.macd(monthly["Close"].astype(float))
        monthly_checks[2] = _direction(float(line.iloc[-1] - signal.iloc[-1]))
    checks["monthly"] = monthly_checks

    # WEEKLY: close vs both SMAs is one check; MACD and relative-strength trend.
    weekly_checks: list[bool | None] = [None, None, None]
    if len(weekly) >= 30:
        sma10 = weekly["Close"].rolling(10).mean().iloc[-1]
        sma30 = weekly["Close"].rolling(30).mean().iloc[-1]
        price = float(weekly["Close"].iloc[-1])
        weekly_checks[0] = True if price > sma10 and price > sma30 else (
            False if price < sma10 and price < sma30 else None)
        line, signal, _ = ind.macd(weekly["Close"].astype(float))
        weekly_checks[1] = _direction(float(line.iloc[-1] - signal.iloc[-1]))
        wrel = _relative_series(weekly["Close"], bench_weekly["Close"])
        if len(wrel) >= 10:
            rel_sma10 = wrel.rolling(10).mean().iloc[-1]
            weekly_checks[2] = _direction(float(wrel.iloc[-1] - rel_sma10))
    checks["weekly"] = weekly_checks

    # DAILY: close vs both SMAs is one check; MACD and RSI complete the trio.
    daily_checks: list[bool | None] = [None, None, None]
    if len(close) >= 50:
        sma20 = close.rolling(20).mean().iloc[-1]
        sma50 = close.rolling(50).mean().iloc[-1]
        price = float(close.iloc[-1])
        daily_checks[0] = True if price > sma20 and price > sma50 else (
            False if price < sma20 and price < sma50 else None)
        line, signal, _ = ind.macd(close)
        daily_checks[1] = _direction(float(line.iloc[-1] - signal.iloc[-1]))
        rsi = float(ind.rsi(close, 14).iloc[-1])
        daily_checks[2] = True if rsi > 50 else False if rsi < 50 else None
    checks["daily"] = daily_checks

    return {
        "yearly": _check_score(yearly_checks), "monthly": _check_score(monthly_checks),
        "weekly": _check_score(weekly_checks), "daily": _check_score(daily_checks),
        "checks": checks,
    }


def _quadrant(daily: pd.DataFrame, benchmark_daily: pd.DataFrame) -> dict:
    weekly, bench_weekly = _weekly(daily), _weekly(benchmark_daily)
    rs = _relative_series(weekly["Close"], bench_weekly["Close"])
    if len(rs) < 15:
        return {"quadrant": "Unavailable", "rs_ratio": None, "rs_momentum": None}
    ratio_series = rs / rs.rolling(10).mean()
    ratio = float(ratio_series.iloc[-1])
    momentum = float(ratio_series.iloc[-1] / ratio_series.iloc[-5] - 1)
    strong = ratio > 1.0
    improving = momentum > 0.0
    quadrant = (
        "LEADING" if strong and improving else
        "WEAKENING" if strong and not improving else
        "IMPROVING" if not strong and improving else "LAGGING"
    )
    return {"quadrant": quadrant, "rs_ratio": ratio, "rs_momentum": momentum}


def _levels(daily: pd.DataFrame, price: float, currency: str) -> dict:
    frame = daily.tail(756)
    close = frame["Close"].astype(float)
    high = frame["High"].astype(float)
    low = frame["Low"].astype(float)
    atr = float(ind.atr(high, low, close, 14).iloc[-1])
    ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
    supports = [float(low.iloc[i]) for i in range(3, len(low) - 3)
                if low.iloc[i] == low.iloc[i - 3:i + 4].min() and low.iloc[i] < price]
    resistances = [float(high.iloc[i]) for i in range(3, len(high) - 3)
                   if high.iloc[i] == high.iloc[i - 3:i + 4].max() and high.iloc[i] > price]
    supports.extend(value for value in (ma50, ma200) if value is not None and math.isfinite(value) and value < price)
    resistances.extend(value for value in (ma50, ma200) if value is not None and math.isfinite(value) and value > price)
    step = (0.5 if price < 10 else 1.0 if price < 100 else 5.0 if price < 500
            else 10.0 if price < 1000 else 50.0 if currency == "INR" else 25.0)
    nearest_round = round(price / step) * step
    if nearest_round < price:
        supports.append(nearest_round)
    elif nearest_round > price:
        resistances.append(nearest_round)

    def distinct(values, reverse):
        ordered = sorted((v for v in values if math.isfinite(v)), reverse=reverse)
        chosen = []
        min_gap = max(atr * 0.5, price * 0.002)
        for value in ordered:
            if all(abs(value - old) >= min_gap for old in chosen):
                chosen.append(value)
            if len(chosen) == 2:
                break
        return chosen

    lower = distinct(supports, True)
    upper = distinct(resistances, False)
    return {
        "support1": lower[0] if lower else None,
        "support2": lower[1] if len(lower) > 1 else None,
        "resistance1": upper[0] if upper else None,
        "resistance2": upper[1] if len(upper) > 1 else None,
        "buy": round(lower[0] * 1.01, 2) if lower else None,
        "target": round(upper[0] * 0.99, 2) if upper else None,
        "stop": lower[1] if len(lower) > 1 else None,
        "atr": atr,
    }


def stretch_state(daily: pd.DataFrame, weekly: pd.DataFrame,
                  kind: str = "sector") -> dict:
    """Measure 200-DMA gap z-score, 52-week drawdown, weekly RSI and extension."""
    close = daily["Close"].astype(float).dropna()
    high = daily["High"].astype(float).dropna()
    if len(close) < 252 or weekly is None or len(weekly) < 15:
        return {"stretch": "Unavailable", "z": None, "from_high_pct": None,
                "weekly_rsi": None, "price_vs_20_atr": None,
                "overextended": False, "deep_dip": False}
    sma200 = close.rolling(200).mean()
    gap = close / sma200 - 1
    gap_window = gap.dropna().tail(756)
    gap_mean = float(gap_window.mean()) if not gap_window.empty else float("nan")
    gap_std = float(gap_window.std(ddof=0)) if len(gap_window) > 1 else float("nan")
    z = ((float(gap.iloc[-1]) - gap_mean) / gap_std
         if gap_std and math.isfinite(gap_std) else None)
    high52 = float(high.tail(252).max())
    from_high = (float(close.iloc[-1]) / high52 - 1) * 100 if high52 else None
    weekly_rsi = float(ind.rsi(weekly["Close"].astype(float), 14).iloc[-1])
    sma20 = close.rolling(20).mean()
    atr14 = ind.atr(daily["High"].astype(float), daily["Low"].astype(float), close, 14)
    price_vs_20_atr = ((float(close.iloc[-1]) - float(sma20.iloc[-1])) / float(atr14.iloc[-1])
                       if float(atr14.iloc[-1]) > 0 else None)
    extended = ((z is not None and z >= 2) or weekly_rsi >= 75
                or (price_vs_20_atr is not None and price_vs_20_atr > 3))
    dip_limit = -12.0 if kind in ("broad", "commodity") else -20.0
    deep_dip = ((z is not None and z <= -2) or
                (from_high is not None and from_high <= dip_limit) or weekly_rsi <= 30)
    stretched = z is not None and 1.5 <= z < 2
    state = ("OVER-EXTENDED" if extended else "DEEP DIP" if deep_dip else
             "STRETCHED" if stretched else "NORMAL")
    return {"stretch": state, "z": z, "from_high_pct": from_high,
            "weekly_rsi": weekly_rsi, "price_vs_20_atr": price_vs_20_atr,
            "overextended": bool(extended), "deep_dip": bool(deep_dip)}


def analyze_etf(daily: pd.DataFrame, benchmark_daily: pd.DataFrame, price: float,
                kind: str = "sector", market: str = "US",
                end_offset: int = 0) -> dict:
    """Compose timeframe score, quadrant, stretch, levels and last-week state."""
    if daily is None or benchmark_daily is None or daily.empty or benchmark_daily.empty:
        return {}
    if end_offset:
        daily = daily.iloc[:-end_offset] if len(daily) > end_offset else daily.iloc[:0]
        benchmark_daily = (benchmark_daily.iloc[:-end_offset]
                           if len(benchmark_daily) > end_offset else benchmark_daily.iloc[:0])
    if daily.empty or benchmark_daily.empty:
        return {}
    timeframe = timeframe_scores(daily, benchmark_daily)
    composite = composite_score(timeframe)
    if composite >= 0.6:
        label = "Strong Bullish"
    elif composite >= 0.2:
        label = "Bullish"
    elif composite <= -0.6:
        label = "Strong Bearish"
    elif composite <= -0.2:
        label = "Bearish"
    else:
        label = "Neutral"
    weekly = _weekly(daily)
    quadrant = _quadrant(daily, benchmark_daily)
    stretch_kind = ("broad" if kind == "broad" else
                    "commodity" if kind == "commodity" else "sector")
    stretch = stretch_state(daily, weekly, stretch_kind)
    levels = _levels(daily, price, "INR" if market == "India" else "USD")
    return {
        **timeframe, "composite": composite, "label": label,
        **quadrant, **stretch, **levels,
        "as_of": pd.Timestamp(daily.index[-1]).strftime("%Y-%m-%d"),
        "relative_strength": _relative_series(weekly["Close"],
                                               _weekly(benchmark_daily)["Close"]),
    }


TREND_LOOKBACK = 10   # sessions searched for the latest trend flip
TREND_SIDE_CUTOFF = 0.2


def composite_score(scores: dict) -> float:
    """Weighted Y/M/W/D composite used by analyze_etf."""
    return round(0.20 * scores["yearly"] + 0.30 * scores["monthly"]
                 + 0.30 * scores["weekly"] + 0.20 * scores["daily"], 2)


def _trend_side(composite: float) -> str:
    if composite >= TREND_SIDE_CUTOFF:
        return "bull"
    if composite <= -TREND_SIDE_CUTOFF:
        return "bear"
    return "neutral"


TREND_CHANGE_RANK = {
    "🟢 Bearish → Bullish": 0,
    "🟢 Neutral → Bullish": 1,
    "🔴 Bullish → Bearish": 2,
    "🔴 Neutral → Bearish": 3,
    "🟡 Bearish → Neutral": 4,
    "🟡 Bullish → Neutral": 5,
    "↗ Improving (no flip yet)": 6,
    "↘ Weakening (no flip yet)": 7,
}
TREND_SWING = 0.4     # 1-week composite move that counts as improving/weakening


def trend_change(daily: pd.DataFrame, benchmark_daily: pd.DataFrame,
                 current_composite: float, sessions: int = TREND_LOOKBACK) -> dict:
    """Find the most recent flip of the composite trend side in the last `sessions`.

    The composite is recomputed as it stood 1..sessions trading days ago. A flip is
    a change of side (bullish ≥ +0.2, bearish ≤ −0.2, neutral between); passing
    through neutral still counts as Bearish → Bullish if the prior side was bearish.
    """
    history = [current_composite]
    for offset in range(1, sessions + 1):
        if len(daily) <= offset + 260 or len(benchmark_daily) <= offset:
            break
        scores = timeframe_scores(daily.iloc[:-offset], benchmark_daily.iloc[:-offset])
        history.append(composite_score(scores))
    side_now = _trend_side(current_composite)
    week_ago = history[5] if len(history) > 5 else history[-1]
    result = {"change": "", "sessions_ago": None, "composite_week_ago": week_ago,
              "composite_delta": round(current_composite - week_ago, 2),
              "composite_before": None,
              "rank": len(TREND_CHANGE_RANK)}
    flip_at = next((i for i in range(1, len(history))
                    if _trend_side(history[i]) != side_now), None)
    if flip_at is None:
        if result["composite_delta"] >= TREND_SWING and side_now != "bull":
            change = "↗ Improving (no flip yet)"
        elif result["composite_delta"] <= -TREND_SWING and side_now != "bear":
            change = "↘ Weakening (no flip yet)"
        else:
            return result
        result.update(change=change, rank=TREND_CHANGE_RANK[change])
        return result
    # Side before the flip; skip a neutral pause to find a real bear↔bull reversal.
    before = [_trend_side(value) for value in history[flip_at:]]
    if side_now == "neutral":
        prior = before[0]
    else:
        prior = next((side for side in before if side != "neutral"), "neutral")
        if prior == side_now:      # bull → neutral → bull is only a neutral pause
            prior = "neutral"
    names = {"bull": "Bullish", "bear": "Bearish", "neutral": "Neutral"}
    colour = {"bull": "🟢", "bear": "🔴", "neutral": "🟡"}[side_now]
    change = f"{colour} {names[prior]} → {names[side_now]}"
    result.update(change=change, sessions_ago=flip_at - 1,
                  composite_before=history[flip_at],
                  rank=TREND_CHANGE_RANK.get(change, len(TREND_CHANGE_RANK)))
    return result


CONFIRM_SESSIONS = 1   # backtest: a flip that holds one more close is the entry


def benchmark_uptrend(benchmark_daily: pd.DataFrame) -> bool | None:
    """Benchmark close above its 50-day average (None if too little history)."""
    close = benchmark_daily["Close"].astype(float).dropna()
    if len(close) < 50:
        return None
    return bool(close.iloc[-1] > close.tail(50).mean())


def entry_status(change: str, sessions_ago: int | None,
                 bench_up: bool | None = None, benchmark: str = "SPY") -> str:
    """Turn a trend flip into an entry/exit instruction.

    Rules follow a one-year backtest of every flip in the US/India universe:
    - Bearish → Bullish: entering one close after the flip had the best average
      10-session return; waiting longer gave up more than it saved. The edge was
      small (54% wins, +0.6% avg vs +0.3% for any random day).
    - US bullish flips while SPY was below its 50-DMA lost money; India's did not.
    - Bearish flips only worked as exits when the benchmark was below its 50-DMA;
      in a rising market they mostly reversed.
    - Neutral → Bullish had no edge.
    """
    if change == "🟢 Bearish → Bullish":
        if sessions_ago is None or sessions_ago < CONFIRM_SESSIONS:
            status = "⏳ Flipped today — enter only if it is still bullish at the next close"
        elif sessions_ago == CONFIRM_SESSIONS:
            status = "✅ Confirmed — entry at today's close"
        else:
            status = (f"🕒 Late — confirmed {sessions_ago - CONFIRM_SESSIONS} sessions ago; "
                      "buy only on a pullback to the Buy level")
        if bench_up is False and benchmark == "SPY":
            status = (f"⛔ Skip — {benchmark} is below its 50-DMA; US bullish flips "
                      "lost money in that regime")
        return status
    if change == "🟢 Neutral → Bullish":
        return "👀 Watch only — Neutral → Bullish had no edge in the backtest"
    if change in ("🔴 Neutral → Bearish", "🔴 Bullish → Bearish"):
        if bench_up is not False:
            return (f"⚠️ Tighten stop — {benchmark} is in an uptrend; bearish flips "
                    "mostly reversed then")
        if sessions_ago is None or sessions_ago < CONFIRM_SESSIONS:
            return "⚠️ Exit if still bearish at the next close"
        return "🚪 Exit confirmed"
    if change.startswith(("↗", "↘")):
        return "👀 Early warning — no flip yet"
    if change.startswith("🟡"):
        return "Neutral — no trade"
    return ""


def rotation_action(row: dict) -> str:
    """Apply the requested composite/quadrant/stretch action matrix."""
    label, quadrant = row.get("label"), row.get("quadrant")
    stretch, yearly = row.get("stretch"), row.get("yearly")
    if quadrant == "WEAKENING" and stretch == "OVER-EXTENDED":
        return "TAKE PROFITS — rotation out"
    if label in ("Strong Bullish", "Bullish") and stretch == "OVER-EXTENDED":
        return "HOLD / TRIM 1/3 — no chase"
    if label in ("Strong Bullish", "Bullish") and stretch == "NORMAL":
        return "OVERWEIGHT — buy pullbacks"
    if label == "Neutral" and quadrant == "IMPROVING":
        return "WATCHLIST — starter 1/3"
    if label in ("Bearish", "Strong Bearish") and stretch == "DEEP DIP" and yearly == 1:
        return "ACCUMULATE — 30/30/40 near support"
    if label in ("Bearish", "Strong Bearish") and yearly == -1:
        return "AVOID / UNDERWEIGHT — exit bounces"
    if stretch == "STRETCHED":
        return "HOLD — stretched; wait for pullback"
    return "WAIT — mixed signals"
