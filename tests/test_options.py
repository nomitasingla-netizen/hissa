import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yfinance as yf
from streamlit.testing.v1 import AppTest

from core import options as opt


def _side(strikes, oi, vol):
    return pd.DataFrame({"strike": strikes, "lastPrice": [1.0] * len(strikes),
                         "openInterest": oi, "volume": vol,
                         "impliedVolatility": [0.3] * len(strikes)})


STRIKES = [90, 95, 100, 105, 110]
CHAIN = opt.merge_chain(_side(STRIKES, [10, 20, 30, 400, 50], [1, 2, 30, 40, 5]),
                        _side(STRIKES, [60, 300, 40, 20, 10], [6, 30, 60, 4, 1]))


class OptionChainTests(unittest.TestCase):
    def test_window_centres_on_atm_and_clips_at_edges(self):
        self.assertEqual(opt.strike_window(CHAIN, 101, 3)["strike"].tolist(), [95, 100, 105])
        self.assertEqual(opt.strike_window(CHAIN, 89, 3)["strike"].tolist(), [90, 95, 100])
        self.assertEqual(len(opt.strike_window(CHAIN, 100, 50)), 5)

    def test_atm_iv_averages_call_and_put(self):
        self.assertEqual(opt.atm_implied_volatility(CHAIN, 101), 30.0)
        no_iv = CHAIN.assign(c_iv=float("nan"), p_iv=float("nan"))
        self.assertIsNone(opt.atm_implied_volatility(no_iv, 101))

    def test_pcr_by_oi_and_volume_and_support_resistance(self):
        s = opt.summarize(opt.add_change_in_oi(CHAIN, None), 100, 99)
        self.assertEqual((s["pcr_oi"], s["pcr_vol"]), (round(430 / 510, 2), round(101 / 78, 2)))
        self.assertIsNone(s["pcr_chg_oi"])
        self.assertEqual((s["max_call_oi_strike"], s["max_put_oi_strike"]), (105, 95))
        self.assertEqual(s["signal"], "BUY")

    def test_pcr_zero_numerator_and_missing_denominator(self):
        no_put_volume = CHAIN.assign(p_volume=0)
        self.assertEqual(opt.summarize(no_put_volume, 100, 99)["pcr_vol"], 0.0)
        no_call_volume = CHAIN.assign(c_volume=0)
        self.assertIsNone(opt.summarize(no_call_volume, 100, 99)["pcr_vol"])

    def test_change_in_oi_uses_previous_session_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prev = CHAIN.assign(c_oi=CHAIN["c_oi"] - 5, p_oi=CHAIN["p_oi"] + 10)
            opt.save_strike_snapshot("SMH", "2026-12-18", prev, datetime(2026, 12, 3), root)
            opt.save_strike_snapshot("SMH", "2026-12-18", CHAIN, datetime(2026, 12, 4), root)
            base, date = opt.load_baseline("SMH", "2026-12-18", datetime(2026, 12, 4, 15), root)
            self.assertEqual(date, "2026-12-03")
            out = opt.add_change_in_oi(CHAIN, base)
            self.assertTrue((out["c_chg_oi"] == 5).all() and (out["p_chg_oi"] == -10).all())
            s = opt.summarize(out, 100, 101)
            # Calls added, puts cut: no ratio, but a bearish read that drives the signal.
            self.assertIsNone(s["pcr_chg_oi"])
            self.assertEqual(s["chg_oi_label"], "Calls added · puts cut")
            self.assertEqual((s["signal_basis"], s["signal"]), ("ΔOI", "SELL"))

    def test_change_in_oi_direction_when_one_side_unwinds(self):
        def chain(call_chg, put_chg):
            return CHAIN.assign(c_chg_oi=call_chg / 5, p_chg_oi=put_chg / 5)

        bullish = opt.summarize(chain(-2000, 3000), 100, 99)
        self.assertEqual((bullish["chg_oi_label"], bullish["signal"]), ("Puts added · calls cut", "BUY"))
        both_added = opt.summarize(chain(1000, 1500), 100, 99)
        self.assertEqual((both_added["pcr_chg_oi"], both_added["signal"]), (1.5, "BUY"))
        both_cut = opt.summarize(chain(-100, -300), 100, 99)
        self.assertEqual((both_cut["chg_oi_label"], both_cut["signal_basis"]), ("Both sides cut", "volume"))
        self.assertEqual(both_cut["signal"], "BUY")      # volume PCR 1.29 above VWAP

    def test_us_session_hours(self):
        et = opt.MARKET_TZ
        self.assertTrue(opt.us_session_is_open(datetime(2026, 12, 4, 9, 30, tzinfo=et)))
        self.assertFalse(opt.us_session_is_open(datetime(2026, 12, 4, 8, 0, tzinfo=et)))
        self.assertFalse(opt.us_session_is_open(datetime(2026, 12, 4, 16, 5, tzinfo=et)))
        self.assertFalse(opt.us_session_is_open(datetime(2026, 12, 5, 11, 0, tzinfo=et)))   # Saturday
        self.assertTrue(opt.us_session_is_open(datetime(2026, 12, 4, 15, 0, tzinfo=opt.NSE_TZ).replace(hour=21)))   # 21:00 IST = 10:30 ET

    def test_oi_reliability_guards_the_snapshot_baseline(self):
        self.assertTrue(opt.oi_is_reliable(CHAIN))
        self.assertFalse(opt.oi_is_reliable(CHAIN.assign(c_oi=0, p_oi=0)))
        self.assertFalse(opt.oi_is_reliable(CHAIN.assign(c_oi=1, p_oi=1)))

    def test_signal_needs_vwap_confirmation(self):
        self.assertEqual(opt.signal(1.5, 100, 99), "BUY")
        self.assertEqual(opt.signal(1.5, 98, 99), "NEUTRAL")
        self.assertEqual(opt.signal(0.6, 98, 99), "SELL")
        self.assertEqual(opt.signal(0.6, 100, 99), "NEUTRAL")
        self.assertEqual(opt.signal(None, 100, 99), "—")
        self.assertEqual(opt.signal(1.5, 100, None), "—")

    def test_nse_symbols_and_expiries(self):
        self.assertTrue(opt.is_nse_ticker("RELIANCE.NS"))
        self.assertTrue(opt.is_nse_ticker("BANKNIFTY"))
        self.assertEqual(opt.nse_symbol("^NSEI"), "NIFTY")
        self.assertFalse(opt.is_nse_ticker("SMH"))
        with patch.object(opt, "_nse_json", return_value={"expiryDates": [
                "29-Dec-2026", "08-Dec-2026", "bad", "08-Dec-2026"]}) as request:
            self.assertEqual(opt.nse_expiries("nifty.ns"), ("2026-12-08", "2026-12-29"))
            request.assert_called_once_with("/api/option-chain-contract-info", {"symbol": "NIFTY"})

    def test_nse_chain_preserves_exchange_oi_changes_and_iv_units(self):
        payload = {"records": {"timestamp": "04-Dec-2026 10:00:00", "underlyingValue": 100.25,
                   "data": [
                       {"expiryDates": "08-Dec-2026", "strikePrice": 100,
                        "CE": {"lastPrice": 3, "openInterest": 100, "changeinOpenInterest": -7,
                               "totalTradedVolume": 20, "impliedVolatility": 24},
                        "PE": {"lastPrice": 2, "openInterest": 200, "changeinOpenInterest": 30,
                               "totalTradedVolume": 40, "impliedVolatility": 16}},
                       {"expiryDates": "08-Dec-2026", "strikePrice": 105,
                        "PE": {"openInterest": 10, "totalTradedVolume": 1}},
                       {"expiryDates": "29-Dec-2026", "strikePrice": 110,
                        "CE": {"openInterest": 999}},
                   ]}}
        with patch.object(opt, "_nse_json", return_value=payload) as request:
            chain, spot, timestamp = opt.nse_option_chain("NIFTY", "2026-12-08")
            request.assert_called_once_with("/api/option-chain-v3", {
                "type": "Indices", "symbol": "NIFTY", "expiry": "08-Dec-2026"})
        self.assertEqual((spot, timestamp), (100.25, "04-Dec-2026 10:00:00"))
        self.assertEqual(chain["strike"].tolist(), [100, 105])
        row = chain.iloc[0]
        self.assertEqual((row["c_oi"], row["p_oi"], row["c_chg_oi"], row["p_chg_oi"]),
                         (100, 200, -7, 30))
        self.assertAlmostEqual(row["c_iv"], 0.24)
        self.assertAlmostEqual(row["p_iv"], 0.16)
        self.assertTrue(pd.isna(chain.iloc[1]["c_chg_oi"]))
        self.assertEqual(opt.atm_implied_volatility(chain, spot), 20.0)
        self.assertEqual(opt.summarize(chain, spot, None)["pcr_vol"], 2.05)
        payload["records"]["underlyingValue"] = -1
        payload["records"]["data"][0]["PE"]["underlyingValue"] = 100.25
        self.assertEqual(opt.parse_nse_option_chain(payload, "2026-12-08")[1], 100.25)
        with patch.object(opt, "_nse_json", return_value=payload) as request:
            opt.nse_option_chain("RELIANCE.NS", "2026-12-08")
            self.assertEqual(request.call_args.args[1]["type"], "Equity")
            self.assertEqual(request.call_args.args[1]["symbol"], "RELIANCE")

    def test_nse_vwap_fallback_and_session_freshness(self):
        stamp = "04-Dec-2026 10:00:00"
        with patch.object(opt, "_nse_json", return_value={
                "priceInfo": {"vwap": "1,330.25", "lastPrice": 1340}}):
            self.assertEqual(opt.nse_underlying_vwap("RELIANCE.NS", stamp), (1330.25, 1340))
        active = {"timestamp": stamp, "data": [{"symbol": "RELIANCE", "lastPrice": 1340,
                  "totalTradedVolumecsv": 100, "totalTradedValuecsv": 133_500}]}

        def fake_request(path, params):
            if path == "/api/quote-equity":
                raise opt.NSEOptionsError("quote unavailable")
            return active

        with patch.object(opt, "_nse_json", side_effect=fake_request) as request:
            self.assertEqual(opt.nse_underlying_vwap("RELIANCE.NS", stamp), (1335, 1340))
            self.assertEqual(opt.nse_underlying_vwap("RELIANCE.NS", "03-Dec-2026 10:00:00"),
                             (None, None))
            active["timestamp"] = "04-Dec-2026 09:30:00"
            self.assertEqual(opt.nse_underlying_vwap("RELIANCE.NS", stamp), (None, None))
            request.reset_mock()
            self.assertEqual(opt.nse_underlying_vwap("NIFTY", stamp), (None, None))
            request.assert_not_called()
        self.assertTrue(opt.nse_session_is_open(stamp, datetime(2026, 12, 4, 10, 5)))
        self.assertFalse(opt.nse_session_is_open(stamp, datetime(2026, 12, 4, 10, 20)))
        self.assertFalse(opt.nse_session_is_open(stamp, datetime(2026, 12, 4, 16, 0)))
        self.assertFalse(opt.nse_session_is_open(stamp, datetime(2026, 12, 7, 10, 0)))

    def test_nse_tab_uses_exchange_data_and_handles_unlisted_symbols(self):
        chain = CHAIN.assign(c_chg_oi=[-7, 1, 2, 3, 4], p_chg_oi=[30, 1, 2, 3, 4])

        def expiries(ticker):
            return () if "NIFTYBEES" in ticker else ("2026-12-08", "2026-12-29")

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with patch.object(opt, "nse_expiries", side_effect=expiries), \
             patch.object(opt, "nse_option_chain", return_value=(
                 chain, 100, "04-Dec-2026 10:00:00")) as fetch_chain, \
             patch.object(opt, "nse_underlying_vwap", return_value=(None, None)), \
             patch.object(opt, "load_log", return_value=pd.DataFrame(columns=opt.LOG_COLUMNS)), \
             patch.object(yf, "Ticker", side_effect=AssertionError("unexpected Yahoo call")) as yahoo:
            at = AppTest.from_file(str(app_path), default_timeout=120)
            at.session_state["opt_ticker"] = "NIFTY"
            at.session_state["opt_market"] = "Auto"
            at.session_state["opt_log"] = False
            at.run()
            self.assertFalse(at.exception, [exc.value for exc in at.exception])
            self.assertEqual(yahoo.call_count, 0)
            self.assertEqual(fetch_chain.call_args.args[0], "NIFTY")
            tab = at.tabs[0]
            self.assertTrue(any("Source: NSE" in caption.value for caption in tab.caption))
            metrics = {metric.label: metric.value for metric in tab.metric}
            self.assertEqual(metrics["PCR (Volume)"], "1.29")
            self.assertEqual(metrics["Option signal"], "—")
            self.assertIn(-7, tab.dataframe[0].value["Change in OI"].tolist())
            self.assertTrue(any("04-Dec-2026 10:00:00 IST" in text.value for text in tab.markdown))

            at.radio(key="opt_market").set_value("India (NSE)")
            at.text_input(key="opt_ticker").set_value("RELIANCE")
            at.run()
            self.assertFalse(at.exception, [exc.value for exc in at.exception])
            self.assertEqual(fetch_chain.call_args.args[0], "RELIANCE")
            self.assertEqual(yahoo.call_count, 0)

            at.radio(key="opt_market").set_value("Auto")
            at.run()
            self.assertFalse(at.exception, [exc.value for exc in at.exception])
            self.assertTrue(any("Source: NSE" in caption.value for caption in at.tabs[0].caption))
            self.assertEqual(yahoo.call_count, 1)
            at.text_input(key="opt_ticker").set_value("NIFTYBEES.NS")
            at.run()
            self.assertFalse(at.exception, [exc.value for exc in at.exception])
            self.assertTrue(any("No option expiries" in warning.value for warning in at.tabs[0].warning))
            self.assertEqual(yahoo.call_count, 1)

    def test_vwap_proximity_threshold_and_side(self):
        self.assertEqual(opt.vwap_proximity(100.1, 100, 0.15)["near"], True)
        self.assertEqual(opt.vwap_proximity(99.8, 100, 0.15)["near"], False)
        self.assertEqual(opt.vwap_proximity(99.9, 100, 0.15)["side"], "below")
        self.assertIsNone(opt.vwap_proximity(100, None, 0.15))

    def test_max_pain_and_intraday_log_dedupes_per_minute(self):
        self.assertEqual(opt.max_pain(CHAIN), 100)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s = {"spot": 100, "pcr_vol": 1.1, "signal": "NEUTRAL"}
            opt.append_log("SMH", "2026-12-18", s, datetime(2026, 12, 3, 15, 0), root)
            opt.append_log("SMH", "2026-12-18", s, datetime(2026, 12, 4, 10, 0), root)
            log = opt.append_log("SMH", "2026-12-18", {**s, "pcr_vol": 1.3},
                                 datetime(2026, 12, 4, 10, 0), root)
            self.assertEqual(log["pcr_vol"].tolist(), [1.3])
            self.assertEqual(len(opt.load_log("SMH", "2026-12-18", root)), 2)


if __name__ == "__main__":
    unittest.main()
