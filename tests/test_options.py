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

    def test_oi_walls_ignore_in_the_money_strikes(self):
        # Chart 1 shape: the biggest call OI sits below spot and the biggest put OI above it.
        strikes = [427.5, 432.5, 440, 442.5, 447.5]
        chain = opt.merge_chain(_side(strikes, [700, 5, 110, 20, 120], [1] * 5),
                                _side(strikes, [55, 75, 25, 530, 215], [1] * 5))
        s = opt.summarize(chain, 440, None)
        self.assertEqual((s["max_call_oi_strike"], s["max_put_oi_strike"]), (447.5, 432.5))
        no_otm_calls = chain.assign(c_oi=[700, 5, 0, 0, 0])
        self.assertIsNone(opt.oi_wall(no_otm_calls, 441, "c"))
        self.assertIsNone(opt.oi_wall(chain, None, "p"))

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

    def test_pcr_bias_colours_the_browser_tab(self):
        self.assertEqual([opt.pcr_bias(p) for p in (1.2, float("inf"), 0.8, 0.0, 1.0, None)],
                         ["bullish", "bullish", "bearish", "bearish", "sideways", "sideways"])
        s = opt.summarize(CHAIN, 100, 99)
        self.assertEqual((s["signal_pcr"], s["bias"]), (s["pcr_vol"], "bullish"))

    def _wide_chain(self):
        # Shaped like a real 70-strike chain: thin OI near spot, a matched call/put
        # block at 450, distant tail hedges at 370 and covered calls at 485.
        strikes = [float(x) for x in range(360, 505, 5)]
        c = {k: (5 if k < 440 else 10) for k in strikes}
        p = {k: (5 if k > 450 else 30) for k in strikes}
        p.update({370: 4650, 380: 770, 425: 310, 435: 290, 440: 190, 450: 2418})
        c.update({440: 260, 450: 2350, 470: 330, 485: 2500})
        return pd.DataFrame({"strike": strikes, "c_oi": [c[k] for k in strikes],
                             "p_oi": [p[k] for k in strikes], "c_volume": 0, "p_volume": 0,
                             "c_iv": 0.30, "p_iv": 0.30, "c_last": 4.0, "p_last": 4.2})

    def test_weekly_expiry_prefers_friday_within_a_week(self):
        exp = ["2026-12-04", "2026-12-07", "2026-12-09", "2026-12-11", "2026-12-14", "2026-12-18"]
        self.assertEqual(opt.weekly_expiry(exp, datetime(2026, 12, 5).date()), ("2026-12-11", True))
        self.assertEqual(opt.weekly_expiry(exp, datetime(2026, 12, 11).date()), ("2026-12-18", True))
        self.assertEqual(opt.weekly_expiry(["2026-12-29", "2027-01-26"], datetime(2026, 12, 5).date(),
                                           "India"), ("2026-12-29", False))
        self.assertEqual(opt.weekly_expiry(["2026-12-01"], datetime(2026, 12, 5).date()), (None, False))

    def test_walls_skip_pins_atm_and_tiny_strikes(self):
        ch = self._wide_chain()
        self.assertEqual(opt.pin_strikes(ch), [450.0])
        self.assertEqual(opt.oi_walls(ch, 440.3, "c", exclude=[450.0]), (470.0, 485.0))
        self.assertEqual(opt.oi_walls(ch, 440.3, "p", exclude=[450.0]), (435.0, 370.0))
        self.assertEqual(opt.oi_walls(ch.assign(c_oi=0), 440.3, "c"), (None, None))

    def test_far_hedge_does_not_hide_nearby_pin_or_walls(self):
        # A put block 20% below spot, far bigger than anything near it (as on the live chain).
        ch = self._wide_chain()
        ch = pd.concat([ch, pd.DataFrame({"strike": [350.0], "c_oi": [0], "p_oi": [29000],
                                          "c_volume": 0, "p_volume": 0, "c_iv": 0.3, "p_iv": 0.3,
                                          "c_last": 0.1, "p_last": 0.1})]).sort_values("strike")
        ch = ch.reset_index(drop=True)
        self.assertEqual(opt.pin_strikes(ch, 440.3), [450.0])
        markers = {m["kind"]: (m["strike"], m["label"]) for m in opt.strike_markers(ch, 440.3)}
        self.assertEqual(markers["pin"], (450.0, "PIN"))
        self.assertEqual(markers["support"], (435.0, "S"))
        self.assertEqual(markers["support_major"], (350.0, "S largest"))
        self.assertEqual(markers["resistance"], (470.0, "R"))
        self.assertEqual(markers["resistance_major"], (485.0, "R largest"))

    def test_weekly_range_uses_walls_inside_the_expected_move(self):
        now = datetime(2026, 12, 7, 10, 0, tzinfo=opt.MARKET_TZ)
        wr = opt.weekly_range(self._wide_chain(), 440.3, "2026-12-11", now)
        mv = wr["move"]
        self.assertEqual(mv["basis"], "IV")
        self.assertAlmostEqual(mv["band"], 440.3 * 0.30 * ((4 * 86400 + 6 * 3600) / (365 * 86400)) ** 0.5)
        self.assertEqual(mv["straddle"], 8.2)
        self.assertEqual((wr["range_low"], wr["low_basis"]), (435.0, "put wall"))
        self.assertEqual(wr["high_basis"], "expected move")       # 470 lies beyond the move
        self.assertAlmostEqual(wr["range_high"], 440.3 + mv["band"])
        self.assertEqual(wr["pins"], [450.0])
        levels = {r["Level"]: r for r in wr["rows"]}
        self.assertEqual(levels["Major support"]["Strike"], 370.0)
        self.assertFalse(levels["Major support"]["Inside expected move"])
        self.assertEqual(levels["Pin"]["OI"], 2350 + 2418)

    def test_expected_move_falls_back_to_straddle(self):
        ch = self._wide_chain().assign(c_iv=float("nan"), p_iv=float("nan"))
        mv = opt.expected_move(ch, 440.3, "2026-12-11", datetime(2026, 12, 7, 10, tzinfo=opt.MARKET_TZ))
        self.assertEqual((mv["basis"], mv["band"]), ("straddle", 8.2 * 1.25))

    def test_options_bias_combines_pcr_readings_near_spot(self):
        def chain(c_oi, p_oi, c_vol, p_vol):
            strikes = [430.0, 435.0, 440.0, 445.0, 450.0, 300.0]
            return pd.DataFrame({"strike": strikes, "c_oi": c_oi + [0], "p_oi": p_oi + [99999],
                                 "c_volume": c_vol + [0], "p_volume": p_vol + [99999]})
        # Put-heavy near spot, price above VWAP; the huge far hedge at 300 is ignored.
        bull = opt.options_bias(chain([100] * 5, [150] * 5, [100] * 5, [130] * 5), 440, 12, 438)
        self.assertEqual((bull["pcr_oi"], bull["pcr_vol"]), (1.5, 1.3))
        expected = round(100 * (0.35 * 1 + 0.25 * 0.75 + 0.15 * 1) / 0.75)
        self.assertEqual((bull["score"], bull["label"], bull["agree"], bull["used"]),
                         (expected, "Bullish", 3, 3))
        bear = opt.options_bias(chain([200] * 5, [100] * 5, [200] * 5, [90] * 5), 440, 12, 442)
        self.assertEqual((bear["score"], bear["label"]), (-100, "Bearish"))
        flat = opt.options_bias(chain([100] * 5, [100] * 5, [100] * 5, [105] * 5), 440, 12, None)
        self.assertEqual(flat["label"], "Sideways")
        # Change in OI: puts added while calls cut counts fully bullish.
        with_chg = chain([100] * 5, [100] * 5, [100] * 5, [100] * 5).assign(
            c_chg_oi=-10.0, p_chg_oi=20.0)
        self.assertEqual(opt.options_bias(with_chg, 440, 12)["scores"]["pcr_chg_oi"], 1.0)
        self.assertIsNone(opt.options_bias(chain([0] * 5, [0] * 5, [0] * 5, [0] * 5), 440, 12)["score"])

    def test_change_in_oi_score_scales_with_size(self):
        base = pd.DataFrame({"strike": [440.0, 445.0], "c_oi": [50_000, 50_000],
                             "p_oi": [50_000, 50_000], "c_volume": [1000, 1000],
                             "p_volume": [1000, 1000]})
        # Puts added, calls cut: an infinite PCR, but only 300 contracts on 200k OI.
        tiny = base.assign(p_chg_oi=100.0, c_chg_oi=-50.0)
        score = opt.options_bias(tiny, 442, 10)["scores"]["pcr_chg_oi"]
        self.assertAlmostEqual(score, 300 / 20_000)
        self.assertEqual(opt.options_bias(tiny, 442, 10)["pcr_chg_oi"], float("inf"))
        # A shift worth 10% of near-spot OI scores fully; bearish flow is negative.
        big = base.assign(p_chg_oi=15_000.0, c_chg_oi=-5_000.0)
        self.assertEqual(opt.options_bias(big, 442, 10)["scores"]["pcr_chg_oi"], 1.0)
        bear = base.assign(p_chg_oi=1_000.0, c_chg_oi=6_000.0)
        self.assertAlmostEqual(opt.options_bias(bear, 442, 10)["scores"]["pcr_chg_oi"], -0.5)

    def test_options_bias_with_unreported_oi_uses_volume(self):
        # Yahoo before the U.S. open: zero OI everywhere but real volume.
        pre_open = pd.DataFrame({"strike": [445.0, 450.0, 455.0], "c_oi": [0, 0, 0],
                                 "p_oi": [0, 0, 0], "c_volume": [9000, 12000, 8000],
                                 "p_volume": [4000, 6000, 3000],
                                 "c_chg_oi": [-5000.0] * 3, "p_chg_oi": [-4000.0] * 3})
        out = opt.options_bias(pre_open, 450, 10)
        self.assertTrue(out["oi_missing"])
        self.assertNotEqual(out["label"], "Illiquid")
        self.assertIsNone(out["scores"]["pcr_oi"])
        self.assertIsNone(out["scores"]["pcr_chg_oi"])
        self.assertEqual(out["scores"]["pcr_vol"], -1.0)
        self.assertEqual(out["label"], "Bearish")
        quiet = pre_open.assign(c_volume=[1, 0, 0], p_volume=[0, 1, 0])
        self.assertEqual(opt.options_bias(quiet, 450, 10)["label"], "OI missing")

    def test_options_bias_refuses_illiquid_chains(self):
        # NIFTYNXT50-like: single-digit OI per strike must not read as -100 bearish.
        thin = pd.DataFrame({"strike": [72000.0, 72500.0, 73000.0, 73500.0],
                             "c_oi": [7, 0, 5, 1], "p_oi": [0, 0, 5, 0],
                             "c_volume": [2, 0, 1, 0], "p_volume": [0, 0, 0, 0]})
        out = opt.options_bias(thin, 73500, 2600, 73400)
        self.assertEqual(out["label"], "Illiquid")
        self.assertIsNone(out["score"])
        self.assertEqual(out["liquidity"]["oi"], 18)
        self.assertTrue(opt.is_illiquid(thin, 73500, 2600))
        # Enough OI but almost no volume: OI counts, the volume reading is dropped.
        deep = thin.assign(c_oi=[700, 0, 500, 100], p_oi=[0, 0, 500, 0])
        out = opt.options_bias(deep, 73500, 2600)
        self.assertIsNone(out["scores"]["pcr_vol"])
        self.assertIsNotNone(out["score"])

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
            self.assertEqual(metrics["PCR signal"], "—")
            self.assertTrue(any("Trade plan" in text.value for text in tab.markdown))
            chain_tables = [d.value for d in tab.dataframe if "Last" in getattr(d.value, "columns", [])]
            self.assertIn(-7, chain_tables[0]["Change in OI"].tolist())
            self.assertTrue(any("Weekly range" in text.value for text in tab.markdown))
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


class TradePlanTests(unittest.TestCase):
    NOW = datetime(2026, 12, 11, 10, 0, tzinfo=opt.MARKET_TZ)

    def chain(self, days):
        strikes = [float(k) for k in range(88, 113)]
        years = days / 365 if days else 6 / (24 * 365)
        rows = []
        for k in strikes:
            rows.append({"strike": k, "c_oi": 1000, "p_oi": 1000, "c_volume": 100,
                         "p_volume": 100, "c_iv": 0.3, "p_iv": 0.3,
                         "c_last": round(opt.bs_price(100, k, years, 0.3, "c"), 2) or None,
                         "p_last": round(opt.bs_price(100, k, years, 0.3, "p"), 2) or None})
        return pd.DataFrame(rows)

    @staticmethod
    def wr(sup=97.0, res=106.0, band=8.0, pins=()):
        return {"support": sup, "resistance": res, "support_major": sup,
                "resistance_major": res, "pins": list(pins), "move": {"band": band}}

    @staticmethod
    def bias(score, used=3, vwap=1.0):
        label = "Bullish" if score >= 25 else "Bearish" if score <= -25 else "Sideways"
        return {"score": score, "label": label, "agree": used, "used": used,
                "scores": {"vwap": vwap}}

    def plan(self, score, expiry="2026-12-16", days=5, wr=None, **bias_kw):
        return opt.trade_plan(self.chain(days), 100.0, expiry, self.NOW,
                              self.bias(score, **bias_kw), wr or self.wr(), vwap=99.0)

    def test_black_scholes_put_call_parity(self):
        c = opt.bs_price(100, 95, 0.1, 0.25, "c")
        p = opt.bs_price(100, 95, 0.1, 0.25, "p")
        self.assertAlmostEqual(c - p, 5.0, places=6)
        self.assertEqual(opt.bs_price(100, 95, 0, 0.25, "c"), 5.0)

    def test_expiry_today_buys_the_atm_option_with_a_time_stop(self):
        plan = self.plan(60, expiry="2026-12-11", days=0)
        self.assertEqual(plan["action"], "BUY")
        self.assertEqual(plan["trade"], "Buy 100 CALL")
        self.assertIn("15:30 ET", plan["time_stop"])
        self.assertAlmostEqual(plan["stop"], 96.2)
        self.assertEqual(plan["target"], 106.0)
        pr = plan["premium"]
        self.assertGreaterEqual(pr["stop"], pr["entry"] * 0.5 - 1e-9)
        self.assertGreater(pr["target"], pr["entry"])

    def test_later_expiry_strong_bias_buys_one_strike_in_the_money(self):
        self.assertEqual(self.plan(60)["trade"], "Buy 99 CALL")
        bear = self.plan(-60, wr=self.wr(sup=94.0, res=103.0), vwap=-1.0)
        self.assertEqual((bear["action"], bear["trade"]), ("SELL", "Buy 101 PUT"))

    def test_later_expiry_moderate_bias_sells_a_spread_at_the_wall(self):
        plan = self.plan(35)
        self.assertEqual(plan["action"], "BUY")
        self.assertEqual(plan["trade"], "Sell 97 PUT / buy 96 PUT (credit spread)")
        pr = plan["premium"]
        self.assertEqual(pr["type"], "credit")
        self.assertAlmostEqual(pr["max_loss"], 1 - pr["entry"])
        # Wall too close to spot to sell against: buy the option instead.
        close = self.plan(35, wr=self.wr(sup=99.0, res=106.0, band=8.0))
        self.assertTrue(close["trade"] is None or close["trade"].startswith("Buy"))

    def test_stop_is_capped_at_half_the_expected_move(self):
        plan = self.plan(60, wr=self.wr(sup=93.0, res=110.0, band=8.0))
        self.assertAlmostEqual(plan["stop"], 96.0)
        self.assertIn("farther", plan["stop_basis"])

    def test_price_on_wrong_side_of_vwap_waits_when_vwap_leaves_room(self):
        plan = self.plan(60, vwap=-1.0)      # VWAP 99, target 106, stop 96.2
        self.assertEqual(plan["action"], "WAIT")
        self.assertIn("above VWAP 99.00", plan["condition"])
        self.assertEqual(plan["entry"], 99.0)
        self.assertAlmostEqual(plan["rr"], 7 / 2.8)
        self.assertEqual(plan["trade"], "Buy 98 CALL")   # one strike ITM of the trigger
        self.assertTrue(plan["legs"][0]["at_trigger"])

    def run_vwap(self, vwap, wr):
        return opt.trade_plan(self.chain(5), 100.0, "2026-12-16", self.NOW,
                              self.bias(60, vwap=-1.0), wr, vwap=vwap)

    def test_vwap_at_the_target_is_no_trade_unless_price_sits_on_the_wall(self):
        # SMH case: VWAP 105.9 vs target 106 — waiting for VWAP leaves nothing.
        plan = self.run_vwap(105.9, self.wr(sup=97.0, res=106.0))
        self.assertEqual(plan["action"], "NO TRADE")
        self.assertTrue(any("nothing left to gain" in r for r in plan["reasons"]))
        # Same, but price is on the put wall: tight-stop entry with VWAP as target.
        plan = self.run_vwap(105.9, self.wr(sup=99.0, res=106.0))
        self.assertEqual(plan["action"], "BUY")
        self.assertAlmostEqual(plan["stop"], 98.2)
        self.assertEqual(plan["target"], 105.9)
        self.assertIn("half size", plan["condition"])
        self.assertEqual(plan["entry"], 100.0)

    def test_stale_last_price_is_replaced_by_the_model(self):
        chain = self.chain(5)
        chain.loc[chain["strike"] == 99, "c_last"] *= 3
        plan = opt.trade_plan(chain, 100.0, "2026-12-16", self.NOW, self.bias(60),
                              self.wr(), vwap=99.0)
        leg = plan["legs"][0]
        self.assertTrue(leg["stale"])
        self.assertAlmostEqual(leg["premium"],
                               opt.bs_price(100, 99, (opt.expiry_close("2026-12-16") -
                                                      self.NOW).total_seconds() / (365 * 86400),
                                            0.3, "c"), places=4)
        # At the 106 target a 99 call is worth ~intrinsic 7; scaling to the stale
        # last price (3x) would have tripled that.
        self.assertGreaterEqual(plan["premium"]["target"], 7.0)
        self.assertLess(plan["premium"]["target"], 8.0)

    def test_no_trade_cases(self):
        self.assertEqual(self.plan(80, used=1)["action"], "NO TRADE")
        tight = self.plan(60, wr=self.wr(sup=97.0, res=101.5))
        self.assertEqual(tight["action"], "NO TRADE")
        self.assertTrue(any("What would change it" in r and "101.50 (call wall) clears the "
                            "way to 108.00 (expected-move edge)" in r for r in tight["reasons"]))
        illiquid = opt.trade_plan(self.chain(5), 100.0, "2026-12-16", self.NOW,
                                  {"score": None, "label": "Illiquid"}, self.wr())
        self.assertEqual(illiquid["action"], "NO TRADE")
        self.assertEqual(self.plan(5, expiry="2026-12-11", days=0)["action"], "NO TRADE")
        no_move = self.plan(60, wr=dict(self.wr(), move={"band": None}))
        self.assertEqual(no_move["action"], "NO TRADE")
        self.assertIn("No expected move", no_move["headline"])

    def test_sideways_iron_condor_needs_walls_outside_half_the_move(self):
        condor = self.plan(5, wr=self.wr(sup=95.0, res=105.0))
        self.assertEqual(condor["action"], "SELL PREMIUM")
        self.assertIn("sell 105 call / buy 106 call, sell 95 put / buy 94 put", condor["trade"])
        self.assertEqual(self.plan(5)["action"], "NO TRADE")   # walls 97/106 vs ±8 move


if __name__ == "__main__":
    unittest.main()
