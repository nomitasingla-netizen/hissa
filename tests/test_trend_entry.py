import unittest
from datetime import date

import numpy as np
import pandas as pd

from core import trend_entry as te


def _frame(n, freq, end=200.0, rate=0.01):
    idx = pd.date_range("2018-01-01", periods=n, freq=freq)
    close = end * np.exp(-rate * np.arange(n)[::-1])
    return pd.DataFrame({"Open": close, "High": close * 1.002, "Low": close * 0.998,
                         "Close": close, "Volume": 1000}, index=idx)


def _uptrend_frames():
    return {"1wk": _frame(200, "W-FRI"), "1d": _frame(300, "B", rate=0.002),
            "4h": _frame(200, "4h", rate=0.001), "2h": _frame(200, "2h", rate=0.001)}


def _fresh_cross_weekly(n=200):
    """Long uptrend, an 8-week dip, then a 5-week rally => fresh MACD up-cross."""
    f = _frame(n, "W-FRI")
    c = f["Close"].to_numpy().copy()
    base = c[-13]
    c[-13:] = np.concatenate([base * np.linspace(1, 0.97, 8),
                              base * 0.97 * np.exp(0.02 * np.arange(1, 6))])
    f["Open"] = f["Close"] = c
    f["High"], f["Low"] = c * 1.002, c * 0.998
    return f


def _row(**kw):
    base = {"ticker": "XLE", "market": "US", "error": None, "score": 100.0,
            "weekly_st": 1, "weekly_macd_bull": True, "above_weekly_sma": True,
            "weekly_macd_bars_since_cross": 2, "daily_st": 1, "above_daily_sma50": True,
            "rs_strong": True, "chasing": False, "ext_atr": 1.0,
            "pullback_to": None, "rs_ratio": 1.02}
    base.update(kw)
    return base


class TrendEntryTests(unittest.TestCase):
    def test_full_uptrend_with_fresh_cross_buys(self):
        bench = _frame(200, "W-FRI", rate=0.002)
        frames = _uptrend_frames()
        frames["1wk"] = _fresh_cross_weekly()
        row = te.evaluate("XLE", "US", frames, bench, weekly_sma=30)
        self.assertIsNone(row["error"])
        self.assertEqual(row["score"], 100.0)
        self.assertTrue(row["rs_strong"])
        self.assertLessEqual(row["weekly_macd_bars_since_cross"], 2)
        row["chasing"] = False
        self.assertEqual(te.entry_gate(row)[0], "BUY")

    def test_old_weekly_crossover_is_watch_not_buy(self):
        bench = _frame(200, "W-FRI", rate=0.002)
        row = te.evaluate("XLE", "US", _uptrend_frames(), bench, weekly_sma=30)
        self.assertTrue(row["weekly_macd_bull"])
        self.assertGreater(row["weekly_macd_bars_since_cross"], 100)
        row["chasing"] = False
        gate, reasons = te.entry_gate(row)
        self.assertEqual(gate, "WATCH")
        self.assertIn("no fresh weekly MACD crossover", reasons[0])
        self.assertEqual(te.entry_gate(_row(weekly_macd_bars_since_cross=9),
                                     macd_cross_weeks=9)[0], "BUY")
        self.assertEqual(te.entry_gate(_row(weekly_macd_bars_since_cross=None))[0], "WATCH")

    def test_daily_setup_is_mandatory_even_with_high_score(self):
        gate, reasons = te.entry_gate(_row(daily_st=-1, score=90))
        self.assertEqual((gate, reasons), ("WATCH", ["daily setup: Supertrend not bullish"]))
        gate, reasons = te.entry_gate(_row(above_daily_sma50=False, score=90))
        self.assertEqual((gate, reasons), ("WATCH", ["daily setup: price below 50-DMA"]))

    def test_holdings_lookup_for_earnings(self):
        self.assertIn("HDFCBANK", te.holdings_for("BANKBEES.NS", "India"))
        self.assertEqual(te.holdings_for("GOLDBEES.NS", "India"), [])
        self.assertEqual(te.holdings_for("JUNIORBEES.NS", "India"), [])
        self.assertIsNone(te.holdings_for("XLE", "US"))
        overrides = te.parse_holdings_overrides("juniorbees.ns = trent, hal\nbad line\nXLE=XOM")
        self.assertEqual(te.holdings_for("JUNIORBEES.NS", "India", overrides), ["TRENT", "HAL"])
        self.assertEqual(te.holdings_for("XLE", "US", overrides), ["XOM"])

    def test_score_uses_timeframe_weights(self):
        def falling(freq):
            f = _frame(200, freq)
            close = 200 - 0.005 * np.arange(200) ** 2
            f.loc[:, ["Open", "Close"]] = np.column_stack([close, close])
            f["High"], f["Low"] = close * 1.002, close * 0.998
            return f

        frames = _uptrend_frames()
        frames["4h"] = falling("4h")
        frames["2h"] = falling("2h")
        row = te.evaluate("XLE", "US", frames, None)
        self.assertEqual(row["score"], 70.0)

    def test_weekly_direction_is_mandatory_even_with_high_score(self):
        gate, reasons = te.entry_gate(_row(weekly_macd_bull=False, score=90))
        self.assertEqual(gate, "AVOID")
        self.assertIn("TREND EXIT — weekly MACD crossed down", reasons)

    def test_filters_in_order(self):
        self.assertEqual(te.entry_gate(_row(score=69))[0], "WATCH")
        self.assertEqual(te.entry_gate(_row(rs_strong=False))[0], "WATCH")
        self.assertEqual(te.entry_gate(_row(rs_strong=False), use_rs=False)[0], "BUY")
        gate, reasons = te.entry_gate(_row(chasing=True, ext_atr=3.4, pullback_to=95.0))
        self.assertEqual(gate, "WAIT")
        self.assertIn("95.00", reasons[0])

    def test_exit_signal_priority(self):
        self.assertIsNone(te.exit_signal(_row()))
        self.assertTrue(te.exit_signal(_row(daily_st=-1)).startswith("STOP"))
        self.assertTrue(te.exit_signal(_row(weekly_st=-1, daily_st=-1)).startswith("TREND"))

    def test_select_one_per_correlation_group_and_cap(self):
        rows = [_row(ticker=t, score=s, gate="BUY", reasons=[])
                for t, s in (("QQQ", 95), ("SMH", 99), ("XLE", 90), ("XLF", 85), ("GLD", 80))]
        te.select_positions(rows, 3)
        final = {r["ticker"]: r["final"] for r in rows}
        self.assertEqual(final, {"SMH": "BUY", "QQQ": "SKIP", "XLE": "BUY",
                                 "XLF": "BUY", "GLD": "SKIP"})
        self.assertIn("same bet as SMH", rows[0]["reasons"][0])

    def test_position_size_risks_percent_of_account(self):
        plan = te.position_plan(_row(price=100.0, daily_st_line=95.0), 100_000, 1.0, 3,
                                {"resistance1": 100.5, "resistance2": 120.0})
        self.assertEqual(plan["units"], 200)
        self.assertEqual(plan["risk_amt"], 1000.0)
        self.assertEqual((plan["t1"], plan["t2"]), (118.8, None))
        capped = te.position_plan(_row(price=100.0, daily_st_line=99.9), 30_000, 2.0, 3, None)
        self.assertEqual(capped["units"], 100)

    def test_event_blackout_window(self):
        events = te.upcoming_events(date(2026, 12, 8), 2, [("2026-12-20", "RBI"), ("bad", "x")])
        self.assertEqual([label for _, label in events], ["FOMC decision", "CPI"])
        self.assertEqual(te.upcoming_events(date(2026, 12, 18), 2, [("2026-12-20", "RBI")]),
                         [(date(2026, 12, 20), "RBI")])


if __name__ == "__main__":
    unittest.main()
