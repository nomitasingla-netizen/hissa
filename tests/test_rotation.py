import unittest
from unittest.mock import patch

import pandas as pd

from core import rotation


class RotationHistoryTests(unittest.TestCase):
    def test_history_without_volume_remains_available(self):
        frame = pd.DataFrame(
            {"Open": 100.0, "High": 102.0, "Low": 99.0, "Close": 101.0},
            index=pd.bdate_range("2025-01-01", periods=300),
        )
        with patch.object(rotation.yf, "download", return_value=frame):
            history = rotation.fetch_rotation_histories(["INFRAIETF.NS"])["INFRAIETF.NS"]
        self.assertTrue(history["Volume"].isna().all())
        pd.testing.assert_frame_equal(history.drop(columns="Volume"), frame)
        self.assertIn("composite", rotation.analyze_etf(history, history, 101.0))

    def test_single_nse_download_accepts_both_multiindex_layouts(self):
        frame = pd.DataFrame(
            {"Open": [100.0], "High": [102.0], "Low": [99.0],
             "Close": [101.0], "Volume": [1000]},
            index=pd.to_datetime(["2026-11-25"]),
        )
        ticker_first = pd.concat({"INFRAIETF.NS": frame}, axis=1)
        for data in (frame, ticker_first, ticker_first.swaplevel(axis=1)):
            with self.subTest(columns=data.columns):
                with patch.object(rotation.yf, "download", return_value=data):
                    histories = rotation.fetch_rotation_histories(["INFRAIETF.NS"])
                pd.testing.assert_frame_equal(histories["INFRAIETF.NS"], frame)

    def test_nse_symbols_and_benchmark_get_exchange_suffix(self):
        for symbol in ("INFRAIETF", "NIFTYBEES", "INFRAIETF.NS"):
            with self.subTest(symbol=symbol):
                self.assertEqual(
                    rotation.history_symbol(symbol, "India"),
                    symbol.removesuffix(".NS") + ".NS",
                )
        self.assertEqual(rotation.history_symbol("SPY", "US"), "SPY")

    def test_mixed_market_download_retains_exchange_qualified_keys(self):
        frame = pd.DataFrame(
            {"Open": [100.0], "High": [102.0], "Low": [99.0],
             "Close": [101.0], "Volume": [1000]},
            index=pd.to_datetime(["2026-11-25"]),
        )
        symbols = [rotation.history_symbol(symbol, market) for symbol, market in
                   (("INFRAIETF", "India"), ("NIFTYBEES", "India"), ("SPY", "US"))]
        with patch.object(rotation.yf, "download", return_value=pd.concat(
            {symbol: frame for symbol in symbols}, axis=1
        )) as download:
            histories = rotation.fetch_rotation_histories(symbols)
        self.assertEqual(download.call_args.kwargs["tickers"], symbols)
        self.assertEqual(set(histories), set(symbols))
        for symbol in symbols:
            pd.testing.assert_frame_equal(histories[symbol], frame)


class TrendChangeTests(unittest.TestCase):
    def _run(self, past_composites, now):
        index = pd.bdate_range("2021-01-01", periods=400)
        daily = pd.DataFrame({"Close": 100.0}, index=index)
        n = len(daily)

        def fake_scores(frame, _bench):
            value = past_composites[n - len(frame) - 1]
            # composite_score(all equal x) == x
            return {"yearly": value, "monthly": value, "weekly": value, "daily": value}

        with patch.object(rotation, "timeframe_scores", side_effect=fake_scores):
            return rotation.trend_change(daily, daily, now, sessions=len(past_composites))

    def test_bearish_to_bullish_through_neutral(self):
        out = self._run([0.1, 0.0, -0.4, -0.6, -0.6, -0.6], 0.5)
        self.assertEqual(out["change"], "🟢 Bearish → Bullish")
        self.assertEqual(out["sessions_ago"], 0)
        self.assertEqual(out["composite_week_ago"], -0.6)

    def test_bullish_to_bearish_two_sessions_ago(self):
        out = self._run([-0.3, -0.3, 0.4, 0.6, 0.6], -0.5)
        self.assertEqual(out["change"], "🔴 Bullish → Bearish")
        self.assertEqual(out["sessions_ago"], 2)

    def test_steady_and_neutral_pause(self):
        self.assertEqual(self._run([0.5, 0.6, 0.7], 0.6)["change"], "")
        self.assertEqual(self._run([0.0, 0.5], 0.5)["change"], "🟢 Neutral → Bullish")
        out = self._run([0.5, 0.5], 0.0)
        self.assertEqual(out["change"], "🟡 Bullish → Neutral")
        self.assertEqual(self._run([-1.0] * 6, -0.3)["change"], "↗ Improving (no flip yet)")
        self.assertEqual(self._run([1.0] * 6, 0.4)["change"], "↘ Weakening (no flip yet)")
        self.assertLess(self._run([-0.5], 0.5)["rank"], self._run([0.5], -0.5)["rank"])


class EntryStatusTests(unittest.TestCase):
    def test_bullish_reversal_confirms_after_one_session(self):
        change = "🟢 Bearish → Bullish"
        self.assertTrue(rotation.entry_status(change, 0).startswith("⏳"))
        self.assertTrue(rotation.entry_status(change, 1).startswith("✅"))
        self.assertTrue(rotation.entry_status(change, 4).startswith("🕒"))
        self.assertTrue(rotation.entry_status(change, 1, False, "SPY").startswith("⛔"))
        self.assertTrue(rotation.entry_status(change, 1, False, "NIFTYBEES").startswith("✅"))
        self.assertTrue(rotation.entry_status(change, 1, True, "SPY").startswith("✅"))

    def test_other_changes(self):
        self.assertTrue(rotation.entry_status("🟢 Neutral → Bullish", 1).startswith("👀"))
        bear = "🔴 Bullish → Bearish"
        self.assertIn("Tighten stop", rotation.entry_status(bear, 2, True))
        self.assertTrue(rotation.entry_status(bear, 0, False).startswith("⚠️ Exit if"))
        self.assertTrue(rotation.entry_status(bear, 2, False).startswith("🚪"))
        self.assertTrue(rotation.entry_status("🔴 Neutral → Bearish", 1, False).startswith("🚪"))
        self.assertEqual(rotation.entry_status("", None), "")

    def test_benchmark_uptrend(self):
        idx = pd.bdate_range("2026-01-01", periods=60)
        rising = pd.DataFrame({"Close": range(60)}, index=idx)
        self.assertTrue(rotation.benchmark_uptrend(rising))
        self.assertFalse(rotation.benchmark_uptrend(rising.iloc[::-1].set_axis(idx)))
        self.assertIsNone(rotation.benchmark_uptrend(rising.tail(10)))


if __name__ == "__main__":
    unittest.main()
