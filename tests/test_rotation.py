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


if __name__ == "__main__":
    unittest.main()
