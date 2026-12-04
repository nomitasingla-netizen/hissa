import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from core import rotation


class RotationFilterUiTests(unittest.TestCase):
    def test_optional_filters_and_tradingview_links(self):
        index = pd.bdate_range("2025-01-01", periods=300)
        base = pd.DataFrame({
            "Open": 100.0, "High": 102.0, "Low": 98.0,
            "Close": 100.0, "Volume": 200_000.0,
        }, index=index)
        histories = {}
        volumes = {
            "NIFTYBEES.NS": float("nan"), "SETFNIF50.NS": 200_000.0,
            "UTINIFTETF.NS": 100.0, "ITBEES.NS": 100.0, "VOO": 100.0,
            "IVV": float("nan"), "SPY": 200_000.0,
        }
        for ticker, volume in volumes.items():
            histories[ticker] = base.copy()
            histories[ticker]["Volume"] = volume
        volume_column = histories["NIFTYBEES.NS"].columns.get_loc("Volume")
        histories["NIFTYBEES.NS"].iloc[:-63, volume_column] = 200_000.0
        histories["NIFTYBEES.NS"].iloc[-39:, volume_column] = 200_000.0

        india_symbols = ("NIFTYBEES", "SETFNIF50", "UTINIFTETF", "ITBEES")
        us_symbols = ("VOO", "IVV", "SPY")
        india_specs = [rotation.ETFSpec(
                           "India", s, "Technology / IT" if s == "ITBEES" else "Large cap",
                           "sector" if s == "ITBEES" else "cap", "Nifty 50")
                       for s in india_symbols]
        us_specs = [rotation.ETFSpec("US", s, "Large cap", "cap", s) for s in us_symbols]
        snapshot = pd.DataFrame([
            {"symbol": s, "assets": "Nifty 50", "ltP": 100.0, "nav": 100.0}
            for s in india_symbols
        ])
        india_aum = {"NIFTYBEES": 5000.0, "SETFNIF50": 3000.0,
                     "UTINIFTETF": 2000.0, "ITBEES": 500.0}
        us_aum = {"VOO": 900_000_000.0, "IVV": 800_000_000.0, "SPY": 800_000_000.0}

        def fake_analyze(daily, benchmark_daily, price, **kwargs):
            return {
                "yearly": 1, "monthly": 1, "weekly": 1, "daily": 1,
                "composite": 1.0, "label": "Strong Bullish",
                "quadrant": "IMPROVING" if kwargs.get("end_offset") else "LEADING",
                "rs_ratio": 1.1, "rs_momentum": 0.02, "stretch": "NORMAL",
                "z": 0.0, "from_high_pct": -5.0, "weekly_rsi": 60.0,
                "support1": 95.0, "support2": 90.0,
                "resistance1": 110.0, "resistance2": 120.0,
                "buy": 95.95, "target": 108.9, "stop": 90.0,
                "as_of": "2026-11-25",
            }

        replacements = {
            "fetch_india_etf_snapshot": lambda: {"frame": snapshot, "timestamp": "test"},
            "fetch_amfi_scheme_aum": lambda: {"aum_crore": {}, "quarter": "test", "url": ""},
            "india_universe": lambda _: india_specs,
            "missing_india_symbols": lambda _: [],
            "india_aum_for": lambda spec, _: (india_aum[spec.symbol], "test"),
            "us_universe": lambda _: us_specs,
            "fetch_yahoo_fund_snapshots": lambda tickers: {
                ticker: {"aum": us_aum[ticker], "price": 100.0} for ticker in tickers},
            "fetch_rotation_histories": lambda tickers: {
                ticker: histories[ticker] for ticker in tickers if ticker in histories},
            "analyze_etf": fake_analyze,
        }
        with ExitStack() as stack:
            for name, replacement in replacements.items():
                stack.enter_context(patch.object(rotation, name, side_effect=replacement))
            app_path = Path(__file__).resolve().parents[1] / "app.py"
            at = AppTest.from_file(str(app_path)).run(timeout=120)
            next(radio for radio in at.radio if radio.label == "Market").set_value("Both")
            at.run(timeout=120)
            at.button(key="rotation_refresh").click().run(timeout=120)
            self.assertFalse(at.exception, [exc.value for exc in at.exception])

            report = at.session_state["sector_rotation_results"]
            self.assertTrue(report["traded_value_filter"])
            self.assertEqual(report["rows"]["India"][0]["Signal ETF"], "SETFNIF50")
            self.assertEqual(report["rows"]["US"][0]["Signal ETF"], "SPY")
            self.assertIn("BLOCKED", report["rows"]["India"][0]["Action"])

            inav_column = "Live iNAV (₹) — enter from issuer/broker"
            editor_key = f"rotation_india_inav_editor_{report['scan_id']}"
            at.session_state[editor_key] = {
                "edited_rows": {0: {inav_column: 100.0}}, "added_rows": [], "deleted_rows": []}
            at.run(timeout=120)
            self.assertIn("iNAV ✓", at.session_state["sector_rotation_results"]["rows"]["India"][0]["Action"])

            at.toggle(key="rotation_use_turnover_filter").set_value(False).run(timeout=120)
            changed_report = at.session_state["sector_rotation_results"]
            self.assertEqual(changed_report["rows"]["India"][0]["Signal ETF"], "NIFTYBEES")
            self.assertTrue(all("BLOCKED" in row["Action"] for row in changed_report["rows"]["India"]))
            self.assertNotEqual(report["scan_id"], changed_report["scan_id"])
            at.toggle(key="rotation_use_turnover_filter").set_value(True).run(timeout=120)
            report = at.session_state["sector_rotation_results"]
            self.assertIn("BLOCKED", report["rows"]["India"][0]["Action"])
            editor_key = f"rotation_india_inav_editor_{report['scan_id']}"
            at.session_state[editor_key] = {
                "edited_rows": {0: {inav_column: 90.0}}, "added_rows": [], "deleted_rows": []}
            at.run(timeout=120)
            self.assertIn("WAIT", at.session_state["sector_rotation_results"]["rows"]["India"][0]["Action"])

            at.toggle(key="rotation_use_inav_check").set_value(False).run(timeout=120)
            india_row = at.session_state["sector_rotation_results"]["rows"]["India"][0]
            self.assertEqual(india_row["Action"], india_row["Model action"])
            self.assertIsNone(india_row["iNAV deviation %"])

            at.toggle(key="rotation_use_turnover_filter").set_value(False).run(timeout=120)
            self.assertFalse(at.exception, [exc.value for exc in at.exception])
            report = at.session_state["sector_rotation_results"]
            self.assertFalse(report["traded_value_filter"])
            self.assertEqual(report["rows"]["India"][0]["Signal ETF"], "NIFTYBEES")
            self.assertEqual(report["rows"]["India"][0]["3M avg traded value"], "—")
            india_it = next(row for row in report["rows"]["India"] if row["Signal ETF"] == "ITBEES")
            self.assertEqual(india_it["3M avg traded value"], "₹10,000")
            self.assertEqual(report["rows"]["US"][0]["Signal ETF"], "VOO")
            self.assertEqual(report["rows"]["US"][0]["3M avg traded value"], "$10.0K")
            self.assertEqual(report["rows"]["US"][0]["_alternative_symbols"], ["SPY", "IVV"])
            self.assertTrue(at.number_input(key="rotation_us_min_turnover").disabled)

            tables = [element for element in at.dataframe
                      if "Composite" in element.value.columns and "Signal ETF" in element.value.columns]
            india_table = next(element for element in tables
                               if "NSE:NIFTYBEES" in element.value["Signal ETF"].iloc[0])
            us_table = next(element for element in tables
                            if element.value["Signal ETF"].iloc[0].endswith("symbol=VOO"))
            self.assertTrue(india_table.value["Alternative 1"].iloc[0].endswith("symbol=NSE:SETFNIF50"))
            self.assertTrue(us_table.value["Alternative 1"].iloc[0].endswith("symbol=SPY"))
            columns = json.loads(india_table.proto.columns)
            self.assertEqual(columns["Signal ETF"]["type_config"]["type"], "link")
            self.assertEqual(columns["Alternative 1"]["type_config"]["type"], "link")

            at.toggle(key="rotation_use_turnover_filter").set_value(True).run(timeout=120)
            report = at.session_state["sector_rotation_results"]
            self.assertEqual(report["rows"]["India"][0]["Signal ETF"], "SETFNIF50")
            self.assertEqual(report["rows"]["US"][0]["Signal ETF"], "SPY")
            at.number_input(key="rotation_us_min_turnover").set_value(50_000_000.0).run(timeout=120)
            self.assertEqual(at.session_state["sector_rotation_results"]["rows"]["US"], [])
            at.number_input(key="rotation_us_min_turnover").set_value(1_000_000.0).run(timeout=120)
            self.assertEqual(at.session_state["sector_rotation_results"]["rows"]["US"][0]["Signal ETF"], "SPY")
            at.toggle(key="rotation_use_inav_check").set_value(True).run(timeout=120)
            self.assertIn("BLOCKED", at.session_state["sector_rotation_results"]["rows"]["India"][0]["Action"])
            self.assertFalse(at.exception, [exc.value for exc in at.exception])


if __name__ == "__main__":
    unittest.main()
