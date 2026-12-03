import unittest

import numpy as np
import pandas as pd

from research.intraday_history import basis_test as basis
from research.intraday_history import flow_test as flow
from research.intraday_history import spot_archive as audit


def prices(minutes, level=100.0):
    return pd.DataFrame(
        {
            "open_ms": flow.START + np.arange(minutes) * basis.MINUTE,
            "open": level,
            "close": level,
            "trades": 1,
        }
    )


class BasisTests(unittest.TestCase):
    def test_spot_timestamp_units_and_off_grid_rejection(self):
        t = flow.START
        other = t + basis.MINUTE
        candles = [
            [t, 100, 100, 100, 100, 1, t + basis.MINUTE - 1, 100, 1, 1, 100, 0],
            [
                1000 * other,
                100,
                100,
                100,
                100,
                1,
                1000 * (other + basis.MINUTE) - 10,
                100,
                1,
                1,
                100,
                0,
            ],
        ]
        raw = pd.DataFrame(candles, columns=audit.KLINE_COLUMNS)
        parsed = audit.normalize(raw, t, t + 2 * basis.MINUTE)
        self.assertEqual(parsed.index.tolist(), [t, other])
        self.assertEqual(parsed.irregular_close.tolist(), [False, True])
        raw.loc[1, "open_time"] += 1
        with self.assertRaisesRegex(ValueError, "Fractional"):
            audit.normalize(raw, t, t + 2 * basis.MINUTE)

    def test_missing_spot_minute_requires_bracketing_executions(self):
        table = pd.DataFrame(
            {
                **dict.fromkeys(audit.PRICES, 100.0),
                "volume": 1.0,
                "quote_volume": 100.0,
                "trades": 1.0,
                "taker_buy_base_volume": 1.0,
                "taker_buy_quote_volume": 100.0,
            },
            index=pd.RangeIndex(0, 4 * basis.MINUTE, basis.MINUTE, name="open_ms"),
        )
        history = table.copy()
        history.loc[2 * basis.MINUTE] = np.nan
        executions = table.iloc[[0, 1, 3]].assign(first_id=[10, 11, 12], last_id=[10, 11, 12])
        checked = np.array([False, False, True, False])
        qualified, changed, unresolved = audit.reconcile([history], executions, checked)
        self.assertEqual(changed, [2 * basis.MINUTE])
        self.assertEqual(unresolved, [])
        self.assertEqual(qualified.loc[2 * basis.MINUTE, "trades"], 0)
        self.assertTrue(qualified.loc[2 * basis.MINUTE, audit.PRICES].isna().all())
        executions.loc[3 * basis.MINUTE, ["first_id", "last_id"]] = [15, 15]
        _, _, unresolved = audit.reconcile([history], executions, checked)
        self.assertEqual(unresolved, [2 * basis.MINUTE])

    def test_signal_uses_closed_prices_and_only_prior_same_hour_baseline(self):
        future = prices(62 * 1440, level=100.1)
        spot = prices(len(future))
        at = 60 * 1440 + 60
        t = future.open_ms.iat[at]
        future.loc[at - 15 : at - 1, "close"] = 101.5
        result = basis.signals(future, spot).set_index("decision_ms")
        self.assertAlmostEqual(result.at[t, "baseline_bp"], 10_000 * np.log(1.001))
        self.assertAlmostEqual(result.at[t, "basis_bp"], 10_000 * np.log(1.015))
        future.loc[at:, "close"] = 10_000
        spot.loc[at:, "close"] = 1
        changed = basis.signals(future, spot).set_index("decision_ms")
        pd.testing.assert_series_equal(result.loc[t], changed.loc[t])
        spot.loc[at - 1, ["close", "trades"]] = [np.nan, 0]
        unavailable = basis.signals(future, spot).set_index("decision_ms").loc[t]
        self.assertTrue(np.isnan(unavailable.residual_bp))
        self.assertFalse(unavailable.minute_pair_available)

    def test_frozen_threshold_and_first_only_per_cycle(self):
        t = flow.CUTOFF
        events = pd.DataFrame(
            {
                "decision_ms": [
                    t - 4,
                    t - 3,
                    t - 2,
                    t - 1,
                    t + basis.HOUR,
                    t + 2 * basis.HOUR,
                    t + 9 * basis.HOUR,
                    t + 10 * basis.HOUR,
                ],
                "residual_bp": [1.0, 2.0, 5.0, 9.0, 12.0, -40.0, -30.0, 1.0],
            }
        )
        out, meta = basis.choose(events)
        self.assertAlmostEqual(meta["abs_residual_p90_bp"], 7.8)
        self.assertEqual(
            out.selection.to_list(), ["selected", "later_same_cycle", "selected", "below_threshold"]
        )
        self.assertEqual(out.side.to_list(), [-1, 1, 1, -1])

    def test_basis_can_close_entirely_through_either_price(self):
        perp, spot = prices(480, level=102.0), prices(480)
        selected = pd.DataFrame(
            {
                "decision_ms": [flow.START + basis.HOUR],
                "funding_cycle_ms": [flow.START],
                "side": [-1],
            }
        )
        spot.loc[301, ["open", "close"]] = [102.0, 102.0]
        catchup = basis.trade(selected, perp, spot, []).iloc[0]
        self.assertEqual(catchup.exit_ms - catchup.entry_ms, basis.HOLD)
        self.assertEqual(catchup.perp_correction_bp, 0)
        self.assertGreater(catchup.spot_catchup_bp, 190)
        self.assertLess(catchup.net, 0)
        perp.loc[301, "open"] = 100
        spot.loc[301, "open"] = 100
        unwind = basis.trade(selected, perp, spot, []).iloc[0]
        self.assertAlmostEqual(catchup.convergence_bp, unwind.convergence_bp)
        self.assertEqual(unwind.spot_catchup_bp, 0)
        self.assertGreater(unwind.net, 170)
        cash = -(unwind.exit_fill - unwind.entry_fill) - 0.00055 * (
            unwind.entry_fill + unwind.exit_fill
        )
        self.assertAlmostEqual(unwind.net, 10_000 * cash / unwind.entry_fill)

    def test_funding_buffer_and_no_fabricated_spot_or_perp_price(self):
        perp, spot = prices(480, level=102.0), prices(480)
        selected = pd.DataFrame(
            {
                "decision_ms": [flow.START + basis.HOUR],
                "funding_cycle_ms": [flow.START],
                "side": [-1],
            }
        )
        schedules = [flow.START + 2 * basis.HOUR]
        taken = basis.trade(selected, perp, spot, schedules).iloc[0]
        self.assertEqual(taken.execution, "unpriced_funding")
        self.assertTrue(np.isnan(taken.net))
        spot.loc[301, ["open", "trades"]] = [np.nan, 0]
        no_spot = basis.trade(selected, perp, spot, []).iloc[0]
        self.assertTrue(np.isfinite(no_spot.net))
        self.assertTrue(np.isnan(no_spot.convergence_bp))
        perp.loc[301, ["open", "trades"]] = [9999, 0]
        delay = basis.trade(selected, perp, spot, []).iloc[0]
        self.assertEqual(delay.exit_delay_minutes, 1)
        self.assertEqual(delay.exit_ref, perp.open.iat[302])
        perp.loc[61, ["open", "trades"]] = [9999, 0]
        rejected = basis.trade(selected, perp, spot, []).iloc[0]
        self.assertEqual(rejected.execution, "cancelled_entry")
        self.assertTrue(np.isnan(rejected.entry_ref))
