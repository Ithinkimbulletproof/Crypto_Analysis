"""manage.py grid_ab_gate — A/B режим-гейта грида (диагностика go/no-go).

Тестирует главный тезис: даёт ли селективный режим-гейт (HMM state 0 + ADX + BB)
после-costs преимущество над "always-on" бэктестом на той же истории/параметрах.

Гейт вкл/выкл достигается ТОЛЬКО инъекцией входов (без правок shared/live-кода):
  * OFF гейт  = min_range_pct→ε, max_adx→∞  ⇒ compute_grid_params не блокирует
  * OFF HMM   = hmm_state≡0                 ⇒ HMM-фильтр пропускает все бары

Варианты: ON_full (hmm+adx+bb) | OFF_always (none) | HMM_only | ADXBB_only.
ML-фильтр выключен (signal_pairs=None) во всех.
"""

import os
from dataclasses import replace

import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.deflated_sharpe import sharpe_from_returns
from crypto_analysis.trading.grid_backtest import simulate_grid_on_history
from crypto_analysis.trading.grid_trading import DEFAULT_GRID_PARAMS
from crypto_analysis.trading.grid_tuner import build_adx_series, build_hmm_state_series
from crypto_analysis.trading.strategy_config import DATA_DIR


def _max_drawdown(equity: list[float]) -> float:
    if not equity:
        return 0.0
    eq = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(eq)
    return float((peak - eq).max())


def _metrics(res) -> dict:
    br = np.asarray(res.bar_returns, dtype=float)
    sr, _n, _s, _k = sharpe_from_returns(br)
    tp_gain = res.total_pnl - res.stale_loss
    return {
        "total_pnl": res.total_pnl,
        "tp_gain": tp_gain,
        "stale_loss": res.stale_loss,
        "trades": res.trade_count,
        "stale": res.stale_count,
        "bars_active": res.bars_active,
        "maxdd": _max_drawdown(res.equity_curve),
        "sharpe": sr if np.isfinite(sr) else float("nan"),
    }


class Command(BaseCommand):
    help = "A/B режим-гейта грида: ON(full) vs OFF(always) vs HMM-only vs ADXBB-only."

    def add_arguments(self, parser):
        parser.add_argument("--pairs", type=str, default="BTC_USDT,ETH_USDT,BNB_USDT")
        parser.add_argument(
            "--slippage-bps",
            type=float,
            default=0.0,
            help="проскальзывание на сторону в bps (round-trip = 2×)",
        )

    def handle(self, *args, **opts):
        pairs = [p.strip() for p in opts["pairs"].split(",") if p.strip()]
        slip = opts["slippage_bps"] / 1e4
        base = DEFAULT_GRID_PARAMS
        open_gate = replace(base, min_range_pct=1e-6, max_adx=1e12)

        for cur in pairs:
            data_file = os.path.join(DATA_DIR, f"unified_data_{cur}.csv")
            if not os.path.exists(data_file):
                self.stdout.write(f"❌ нет {data_file}")
                continue
            hist = pd.read_csv(data_file)
            if "date" in hist.columns:
                if np.issubdtype(hist["date"].dtype, np.number):
                    hist["date"] = pd.to_datetime(hist["date"], unit="s")
                else:
                    hist["date"] = pd.to_datetime(hist["date"])
            need = {"close_price", "high_price", "low_price"}
            if not need.issubset(hist.columns):
                self.stdout.write(f"❌ {cur}: нет колонок {need - set(hist.columns)}")
                continue

            adx = build_adx_series(hist)
            hmm_real = build_hmm_state_series(hist, cur)
            hmm_zero = pd.DataFrame({"hmm_state": np.zeros(len(hist), dtype=int)})

            variants = {
                "ON_full   (hmm+adx+bb)": (base, hmm_real),
                "OFF_always(none)      ": (open_gate, hmm_zero),
                "HMM_only  (hmm)       ": (open_gate, hmm_real),
                "ADXBB_only(adx+bb)    ": (base, hmm_zero),
            }

            self.stdout.write("")
            self.stdout.write(
                f"=== {cur}  ({len(hist)} баров, slippage={opts['slippage_bps']}bps/side) ==="
            )
            self.stdout.write(
                f"{'variant':<24} {'net_pnl$':>10} {'tp_gain$':>10} "
                f"{'stale$':>10} {'trades':>7} {'stale#':>7} {'active':>7} "
                f"{'maxDD$':>9} {'sharpe':>8}"
            )
            for name, (pr, sig) in variants.items():
                res = simulate_grid_on_history(
                    hist,
                    sig,
                    adx,
                    cur,
                    signal_pairs=None,
                    collect_trades=False,
                    params=pr,
                    slippage_frac=slip,
                )
                m = _metrics(res)
                self.stdout.write(
                    f"{name:<24} {m['total_pnl']:>10.2f} {m['tp_gain']:>10.2f} "
                    f"{m['stale_loss']:>10.2f} {m['trades']:>7d} {m['stale']:>7d} "
                    f"{m['bars_active']:>7d} {m['maxdd']:>9.2f} {m['sharpe']:>8.4f}"
                )
