"""manage.py trend_basket — T3 кросс-секционный баскет trend-following.

Две формы (long-only спот, look-ahead-safe, net от --cost-bps):
  * ts_ens  — equal-weight ПОРТФЕЛЬ из per-asset ENSEMBLE-стратегий (T2-форма
    на всех парах, дневной ребаланс к equal-weight). Прямое расширение ширины.
  * xs_topk — кросс-секционный: каждый ребаланс держим top-K пар по ensemble-
    score (только score≥--min-score, иначе кэш), equal-weight, ребаланс каждые R дней.

Бенчмарки: BTC-hold и equal-weight-hold баскет. + sub-period разбивка (риск N≈1).
Переиспользует хелперы trend_oos.
"""

import numpy as np
import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.management.commands.trend_oos import (
    CONFIGS,
    _ann_sharpe,
    _cagr_dd_cal,
    _load_daily,
    _net_from_pos,
    _raw_pos,
)

ANN = 365


def _ensemble(daily, cost):
    ret = daily.pct_change()
    raw = pd.DataFrame({f"{k}{L}": _raw_pos(daily, k, L) for k, L in CONFIGS})
    ens_pos = raw.mean(axis=1)
    return ens_pos, ret, _net_from_pos(ens_pos, ret, cost)


def _line(tag, r):
    r = np.asarray(r, float)
    c, d, cal = _cagr_dd_cal(r)
    return f"{tag:<22} Sharpe {_ann_sharpe(r):5.2f}  CAGR {c * 100:6.1f}%  maxDD {d * 100:6.1f}%  Calmar {cal:5.2f}"


def _subperiods(name, r, bench, nsplit):
    r = np.asarray(r, float)
    b = np.asarray(bench, float)
    m = len(r)
    out = []
    for i in range(nsplit):
        s, e = i * m // nsplit, (i + 1) * m // nsplit
        rs, bs = _ann_sharpe(r[s:e]), _ann_sharpe(b[s:e])
        out.append(f"p{i + 1}:{rs:+.2f}vs{bs:+.2f}{'✅' if rs > bs else '⛔'}")
    return f"    sub-period Sharpe ({name} vs BTC): " + "  ".join(out)


class Command(BaseCommand):
    help = "T3 баскет trend-following (ts_ens / xs_topk) vs BTC-hold и EW-hold."

    def add_arguments(self, parser):
        parser.add_argument("--pairs", type=str, default="")
        parser.add_argument(
            "--mode", type=str, default="both", choices=["ts_ens", "xs_topk", "both"]
        )
        parser.add_argument("--topk", type=int, default=5)
        parser.add_argument("--rebalance", type=int, default=7, help="дней между ребалансами (xs)")
        parser.add_argument(
            "--min-score", type=float, default=0.5, help="порог ensemble-score для xs (long-only)"
        )
        parser.add_argument("--cost-bps", type=float, default=20.0)
        parser.add_argument(
            "--splits", type=int, default=3, help="сколько sub-периодов для стабильности"
        )

    def handle(self, *args, **opts):
        pairs = [p.strip() for p in opts["pairs"].split(",") if p.strip()] or list(
            settings.CRYPTOPAIRS_UNDERSCORE
        )
        cost = opts["cost_bps"] / 1e4
        nsplit = opts["splits"]

        dailies = {}
        for cur in pairs:
            d = _load_daily(cur)
            if d is not None and len(d) > 300:
                dailies[cur] = d
        if "BTC_USDT" not in dailies:
            self.stdout.write("❌ нет BTC для бенчмарка")
            return
        self.stdout.write(
            f"\n=== T3 баскет: {len(dailies)} пар, cost={opts['cost_bps']}bps, "
            f"topK={opts['topk']}, rebal={opts['rebalance']}д ==="
        )

        # --- ts_ens: equal-weight портфель per-asset ENSEMBLE-стратегий ---
        if opts["mode"] in ("ts_ens", "both"):
            nets = {c: _ensemble(d, cost)[2] for c, d in dailies.items()}
            port = pd.DataFrame(nets).dropna()
            idx = port.index
            port_ret = port.mean(axis=1).to_numpy()
            rets = pd.DataFrame({c: d.pct_change() for c, d in dailies.items()}).reindex(idx)
            ew_hold = rets.mean(axis=1).to_numpy()
            btc = dailies["BTC_USDT"].pct_change().reindex(idx).to_numpy()
            self.stdout.write(f"\n[ts_ens]  ({len(idx)} дней общего окна)")
            self.stdout.write("  " + _line("PORTFOLIO(ts_ens)", port_ret))
            self.stdout.write("  " + _line("BTC-hold", btc))
            self.stdout.write("  " + _line("EW-hold basket", ew_hold))
            self.stdout.write(_subperiods("ts_ens", port_ret, btc, nsplit))
            go = _ann_sharpe(port_ret) > max(_ann_sharpe(btc), _ann_sharpe(ew_hold))
            self.stdout.write(f"  >>> ts_ens vs оба бенчмарка: {'PASS ✅' if go else 'FAIL ⛔'}")

        # --- xs_topk: кросс-секционный top-K по ensemble-score ---
        if opts["mode"] in ("xs_topk", "both"):
            closes = pd.DataFrame(dict(dailies)).dropna()
            idx = closes.index
            rets = closes.pct_change()
            scores = pd.DataFrame(
                {
                    c: pd.DataFrame(
                        {f"{k}{L}": _raw_pos(closes[c], k, L) for k, L in CONFIGS}
                    ).mean(axis=1)
                    for c in closes.columns
                }
            ).reindex(idx)
            names = list(closes.columns)
            R, K, mins = opts["rebalance"], opts["topk"], opts["min_score"]
            cur_w = pd.Series(0.0, index=names)
            port_ret, turns = [], 0.0
            rv = rets.to_numpy()
            sv = scores.to_numpy()
            nn = len(idx)
            for t in range(nn):
                trn = 0.0
                if t % R == 0:
                    s = pd.Series(sv[t], index=names).dropna()
                    elig = s[s >= mins].sort_values(ascending=False)
                    chosen = list(elig.index[:K])
                    new_w = pd.Series(0.0, index=names)
                    if chosen:
                        new_w[chosen] = 1.0 / len(chosen)
                    trn = float((new_w - cur_w).abs().sum())
                    turns += trn
                    cur_w = new_w
                day_r = np.nansum(cur_w.to_numpy() * rv[t]) - trn * cost
                port_ret.append(day_r)
            port_ret = np.asarray(port_ret)
            btc = rets["BTC_USDT"].to_numpy()
            ew_hold = rets.mean(axis=1).to_numpy()
            sw_yr = turns / (nn / ANN)
            self.stdout.write(
                f"\n[xs_topk] ({len(idx)} дней, top-{K}, ребаланс {R}д, оборот ~{sw_yr:.1f} w/год)"
            )
            self.stdout.write("  " + _line("PORTFOLIO(xs_topk)", port_ret))
            self.stdout.write("  " + _line("BTC-hold", btc))
            self.stdout.write("  " + _line("EW-hold basket", ew_hold))
            self.stdout.write(_subperiods("xs_topk", port_ret, btc, nsplit))
            go = _ann_sharpe(port_ret) > max(_ann_sharpe(btc), _ann_sharpe(ew_hold))
            self.stdout.write(f"  >>> xs_topk vs оба бенчмарка: {'PASS ✅' if go else 'FAIL ⛔'}")
