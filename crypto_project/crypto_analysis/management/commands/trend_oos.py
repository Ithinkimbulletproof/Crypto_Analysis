"""manage.py trend_oos — T2 честный OOS-гейт для multi-day trend-following.

Два варианта на purged walk-forward, оба long-only спот, look-ahead-safe
(pos = сигнал.shift(1)), net от --cost-bps round-trip на переключение:

  * ADAPTIVE  — на каждом фолде берём lookback с лучшим TRAIN-Sharpe, оцениваем
    OOS. + Deflated Sharpe + PBO (селекционное смещение). Слабейший вариант.
  * ENSEMBLE  — фиксированная непрерывная экспозиция = среднее ВСЕХ сигналов
    (НЕТ выбора ⇒ нет PBO-проблемы). Честное представление трендфоллоу.

Всё vs buy-and-hold на том же OOS-окне. Переиспользует harness сигналки.
"""

import os

import numpy as np
import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.deflated_sharpe import (
    deflated_sharpe_ratio,
    sharpe_from_returns,
)
from crypto_analysis.ml_models.walk_forward import PurgedWalkForwardSplit
from crypto_analysis.trading.grid_tuner import compute_pbo
from crypto_analysis.trading.strategy_config import DATA_DIR

ANN = 365
CONFIGS = [("tsmom", L) for L in (20, 40, 60, 90, 120)] + [("ma", L) for L in (50, 100, 200)]


def _load_daily(cur):
    path = os.path.join(DATA_DIR, f"unified_data_{cur}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "date" not in df.columns or "close_price" not in df.columns:
        return None
    if np.issubdtype(df["date"].dtype, np.number):
        df["date"] = pd.to_datetime(df["date"], unit="s")
    else:
        df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    return df["close_price"].astype(float).resample("1D").last().dropna()


def _raw_pos(daily, kind, L):
    if kind == "tsmom":
        sig = (daily.pct_change(L) > 0).astype(float)
    else:
        sig = (daily > daily.rolling(L).mean()).astype(float)
    return sig.shift(1)  # look-ahead-safe


def _net_from_pos(pos, ret, cost):
    return pos * ret - pos.diff().abs() * cost


def _ann_sharpe(r):
    r = r[np.isfinite(r)]
    if len(r) < 2 or r.std() == 0:
        return float("nan")
    return r.mean() / r.std() * np.sqrt(ANN)


def _cagr_dd_cal(r):
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return float("nan"), float("nan"), float("nan")
    eq = np.cumprod(1 + r)
    cagr = eq[-1] ** (ANN / len(r)) - 1
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    cal = cagr / abs(dd) if dd < 0 else float("nan")
    return cagr, dd, cal


def _line(tag, r):
    c, d, cal = _cagr_dd_cal(r)
    return f"{tag:<14} Sharpe {_ann_sharpe(r):5.2f}  CAGR {c * 100:6.1f}%  maxDD {d * 100:6.1f}%  Calmar {cal:5.2f}"


class Command(BaseCommand):
    help = "T2 OOS-гейт trend-following (purged WF + DSR + PBO vs buy-and-hold)."

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="по умолчанию — settings.CRYPTOPAIRS (реальная вселенная 15)",
        )
        parser.add_argument("--cost-bps", type=float, default=20.0)
        parser.add_argument("--folds", type=int, default=5)
        parser.add_argument("--purge", type=int, default=30)
        parser.add_argument("--min-train", type=int, default=400)
        parser.add_argument("--blocks", type=int, default=8)

    def handle(self, *args, **opts):
        pairs = [p.strip() for p in opts["pairs"].split(",") if p.strip()]
        if not pairs:
            pairs = list(settings.CRYPTOPAIRS_UNDERSCORE)
        cost = opts["cost_bps"] / 1e4

        for cur in pairs:
            daily = _load_daily(cur)
            if daily is None or len(daily) < opts["min_train"] + 200:
                self.stdout.write(f"\n### {cur}: недостаточно данных")
                continue
            ret = daily.pct_change()

            raw = pd.DataFrame({f"{k}{L}": _raw_pos(daily, k, L) for k, L in CONFIGS})
            names = list(raw.columns)
            netcols = {n: _net_from_pos(raw[n], ret, cost) for n in names}
            netcols["BH"] = ret
            mat = pd.DataFrame(netcols).dropna()
            idx = mat.index
            arr = {n: mat[n].to_numpy() for n in names}
            bh = mat["BH"].to_numpy()
            m = len(idx)

            # Ensemble: непрерывная экспозиция = среднее всех сигналов (без выбора)
            ens_pos = raw.loc[idx].mean(axis=1)
            ens = _net_from_pos(ens_pos, ret.loc[idx], cost).to_numpy()

            splitter = PurgedWalkForwardSplit(
                n_folds=opts["folds"],
                purge_bars=opts["purge"],
                embargo_pct=0.02,
                min_train_size=opts["min_train"],
            )
            try:
                folds = splitter.split(m)
            except ValueError as e:
                self.stdout.write(f"\n### {cur}: WF не построен — {e}")
                continue

            oos_a, oos_e, oos_bh, picks = [], [], [], []
            for tr, te in folds:
                tr_sh = {n: _ann_sharpe(arr[n][tr]) for n in names}
                best = max(names, key=lambda n: tr_sh[n] if np.isfinite(tr_sh[n]) else -1e9)
                picks.append(best)
                oos_a.append(arr[best][te])
                oos_e.append(ens[te])
                oos_bh.append(bh[te])
            oos_a = np.concatenate(oos_a)
            oos_e = np.concatenate(oos_e)
            oos_bh = np.concatenate(oos_bh)
            bh_sh = _ann_sharpe(oos_bh)
            _, _, bh_cal = _cagr_dd_cal(oos_bh)

            # DSR + PBO для ADAPTIVE (селекция среди конфигов)
            full = {n: sharpe_from_returns(arr[n]) for n in names}
            best_full = max(names, key=lambda n: full[n][0] if np.isfinite(full[n][0]) else -1e9)
            sr, n_obs, skew, kurt = full[best_full]
            trials = [full[n][0] for n in names if np.isfinite(full[n][0])]
            dsr = (
                deflated_sharpe_ratio(sr, trials, n_obs, skew=skew, kurtosis=kurt)
                if np.isfinite(sr) and len(trials) >= 2
                else float("nan")
            )
            nb = opts["blocks"]
            block = m // nb
            pmat = [
                [
                    sharpe_from_returns(arr[n][b * block : (b + 1) * block if b < nb - 1 else m])[0]
                    for b in range(nb)
                ]
                for n in names
            ]
            pmat = [[x if np.isfinite(x) else 0.0 for x in row] for row in pmat]
            pbo = compute_pbo(np.asarray(pmat))

            a_sh, e_sh = _ann_sharpe(oos_a), _ann_sharpe(oos_e)
            # Calmar нужен только ENSEMBLE-гейту: ADAPTIVE проверяется по DSR/PBO.
            _, _, e_cal = _cagr_dd_cal(oos_e)
            uniq = {p: picks.count(p) for p in sorted(set(picks))}
            ens_go = e_sh > bh_sh and e_cal > bh_cal
            adp_go = (
                a_sh > bh_sh and np.isfinite(dsr) and dsr >= 0.9 and np.isfinite(pbo) and pbo < 0.5
            )

            self.stdout.write(
                f"\n### {cur}  ({m}д OOS, {len(folds)} фолдов, cost={opts['cost_bps']}bps) ==="
            )
            self.stdout.write("  " + _line("BUY&HOLD", oos_bh))
            self.stdout.write(
                "  " + _line("ADAPTIVE", oos_a) + f"  | DSR {dsr:.2f} PBO {pbo:.2f} picks {uniq}"
            )
            self.stdout.write("  " + _line("ENSEMBLE", oos_e) + "  | (без выбора → нет PBO-риска)")
            self.stdout.write(
                f"  >>> ENSEMBLE vs BH: {'PASS ✅' if ens_go else 'FAIL ⛔'}"
                f"  |  ADAPTIVE gate: {'PASS ✅' if adp_go else 'FAIL ⛔'}"
            )
