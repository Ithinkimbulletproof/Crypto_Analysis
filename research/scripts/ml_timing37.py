"""Попытка 37: скачивание данных, шаг 1 (без доходностей) и шаг 2 (вердикт).

Спецификация — research/README.md, раздел «Попытка 37: ML-ансамбль для
тайминга ликвидных перпов — предрегистрация». Контракт данных и модели — в
ml37.py, поиск гиперпараметров — в ml_hpo37.py (запускает владелец).

    python -m research.scripts.ml_timing37 --fetch     шаг run_pipeline fetch_perp37
    python -m research.scripts.ml_timing37 --step 1    санитарный отчёт без доходностей
    python -m research.scripts.ml_timing37 --step 2    единственный прогон с вердиктом

Шаг 2 до чтения любой метки или цены позже 2021-12-31 сверяет замороженный
JSON поиска: файл в git без правок, sha256 = FROZEN_HPO_SHA256, хэш данных
discovery, пересчитанный по ПОЛНЫМ данным, хэши кода, версии библиотек.
Любое несовпадение — поломка. Во время перефитов печатаются только номер, Q,
число строк и время; D и метрики периода проверки считаются один раз в конце.
Код возврата 1 — любой исход, кроме 1, и любая поломка.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from . import binance_archive as ba
from . import ml37 as m
from .funding_neutral_sorts import trial_threshold_sigma

# Заполняется коммитом «Попытка 37: гиперпараметры заморожены».
FROZEN_HPO_SHA256 = ""

REPO = Path(__file__).resolve().parents[2]
HPO_JSON = REPO / "research" / "attempt37_hpo.json"
REFIT_DIR = m.ATTEMPT_DIR / "refits"
README = REPO / "research" / "README.md"
REGISTRATION = "## Попытка 37: ML-ансамбль для тайминга ликвидных перпов — предрегистрация"

LAST_MONTH = "2026-08"
WORKERS = 32
GENERIC_DUP_SHARE = 0.001

# ════════════════════════════════════════════════════════════════
# Общее: git, хэши, печать
# ════════════════════════════════════════════════════════════════


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes() -> dict[str, str]:
    """sha256 файлов, входящих в code_sha256 (байты с LF)."""
    out = {}
    for name in ("ml37.py", "ml_hpo37.py"):
        raw = (REPO / "research" / "scripts" / name).read_bytes().replace(b"\r\n", b"\n")
        out[name] = hashlib.sha256(raw).hexdigest()
    return out


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False)


def versions() -> dict[str, str]:
    import catboost
    import hmmlearn
    import lightgbm
    import optuna
    import sklearn
    import torch
    import xgboost

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
        "catboost": catboost.__version__,
        "optuna": optuna.__version__,
        "torch": torch.__version__,
        "hmmlearn": hmmlearn.__version__,
    }


def p(text: str = "") -> None:
    print(text, flush=True)


# ════════════════════════════════════════════════════════════════
# Скачивание (шаг run_pipeline fetch_perp37)
# ════════════════════════════════════════════════════════════════

_local = threading.local()


def session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=3))
        _local.session = s
    return s


def _frame_bars(raw_frames: list[pd.DataFrame], symbol: str) -> pd.DataFrame:
    """Склейка klines-подобных файлов: дата, проверка полуночи, дубли."""
    if not raw_frames:
        return pd.DataFrame()
    df = pd.concat(raw_frames, ignore_index=True)
    df["open_time"] = ba._normalize_epoch(df["open_time"])
    df["date"] = df["open_time"].dt.floor("D")
    if (df["open_time"] != df["date"]).any():
        raise m.Breakage(f"{symbol}: open_time не в 00:00 UTC")
    df["symbol"] = symbol
    return df


def _download(symbol: str, dataset: str, months: list[str]) -> tuple[list, list[str]]:
    frames, keys = [], []
    for month in months:
        raw = ba.fetch_archive_file(symbol, month, "um", dataset, "1d", session())
        if raw is None:
            continue
        keys.append(ba.archive_key(symbol, month, "um", dataset, "1d"))
        frames.append(ba.read_archive_csv(raw, ba.KLINE_COLUMNS))
    return frames, keys


def fetch_series(symbol: str, dataset: str) -> tuple[pd.DataFrame, list[str], int]:
    """Месячные файлы до 2026-08 плюс дневные на дни внутри истории, которых
    нет в месячных (обрезанные месячные файлы). Возвращает (бары, ключи, докачано)."""
    months = [x for x in ba.list_months(symbol, "1d", "um", session(), dataset) if x <= LAST_MONTH]
    frames, keys = _download(symbol, dataset, months)
    bars = _frame_bars(frames, symbol)
    if bars.empty:
        return bars, keys, 0
    days = pd.date_range(bars["date"].min(), min(bars["date"].max(), m.DATA_END), freq="D")
    missing = days.difference(pd.DatetimeIndex(bars["date"].unique()))
    filled = 0
    extra = []
    for day in missing:
        period = day.strftime("%Y-%m-%d")
        raw = ba.fetch_archive_file(symbol, period, "um", dataset, "1d", session())
        if raw is None:
            continue
        keys.append(ba.archive_key(symbol, period, "um", dataset, "1d"))
        extra.append(ba.read_archive_csv(raw, ba.KLINE_COLUMNS))
        filled += 1
    if extra:
        bars = pd.concat([bars, _frame_bars(extra, symbol)], ignore_index=True)
    bars = bars[bars["date"] <= m.DATA_END]
    return bars, keys, filled


def _dedupe_bars(bars: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Один день дважды: остаётся бар с большим числом сделок."""
    bars = bars.sort_values(["symbol", "date", "trades"], ascending=[True, True, False])
    dup = bars.duplicated(["symbol", "date"])
    differing = bars[bars.duplicated(["symbol", "date"], keep=False)].drop_duplicates(
        ["symbol", "date", "close", "volume"]
    )
    n_diff = int(differing.duplicated(["symbol", "date"]).sum())
    return bars[~dup], n_diff


def fetch() -> int:
    m.ATTEMPT_DIR.mkdir(parents=True, exist_ok=True)
    symbols = [s for s in ba.list_symbols("um", session(), "klines") if m.PERP_RE.match(s)]
    p(f"USDT-перпов в бакете (включая делистнутые): {len(symbols)}")

    all_keys: list[str] = []
    frames, filled = [], 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for k, (bars, keys, n) in enumerate(
            pool.map(lambda s: fetch_series(s, "klines"), symbols), 1
        ):
            frames.append(bars)
            all_keys += keys
            filled += n
            if k % 100 == 0:
                p(f"  klines: {k}/{len(symbols)}")
    klines = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    klines, n_diff = _dedupe_bars(klines)
    if n_diff > GENERIC_DUP_SHARE * len(klines):
        raise m.Breakage(f"расходящихся дублей баров {n_diff} больше 0.1%")
    bad_taker = (klines["taker_buy_quote_volume"] < 0) | (
        klines["taker_buy_quote_volume"] > klines["quote_volume"] * (1 + 1e-9)
    )
    if bad_taker.any():
        # Дефект архива в отдельном баре (QNTUSDT 2023-09-20: taker больше оборота):
        # taker-колонка бара становится NaN, признаки taker в его окнах — NaN, и
        # строка не допускается по правилу полного окна. Поломка — только если
        # таких баров больше MAX_BAD_TAKER.
        show = klines[bad_taker][["symbol", "date", "quote_volume", "taker_buy_quote_volume"]]
        p(
            f"taker_buy_quote_volume вне [0, quote_volume] — колонка обнулена в NaN:\n{show.to_string()}"
        )
        if bad_taker.mean() > m.MAX_BAD_TAKER:
            raise m.Breakage(f"баров с taker вне [0, quote_volume] {bad_taker.mean():.4%} > 0.01%")
        klines.loc[bad_taker, "taker_buy_quote_volume"] = np.nan
    cols = ["symbol", "date", "open", "high", "low", "close", "volume", "quote_volume", "trades",
            "taker_buy_quote_volume"]  # fmt: skip
    klines = klines[cols].sort_values(["symbol", "date"]).reset_index(drop=True)
    klines.to_parquet(m.KLINES, index=False)
    p(f"klines: {len(klines):,} баров, {klines['symbol'].nunique()} символов; "
      f"докачано дневных файлов: {filled}; расходящихся дублей: {n_diff}")  # fmt: skip

    # Премия и фондирование — только перпам, хоть раз попавшим в топ-30 по adv_30.
    spot = pd.read_parquet(m.SPOT_PANEL, columns=["symbol", "date", "volume", "trades"])
    bars = m.live_bars(klines, m.DATA_END)
    frame = m.admission(bars, m.spot_alive(spot))
    frame["candidate"] = frame["spot_live"] & ~frame["excluded"] & frame["adv_30"].notna()
    top = m.top_by_adv(frame, "candidate", m.FETCH_TOP)
    chosen = sorted(set(top["symbol"]) | {"BTCUSDT"})
    p(f"перпов, хоть раз попавших в топ-{m.FETCH_TOP}: {len(chosen)}")

    prem_frames, fund_frames = [], []

    def premium_task(sym):
        bars_p, keys, _ = fetch_series(sym, "premiumIndexKlines")
        return bars_p, keys

    def funding_task(sym):
        months = [
            x for x in ba.list_months(sym, "1d", "um", session(), "fundingRate") if x <= LAST_MONTH
        ]
        out, keys = [], []
        for month in months:
            fr = ba.fetch_funding_rate(sym, month, session=session())
            if len(fr):
                out.append(fr)
                keys.append(ba.archive_key(sym, month, "um", "fundingRate"))
        return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), keys

    with ThreadPoolExecutor(WORKERS) as pool:
        for bars_p, keys in pool.map(premium_task, chosen):
            if not bars_p.empty:
                prem_frames.append(bars_p[["symbol", "date", "close"]])
            all_keys += keys
        for fr, keys in pool.map(funding_task, chosen):
            if not fr.empty:
                fund_frames.append(fr)
            all_keys += keys
    premium = pd.concat(prem_frames, ignore_index=True).drop_duplicates(["symbol", "date"])
    premium.sort_values(["symbol", "date"]).to_parquet(m.PREMIUM, index=False)
    funding = pd.concat(fund_frames, ignore_index=True)
    funding.to_parquet(m.FUNDING, index=False)
    p(f"премия: {len(premium):,} баров; фондирование: {len(funding):,} начислений")

    # Только диагностика: metrics BTCUSDT.
    days = pd.date_range("2020-09-01", m.DATA_END.tz_convert(None), freq="D")
    metric_frames = []

    def metrics_task(day):
        period = day.strftime("%Y-%m-%d")
        fr = ba.fetch_metrics("BTCUSDT", period, session=session())
        key = ba.archive_key("BTCUSDT", period, "um", "metrics") if len(fr) else None
        return fr, key

    with ThreadPoolExecutor(WORKERS) as pool:
        for fr, key in pool.map(metrics_task, days):
            if key:
                metric_frames.append(fr)
                all_keys.append(key)
    pd.concat(metric_frames, ignore_index=True).to_parquet(m.METRICS_BTC, index=False)

    manifest = []
    for key in sorted(set(all_keys)):
        path = ba.CACHE_DIR / key.removeprefix("data/")
        manifest.append({"key": key, "size": path.stat().st_size, "sha256": sha256_file(path)})
    man = pd.DataFrame(manifest)
    man.to_csv(m.MANIFEST, index=False, lineterminator="\n")
    p(f"манифест: {len(man):,} файлов, sha256 {sha256_file(m.MANIFEST)}")
    return 0


# ════════════════════════════════════════════════════════════════
# Шаг 1: санитарный отчёт без доходностей
# ════════════════════════════════════════════════════════════════

FORBIDDEN = {"y", "R", "r", "phi", "exit_close", "fwd_ret_7d", "w", "D", "position"}


def refuse_returns(frame: pd.DataFrame) -> None:
    """Функция отчёта по P не принимает меток, доходностей, позиций и D."""
    bad = FORBIDDEN & set(frame.columns)
    if bad:
        raise m.Breakage(f"отчёту шага 1 переданы запрещённые колонки: {sorted(bad)}")


def p_report(rows: pd.DataFrame, cost_params: dict) -> None:
    """Счётчики по P: размеры, неполные окна, ожидаемая стоимость единицы объёма."""
    refuse_returns(rows)
    total = len(rows)
    incomplete = int((~rows["complete"]).sum())
    p(f"  строк панели на P: {total:,}; без полного окна признаков: {incomplete:,} "
      f"({incomplete / max(total, 1):.2%})")  # fmt: skip
    for feat in m.FEATURES:
        bad = int((~np.isfinite(rows[feat].to_numpy(dtype=float))).sum())
        if bad:
            p(f"    {feat}: NaN/inf {bad:,}")
    basket = rows[(rows["rank"] <= m.BASKET_N) & (rows["date"].dt.dayofweek == 0)]
    unit = []
    for row in basket.itertuples(index=False):
        sp, rv, adv = cost_params[(row.date, row.symbol)]
        c = m.unit_cost(sp, rv, adv, 0.4 * m.CAPITAL * m.SIGMA_REF / max(rv, 1e-9) / m.BASKET_N)
        unit.append({"year": row.date.year, "symbol": row.symbol, **c})
    u = pd.DataFrame(unit)
    if len(u):
        u["total"] = u[["fee", "spread", "slippage"]].sum(axis=1)
        p("  ожидаемая стоимость единицы объёма в корзине при |w| = 0.4 (медиана по годам):")
        p(
            (u.groupby("year")[["fee", "spread", "slippage", "total"]].median() * 100)
            .round(4)
            .to_string()
        )


def invariance_check(inputs: dict, full: m.Dataset, cuts: list[pd.Timestamp]) -> float:
    """Признаки и состав панели при обрезке данных после даты: максимум разности."""
    worst = 0.0
    feats_full = full.features.set_index(["symbol", "date"])[list(m.FEATURES)]
    for cut in cuts:
        cut_inputs = {
            "klines": inputs["klines"][inputs["klines"]["date"] <= cut],
            "premium": inputs["premium"][inputs["premium"]["date"] <= cut],
            "funding": inputs["funding"][
                np.asarray(
                    ba._normalize_epoch(inputs["funding"]["calc_time"]).round("h").floor("D") <= cut
                )
            ],
            "spot": inputs["spot"][inputs["spot"]["date"] <= cut],
        }
        ds = m.build_dataset(cut_inputs, cut)
        sample = ds.features[ds.features["date"] <= cut - pd.Timedelta(days=m.LIFE_PAUSE)]
        a = sample.set_index(["symbol", "date"])[list(m.FEATURES)]
        b = feats_full.reindex(a.index)
        diff = np.nanmax(np.abs(a.to_numpy(dtype=float) - b.to_numpy(dtype=float)))
        both_nan = np.isnan(a.to_numpy(dtype=float)) == np.isnan(b.to_numpy(dtype=float))
        worst = max(worst, float(diff if np.isfinite(diff) else 0.0), float((~both_nan).sum()))
        pan_a = ds.panel[ds.panel["date"] <= cut - pd.Timedelta(days=m.LIFE_PAUSE)]
        pan_b = full.panel[full.panel["date"] <= cut - pd.Timedelta(days=m.LIFE_PAUSE)]
        same = (
            pan_a[["symbol", "date"]]
            .reset_index(drop=True)
            .equals(pan_b[["symbol", "date"]].reset_index(drop=True))
        )
        p(f"  обрезка по {cut.date()}: max |Δ признака| {diff:.3g}; NaN не совпали {int((~both_nan).sum())}; "
          f"состав панели {'совпал' if same else 'НЕ СОВПАЛ'}")  # fmt: skip
        if not same:
            worst = max(worst, 1.0)
    return worst


def hmm_prefix_check(full: m.Dataset, n: int = 3) -> float:
    """Фильтр HMM в t = последняя строка predict_proba hmmlearn на префиксе."""
    from hmmlearn.hmm import GaussianHMM

    obs = full.hmm_obs
    x = obs[["ell", "lsig"]].to_numpy(dtype=float)
    worst = 0.0
    rng = np.random.default_rng(m.SEED)
    for fit in rng.choice(full.hmm_fits, size=min(n, len(full.hmm_fits)), replace=False):
        in_month = (obs["date"] >= fit.month) & (obs["date"] < fit.month + pd.offsets.MonthBegin(1))
        last = int(np.flatnonzero(in_month.to_numpy())[-1])
        z = (x[: last + 1] - fit.mean) / fit.sd
        model = GaussianHMM(n_components=3, covariance_type="diag")
        model.startprob_, model.transmat_, model.means_ = fit.start, fit.trans, fit.means
        model.covars_ = fit.variances
        ref = model.predict_proba(z)[-1][fit.order]
        alpha, _ = m.forward_filter(z, fit.start, fit.trans, fit.means, fit.variances)
        worst = max(worst, float(np.abs(alpha[-1][fit.order] - ref).max()))
    return worst


def step1() -> int:
    m.check_calendars()
    cuts = m.samples()
    p("== Шаг 1 попытки 37: санитарный отчёт без доходностей ==")
    p(f"порог t: {m.threshold():.4f}")
    p(f"P: {cuts['P'][0].date()} .. {cuts['P'][-1].date()}, {len(cuts['P'])} недель; "
      f"P_post {len(cuts['P_post'])}; B {len(cuts['B'])}; годы "
      + ", ".join(f"{y} {len(cuts[str(y)])}" for y in range(2022, 2027)))  # fmt: skip
    p(f"перефиты: {len(m.refit_dates())} ({m.refit_dates()[0].date()} .. {m.refit_dates()[-1].date()}); "
      f"оценок HMM: {len(m.hmm_months())}")  # fmt: skip

    inputs = m.read_inputs(m.DATA_END)
    ds = m.build_dataset(inputs, m.DATA_END)
    start = m.discovery_start(ds.count)
    days = (m.DISC_LAST_ROW - start).days + 1
    p(f"начало discovery по правилу: {start.date()} (зарегистрировано {m.DISC_FIRST.date()}); "
      f"дней discovery {days} (зарегистрировано {m.DISC_DAYS})")  # fmt: skip
    if start != m.DISC_FIRST or days != m.DISC_DAYS:
        p(
            "  РАСХОЖДЕНИЕ с регистрацией: календари пересчитываются до поиска (свободное исправление)"
        )

    # Архив.
    fr = ds.funding
    p(f"фондирование: отметок дальше 60 с от часа {fr.off_hour}; фантомных начислений "
      f"{fr.phantom}; одинаковых дублей {fr.duplicates}")  # fmt: skip
    intervals = inputs["funding"]["funding_interval_hours"].value_counts().sort_index()
    p(f"  интервалы фондирования, ч: {intervals.to_dict()}")

    # Панель.
    cnt = ds.count
    disc_cnt = cnt[(cnt.index >= start) & (cnt.index <= m.DISC_LAST_ROW)]
    p_cnt = cnt.reindex(cuts["P"])
    p(f"допущено в день discovery: мин {disc_cnt.min()}, медиана {disc_cnt.median():.0f}; "
      f"в понедельник P: мин {p_cnt.min()}, медиана {p_cnt.median():.0f}")  # fmt: skip
    if disc_cnt.min() < m.MIN_PANEL or p_cnt.min() < m.MIN_PANEL or p_cnt.isna().any():
        raise m.Breakage("меньше 10 допущенных в день discovery или в понедельник P")
    members = ds.panel.merge(
        ds.frame[["symbol", "date", "adv_30"]], on=["symbol", "date"], how="left"
    )
    sig = m.sigma30(ds.bars)
    members = members.merge(sig, on=["symbol", "date"], how="left")
    summary = members.groupby("symbol").agg(
        first=("date", "min"), last=("date", "max"), days=("date", "size"),
        adv=("adv_30", "median"), sigma=("sigma", "median"), best_rank=("rank", "min"),
    )  # fmt: skip
    p(f"инструментов, хоть раз побывавших в панели: {len(summary)}; в корзине: "
      f"{int((summary['best_rank'] <= m.BASKET_N).sum())}")  # fmt: skip
    p(summary.sort_values("first").to_string(float_format=lambda v: f"{v:,.4g}"))
    pegged = summary[summary["sigma"] < 0.005]
    if len(pegged):
        raise m.Breakage(f"в панели не-монеты с σ < 0.5%: {list(pegged.index)}")
    excluded = ds.frame[ds.frame["excluded"]]["symbol"].unique()
    no_spot = ds.frame[~ds.frame["spot_live"] & ~ds.frame["excluded"]]["symbol"].unique()
    p(
        f"исключены списком: {len(excluded)} символов; без живой спотовой пары хоть раз: {len(no_spot)}"
    )
    p(f"  списком: {', '.join(sorted(excluded)[:60])}")
    weekly = ds.panel[ds.panel["date"].isin(cuts["P"])]
    changes = []
    prev = None
    for _, grp in weekly.groupby("date"):
        cur = set(grp[grp["rank"] <= m.BASKET_N]["symbol"])
        if prev is not None:
            changes.append(len(cur - prev))
        prev = cur
    p(
        f"смен корзины K_t в неделю: медиана {np.median(changes):.0f}, среднее {np.mean(changes):.2f}"
    )
    ends = ds.bars[ds.bars["life_end"]][["symbol", "date"]]
    in_basket = weekly[weekly["rank"] <= m.BASKET_N]
    dead = ends.merge(in_basket[["symbol"]].drop_duplicates(), on="symbol")
    dead = dead[(dead["date"] >= m.P_FIRST) & (dead["date"] <= m.DATA_END)]
    p(f"концы жизни у монет корзины внутри P: {len(dead)} {dead.to_dict('records')}")

    # Признаки.
    disc = m.discovery_rows(ds)
    p(f"строк discovery: {len(disc):,} ({disc['symbol'].nunique()} монет)")
    q = disc[list(m.FEATURES)].quantile([0.01, 0.5, 0.99]).T
    p("квантили признаков на discovery (1% / 50% / 99%):")
    p(q.to_string(float_format=lambda v: f"{v:.3g}"))
    for k, (name, s, e) in enumerate(m.FOLDS, 1):
        tr = disc[disc["role"].str.contains(f"t{k}")]
        va = disc[disc["role"].str.contains(f"v{k}")]
        base = tr["y"].mean()
        p(f"  {name}: обучение {tr['date'].min().date()} .. {tr['date'].max().date()} ({len(tr):,}), "
          f"проверка {s.date()} .. {e.date()} ({len(va):,}); доля y=1 {base:.3f} / {va['y'].mean():.3f}; "
          f"log-loss константы {m.log_loss(va['y'].to_numpy(), np.full(len(va), base)):.5f}")  # fmt: skip
    occ = ds.features[(ds.features["symbol"] == "BTCUSDT") & (ds.features["date"] <= m.DISC_END)]
    p(f"HMM на discovery: средние hmm_mid {occ['hmm_mid'].mean():.3f}, hmm_high {occ['hmm_high'].mean():.3f}; "
      f"оценок {len(ds.hmm_fits)}, упавших запусков EM {sum(f.failed for f in ds.hmm_fits)}")  # fmt: skip

    p_rows = m.panel_rows(ds, m.P_FIRST, m.P_LAST)
    spot_cost = m.spot_costs(inputs["spot"])
    short = p_rows[p_rows["rank"] <= m.BASKET_N][["symbol", "date"]].copy()
    short["spot"] = [
        m.spot_symbol(s, d) for s, d in zip(short["symbol"], short["date"], strict=True)
    ]
    short = short.merge(spot_cost[["spot", "date", "adv_bars"]], on=["spot", "date"], how="left")
    short = short[short["adv_bars"] < 30]
    p(f"строк корзины на P со спотовой историей короче 30 баров (adv_30 по имеющимся): {len(short)} "
      f"{sorted(short['symbol'].unique())}")  # fmt: skip
    cost_params = m.cost_table(p_rows[(p_rows["rank"] <= m.BASKET_N)], spot_cost)
    p_report(p_rows.drop(columns=[c for c in p_rows.columns if c in FORBIDDEN]), cost_params)
    share = (~p_rows["complete"]).mean()
    if share > m.MAX_BROKEN:
        raise m.Breakage(f"строк панели без полного окна {share:.2%} > 1%")

    for q_start in m.refit_dates():
        n_rows = int(
            ((ds.panel["date"] >= m.DISC_FIRST) & (ds.panel["date"] <= m.train_end(q_start))).sum()
        )
        p(f"  перефит {q_start.date()}: строк панели в окне обучения {n_rows:,}")

    p("инвариантность к обрезке (реальные данные, только максимум разности):")
    worst = invariance_check(inputs, ds, [m.ts("2021-03-31"), m.DISC_END])
    hmm_err = hmm_prefix_check(ds)
    p(f"  фильтр HMM против predict_proba на префиксе: max |Δ| {hmm_err:.2e}")
    if worst > 0 or hmm_err > 1e-8:
        raise m.Breakage("проверка инвариантности не прошла")

    data_sha = m.discovery_hash(ds.features, ds.panel, disc, ds.hmm_obs)
    p(f"data_sha256 (по полным данным): {data_sha}")
    p(f"code_sha256: {code_hashes()}")
    if m.MANIFEST.exists():
        p(f"manifest_sha256: {sha256_file(m.MANIFEST)}")
    return 0


# ════════════════════════════════════════════════════════════════
# Шаг 2: единственный прогон с вердиктом
# ════════════════════════════════════════════════════════════════


def check_frozen(full: m.Dataset) -> dict:
    """Проверки замороженного JSON до чтения любой метки или цены после 2021-12-31."""
    if not FROZEN_HPO_SHA256:
        raise m.Breakage("FROZEN_HPO_SHA256 пуст: гиперпараметры не заморожены коммитом")
    rel = HPO_JSON.relative_to(REPO).as_posix()
    if git("ls-files", "--error-unmatch", rel).returncode != 0:
        raise m.Breakage("JSON поиска не отслеживается git")
    if git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        raise m.Breakage("JSON поиска изменён относительно HEAD")
    if sha256_file(HPO_JSON) != FROZEN_HPO_SHA256:
        raise m.Breakage("sha256 JSON не равен FROZEN_HPO_SHA256")
    frozen = json.loads(HPO_JSON.read_text(encoding="utf-8"))
    disc = m.discovery_rows(full)
    data_sha = m.discovery_hash(full.features, full.panel, disc, full.hmm_obs)
    if data_sha != frozen["data"]["data_sha256"]:
        raise m.Breakage("хэш discovery по полным данным не совпал с JSON")
    if code_hashes() != frozen["code_sha256"]:
        raise m.Breakage("хэши кода не совпали с JSON")
    if git("merge-base", "--is-ancestor", frozen["code_commit"], "HEAD").returncode != 0:
        raise m.Breakage("code_commit JSON не предок HEAD")
    if versions() != frozen["versions"]:
        raise m.Breakage(f"версии библиотек не совпали: {versions()} против {frozen['versions']}")
    if list(m.FEATURES) != frozen["features"]:
        raise m.Breakage("список признаков не совпал с JSON")
    for name in m.MODELS:
        info = frozen["models"][name]
        done = sum(info["counts"].values())
        if done < m.BUDGETS[name] or info["counts"].get("COMPLETE", 0) == 0:
            raise m.Breakage(f"{name}: бюджет поиска не добран")
        if info["counts"].get("FAIL", 0) > 0.1 * m.BUDGETS[name]:
            raise m.Breakage(f"{name}: FAIL больше 10% бюджета")
    p(f"заморозка проверена: прогонов поиска {frozen.get('hpo_run', 1)}")
    return frozen


def refit_predictions(
    full: m.Dataset, rows_lab: pd.DataFrame, frozen: dict, data_sha: str
) -> pd.DataFrame:
    """19 перефитов замороженного конвейера; прогнозы кэшируются по (Q, sha JSON, хэш данных)."""
    REFIT_DIR.mkdir(parents=True, exist_ok=True)
    windows = m.Windows(full.features)
    refits = m.refit_dates()
    targets_all = m.panel_rows(full, refits[0], m.DATA_END)
    targets_all = targets_all[targets_all["complete"]]
    out = []
    for k, q_start in enumerate(refits):
        q_end = refits[k + 1] - pd.Timedelta(days=1) if k + 1 < len(refits) else m.DATA_END
        cache = REFIT_DIR / f"{q_start.date()}_{FROZEN_HPO_SHA256[:12]}_{data_sha[:12]}.parquet"
        target = targets_all[(targets_all["date"] >= q_start) & (targets_all["date"] <= q_end)]
        train = m.training_rows(rows_lab, m.DISC_FIRST, q_start)
        started = time.time()
        if cache.exists():
            pred = pd.read_parquet(cache)
        else:
            pred = target[["symbol", "date"]].copy()
            for name in m.MODELS:
                params = frozen["models"][name]["best_params"]
                (probs,), _, _ = m.fit_predict(name, params, train, [target], windows)
                pred[f"p_{name}"] = probs
            if k == 0:
                for name in m.MODELS:
                    params = frozen["models"][name]["best_params"]
                    (again,), _, _ = m.fit_predict(name, params, train, [target], windows)
                    tol = 1e-6 if name == "lstm" else 0.0
                    if np.abs(again - pred[f"p_{name}"].to_numpy()).max() > tol:
                        raise m.Breakage(f"повтор первого перефита не совпал: {name}")
            pred["pi"] = train["y"].mean()
            pred["refit"] = q_start
            pred.to_parquet(cache, index=False)
        p(f"  перефит {k + 1}/{len(refits)} Q={q_start.date()}: строк обучения {len(train):,}, "
          f"прогнозов {len(pred):,}, {time.time() - started:.0f} с")  # fmt: skip
        out.append(pred)
    preds = pd.concat(out, ignore_index=True)
    preds["p"] = preds[[f"p_{n}" for n in m.MODELS]].mean(axis=1)
    return preds


def build_book(
    full: m.Dataset, preds: pd.DataFrame, kappa: float, model: str = "p", top: int = m.BASKET_N
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Строки корзины на понедельники P с v, w, R, r и эталонами; плюс w панели."""
    cuts = m.samples()
    monday = full.panel[full.panel["date"].isin(cuts["P"])]
    monday = monday.merge(preds[["symbol", "date", model, "pi"]], on=["symbol", "date"], how="left")
    monday["w"] = m.exposure(monday[model].to_numpy(), monday["pi"].to_numpy(), kappa)
    no_pred = monday["w"].isna() & (monday["rank"] <= top)
    monday["w"] = monday["w"].fillna(0.0)
    basket = monday[monday["rank"] <= top].copy()
    share = no_pred.sum() / max(len(basket), 1)
    if share > m.MAX_BROKEN:
        raise m.Breakage(f"монето-недель корзины без прогноза {share:.2%} > 1%")
    sig = m.sigma30(full.bars)
    basket = basket.merge(sig, on=["symbol", "date"], how="left")
    if basket["sigma"].isna().any():
        raise m.Breakage("нет σ̂_30 у строки корзины")
    basket["v"] = m.sleeve(basket["sigma"].to_numpy())
    hold = m.holding_returns(full.bars, full.f, basket, m.DATA_END)
    basket = basket.merge(hold, on=["symbol", "date"], how="left")
    if (basket["R"].abs() > m.MAX_WEEKLY_R).any() or basket["R"].isna().any():
        raise m.Breakage("|R| > 500% за неделю или нет доходности удержания")
    w_hat = m.static_benchmark(basket.assign(in_basket=True))
    basket["base_w"] = basket["symbol"].map(w_hat)
    fast = m.fast_benchmark(monday[["symbol", "date", "w"]], w_hat)
    basket["base_fast"] = [
        fast.get((s, d), np.nan) for s, d in zip(basket["symbol"], basket["date"], strict=True)
    ]
    basket["base_fast"] = basket["base_fast"].fillna(basket["base_w"])
    counters = {
        "no_pred": int(no_pred.sum()),
        "gap": int(basket["gap"].sum()),
        "missing_funding": int(basket["missing_funding"].sum()),
        "held_days": int(basket["held_days"].sum()),
        "delisted": int(basket["delisted"].sum()),
        "w_hat": w_hat,
    }
    return basket, monday, counters


def perf(series: pd.Series) -> dict:
    x = series.dropna()
    wealth = (1 + x).cumprod()
    years = len(x) / 52
    return {
        "mean": x.mean(),
        "sharpe": x.mean() / x.std(ddof=1) * np.sqrt(52) if x.std(ddof=1) > 0 else np.nan,
        "cagr": wealth.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "maxdd": (wealth / wealth.cummax() - 1).min(),
    }


def step2() -> int:
    m.check_calendars()
    p("== Шаг 2 попытки 37: единственный прогон с вердиктом ==")
    inputs = m.read_inputs(m.DATA_END)
    full = m.build_dataset(inputs, m.DATA_END)
    frozen = check_frozen(full)
    data_sha = frozen["data"]["data_sha256"]
    kappa = frozen["ensemble"]["kappa"]

    rows = m.panel_rows(full, m.DISC_FIRST, m.DATA_END)
    rows = rows[rows["complete"]]
    lab = m.labels(full.bars, m.DATA_END, m.DATA_END)
    rows_lab = rows.merge(lab, on=["symbol", "date"], how="inner")
    preds = refit_predictions(full, rows_lab, frozen, data_sha)

    spot_cost = m.spot_costs(inputs["spot"])
    basket, _, counters = build_book(full, preds, kappa)
    held = counters["held_days"]
    if counters["missing_funding"] > m.MAX_BROKEN * held:
        raise m.Breakage("больше 1% удерживаемых монето-дней без начисления")
    if counters["gap"] > m.MAX_GAP_LABEL * len(basket):
        raise m.Breakage("больше 0.5% монето-недель корзины с пропуском на t+7")
    cost_params = m.cost_table(basket, spot_cost)
    cuts = m.samples()
    weekly = m.run_book(basket, cost_params, cuts["P"])
    d = weekly["D"]
    res = m.classify(d, weekly["D_gross"], d.loc[cuts["P_post"]], weekly["D_fast"])
    band = m.sharpe_band(d)

    p("")
    p("== Вердикт ==")
    p(
        f"D на P ({len(d)} недель): {d.mean() * 100:+.4f}% в неделю; валовый {weekly['D_gross'].mean() * 100:+.4f}%"
    )
    p(f"C1: t_rule(D) = {res['t']:.3f} при пороге {m.threshold():.4f} -> {res['C1']}")
    p(f"C2: t_rule(D на P_post) = {res['t_post']:.3f} при пороге {m.C2_T} -> {res['C2']}")
    p(f"C3: t_rule(D_fast) = {res['t_fast']:.3f} при пороге {m.C3_T} -> {res['C3']}")
    p(f"t_rule(D^gross) = {res['t_gross']:.3f}")
    p(f"годовой Sharpe D {band['sharpe']:.2f}; 95%: {band['lo95']:.2f} .. {band['hi95']:.2f}; "
      f"нижняя граница на уровне порога {band['lo_thr']:.2f}")  # fmt: skip
    p(f"ИСХОД: {res['outcome']}")
    p(f"счётчики: без прогноза {counters['no_pred']}, пропуск на t+7 {counters['gap']}, "
      f"делистингов {counters['delisted']}, дней без начисления {counters['missing_funding']}/{held}")  # fmt: skip

    diagnostics(full, preds, basket, weekly, cost_params, spot_cost, frozen, cuts)
    return 0 if res["outcome"] == "1" else 1


def diagnostics(full, preds, basket, weekly, cost_params, spot_cost, frozen, cuts) -> None:
    """Диагностика, которая никогда не становится вердиктом."""
    p("")
    p("== Диагностика (вердикт не меняет) ==")
    costs = weekly[["fee", "spread", "slippage", "delisting"]].mean() * 52 * 100
    p(
        f"издержки, % годовых: {costs.round(3).to_dict()}; оборот {weekly['turnover'].mean() * 52:.1f} капиталов в год"
    )
    p(f"средние w {basket['w'].mean():.3f}, |w| {basket['w'].abs().mean():.3f}, "
      f"доля клиппинга {(basket['w'].abs() >= 1).mean():.2%}")  # fmt: skip
    ew = basket.groupby("date")["r"].mean().reindex(cuts["P"]).fillna(0.0)
    btc = basket[basket["symbol"] == "BTCUSDT"].set_index("date")["r"].reindex(cuts["P"])
    for name, series in (
        ("стратегия net", weekly["strategy"]),
        ("эталон ŵ_i", weekly["benchmark"]),
        ("EW-hold корзины", ew),
        ("BTC-hold", btc),
    ):
        stats = perf(series)
        p(f"  {name:16s} среднее {stats['mean'] * 100:+.3f}%/нед, Sharpe {stats['sharpe']:.2f}, "
          f"CAGR {stats['cagr']:+.1%}, maxDD {stats['maxdd']:.1%}")  # fmt: skip
    years = ("2022", "2023", "2024", "2025", "2026")
    for label, cut in (
        ("B", cuts["B"]),
        ("P_post", cuts["P_post"]),
        *((y, cuts[y]) for y in years),
    ):
        part = weekly["D"].loc[cut]
        p(f"  D на {label}: {part.mean() * 100:+.4f}%/нед, t {m.t_rule(part):.2f}")
    for year in ("2022", "2023", "2024", "2025", "2026"):
        rest = weekly["D"].drop(cuts[year])
        p(f"  без {year}: t {m.t_rule(rest):.2f}")
    ac = [weekly["D"].autocorr(k) for k in range(1, 5)]
    p(f"автокорреляция D на лагах 1–4: {np.round(ac, 3).tolist()}")
    total = weekly["D"].sum()
    top = weekly["D"].sort_values(ascending=False)
    p(f"сумма D {total * 100:.2f} п.п.; лучшие 1/5/10 недель: "
      f"{top.iloc[:1].sum() * 100:.2f} / {top.iloc[:5].sum() * 100:.2f} / {top.iloc[:10].sum() * 100:.2f}")  # fmt: skip
    for day in ("2022-05-09", "2022-11-07"):
        if m.ts(day) in weekly.index:
            p(f"  неделя {day}: D {weekly.loc[m.ts(day), 'D'] * 100:+.3f}%")
    for n_trials in (60, 402):
        thr = trial_threshold_sigma(n_trials)
        p(f"порог при N = {n_trials}: {thr:.4f}; прошёл бы: {m.t_rule(weekly['D']) > thr}")

    # Качество прогноза по моделям и годам: только понедельники корзины и все дни панели.
    lab = m.labels(full.bars, m.DATA_END, m.DATA_END)[["symbol", "date", "y"]]
    scored = preds.merge(lab, on=["symbol", "date"], how="inner")
    scored = scored[(scored["date"] >= m.P_FIRST) & (scored["date"] <= m.P_LAST)]
    for name in [*m.MODELS, "ensemble"]:
        col = "p" if name == "ensemble" else f"p_{name}"
        yv, pv = scored["y"].to_numpy(), scored[col].to_numpy()
        p(f"  {name:9s} все дни панели: AUC {m.auc(yv, pv):.4f}, log-loss {m.log_loss(yv, pv):.5f} "
          f"(константа π {m.log_loss(yv, scored['pi'].to_numpy()):.5f}), точность "
          f"{((pv > scored['pi']) == (yv == 1)).mean():.4f}")  # fmt: skip
    for year, grp in scored.groupby(scored["date"].dt.year):
        p(f"  ансамбль {year}: AUC {m.auc(grp['y'].to_numpy(), grp['p'].to_numpy()):.4f}")

    # D по моделям (своё κ) и варианты корзины: те же строки корзины, другие w.
    variants = [
        (f"модель {n}", f"p_{n}", frozen["ensemble"]["kappa_by_model"][n], m.BASKET_N)
        for n in m.MODELS
    ]
    variants += [
        ("топ-5", "p", frozen["ensemble"]["kappa"], 5),
        ("топ-15", "p", frozen["ensemble"]["kappa"], 15),
    ]
    for label, col, k_value, top_n in variants:
        try:
            b2, _, _ = build_book(full, preds, k_value, model=col, top=top_n)
            w2 = m.run_book(b2, {**cost_params, **m.cost_table(b2, spot_cost)}, cuts["P"])
        except m.Breakage as exc:
            p(f"  {label}: {exc}")
            continue
        p(f"  D {label}: {w2['D'].mean() * 100:+.4f}%/нед, t {m.t_rule(w2['D']):.2f}")
    alt = basket.copy()
    for label, base in (
        ("эталон 0", 0.0),
        ("общий ŵ", float((alt["v"] * alt["w"]).sum() / alt["v"].sum())),
    ):
        alt["base_w"] = base
        alt["base_fast"] = base
        w3 = m.run_book(alt, cost_params, cuts["P"])
        p(f"  D с эталоном «{label}»: {w3['D'].mean() * 100:+.4f}%/нед, t {m.t_rule(w3['D']):.2f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--fetch", action="store_true", help="скачать данные попытки (fetch_perp37)"
    )
    parser.add_argument("--step", type=int, choices=(1, 2), help="шаг 1 или шаг 2")
    args = parser.parse_args()
    try:
        if args.fetch:
            return fetch()
        if args.step == 1:
            return step1()
        if args.step == 2:
            return step2()
    except m.Breakage as exc:
        p(f"ПОЛОМКА: {exc}")
        return 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
