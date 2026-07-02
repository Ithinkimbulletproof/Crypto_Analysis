"""
Quick snapshot of data-collection health for ML readiness.

Usage (run from crypto_project/):
    python data_status.py
    python data_status.py --delta 6   # прирост за 6 часов вместо 3
    python data_status.py --target 2026-07-07   # другая целевая дата

Что показывает:
    1. Количество процессов python.exe (грубая проверка "коллекторы живы")
    2. По каждой таблице: всего строк, последняя запись, возраст,
       прирост за N часов, статус свежести.
    3. Coverage: сколько из 21 пары пишут MarketData за последние 2 дня.
    4. Прогресс к таргетам на целевую дату (по умолчанию 2026-07-07).
    5. Global quality score + retrain gate state.

Никакие файлы не пишет, никуда не отправляет — чисто read-only отчёт в stdout.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone

import django

# UTF-8 stdout, иначе PowerShell cp1251 падает на русских строках.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "crypto_project.settings")
django.setup()

from django.apps import apps  # noqa: E402
from django.conf import settings  # noqa: E402
from django.db.models import Count, Max, Min, Q  # noqa: E402
from django.db.models.functions import TruncDate  # noqa: E402


# ----------------------------------------------------------------------------
# Настройки: ожидаемые интервалы (мин) и таргеты на 07.07.2026
# ----------------------------------------------------------------------------

# None = backfill/historical only, stale-проверка не применяется.
FRESHNESS_MIN = {
    "OrderbookSnapshot":          10,
    "TradeAggregate":              10,
    "LiquidationData":             60,
    "BinanceLiquidationData":      60,
    "MarketData":                 120,
    "DerivativesData":            120,
    "SentimentData":               90,
    "CrossAssetData":              60,
    "NewsHeadline":               120,
    "OnchainData":            60 * 26,
    "WallEvent":               60 * 6,
    "FundingRatePrecise":      60 * 9,
    "GoogleTrendsData":       60 * 26,
    "CoinGeckoAdjustedVolume":60 * 26,
    "DollarBar":                  120,
    "TakerBuySellData":           120,
    "EstimatedLiquidationLevel":  120,
    # Группа A/C (17.06.2026): новые коллекторы
    "CoinbasePremium":             30,   # collect_coinbase_premium loop 15m
    "DeribitOptionsData":          60,   # collect_deribit_options loop 30m
    "MinerData":               60 * 8,   # collect_miner loop 6h (+ backfill)
    "ModelHealth":                 30,
    "PerformanceSnapshot":         30,
    "IndicatorData":              120,
    "DataQualityEvent":          None,
    "AdaptiveSLTPConfig":        None,
    "TradeRecord":               None,
    "CryptoPrediction":          None,
    "ModelVersion":              None,
    "WalkForwardResult":         None,
    "RetrainEvent":              None,
}

# Коллекторы, у которых известны легитимные причины пустого/редкого потока.
# Их STALE/WARN не должен попадать в общий summary как проблема, но колонка
# `Fresh` всё равно покажет реальный статус.
TOLERATED_STALE = {
    # Binance Futures WS блокирует наш IP (region restriction). Bybit liquidations
    # — primary источник, Binance даёт cross-exchange сигнал когда работает.
    # Подтверждено пробой: даже btcusdt@aggTrade пуст за 15s (см. _ws_probe.py).
    "BinanceLiquidationData",
}

# Таблицы, которые наполняет prepare_data (run_complete_data_fetch) ПАЧКОЙ, а не
# непрерывным коллектором. Их «свежесть» = «когда последний раз гонялся
# prepare_data», поэтому STALE между запусками — НОРМА, не авария. Биржа отдаёт
# историю свечей, так что июльский prepare_data дотянет их до текущего момента.
BATCH_FETCHED = {"MarketData", "IndicatorData", "DerivativesData"}

# Поля, в которых timestamp указывает на БУДУЩИЙ момент (next funding /
# next sentiment slot). Для них отрицательный Age — норма, не STALE.
FUTURE_TS_FIELDS = {"funding_time"}

# Таргеты на 07.07.2026 (см. раздел про прогресс в плане / чате).
# Прочерк — таблица не целевая или зависит от волатильности / регистровых событий.
TARGET_2026_07_07 = {
    "IndicatorData":            30_000_000,
    "MarketData":                1_250_000,
    "DerivativesData":             820_000,
    "OrderbookSnapshot":           600_000,
    "OnchainData":                  80_000,
    "ModelHealth":                  55_000,
    "PerformanceSnapshot":          55_000,
    "BinanceLiquidationData":       90_000,
    "FundingRatePrecise":           20_000,
    "LiquidationData":              60_000,
    "TakerBuySellData":             32_000,
    "EstimatedLiquidationLevel":    30_000,
    "SentimentData":                 9_500,
    "GoogleTrendsData":              7_000,
    "TradeAggregate":              125_000,
    "WallEvent":                    35_000,
    "CoinGeckoAdjustedVolume":       3_500,
    "NewsHeadline":                  3_500,
    "CrossAssetData":                1_700,
    "DollarBar":                    20_000,
    # Группа A/C (17.06.2026): live-старт 2026-06-17, таргет к 17 июля (~30 дней
    # на 13ч/день non-24/7). CoinbasePremium — чистейший gauge зрелости live-only
    # фич (без backfill: 18 пар × ~15м). Deribit/Miner включают backfill → их %
    # высокий сразу; ориентир зрелости skew/OFI — по CoinbasePremium.
    "CoinbasePremium":              20_000,
    "DeribitOptionsData":            3_800,
    "MinerData":                     1_200,
}

# Дата старта live-накопления (для корректного % прогресса и Track).
# Реал-тайм стартовал 2026-04-07; коллекторы Группы A/C — с 2026-06-17.
DEFAULT_COLLECTION_START = date(2026, 4, 7)
COLLECTION_START = {
    "CoinbasePremium":    date(2026, 6, 17),
    "DeribitOptionsData": date(2026, 6, 17),
    "MinerData":          date(2026, 6, 17),
}

# ----------------------------------------------------------------------------
# LIVE-FEATURE MATURITY GATE (для решения "пора ли запускать bulk-tune")
# ----------------------------------------------------------------------------
# Только live-only source-колонки, которые НЕ бэкфиллятся и на старте пусты →
# их производные фичи (z-score/streak) остаются инертным шумом, пока окна не
# прогрелись. Проверяем именно ту стадию, что кормит июльский Optuna-перебор.
#
# ВНЕ гейта (бэкфиллятся, зрелы сразу): dvol (Deribit), miner hashrate/difficulty.
# Матчинг пар — по базовому активу (startswith), т.к. форматы символов разные:
# CoinbasePremium "BTC/USDT", OrderbookSnapshot "BTCUSDT", Deribit "BTC".
#
# zwindow_h / zmin_h — длиннейшее z-окно фичи и его min_periods (в часах = барах
# при 1h-баре). Фича прогрета на последнем баре, когда в trailing-окне набралось
# >= zmin_h непрерывных (с учётом forward-fill 2д) часов истории.
_SIGNAL_BASES = [p.split("/")[0] for p in getattr(settings, "SIGNAL_PAIRS",
                                                  ["BTC/USDT", "ETH/USDT", "SOL/USDT"])]

LIVE_FEATURE_SOURCES = [
    {"label": "cb_premium", "feature": "cb_premium_zscore 7d",
     "model": "CoinbasePremium", "ts": "timestamp", "value": "premium_bps",
     "pair_field": "symbol", "bases": _SIGNAL_BASES,
     "zwindow_h": 168, "zmin_h": 56},
    {"label": "deribit_skew", "feature": "skew_25d_zscore 7d",
     "model": "DeribitOptionsData", "ts": "timestamp", "value": "skew_25d",
     "pair_field": "currency", "bases": ["BTC", "ETH"],
     "zwindow_h": 168, "zmin_h": 56},
    {"label": "deribit_pc_oi", "feature": "pc_oi_ratio_zscore 7d",
     "model": "DeribitOptionsData", "ts": "timestamp", "value": "put_call_oi_ratio",
     "pair_field": "currency", "bases": ["BTC", "ETH"],
     "zwindow_h": 168, "zmin_h": 56},
    {"label": "ofi_best", "feature": "ofi_best_zscore 1d",
     "model": "OrderbookSnapshot", "ts": "timestamp", "value": "best_bid_size",
     "pair_field": "symbol", "bases": _SIGNAL_BASES,
     "zwindow_h": 24, "zmin_h": 8},
    {"label": "mempool", "feature": "mempool_congestion 7d",
     "model": "MinerData", "ts": "timestamp", "value": "fee_fastest",
     "pair_field": None, "bases": ["GLOBAL"],
     "zwindow_h": 168, "zmin_h": 56},
]

FORWARD_FILL_HORIZON_H = 48  # forward_fill_with_max_gap(2д) в build_unified_dataframe

TS_CANDIDATES = [
    "date", "timestamp", "funding_time", "started_at",
    "published_at", "appeared_at", "detected_at", "created_at",
]

EXPECTED_COLLECTORS = {
    "collect_liquidations", "collect_binance_liquidations", "collect_orderbook",
    "collect_trades", "collect_extra_derivatives", "collect_cross_asset",
    "collect_sentiment", "collect_news", "collect_onchain",
    "collect_funding_rates", "collect_google_trends", "collect_cg_volume",
    "collect_coinmetrics", "collect_defillama_history",
    "collect_github_activity", "collect_coingecko_history",
    # Группа A/C (17.06.2026)
    "collect_coinbase_premium", "collect_deribit_options", "collect_miner",
    "live_monitor",
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _h(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def _to_dt_utc(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime.combine(value, datetime.max.time(), tzinfo=timezone.utc)
    return None


def _count_python_processes() -> int:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Process python -ErrorAction SilentlyContinue).Count"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        return int(out) if out.isdigit() else 0
    except Exception:
        return 0


def _maturity_for_source(spec: dict, base: str, now: datetime) -> dict:
    """Метрики зрелости одной live-source-колонки по одному базовому активу."""
    from crypto_analysis import models as m

    Model = getattr(m, spec["model"])
    ts, value = spec["ts"], spec["value"]

    qs = Model.objects.filter(**{f"{value}__isnull": False})
    if spec["pair_field"] is not None:
        qs = qs.filter(**{f"{spec['pair_field']}__startswith": base})

    cov = {}
    for w in (7, 14, 30):
        wstart = now - timedelta(days=w)
        days = (qs.filter(**{f"{ts}__gte": wstart})
                .annotate(_d=TruncDate(ts)).values("_d").distinct().count())
        # Скользящее W*24ч-окно задевает до W+1 календарных дат → кап на 100%.
        cov[w] = min(100.0, days / w * 100.0)

    zstart = now - timedelta(hours=spec["zwindow_h"])
    agg = qs.filter(**{f"{ts}__gte": zstart}).aggregate(mn=Min(ts), mx=Max(ts))
    first_z, last_z = _to_dt_utc(agg["mn"]), _to_dt_utc(agg["mx"])

    if last_z is None:
        return {"label": spec["label"], "feature": spec["feature"], "base": base,
                "cov": cov, "depth_h": 0.0, "zmin_h": spec["zmin_h"],
                "last_age_h": None, "warm": False}

    last_age_h = (now - last_z).total_seconds() / 3600.0
    recent = last_age_h <= FORWARD_FILL_HORIZON_H
    depth_h = (last_z - first_z).total_seconds() / 3600.0 if first_z else 0.0
    warm = recent and depth_h >= spec["zmin_h"]
    return {"label": spec["label"], "feature": spec["feature"], "base": base,
            "cov": cov, "depth_h": depth_h, "zmin_h": spec["zmin_h"],
            "last_age_h": last_age_h, "warm": warm}


def _print_maturity(now: datetime) -> list[str]:
    """Секция зрелости live-фич. Возвращает список НЕзрелых (source:base)."""
    _h("6. LIVE-FEATURE MATURITY (gate для bulk-tune: live-only колонки)")
    print(f"  {'Source / feature':28s} {'Pair':6s} "
          f"{'cov7':>6s} {'cov14':>6s} {'cov30':>6s} "
          f"{'z-depth':>10s} {'last':>7s}  Warm")
    print("-" * 84)

    immature: list[str] = []
    for spec in LIVE_FEATURE_SOURCES:
        for base in spec["bases"]:
            try:
                r = _maturity_for_source(spec, base, now)
            except Exception as e:
                print(f"  {spec['label']:28s} {base:6s}  ERROR: {e}")
                immature.append(f"{spec['label']}:{base}")
                continue

            depth_s = f"{r['depth_h']:.0f}/{r['zmin_h']}h"
            last_s = ("-" if r["last_age_h"] is None
                      else f"{r['last_age_h']:.0f}h")
            warm_s = "OK" if r["warm"] else "NO"
            print(f"  {r['feature']:28.28s} {base:6s} "
                  f"{r['cov'][7]:5.0f}% {r['cov'][14]:5.0f}% {r['cov'][30]:5.0f}% "
                  f"{depth_s:>10s} {last_s:>7s}  {warm_s}")
            if not r["warm"]:
                immature.append(f"{spec['label']}:{base}")

    print()
    if not immature:
        print("  ЗРЕЛО: все live-only фичи прогреты → gate для полного bulk-tune ОТКРЫТ.")
    else:
        print(f"  НЕ ЗРЕЛО ({len(immature)}): {immature}")
        print("  cov = % дней с данными за N дней; z-depth = набранных часов из "
              "min_periods фичи; Warm=NO → z-score ещё инертный шум для тюнера.")
    print("  (dvol / hashrate / difficulty бэкфиллятся → зрелы, в гейт не входят.)")
    return immature


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", type=float, default=3.0,
                        help="Окно прироста в часах (default 3)")
    parser.add_argument("--target", type=str, default="2026-07-07",
                        help="Целевая дата для прогресс-чека YYYY-MM-DD "
                             "(default 2026-07-07)")
    parser.add_argument("--no-quality", action="store_true",
                        help="Пропустить запуск check_data_quality")
    args = parser.parse_args()

    try:
        target_date = datetime.strptime(args.target, "%Y-%m-%d").date()
    except ValueError:
        print(f"Bad --target: {args.target}, use YYYY-MM-DD")
        return 2

    now = datetime.now(timezone.utc)
    delta_ago = now - timedelta(hours=args.delta)
    today = now.date()
    days_to_target = (target_date - today).days

    # --- 1. Processes -------------------------------------------------------
    _h("1. PROCESSES")
    n_py = _count_python_processes()
    expected_min = len(EXPECTED_COLLECTORS) * 2  # venv stub даёт х2
    status = "OK" if n_py >= expected_min else "LOW"
    print(f"  python.exe running: {n_py}  "
          f"(ожидаемо ~{expected_min}-{expected_min * 3}, {status})")
    print(f"  ожидаемых коллекторов: {len(EXPECTED_COLLECTORS)}  "
          f"(см. _launcher.py). Если свежесть ниже в порядке — коллекторы живы.")

    # --- 2. Таблицы: freshness + delta + target -----------------------------
    _h(f"2. ТАБЛИЦЫ  (прирост за {args.delta:g}h, таргет на {target_date})")

    rows = []
    for M in apps.get_app_config("crypto_analysis").get_models():
        try:
            n_total = M.objects.count()
        except Exception:
            continue
        name = M.__name__

        field_names = {f.name for f in M._meta.get_fields()
                       if hasattr(f, "name")}
        ts = next((c for c in TS_CANDIDATES if c in field_names), None)

        latest_raw = None
        delta_rows = None
        if ts and n_total:
            try:
                latest_raw = M.objects.aggregate(mx=Max(ts))["mx"]
                delta_rows = M.objects.filter(**{f"{ts}__gte": delta_ago}).count()
            except Exception:
                pass

        latest_dt = _to_dt_utc(latest_raw)
        if latest_dt is not None:
            age_min = (now - latest_dt).total_seconds() / 60
        else:
            age_min = None

        # Если timestamp смотрит в будущее (next funding cycle и т.п.),
        # это легитимно — коллектор предсказывает следующий слот.
        # Для freshness считаем "только что записанным".
        is_future_ts = ts in FUTURE_TS_FIELDS or (age_min is not None and age_min < 0)
        age_for_check = max(age_min, 0) if age_min is not None else None

        limit = FRESHNESS_MIN.get(name, "skip")
        if name in BATCH_FETCHED:
            freshness = "BATCH"      # наполняется prepare_data, не коллектором — STALE тут норма
        elif limit == "skip" or limit is None or ts is None:
            freshness = "—"
        elif age_for_check is None:
            freshness = "EMPTY"
        elif age_for_check <= limit:
            freshness = "OK"
        elif age_for_check <= limit * 2:
            freshness = "WARN"
        else:
            freshness = "STALE"

        target = TARGET_2026_07_07.get(name)
        if target:
            pct = n_total / target * 100
            progress = f"{pct:5.1f}%"
            coll_start = COLLECTION_START.get(name, DEFAULT_COLLECTION_START)
            on_track = ("OK" if pct >= _expected_progress_pct(today, target_date, coll_start)
                        else "LAG")
        else:
            progress = "—"
            on_track = "—"

        rows.append({
            "name": name,
            "rows": n_total,
            "ts": ts,
            "last": latest_raw,
            "age_min": age_min,
            "delta": delta_rows,
            "freshness": freshness,
            "target": target,
            "progress": progress,
            "on_track": on_track,
        })

    rows.sort(key=lambda r: -r["rows"])

    h1 = f"{'Model':28s}"
    h2 = f"{'Rows':>12s}"
    h3 = f"{'Last write':17s}"
    h4 = f"{'Age':>8s}"
    h5 = f"{'+':>7s}{args.delta:g}h "
    h6 = f"{'Fresh':6s}"
    h7 = f"{'Target':>10s}"
    h8 = f"{'Progress':>9s}"
    h9 = "Track"
    print(f"{h1} {h2} {h3} {h4} {h5}{h6} {h7} {h8}  {h9}")
    print("-" * 108)

    for r in rows:
        last_s = (r["last"].strftime("%Y-%m-%d %H:%M")
                  if hasattr(r["last"], "strftime") else "-")
        # Отрицательный age = timestamp в будущем (next funding и т.п.)
        # Показываем как "in Xm" вместо "-Xm" — никого не пугает.
        if r["age_min"] is None:
            age_s = "-"
        elif r["age_min"] < -1:
            age_s = f"in{abs(r['age_min']):.0f}m"
        else:
            age_s = f"{max(r['age_min'], 0):.0f}m"
        delta_s = (f"{r['delta']:+d}" if r["delta"] is not None else "-")
        target_s = (f"{r['target']:,}" if r["target"] else "—")
        print(
            f"{r['name']:28s} {r['rows']:>12,} {last_s:17s} {age_s:>8s} "
            f"{delta_s:>8s} {r['freshness']:6s} {target_s:>10s} "
            f"{r['progress']:>9s}  {r['on_track']}"
        )

    # --- 3. Coverage --------------------------------------------------------
    _h("3. COVERAGE: 21 пара в MarketData (на момент последней выборки prepare_data)")
    try:
        from crypto_analysis.models import MarketData
        # MarketData — batch (prepare_data), не непрерывный коллектор. Меряем
        # покрытие относительно ПОСЛЕДНЕЙ свечи в БД, а не "сейчас−2д" — иначе
        # между запусками prepare_data покрытие ложно падает в 0.
        latest_md = MarketData.objects.aggregate(mx=Max("date"))["mx"]
        ref = latest_md or now
        cutoff = ref - timedelta(days=2)
        pairs = list(getattr(settings, "CRYPTOPAIRS", []))
        present = set(
            MarketData.objects.filter(date__gte=cutoff)
            .values_list("cryptocurrency", flat=True)
            .distinct()
        )
        missing = [p for p in pairs if p not in present]
        ok = len(set(pairs) & present)
        ref_s = ref.strftime("%Y-%m-%d %H:%M") if hasattr(ref, "strftime") else "-"
        print(f"  Expected: {len(pairs)}  |  Present (≤2д от {ref_s}): {ok}")
        if missing:
            print(f"  MISSING last 2d: {missing}")
        else:
            print("  OK: все 21 пара пишутся за последние 2 дня")
    except Exception as e:
        print(f"  coverage check failed: {e}")

    # --- 4. OHLCV sanity ----------------------------------------------------
    _h("4. MARKETDATA OHLCV SANITY (last 14d)")
    try:
        from crypto_analysis.models import MarketData
        cutoff = now - timedelta(days=14)
        qs = MarketData.objects.filter(date__gte=cutoff)
        total = qs.count()
        bad = qs.filter(
            Q(open_price__isnull=True) | Q(high_price__isnull=True)
            | Q(low_price__isnull=True) | Q(close_price__isnull=True)
            | Q(volume__isnull=True)
        ).count()
        dups = (
            qs.values("cryptocurrency", "date")
            .annotate(c=Count("id"))
            .filter(c__gt=1)
            .count()
        )
        pct = (bad / total * 100) if total else 0
        print(f"  Rows 14d: {total:,}  |  NaN OHLCV: {bad} ({pct:.3f}%)  "
              f"|  (coin,date) duplicates: {dups}  "
              f"|  {'OK' if bad == 0 and dups == 0 else 'WARN'}")
    except Exception as e:
        print(f"  sanity check failed: {e}")

    # --- 5. Quality gate ----------------------------------------------------
    if not args.no_quality:
        _h("5. DATA QUALITY GATE (lookback 7d)")
        try:
            from crypto_analysis.preprocess.data_quality import (
                compute_quality_score, is_retrain_allowed,
            )
            score = compute_quality_score(lookback_days=7)
            allowed, _, blocking = is_retrain_allowed(lookback_days=7)
            print(f"  Score: {score:.4f}  (threshold 0.90)")
            print(f"  Retrain gate: {'OPEN' if allowed else 'BLOCKED'}  "
                  f"(blocking events: {blocking})")
            print(f"  Полный аудит с деталями:  "
                  f"python manage.py check_data_quality --lookback 7 --report")
        except Exception as e:
            print(f"  quality check failed: {e}")

    # --- 6. Live-feature maturity gate --------------------------------------
    try:
        immature_features = _print_maturity(now)
    except Exception as e:
        print(f"  maturity check failed: {e}")
        immature_features = None

    # --- 7. Summary ---------------------------------------------------------
    _h("7. SUMMARY")
    print(f"  Дней до таргет-даты ({target_date}): {days_to_target}")
    if immature_features is not None:
        if immature_features:
            print(f"  Live-фичи НЕ зрелы: {immature_features}")
        else:
            print("  Live-фичи зрелы: gate для bulk-tune открыт.")

    lag_tables = [r["name"] for r in rows if r["on_track"] == "LAG"]
    stale_tables = [r["name"] for r in rows
                    if r["freshness"] in ("STALE", "WARN")
                    and r["name"] not in TOLERATED_STALE]
    empty_tables = [r["name"] for r in rows if r["freshness"] == "EMPTY"]
    tolerated_seen = [r["name"] for r in rows
                      if r["freshness"] in ("STALE", "WARN")
                      and r["name"] in TOLERATED_STALE]

    if not (lag_tables or stale_tables or empty_tables):
        print("  Всё в норме: свежесть OK, прирост идёт по таргету.")
    else:
        if stale_tables:
            print(f"  STALE/WARN: {stale_tables}")
        if lag_tables:
            print(f"  LAG (отстают от таргета): {lag_tables}")
        if empty_tables:
            print(f"  EMPTY: {empty_tables}")

    if tolerated_seen:
        print(f"  IGNORED STALE (известные ограничения): {tolerated_seen}")
        if "BinanceLiquidationData" in tolerated_seen:
            print("    BinanceLiquidationData: Binance Futures WS блокирует "
                  "наш IP (region). Primary источник ликвидаций — Bybit, "
                  "он пишет нормально. Проверить вручную: "
                  "python _ws_probe.py")

    print()
    return 0


def _expected_progress_pct(today: date, target_date: date,
                           start: date = DEFAULT_COLLECTION_START) -> float:
    """
    Сколько % таргета должно быть накоплено к сегодняшнему дню при линейном
    накоплении от ``start`` (по умолчанию 2026-04-07 — старт реал-тайма; для
    коллекторов Группы A/C — 2026-06-17, см. COLLECTION_START) до target_date.
    Backfilled-таблицы всегда будут over 100% — это ОК.
    """
    total_days = max((target_date - start).days, 1)
    elapsed = max((today - start).days, 0)
    return min(elapsed / total_days * 100, 100.0)


if __name__ == "__main__":
    sys.exit(main())
