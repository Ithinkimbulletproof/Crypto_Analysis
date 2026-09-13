"""
Quick snapshot of data-collection health for ML readiness.

Usage (run from crypto_project/):
    python data_status.py
    python data_status.py --delta 6          # прирост за 6 часов вместо 3
    python data_status.py --target 2026-07-07  # другая целевая дата

Что показывает:
    1. Количество процессов python.exe (грубая проверка "коллекторы живы")
    2. По каждой таблице: всего строк, последняя запись, возраст,
       прирост за N часов, статус свежести.
    3. Coverage: сколько пар из settings.CRYPTOPAIRS пишут MarketData
       за последние двое суток.
    4. Прогресс к таргетам по строкам на целевую дату.
    5. Global quality score + retrain gate state.
    6. Зрелость live-only фич (gate для bulk-tune).
    7. Summary.

Никакие файлы не пишет, никуда не отправляет — чисто read-only отчёт в stdout.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta

import django

# UTF-8 stdout, иначе PowerShell cp1251 падает на русских строках.
with contextlib.suppress(AttributeError, ValueError, OSError):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "crypto_project.settings")
django.setup()

from _launcher import command_names  # noqa: E402
from django.apps import apps  # noqa: E402
from django.conf import settings  # noqa: E402
from django.core.exceptions import FieldError  # noqa: E402
from django.db import DatabaseError  # noqa: E402
from django.db.models import Count, Max, Min, Q  # noqa: E402
from django.db.models.functions import TruncDate  # noqa: E402

# ----------------------------------------------------------------------------
# Настройки отчёта
# ----------------------------------------------------------------------------

DEFAULT_DELTA_HOURS = 3.0
DEFAULT_TARGET_DATE = "2026-07-07"

COVERAGE_LOOKBACK_DAYS = 2  # окно, в котором пара считается «пишется»
OHLCV_SANITY_DAYS = 14
QUALITY_LOOKBACK_DAYS = 7
QUALITY_SCORE_THRESHOLD = 0.90
MATURITY_COV_WINDOWS = (7, 14, 30)  # дни, за которые считаем покрытие live-фич
PS_TIMEOUT_SEC = 15
# Каждый коллектор виден как python.exe + venv-stub, отсюда множитель.
PROCS_PER_COLLECTOR = 2

# None = backfill/historical only, stale-проверка не применяется.
FRESHNESS_MIN = {
    "OrderbookSnapshot": 10,
    "TradeAggregate": 10,
    "LiquidationData": 60,
    "BinanceLiquidationData": 60,
    "MarketData": 120,
    "DerivativesData": 120,
    "SentimentData": 90,
    "CrossAssetData": 60,
    "NewsHeadline": 120,
    "OnchainData": 60 * 26,
    "WallEvent": 60 * 6,
    "FundingRatePrecise": 60 * 9,
    "GoogleTrendsData": 60 * 26,
    "CoinGeckoAdjustedVolume": 60 * 26,
    "DollarBar": 120,
    "TakerBuySellData": 120,
    "EstimatedLiquidationLevel": 120,
    "CoinbasePremium": 30,  # collect_coinbase_premium loop 15m
    "DeribitOptionsData": 60,  # collect_deribit_options loop 30m
    "MinerData": 60 * 8,  # collect_miner loop 6h (+ backfill)
    "ModelHealth": 30,
    "PerformanceSnapshot": 30,
    "IndicatorData": 120,
    "DataQualityEvent": None,
    "AdaptiveSLTPConfig": None,
    "TradeRecord": None,
    "CryptoPrediction": None,
    "ModelVersion": None,
    "WalkForwardResult": None,
    "RetrainEvent": None,
}

# Коллекторы, у которых известны легитимные причины пустого/редкого потока.
# Их STALE/WARN не должен попадать в общий summary как проблема, но колонка
# `Fresh` всё равно покажет реальный статус.
TOLERATED_STALE = {
    # Binance Futures WS блокирует наш IP (region restriction). Bybit liquidations
    # — primary источник, Binance даёт cross-exchange сигнал когда работает.
    # Подтверждено пробой: даже btcusdt@aggTrade пуст за 15s (см. tools/probe_binance_ws.py).
    "BinanceLiquidationData",
}

# Таблицы, которые наполняет prepare_data (run_complete_data_fetch) ПАЧКОЙ, а не
# непрерывным коллектором. Их «свежесть» = «когда последний раз гонялся
# prepare_data», поэтому STALE между запусками — НОРМА, не авария. Биржа отдаёт
# историю свечей, так что следующий prepare_data дотянет их до текущего момента.
BATCH_FETCHED = {"MarketData", "IndicatorData", "DerivativesData"}

# Ориентиры по количеству строк на целевую дату: сколько данных нужно набрать,
# чтобы фичи на их основе имели смысл. Прочерк — таблица не целевая или зависит
# от волатильности / регистровых событий.
ROW_TARGETS = {
    "IndicatorData": 30_000_000,
    "MarketData": 1_250_000,
    "DerivativesData": 820_000,
    "OrderbookSnapshot": 600_000,
    "OnchainData": 80_000,
    "ModelHealth": 55_000,
    "PerformanceSnapshot": 55_000,
    "BinanceLiquidationData": 90_000,
    "FundingRatePrecise": 20_000,
    "LiquidationData": 60_000,
    "TakerBuySellData": 32_000,
    "EstimatedLiquidationLevel": 30_000,
    "SentimentData": 9_500,
    "GoogleTrendsData": 7_000,
    "TradeAggregate": 125_000,
    "WallEvent": 35_000,
    "CoinGeckoAdjustedVolume": 3_500,
    "NewsHeadline": 3_500,
    "CrossAssetData": 1_700,
    "DollarBar": 20_000,
    # Live-only источники стартовали позже остальных (см. COLLECTION_START).
    # CoinbasePremium — чистейший gauge зрелости live-only фич (без backfill:
    # 18 пар × ~15м). Deribit/Miner включают backfill → их % высокий сразу;
    # ориентир зрелости skew/OFI — по CoinbasePremium.
    "CoinbasePremium": 20_000,
    "DeribitOptionsData": 3_800,
    "MinerData": 1_200,
}

# Дата старта live-накопления (для корректного % прогресса и Track).
DEFAULT_COLLECTION_START = date(2026, 4, 7)
COLLECTION_START = {
    "CoinbasePremium": date(2026, 6, 17),
    "DeribitOptionsData": date(2026, 6, 17),
    "MinerData": date(2026, 6, 17),
}

# ----------------------------------------------------------------------------
# LIVE-FEATURE MATURITY GATE (для решения "пора ли запускать bulk-tune")
# ----------------------------------------------------------------------------
# Только live-only source-колонки, которые НЕ бэкфиллятся и на старте пусты →
# их производные фичи (z-score/streak) остаются инертным шумом, пока окна не
# прогрелись. Проверяем именно ту стадию, что кормит Optuna-перебор.
#
# ВНЕ гейта (бэкфиллятся, зрелы сразу): dvol (Deribit), miner hashrate/difficulty.
# Матчинг пар — по базовому активу (startswith), т.к. форматы символов разные:
# CoinbasePremium "BTC/USDT", OrderbookSnapshot "BTCUSDT", Deribit "BTC".
#
# zwindow_h / zmin_h — длиннейшее z-окно фичи и его min_periods (в часах = барах
# при 1h-баре). Фича прогрета на последнем баре, когда в trailing-окне набралось
# >= zmin_h непрерывных (с учётом forward-fill 2д) часов истории.
_SIGNAL_BASES = [
    p.split("/")[0] for p in getattr(settings, "SIGNAL_PAIRS", ["BTC/USDT", "ETH/USDT", "SOL/USDT"])
]

LIVE_FEATURE_SOURCES = [
    {
        "label": "cb_premium",
        "feature": "cb_premium_zscore 7d",
        "model": "CoinbasePremium",
        "ts": "timestamp",
        "value": "premium_bps",
        "pair_field": "symbol",
        "bases": _SIGNAL_BASES,
        "zwindow_h": 168,
        "zmin_h": 56,
    },
    {
        "label": "deribit_skew",
        "feature": "skew_25d_zscore 7d",
        "model": "DeribitOptionsData",
        "ts": "timestamp",
        "value": "skew_25d",
        "pair_field": "currency",
        "bases": ["BTC", "ETH"],
        "zwindow_h": 168,
        "zmin_h": 56,
    },
    {
        "label": "deribit_pc_oi",
        "feature": "pc_oi_ratio_zscore 7d",
        "model": "DeribitOptionsData",
        "ts": "timestamp",
        "value": "put_call_oi_ratio",
        "pair_field": "currency",
        "bases": ["BTC", "ETH"],
        "zwindow_h": 168,
        "zmin_h": 56,
    },
    {
        "label": "ofi_best",
        "feature": "ofi_best_zscore 1d",
        "model": "OrderbookSnapshot",
        "ts": "timestamp",
        "value": "best_bid_size",
        "pair_field": "symbol",
        "bases": _SIGNAL_BASES,
        "zwindow_h": 24,
        "zmin_h": 8,
    },
    {
        "label": "mempool",
        "feature": "mempool_congestion 7d",
        "model": "MinerData",
        "ts": "timestamp",
        "value": "fee_fastest",
        "pair_field": None,
        "bases": ["GLOBAL"],
        "zwindow_h": 168,
        "zmin_h": 56,
    },
]

FORWARD_FILL_HORIZON_H = 48  # forward_fill_with_max_gap(2д) в build_unified_dataframe

TS_CANDIDATES = [
    "date",
    "timestamp",
    "funding_time",
    "started_at",
    "published_at",
    "appeared_at",
    "detected_at",
    "created_at",
]

# Состав фонового сбора берём у лаунчера, чтобы списки не разъезжались.
EXPECTED_COLLECTORS = set(command_names())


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
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, date):
        return datetime.combine(value, datetime.max.time(), tzinfo=UTC)
    return None


def _count_python_processes() -> int:
    try:
        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-Process python -ErrorAction SilentlyContinue).Count",
            ],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT_SEC,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 0
    return int(out) if out.isdigit() else 0


def _expected_progress_pct(
    today: date, target_date: date, start: date = DEFAULT_COLLECTION_START
) -> float:
    """
    Сколько % таргета должно быть накоплено к сегодняшнему дню при линейном
    накоплении от ``start`` (по умолчанию 2026-04-07 — старт реал-тайма; для
    поздних коллекторов — см. COLLECTION_START) до target_date.
    Backfilled-таблицы всегда будут over 100% — это ОК.
    """
    total_days = max((target_date - start).days, 1)
    elapsed = max((today - start).days, 0)
    return min(elapsed / total_days * 100, 100.0)


def _maturity_for_source(spec: dict, base: str, now: datetime) -> dict:
    """Метрики зрелости одной live-source-колонки по одному базовому активу."""
    from crypto_analysis import models as m

    Model = getattr(m, spec["model"])
    ts, value = spec["ts"], spec["value"]

    qs = Model.objects.filter(**{f"{value}__isnull": False})
    if spec["pair_field"] is not None:
        qs = qs.filter(**{f"{spec['pair_field']}__startswith": base})

    cov = {}
    for w in MATURITY_COV_WINDOWS:
        wstart = now - timedelta(days=w)
        days = (
            qs.filter(**{f"{ts}__gte": wstart})
            .annotate(_d=TruncDate(ts))
            .values("_d")
            .distinct()
            .count()
        )
        # Скользящее W*24ч-окно задевает до W+1 календарных дат → кап на 100%.
        cov[w] = min(100.0, days / w * 100.0)

    zstart = now - timedelta(hours=spec["zwindow_h"])
    agg = qs.filter(**{f"{ts}__gte": zstart}).aggregate(mn=Min(ts), mx=Max(ts))
    first_z, last_z = _to_dt_utc(agg["mn"]), _to_dt_utc(agg["mx"])

    if last_z is None:
        return {
            "label": spec["label"],
            "feature": spec["feature"],
            "base": base,
            "cov": cov,
            "depth_h": 0.0,
            "zmin_h": spec["zmin_h"],
            "last_age_h": None,
            "warm": False,
        }

    last_age_h = (now - last_z).total_seconds() / 3600.0
    recent = last_age_h <= FORWARD_FILL_HORIZON_H
    depth_h = (last_z - first_z).total_seconds() / 3600.0 if first_z else 0.0
    warm = recent and depth_h >= spec["zmin_h"]
    return {
        "label": spec["label"],
        "feature": spec["feature"],
        "base": base,
        "cov": cov,
        "depth_h": depth_h,
        "zmin_h": spec["zmin_h"],
        "last_age_h": last_age_h,
        "warm": warm,
    }


# ----------------------------------------------------------------------------
# Секции отчёта
# ----------------------------------------------------------------------------


def _print_processes() -> None:
    """1. Сколько python.exe крутится против ожидаемого числа коллекторов."""
    _h("1. PROCESSES")
    n_py = _count_python_processes()
    expected_min = len(EXPECTED_COLLECTORS) * PROCS_PER_COLLECTOR
    status = "OK" if n_py >= expected_min else "LOW"
    print(f"  python.exe running: {n_py}  (ожидаемо ~{expected_min}-{expected_min * 3}, {status})")
    print(
        f"  ожидаемых коллекторов: {len(EXPECTED_COLLECTORS)}  "
        f"(список в _launcher.py). Если свежесть ниже в порядке — коллекторы живы."
    )


def _collect_table_rows(now: datetime, delta_ago: datetime, target_date: date) -> list[dict]:
    """Собрать по каждой модели приложения: объём, свежесть, прирост, прогресс."""
    today = now.date()
    rows: list[dict] = []

    for M in apps.get_app_config("crypto_analysis").get_models():
        name = M.__name__
        field_names = {f.name for f in M._meta.get_fields() if hasattr(f, "name")}
        ts = next((c for c in TS_CANDIDATES if c in field_names), None)

        latest_raw = None
        delta_rows = None
        try:
            n_total = M.objects.count()
            if ts and n_total:
                latest_raw = M.objects.aggregate(mx=Max(ts))["mx"]
                delta_rows = M.objects.filter(**{f"{ts}__gte": delta_ago}).count()
        except (DatabaseError, FieldError):
            # Таблицы ещё нет (миграции не применены) либо поле не запрашивается —
            # пропускаем модель, остальной отчёт от этого не страдает.
            continue

        latest_dt = _to_dt_utc(latest_raw)
        age_min = (now - latest_dt).total_seconds() / 60 if latest_dt is not None else None

        # Отрицательный возраст = timestamp смотрит в будущее (next funding cycle
        # и т.п.) — это легитимно, коллектор записал следующий слот. Для проверки
        # свежести такую запись считаем «только что сделанной».
        age_for_check = max(age_min, 0) if age_min is not None else None

        limit = FRESHNESS_MIN.get(name, "skip")
        if name in BATCH_FETCHED:
            freshness = "BATCH"  # наполняется prepare_data, не коллектором — STALE тут норма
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

        target = ROW_TARGETS.get(name)
        if target:
            pct = n_total / target * 100
            progress = f"{pct:5.1f}%"
            coll_start = COLLECTION_START.get(name, DEFAULT_COLLECTION_START)
            on_track = (
                "OK" if pct >= _expected_progress_pct(today, target_date, coll_start) else "LAG"
            )
        else:
            progress = "—"
            on_track = "—"

        rows.append(
            {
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
            }
        )

    rows.sort(key=lambda r: -r["rows"])
    return rows


def _print_tables(rows: list[dict], delta_hours: float, target_date: date) -> None:
    """2. Таблица «объём / свежесть / прирост / прогресс» по всем моделям."""
    _h(f"2. ТАБЛИЦЫ  (прирост за {delta_hours:g}h, таргет на {target_date})")

    header = (
        f"{'Model':28s} {'Rows':>12s} {'Last write':17s} {'Age':>8s} "
        f"{'+':>7s}{delta_hours:g}h {'Fresh':6s} {'Target':>10s} {'Progress':>9s}  Track"
    )
    print(header)
    print("-" * 108)

    for r in rows:
        last_s = r["last"].strftime("%Y-%m-%d %H:%M") if hasattr(r["last"], "strftime") else "-"
        # Отрицательный age = timestamp в будущем (next funding и т.п.)
        # Показываем как "in Xm" вместо "-Xm" — никого не пугает.
        if r["age_min"] is None:
            age_s = "-"
        elif r["age_min"] < -1:
            age_s = f"in{abs(r['age_min']):.0f}m"
        else:
            age_s = f"{max(r['age_min'], 0):.0f}m"
        delta_s = f"{r['delta']:+d}" if r["delta"] is not None else "-"
        target_s = f"{r['target']:,}" if r["target"] else "—"
        print(
            f"{r['name']:28s} {r['rows']:>12,} {last_s:17s} {age_s:>8s} "
            f"{delta_s:>8s} {r['freshness']:6s} {target_s:>10s} "
            f"{r['progress']:>9s}  {r['on_track']}"
        )


def _print_coverage(now: datetime) -> None:
    """3. Сколько пар из CRYPTOPAIRS реально пишется в MarketData."""
    pairs = list(getattr(settings, "CRYPTOPAIRS", []))
    _h(
        f"3. COVERAGE: {len(pairs)} пар(ы) из CRYPTOPAIRS в MarketData "
        f"(на момент последней выборки prepare_data)"
    )
    try:
        from crypto_analysis.models import MarketData

        # MarketData — batch (prepare_data), не непрерывный коллектор. Меряем
        # покрытие относительно ПОСЛЕДНЕЙ свечи в БД, а не "сейчас−2д" — иначе
        # между запусками prepare_data покрытие ложно падает в 0.
        latest_md = MarketData.objects.aggregate(mx=Max("date"))["mx"]
        ref = latest_md or now
        cutoff = ref - timedelta(days=COVERAGE_LOOKBACK_DAYS)
        present = set(
            MarketData.objects.filter(date__gte=cutoff)
            .values_list("cryptocurrency", flat=True)
            .distinct()
        )
        missing = [p for p in pairs if p not in present]
        ok = len(set(pairs) & present)
        ref_s = ref.strftime("%Y-%m-%d %H:%M") if hasattr(ref, "strftime") else "-"
        print(f"  Expected: {len(pairs)}  |  Present (≤{COVERAGE_LOOKBACK_DAYS}д от {ref_s}): {ok}")
        if missing:
            print(f"  MISSING last {COVERAGE_LOOKBACK_DAYS}d: {missing}")
        else:
            print(
                f"  OK: все {len(pairs)} пар(ы) пишутся за последние {COVERAGE_LOOKBACK_DAYS} дня"
            )
    except Exception as e:  # секция отчёта не должна ронять весь отчёт
        print(f"  coverage check failed: {e}")


def _print_ohlcv_sanity(now: datetime) -> None:
    """4. NaN и дубли в свежем куске MarketData."""
    _h(f"4. MARKETDATA OHLCV SANITY (last {OHLCV_SANITY_DAYS}d)")
    try:
        from crypto_analysis.models import MarketData

        cutoff = now - timedelta(days=OHLCV_SANITY_DAYS)
        qs = MarketData.objects.filter(date__gte=cutoff)
        total = qs.count()
        bad = qs.filter(
            Q(open_price__isnull=True)
            | Q(high_price__isnull=True)
            | Q(low_price__isnull=True)
            | Q(close_price__isnull=True)
            | Q(volume__isnull=True)
        ).count()
        dups = qs.values("cryptocurrency", "date").annotate(c=Count("id")).filter(c__gt=1).count()
        pct = (bad / total * 100) if total else 0
        print(
            f"  Rows {OHLCV_SANITY_DAYS}d: {total:,}  |  NaN OHLCV: {bad} ({pct:.3f}%)  "
            f"|  (coin,date) duplicates: {dups}  "
            f"|  {'OK' if bad == 0 and dups == 0 else 'WARN'}"
        )
    except Exception as e:  # секция отчёта не должна ронять весь отчёт
        print(f"  sanity check failed: {e}")


def _print_quality_gate() -> None:
    """5. Совокупный quality score и состояние retrain-гейта."""
    _h(f"5. DATA QUALITY GATE (lookback {QUALITY_LOOKBACK_DAYS}d)")
    try:
        from crypto_analysis.preprocess.data_quality import (
            compute_quality_score,
            is_retrain_allowed,
        )

        score = compute_quality_score(lookback_days=QUALITY_LOOKBACK_DAYS)
        allowed, _, blocking = is_retrain_allowed(lookback_days=QUALITY_LOOKBACK_DAYS)
        print(f"  Score: {score:.4f}  (threshold {QUALITY_SCORE_THRESHOLD:.2f})")
        print(f"  Retrain gate: {'OPEN' if allowed else 'BLOCKED'}  (blocking events: {blocking})")
        print(
            "  Полный аудит с деталями:  "
            f"python manage.py check_data_quality --lookback {QUALITY_LOOKBACK_DAYS} --report"
        )
    except Exception as e:  # секция отчёта не должна ронять весь отчёт
        print(f"  quality check failed: {e}")


def _print_maturity(now: datetime) -> list[str]:
    """6. Секция зрелости live-фич. Возвращает список НЕзрелых (source:base)."""
    _h("6. LIVE-FEATURE MATURITY (gate для bulk-tune: live-only колонки)")
    print(
        f"  {'Source / feature':28s} {'Pair':6s} "
        f"{'cov7':>6s} {'cov14':>6s} {'cov30':>6s} "
        f"{'z-depth':>10s} {'last':>7s}  Warm"
    )
    print("-" * 84)

    immature: list[str] = []
    for spec in LIVE_FEATURE_SOURCES:
        for base in spec["bases"]:
            try:
                r = _maturity_for_source(spec, base, now)
            except Exception as e:  # одна сломанная модель не рвёт отчёт
                print(f"  {spec['label']:28s} {base:6s}  ERROR: {e}")
                immature.append(f"{spec['label']}:{base}")
                continue

            depth_s = f"{r['depth_h']:.0f}/{r['zmin_h']}h"
            last_s = "-" if r["last_age_h"] is None else f"{r['last_age_h']:.0f}h"
            warm_s = "OK" if r["warm"] else "NO"
            cov = r["cov"]
            print(
                f"  {r['feature']:28.28s} {base:6s} "
                f"{cov[7]:5.0f}% {cov[14]:5.0f}% {cov[30]:5.0f}% "
                f"{depth_s:>10s} {last_s:>7s}  {warm_s}"
            )
            if not r["warm"]:
                immature.append(f"{spec['label']}:{base}")

    print()
    if not immature:
        print("  ЗРЕЛО: все live-only фичи прогреты → gate для полного bulk-tune ОТКРЫТ.")
    else:
        print(f"  НЕ ЗРЕЛО ({len(immature)}): {immature}")
        print(
            "  cov = % дней с данными за N дней; z-depth = набранных часов из "
            "min_periods фичи; Warm=NO → z-score ещё инертный шум для тюнера."
        )
    print("  (dvol / hashrate / difficulty бэкфиллятся → зрелы, в гейт не входят.)")
    return immature


def _print_summary(
    rows: list[dict],
    target_date: date,
    days_to_target: int,
    immature_features: list[str] | None,
) -> None:
    """7. Короткая выжимка: что отстаёт, что протухло, что пустое."""
    _h("7. SUMMARY")
    if days_to_target >= 0:
        print(f"  Дней до таргет-даты ({target_date}): {days_to_target}")
    else:
        print(
            f"  Таргет-дата {target_date} прошла {abs(days_to_target)} дн. назад: "
            f"колонка Track сравнивает с ней, для новой цели задайте --target."
        )
    if immature_features is not None:
        if immature_features:
            print(f"  Live-фичи НЕ зрелы: {immature_features}")
        else:
            print("  Live-фичи зрелы: gate для bulk-tune открыт.")

    lag_tables = [r["name"] for r in rows if r["on_track"] == "LAG"]
    stale_tables = [
        r["name"]
        for r in rows
        if r["freshness"] in ("STALE", "WARN") and r["name"] not in TOLERATED_STALE
    ]
    empty_tables = [r["name"] for r in rows if r["freshness"] == "EMPTY"]
    tolerated_seen = [
        r["name"]
        for r in rows
        if r["freshness"] in ("STALE", "WARN") and r["name"] in TOLERATED_STALE
    ]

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
            print(
                "    BinanceLiquidationData: Binance Futures WS блокирует "
                "наш IP (region). Primary источник ликвидаций — Bybit, "
                "он пишет нормально. Проверить вручную: "
                "python tools/probe_binance_ws.py"
            )

    print()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=DEFAULT_DELTA_HOURS,
        help=f"Окно прироста в часах (default {DEFAULT_DELTA_HOURS:g})",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=DEFAULT_TARGET_DATE,
        help=f"Целевая дата для прогресс-чека YYYY-MM-DD (default {DEFAULT_TARGET_DATE})",
    )
    parser.add_argument(
        "--no-quality", action="store_true", help="Пропустить запуск check_data_quality"
    )
    args = parser.parse_args(argv)

    try:
        target_date = datetime.strptime(args.target, "%Y-%m-%d").date()
    except ValueError:
        print(f"Bad --target: {args.target}, use YYYY-MM-DD")
        return 2

    now = datetime.now(UTC)
    delta_ago = now - timedelta(hours=args.delta)
    days_to_target = (target_date - now.date()).days

    _print_processes()

    rows = _collect_table_rows(now, delta_ago, target_date)
    _print_tables(rows, args.delta, target_date)

    _print_coverage(now)
    _print_ohlcv_sanity(now)
    if not args.no_quality:
        _print_quality_gate()

    try:
        immature_features = _print_maturity(now)
    except Exception as e:  # секция отчёта не должна ронять весь отчёт
        print(f"  maturity check failed: {e}")
        immature_features = None

    _print_summary(rows, target_date, days_to_target, immature_features)
    return 0


if __name__ == "__main__":
    sys.exit(main())
