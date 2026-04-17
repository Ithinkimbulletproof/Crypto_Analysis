"""
Management command: data-quality audit + markdown report.

Проходит по ключевым моделям данных (MarketData, DerivativesData,
OrderbookSnapshot, LiquidationData, SentimentData, CrossAssetData,
TradeAggregate, DollarBar, OnchainData, WallEvent, FundingRatePrecise,
GoogleTrendsData, NewsHeadline) и запускает валидаторы:

    * OHLCV-валидация (gaps/outliers/timestamps) — для MarketData
    * stale-data check                           — для всех real-time коллекторов
    * cross-exchange drift                       — BybitMarketData vs BinanceMarketData
                                                   (если есть)

Результаты:
    1. Пишутся в DataQualityEvent  (это источник правды для retrain gate,
       live_monitor и любой автоматики — см. is_retrain_allowed()).
    2. Печатаются в stdout.
    3. ОПЦИОНАЛЬНО — по флагу --report — сохраняется human-readable snapshot в
       logs/data_quality_report_latest.md (перезаписывается при каждом запуске).
       По умолчанию отчёт НЕ создаётся: никакой код его не читает, а timestamped
       файлы быстро мусорят logs/. Включай --report только для ручного просмотра.

Использование:
    python manage.py check_data_quality                       # только stdout + БД
    python manage.py check_data_quality --report              # + logs/..._latest.md
    python manage.py check_data_quality --lookback 30         # за 30 дней
    python manage.py check_data_quality --symbols BTC/USDT    # фильтр
    python manage.py check_data_quality --no-persist          # не писать в DataQualityEvent
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand
from django.db.models import Max

from crypto_analysis.models import (
    BinanceLiquidationData,
    CoinGeckoAdjustedVolume,
    CrossAssetData,
    DataQualityEvent,
    DerivativesData,
    DollarBar,
    FundingRatePrecise,
    GoogleTrendsData,
    LiquidationData,
    MarketData,
    NewsHeadline,
    OnchainData,
    OrderbookSnapshot,
    SentimentData,
    TradeAggregate,
    WallEvent,
)
from crypto_analysis.preprocess.data_quality import (
    DataQualityValidator,
    ValidationResult,
    compute_quality_score,
    is_retrain_allowed,
)


STALE_LIMITS_MIN = {
    MarketData.__name__:        120,
    DerivativesData.__name__:   120,
    OrderbookSnapshot.__name__: 10,
    TradeAggregate.__name__:    10,
    DollarBar.__name__:         120,
    LiquidationData.__name__:   60,
    BinanceLiquidationData.__name__: 60,
    SentimentData.__name__:     90,
    CrossAssetData.__name__:    60,
    NewsHeadline.__name__:      60,
    OnchainData.__name__:       60 * 26,
    WallEvent.__name__:         60 * 6,
    FundingRatePrecise.__name__: 60 * 9,
    GoogleTrendsData.__name__:  60 * 26,
    CoinGeckoAdjustedVolume.__name__: 60 * 26,
}


class Command(BaseCommand):
    help = "Аудит качества данных: gaps/outliers/timestamps/stale (Phase 1.0)."

    def add_arguments(self, parser):
        parser.add_argument("--lookback", type=int, default=7,
                            help="Lookback window в днях для OHLCV-валидации")
        parser.add_argument("--symbols", type=str, default="",
                            help="Comma-separated symbols. По умолчанию — CRYPTOPAIRS")
        parser.add_argument("--no-persist", action="store_true",
                            help="Не писать DataQualityEvent")
        parser.add_argument("--report", action="store_true",
                            help="Сохранить human-readable snapshot в "
                                 "logs/data_quality_report_latest.md "
                                 "(перезапись). По умолчанию не создаётся.")
        # Legacy noop: раньше отчёт создавался всегда и отключался --no-report.
        # Теперь дефолт инвертирован (отчёт по флагу --report). Флаг оставлен
        # для обратной совместимости старых shell-хабитов / скриптов.
        parser.add_argument("--no-report", action="store_true",
                            help="[deprecated / noop] отчёт теперь по умолчанию "
                                 "не создаётся — флаг оставлен для совместимости.")

    def handle(self, *args, **opts):
        lookback_days = opts["lookback"]
        persist = not opts["no_persist"]
        make_report = bool(opts.get("report"))

        raw_symbols = opts["symbols"].strip()
        if raw_symbols:
            symbols = [s.strip() for s in raw_symbols.split(",") if s.strip()]
        else:
            symbols = list(getattr(settings, "CRYPTOPAIRS", []))

        self.stdout.write("=" * 70)
        self.stdout.write(f"DATA QUALITY AUDIT | lookback={lookback_days}d | "
                          f"symbols={len(symbols)} | persist={persist}")
        self.stdout.write("=" * 70)

        validator = DataQualityValidator()
        results: list[ValidationResult] = []

        self.stdout.write("\n[1/4] Validating OHLCV (MarketData)...")
        results.extend(self._validate_market_data(
            validator, symbols, lookback_days,
        ))

        self.stdout.write("\n[2/4] Checking staleness of real-time collectors...")
        results.extend(self._validate_staleness(validator))

        self.stdout.write("\n[3/4] Cross-exchange drift (Bybit vs Binance)...")
        results.extend(self._validate_cross_exchange(
            validator, symbols, lookback_days,
        ))

        self.stdout.write("\n[4/4] Wash-volume (CoinGecko adjusted)...")
        results.extend(self._validate_wash_volume(
            validator, symbols, lookback_days,
        ))

        total_events = sum(len(r.events) for r in results)
        crit = sum(r.critical_count for r in results)
        warn = sum(r.warning_count for r in results)
        self.stdout.write(
            f"\nИтого событий: {total_events}   critical={crit}   warning={warn}"
        )

        persisted = 0
        if persist and total_events:
            persisted = DataQualityValidator.persist_events(results)
            self.stdout.write(self.style.SUCCESS(
                f"В DataQualityEvent записано: {persisted}"
            ))
        elif not persist:
            self.stdout.write(self.style.WARNING(
                "persist=False — события не записаны"
            ))

        score = compute_quality_score(lookback_days=lookback_days)
        allowed, _, blocking = is_retrain_allowed(lookback_days=lookback_days)
        self.stdout.write(
            f"\nGlobal quality score (за {lookback_days}d): {score:.4f}"
        )
        self.stdout.write(
            f"Retrain gate: {'OPEN' if allowed else 'BLOCKED'} "
            f"(blocking events: {blocking})"
        )

        if make_report:
            report_path = self._write_markdown_report(
                results, score, allowed, blocking, lookback_days,
            )
            self.stdout.write(self.style.SUCCESS(
                f"\nОтчёт: {report_path}"
            ))

        self.stdout.write("\n" + "=" * 70)

    def _validate_market_data(
        self,
        validator: DataQualityValidator,
        symbols: list[str],
        lookback_days: int,
    ) -> list[ValidationResult]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        results: list[ValidationResult] = []
        for sym in symbols:
            qs = (
                MarketData.objects.filter(cryptocurrency=sym, date__gte=cutoff)
                .order_by("date")
                .values("date", "open_price", "high_price",
                        "low_price", "close_price", "volume")
            )
            df = pd.DataFrame.from_records(qs)
            if df.empty:
                continue
            res = validator.validate_ohlcv(
                df, symbol=sym, interval_min=60,
                source_table=MarketData.__name__,
                time_col="date", price_col="close_price", volume_col="volume",
            )
            results.append(res)
            if res.events:
                self.stdout.write(
                    f"  {sym}: {len(res.events)} events "
                    f"(crit={res.critical_count}, warn={res.warning_count})"
                )
        return results

    def _validate_staleness(
        self, validator: DataQualityValidator,
    ) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        checks = [
            (MarketData,           "date",          ""),
            (DerivativesData,      "date",          ""),
            (OrderbookSnapshot,    "timestamp",     ""),
            (TradeAggregate,       "timestamp",     ""),
            (DollarBar,            "started_at",    ""),
            (LiquidationData,      "timestamp",     ""),
            (BinanceLiquidationData, "timestamp",   ""),
            (SentimentData,        "timestamp",     ""),
            (CrossAssetData,       "timestamp",     ""),
            (NewsHeadline,         "published_at",  ""),
            (OnchainData,          "timestamp",     ""),
            (WallEvent,            "appeared_at",   ""),
            (FundingRatePrecise,   "funding_time",  ""),
            (GoogleTrendsData,     "timestamp",     ""),
        ]
        for model, ts_field, sym in checks:
            try:
                latest = model.objects.aggregate(mx=Max(ts_field))["mx"]
            except Exception:
                continue

            max_min = STALE_LIMITS_MIN.get(model.__name__, 60)
            res = validator.check_stale(
                source_table=model.__name__,
                latest_timestamp=latest,
                max_stale_minutes=max_min,
                symbol=sym,
            )
            results.append(res)
            status = "OK"
            if res.events:
                sev = res.events[0]["severity"]
                minutes = res.events[0]["details"].get("stale_minutes", "?")
                status = f"STALE ({sev}, {minutes} min)"
            latest_str = latest.strftime("%Y-%m-%d %H:%M") if latest else "NONE"
            self.stdout.write(
                f"  {model.__name__:25s} | latest={latest_str} | {status}"
            )
        return results

    def _validate_cross_exchange(
        self,
        validator: DataQualityValidator,
        symbols: list[str],
        lookback_days: int,
    ) -> list[ValidationResult]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        results: list[ValidationResult] = []

        primary_qs = (
            MarketData.objects.filter(date__gte=cutoff)
            .values_list("cryptocurrency", flat=True).distinct()
        )
        exchanges_in_table = sorted(
            s for s in primary_qs if "_BINANCE" in s.upper() or "_BYBIT" in s.upper()
        )

        if not exchanges_in_table:
            self.stdout.write(
                "  Пропуск: в MarketData нет symbol'ов с суффиксом "
                "_BINANCE/_BYBIT — cross-exchange check неприменим. "
                "Cross-exchange валидация выполняется через FundingRatePrecise "
                "(см. отдельный check)."
            )
            return self._validate_cross_exchange_funding(validator, lookback_days)

        return results

    def _validate_cross_exchange_funding(
        self,
        validator: DataQualityValidator,
        lookback_days: int,
    ) -> list[ValidationResult]:
        """
        Альтернатива: проверяем cross-exchange drift по funding_rate
        (FundingRatePrecise). Normal |ΔR| < 0.005% (~5 bps в год divergence).
        Значимое расхождение = crowded one-side positioning (signal-level).
        """
        results: list[ValidationResult] = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)

        qs = (
            FundingRatePrecise.objects
            .filter(funding_time__gte=cutoff)
            .values("exchange", "symbol", "funding_time", "funding_rate")
        )
        df = pd.DataFrame.from_records(qs)
        if df.empty:
            return results

        df["funding_time"] = pd.to_datetime(df["funding_time"], utc=True)

        bybit = df[df["exchange"] == "bybit"].copy()
        binance = df[df["exchange"] == "binance"].copy()
        if bybit.empty or binance.empty:
            return results

        merged = pd.merge(
            bybit, binance,
            on=["symbol", "funding_time"],
            suffixes=("_by", "_bi"),
        )
        if merged.empty:
            return results

        merged["diff_bps"] = (
            (merged["funding_rate_by"] - merged["funding_rate_bi"]).abs() * 10000
        )
        drift = merged[merged["diff_bps"] > 5]

        res = ValidationResult(
            source_table=FundingRatePrecise.__name__, n_checked=len(merged),
        )
        for _, row in drift.head(50).iterrows():
            severity = "warning" if row["diff_bps"] < 20 else "critical"
            res.events.append(DataQualityValidator._event(
                "cross_exchange_drift", severity, row["symbol"],
                FundingRatePrecise.__name__, row["funding_time"],
                {
                    "metric":        "funding_rate",
                    "bybit_rate":    float(row["funding_rate_by"]),
                    "binance_rate":  float(row["funding_rate_bi"]),
                    "diff_bps":      round(float(row["diff_bps"]), 3),
                },
            ))
        results.append(res)
        if res.events:
            self.stdout.write(
                f"  Funding rate drift (Bybit vs Binance): "
                f"{len(res.events)} events"
            )
        else:
            self.stdout.write("  Funding rate drift: OK")
        return results

    def _validate_wash_volume(
        self,
        validator: DataQualityValidator,
        symbols: list[str],
        lookback_days: int,
    ) -> list[ValidationResult]:
        """Wash-volume check из CoinGeckoAdjustedVolume."""
        results: list[ValidationResult] = []
        if not CoinGeckoAdjustedVolume.objects.exists():
            self.stdout.write(
                "  Пропуск: CoinGeckoAdjustedVolume пуст "
                "(коллектор ещё не собрал данных)."
            )
            return results

        for sym in symbols:
            res = validator.validate_wash_volume(
                symbol=sym, lookback_days=lookback_days,
            )
            if res.n_checked == 0:
                continue
            results.append(res)
            if res.events:
                top_ratios = sorted(
                    (e["details"].get("wash_ratio", 0) for e in res.events),
                    reverse=True,
                )[:3]
                top_str = ", ".join(f"{r:.2f}" for r in top_ratios if r)
                self.stdout.write(
                    f"  {sym:12s} | wash events: {len(res.events)} | "
                    f"top ratios: [{top_str}]"
                )
        if not results:
            self.stdout.write("  Wash-volume: OK (all symbols clean)")
        return results

    def _write_markdown_report(
        self,
        results: list[ValidationResult],
        score: float,
        retrain_allowed: bool,
        blocking: int,
        lookback_days: int,
    ) -> str:
        logs_dir = Path(settings.BASE_DIR) / "logs"
        logs_dir.mkdir(exist_ok=True)
        # Один файл с перезаписью — не плодим timestamped-копии. История событий
        # всё равно лежит в DataQualityEvent (БД), оттуда её читают автоматика
        # и все analytics-дашборды; .md — только "показать человеку сейчас".
        path = logs_dir / "data_quality_report_latest.md"

        total_events = sum(len(r.events) for r in results)
        crit = sum(r.critical_count for r in results)
        warn = sum(r.warning_count for r in results)

        lines = [
            "# Data Quality Report",
            "",
            f"- **Generated**: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
            f"- **Lookback**: {lookback_days} days",
            f"- **Quality Score**: `{score:.4f}` "
            f"(threshold {0.90})",
            f"- **Retrain gate**: "
            f"{'🟢 OPEN' if retrain_allowed else '🔴 BLOCKED'} "
            f"(blocking events: {blocking})",
            f"- **Total events**: {total_events} "
            f"(critical={crit}, warning={warn})",
            "",
            "## Per-source summary",
            "",
            "| Source | Symbol | Events | Critical | Warning | Score |",
            "|---|---|---|---|---|---|",
        ]
        for res in sorted(
            results,
            key=lambda r: (-r.critical_count, -r.warning_count),
        ):
            if not res.events and not res.n_checked:
                continue
            lines.append(
                f"| {res.source_table} | {res.symbol or '—'} | "
                f"{len(res.events)} | {res.critical_count} | "
                f"{res.warning_count} | {res.quality_score:.3f} |"
            )

        lines.extend([
            "",
            "## Recent DataQualityEvent (last 24h, top 50)",
            "",
            "| When | Severity | Type | Source | Symbol | Details |",
            "|---|---|---|---|---|---|",
        ])
        recent = (
            DataQualityEvent.objects
            .filter(detected_at__gte=datetime.now(timezone.utc) - timedelta(days=1))
            .order_by("-detected_at")[:50]
        )
        for ev in recent:
            det = str(ev.details)[:80].replace("|", "\\|")
            lines.append(
                f"| {ev.detected_at:%m-%d %H:%M} | {ev.severity} | "
                f"{ev.event_type} | {ev.source_table} | {ev.symbol or '—'} | "
                f"`{det}` |"
            )

        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(path)
