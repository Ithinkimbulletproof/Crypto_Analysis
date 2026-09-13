from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings as django_settings
from django.core.management.base import BaseCommand

from crypto_analysis.management.commands.make_predictions import _simulate_position
from crypto_analysis.ml_models.predictions import (
    load_model_and_transformer,
    make_predictions,
    precompute_signals_bulk,
)
from crypto_analysis.trading.attempt_log import build_attempt_row
from crypto_analysis.trading.coin_filters import build_backtest_filters, check_coin_signal_filter
from crypto_analysis.trading.live_cycle import (
    list_unified_currencies,
    min_strength_for,
    normalize_adx,
    signal_conf_floor,
)
from crypto_analysis.trading.regime_detector import detect_regimes
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MAX,
    ADAPTIVE_SL_MIN,
    ADAPTIVE_SL_MULTIPLIERS,
    ADAPTIVE_TP_MAX,
    ADAPTIVE_TP_MIN,
    ADAPTIVE_TP_MULTIPLIERS,
    ADX_WINDOW,
    ATR_WINDOW,
    ATTEMPTS_CSV_PATH,
    DATA_DIR,
    DEFAULT_LOOKBACK,
    DEFAULT_MAX_HOLDING,
    LIVE_HORIZON,
    MIN_BARS_FOR_REGIMES,
    PREDICTIONS_DIR_PATH,
)
from crypto_analysis.trading.strategy_utils import (
    compute_adx_series,
    compute_atr_series,
    normalize_unified_dates,
)

_DATA_DIR = Path(DATA_DIR)
_PREDICTIONS_DIR = PREDICTIONS_DIR_PATH
DEFAULT_OUTPUT_CSV = ATTEMPTS_CSV_PATH
HORIZON = LIVE_HORIZON


class Command(BaseCommand):
    help = (
        "Пересобрать predictions/prediction_attempts.csv из истории за N дней "
        "по всем монетам (или по выбранным), сразу с outcome/virtual_pnl."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--days",
            type=int,
            default=90,
            help="Глубина истории в днях (по умолчанию: 90).",
        )
        parser.add_argument(
            "--csv-path",
            default=str(DEFAULT_OUTPUT_CSV),
            help="Куда сохранить пересобранный prediction_attempts.csv.",
        )
        parser.add_argument(
            "--currencies",
            default="",
            help="Список монет через запятую (например BTC_USDT,ETH_USDT). Пусто = все доступные.",
        )
        parser.add_argument(
            "--no-backup",
            action="store_true",
            default=False,
            help="Не делать backup старого CSV перед перезаписью.",
        )
        parser.add_argument(
            "--include-weak",
            action="store_true",
            default=False,
            help="Включать weak сигналы (по умолчанию только strong/very_strong).",
        )

    def handle(self, *args, **options):
        days = int(options["days"])
        csv_path = Path(options["csv_path"])
        include_weak = bool(options["include_weak"])
        no_backup = bool(options["no_backup"])

        _PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        now = pd.Timestamp.now(tz="UTC")
        cutoff = now - pd.Timedelta(days=days)

        requested = {
            x.strip().upper() for x in str(options.get("currencies", "")).split(",") if x.strip()
        }

        allowed = set(django_settings.CRYPTOPAIRS_UNDERSCORE) | set(
            django_settings.SIGNAL_PAIRS_UNDERSCORE
        )
        currencies = list_unified_currencies(_DATA_DIR, allowed=allowed)
        if requested:
            currencies = [c for c in currencies if c in requested]

        if not currencies:
            self.stdout.write(self.style.ERROR("Не найдено валют для обработки."))
            return

        coin_filters = build_backtest_filters(currencies)
        self.stdout.write(f"Валют к обработке: {len(currencies)}")
        self.stdout.write(f"Период: последние {days} дней (cutoff={cutoff.isoformat()})")

        attempts: list[dict] = []
        skipped_models = 0

        for idx_cur, currency in enumerate(currencies, start=1):
            self.stdout.write(f"[{idx_cur}/{len(currencies)}] {currency}")
            history_file = _DATA_DIR / f"unified_data_{currency}.csv"
            if not history_file.exists():
                self.stdout.write(f"  - пропуск: нет файла {history_file}")
                continue

            try:
                history = normalize_unified_dates(
                    pd.read_csv(history_file, low_memory=False),
                    naive=False,
                    coerce=True,
                )
            except Exception as e:
                self.stdout.write(f"  - пропуск: ошибка чтения ({e})")
                continue

            if len(history) < DEFAULT_LOOKBACK + 10:
                self.stdout.write("  - пропуск: слишком мало данных")
                continue

            try:
                models, transformers = load_model_and_transformer(currency, HORIZON)
            except Exception as e:
                skipped_models += 1
                self.stdout.write(f"  - пропуск: не удалось загрузить модели ({e})")
                continue

            atr_series = compute_atr_series(
                history["high_price"],
                history["low_price"],
                history["close_price"],
                window=ATR_WINDOW,
            )
            adx_series = compute_adx_series(history, window=ADX_WINDOW)

            try:
                signals_df = precompute_signals_bulk(
                    history,
                    models,
                    transformers,
                    horizon=HORIZON,
                    currency=currency,
                    lookback=DEFAULT_LOOKBACK,
                )
            except Exception as e:
                self.stdout.write(f"  - warning: precompute fallback ({e})")
                signals_df = pd.DataFrame(
                    {
                        "signal": ["HOLD"] * len(history),
                        "confidence": [0.0] * len(history),
                        "signal_strength": ["weak"] * len(history),
                        "adx_value": [np.nan] * len(history),
                        "proba_short": [0.0] * len(history),
                        "proba_hold": [0.0] * len(history),
                        "proba_long": [0.0] * len(history),
                        "hmm_state": [-1] * len(history),
                    },
                    index=history.index,
                )
                for i_fb in range(DEFAULT_LOOKBACK, len(history)):
                    window = history.iloc[i_fb - DEFAULT_LOOKBACK : i_fb]
                    if len(window) < DEFAULT_LOOKBACK:
                        continue
                    adx_val = adx_series.iloc[i_fb] if i_fb < len(adx_series) else np.nan
                    try:
                        pred = make_predictions(
                            window,
                            lookback=DEFAULT_LOOKBACK,
                            loaded_models=models,
                            loaded_transformers=transformers,
                            currency=currency,
                            horizons_to_predict=[HORIZON],
                            precomputed_adx=adx_val,
                        ).get(HORIZON)
                    except Exception:
                        pred = None
                    if not pred:
                        continue
                    probs = pred.get("probabilities", [0.0, 0.0, 0.0])
                    signals_df.at[history.index[i_fb], "signal"] = str(pred.get("signal", "HOLD"))
                    signals_df.at[history.index[i_fb], "confidence"] = float(
                        pred.get("confidence", 0) or 0
                    )
                    signals_df.at[history.index[i_fb], "signal_strength"] = str(
                        pred.get("signal_strength", "weak")
                    )
                    signals_df.at[history.index[i_fb], "adx_value"] = pred.get("adx_value", adx_val)
                    signals_df.at[history.index[i_fb], "proba_short"] = float(
                        probs[0] if len(probs) > 0 else 0.0
                    )
                    signals_df.at[history.index[i_fb], "proba_hold"] = float(
                        probs[1] if len(probs) > 1 else 0.0
                    )
                    signals_df.at[history.index[i_fb], "proba_long"] = float(
                        probs[2] if len(probs) > 2 else 0.0
                    )
                    signals_df.at[history.index[i_fb], "hmm_state"] = int(pred.get("hmm_state", -1))

            regimes = (
                detect_regimes(history)
                if len(history) >= MIN_BARS_FOR_REGIMES
                else pd.Series(["transition"] * len(history), index=history.index)
            )

            max_bars = DEFAULT_MAX_HOLDING
            cur_rows = 0

            for i in range(DEFAULT_LOOKBACK, len(history) - 1):
                created_at = pd.to_datetime(history["date"].iloc[i], utc=True, errors="coerce")
                if pd.isna(created_at):
                    continue
                if created_at < cutoff:
                    continue

                row = signals_df.iloc[i]
                signal = str(row.get("signal", "HOLD"))
                if signal not in ("LONG", "SHORT"):
                    continue

                signal_strength = str(row.get("signal_strength", "weak"))
                # signal здесь уже гарантированно LONG или SHORT (проверено выше),
                # поэтому раздельные кортежи выбирает общий min_strength_for.
                if not include_weak and signal_strength not in min_strength_for(signal):
                    continue

                adx_value = row.get("adx_value")
                hmm_state = int(row.get("hmm_state", -1))
                currency_filters = coin_filters.get(currency, {}).get(HORIZON, {})
                adx_for_filter = normalize_adx(adx_value)
                passed_filter, _reason = check_coin_signal_filter(
                    signal=signal,
                    adx_value=adx_for_filter,
                    hmm_state=hmm_state,
                    currency_filters=currency_filters,
                )
                if not passed_filter:
                    continue

                regime = str(regimes.iloc[i]) if i < len(regimes) else "transition"
                confidence = float(row.get("confidence", 0) or 0)
                # Базовый пол здесь не адаптивный (истории на момент бара нет),
                # поэтому берутся умолчания signal_conf_floor —
                # MIN_CONFIDENCE_{LONG,SHORT}_24H, ровно как было.
                conf_floor = signal_conf_floor(
                    signal,
                    coin_filters=currency_filters,
                    regime=regime,
                )
                if confidence < conf_floor:
                    continue

                entry_price = float(history["close_price"].iloc[i])
                current_atr = float(atr_series.iloc[i]) if i < len(atr_series) else 0.0
                sl_mult = float(ADAPTIVE_SL_MULTIPLIERS.get(signal_strength, 2.0))
                tp_mult = float(ADAPTIVE_TP_MULTIPLIERS.get(signal_strength, 1.5))
                sl_pct = max(
                    ADAPTIVE_SL_MIN,
                    min(ADAPTIVE_SL_MAX, (current_atr * sl_mult) / max(entry_price, 1e-12)),
                )
                tp_pct = max(
                    ADAPTIVE_TP_MIN,
                    min(ADAPTIVE_TP_MAX, (current_atr * tp_mult) / max(entry_price, 1e-12)),
                )

                if signal == "LONG":
                    sl_price = entry_price * (1 - sl_pct)
                    tp_price = entry_price * (1 + tp_pct)
                else:
                    sl_price = entry_price * (1 + sl_pct)
                    tp_price = entry_price * (1 - tp_pct)

                future_bars = history.iloc[i + 1 :].reset_index(drop=True)
                sim = _simulate_position(
                    direction=signal,
                    entry_price=entry_price,
                    sl_price=sl_price,
                    tp_price=tp_price,
                    bars_df=future_bars,
                    max_bars=max_bars,
                )
                if not sim:
                    continue

                bars_held = int(sim["bars_held"])
                validate_idx = min(i + bars_held, len(history) - 1)
                validated_at = pd.to_datetime(
                    history["date"].iloc[validate_idx],
                    utc=True,
                    errors="coerce",
                )
                validated_at_iso = validated_at.isoformat() if pd.notna(validated_at) else ""

                # Округление делается ЗДЕСЬ, до build_attempt_row: живой контур
                # пишет значения как есть, и если округлять внутри общей схемы,
                # историческая и живая половины файла разойдутся по знакам.
                attempts.append(
                    build_attempt_row(
                        created_at=created_at,
                        currency=currency,
                        horizon=HORIZON,
                        signal=signal,
                        confidence=round(confidence, 6),
                        raw_confidence=round(confidence, 6),
                        signal_strength=signal_strength,
                        proba_short=float(row.get("proba_short", 0) or 0),
                        proba_hold=float(row.get("proba_hold", 0) or 0),
                        proba_long=float(row.get("proba_long", 0) or 0),
                        entry_price=round(entry_price, 10),
                        sl_price=round(float(sl_price), 10),
                        tp_price=round(float(tp_price), 10),
                        adx_value=(None if adx_for_filter is None else round(adx_for_filter, 6)),
                        hmm_state=int(hmm_state),
                        market_regime=regime,
                        passed_filters=1,
                        validated_at=validated_at_iso,
                        outcome=str(sim["outcome"]),
                        virtual_pnl=round(float(sim["virtual_pnl"]), 6),
                        bars_held=bars_held,
                        source="history_bootstrap",
                    )
                )
                cur_rows += 1

            self.stdout.write(f"  - готово: {cur_rows} записей")

        if not attempts:
            self.stdout.write(self.style.WARNING("Новых записей не сформировано."))
            return

        df_out = pd.DataFrame(attempts)
        df_out["created_at"] = pd.to_datetime(
            df_out["created_at"], utc=True, errors="coerce", format="mixed"
        )
        df_out = (
            df_out.dropna(subset=["created_at"])
            .sort_values(["created_at", "currency"])
            .reset_index(drop=True)
        )
        df_out["created_at"] = df_out["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")

        if csv_path.exists() and not no_backup:
            ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            backup_path = csv_path.with_name(f"{csv_path.stem}.backup_{ts}{csv_path.suffix}")
            csv_path.replace(backup_path)
            self.stdout.write(f"Старый CSV сохранён: {backup_path}")

        df_out.to_csv(csv_path, index=False)
        self.stdout.write(self.style.SUCCESS(f"Готово: {len(df_out)} строк записано в {csv_path}"))
        if skipped_models:
            self.stdout.write(self.style.WARNING(f"Монет без моделей: {skipped_models}"))
