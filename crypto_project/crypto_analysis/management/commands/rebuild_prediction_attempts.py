from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings as django_settings
from django.core.management.base import BaseCommand

from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MAX,
    ADAPTIVE_SL_MIN,
    ADAPTIVE_SL_MULTIPLIERS,
    ADAPTIVE_TP_MAX,
    ADAPTIVE_TP_MIN,
    ADAPTIVE_TP_MULTIPLIERS,
    DEFAULT_LOOKBACK,
    LEVERAGE_BY_STRENGTH,
    MAX_HOLDING_PERIODS,
    MIN_STRENGTH_FOR_LONG_24H,
    MIN_STRENGTH_FOR_SHORT_24H,
    MIN_CONFIDENCE_LONG_24H,
    MIN_CONFIDENCE_SHORT_24H,
    REGIME_CONF_MULT,
    DATA_DIR,
    PREDICTIONS_DIR,
)
from crypto_analysis.trading.coin_filters import build_backtest_filters
from crypto_analysis.ml_models.predictions import (
    load_model_and_transformer,
    make_predictions,
    precompute_signals_bulk,
)
from crypto_analysis.trading.coin_filters import check_coin_signal_filter
from crypto_analysis.trading.regime_detector import detect_regimes


_DATA_DIR = Path(DATA_DIR)
_PREDICTIONS_DIR = Path(PREDICTIONS_DIR)
DEFAULT_OUTPUT_CSV = _PREDICTIONS_DIR / "prediction_attempts.csv"
HORIZON = "24h"


def _simulate_position(
    direction: str,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    bars_df: pd.DataFrame,
    max_bars: int = 36,
) -> dict | None:
    for i in range(min(max_bars, len(bars_df))):
        bar = bars_df.iloc[i]
        if direction == "LONG":
            if float(bar["low_price"]) <= sl_price:
                pnl = (sl_price - entry_price) / entry_price * 100
                return {"outcome": "SL", "virtual_pnl": pnl, "bars_held": i + 1}
            if float(bar["high_price"]) >= tp_price:
                pnl = (tp_price - entry_price) / entry_price * 100
                return {"outcome": "TP", "virtual_pnl": pnl, "bars_held": i + 1}
        else:
            if float(bar["high_price"]) >= sl_price:
                pnl = (entry_price - sl_price) / entry_price * 100
                return {"outcome": "SL", "virtual_pnl": pnl, "bars_held": i + 1}
            if float(bar["low_price"]) <= tp_price:
                pnl = (entry_price - tp_price) / entry_price * 100
                return {"outcome": "TP", "virtual_pnl": pnl, "bars_held": i + 1}

    last_idx = min(max_bars, len(bars_df)) - 1
    if last_idx < 0:
        return None
    exit_price = float(bars_df["close_price"].iloc[last_idx])
    if direction == "LONG":
        pnl = (exit_price - entry_price) / entry_price * 100
    else:
        pnl = (entry_price - exit_price) / entry_price * 100
    return {"outcome": "TIMEOUT", "virtual_pnl": pnl, "bars_held": last_idx + 1}


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    col = out["date"]
    if np.issubdtype(col.dtype, np.number):
        out["date"] = pd.to_datetime(col, unit="s", utc=True)
    else:
        out["date"] = pd.to_datetime(col, utc=True, errors="coerce", format="mixed")
    out = out.dropna(subset=["date"]).reset_index(drop=True)
    return out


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
            x.strip().upper()
            for x in str(options.get("currencies", "")).split(",")
            if x.strip()
        }

        unified_files = [
            f for f in os.listdir(_DATA_DIR)
            if f.startswith("unified_data_") and f.endswith(".csv")
        ]
        available = sorted(
            f.replace("unified_data_", "").replace(".csv", "")
            for f in unified_files
        )
        allowed = set(django_settings.CRYPTOPAIRS_UNDERSCORE) | set(django_settings.SIGNAL_PAIRS_UNDERSCORE)
        currencies = [c for c in available if c in allowed]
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
                history = _parse_dates(pd.read_csv(history_file, low_memory=False))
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

            high_low = history["high_price"] - history["low_price"]
            high_close = np.abs(history["high_price"] - history["close_price"].shift())
            low_close = np.abs(history["low_price"] - history["close_price"].shift())
            tr = pd.DataFrame({"hl": high_low, "hc": high_close, "lc": low_close}).max(axis=1)
            atr_series = tr.rolling(14, min_periods=1).mean()
            try:
                import ta
                adx_series = ta.trend.ADXIndicator(
                    history["high_price"],
                    history["low_price"],
                    history["close_price"],
                    window=14,
                ).adx()
            except Exception:
                adx_series = pd.Series([np.nan] * len(history), index=history.index)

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
                    window = history.iloc[i_fb - DEFAULT_LOOKBACK:i_fb]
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
                    signals_df.at[history.index[i_fb], "confidence"] = float(pred.get("confidence", 0) or 0)
                    signals_df.at[history.index[i_fb], "signal_strength"] = str(pred.get("signal_strength", "weak"))
                    signals_df.at[history.index[i_fb], "adx_value"] = pred.get("adx_value", adx_val)
                    signals_df.at[history.index[i_fb], "proba_short"] = float(probs[0] if len(probs) > 0 else 0.0)
                    signals_df.at[history.index[i_fb], "proba_hold"] = float(probs[1] if len(probs) > 1 else 0.0)
                    signals_df.at[history.index[i_fb], "proba_long"] = float(probs[2] if len(probs) > 2 else 0.0)
                    signals_df.at[history.index[i_fb], "hmm_state"] = int(pred.get("hmm_state", -1))

            regimes = (
                detect_regimes(history)
                if len(history) >= 100
                else pd.Series(["transition"] * len(history), index=history.index)
            )

            max_bars = int(MAX_HOLDING_PERIODS.get(HORIZON, 36))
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
                if not include_weak:
                    if signal == "LONG" and signal_strength not in MIN_STRENGTH_FOR_LONG_24H:
                        continue
                    if signal == "SHORT" and signal_strength not in MIN_STRENGTH_FOR_SHORT_24H:
                        continue

                adx_value = row.get("adx_value")
                hmm_state = int(row.get("hmm_state", -1))
                currency_filters = coin_filters.get(currency, {}).get(HORIZON, {})
                adx_for_filter = None if (adx_value is None or pd.isna(adx_value)) else float(adx_value)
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
                conf_floor_base = MIN_CONFIDENCE_LONG_24H if signal == "LONG" else MIN_CONFIDENCE_SHORT_24H
                coin_conf_floor = (
                    currency_filters.get("min_confidence_long")
                    if signal == "LONG"
                    else currency_filters.get("min_confidence_short")
                )
                if coin_conf_floor is not None:
                    conf_floor_base = max(conf_floor_base, float(coin_conf_floor))
                conf_floor = min(
                    0.80,
                    max(
                        0.35,
                        float(conf_floor_base) * float(REGIME_CONF_MULT.get(signal, {}).get(regime, 1.0)),
                    ),
                )
                if confidence < conf_floor:
                    continue

                entry_price = float(history["close_price"].iloc[i])
                current_atr = float(atr_series.iloc[i]) if i < len(atr_series) else 0.0
                sl_mult = float(ADAPTIVE_SL_MULTIPLIERS.get(signal_strength, 2.0))
                tp_mult = float(ADAPTIVE_TP_MULTIPLIERS.get(signal_strength, 1.5))
                sl_pct = max(ADAPTIVE_SL_MIN, min(ADAPTIVE_SL_MAX, (current_atr * sl_mult) / max(entry_price, 1e-12)))
                tp_pct = max(ADAPTIVE_TP_MIN, min(ADAPTIVE_TP_MAX, (current_atr * tp_mult) / max(entry_price, 1e-12)))

                if signal == "LONG":
                    sl_price = entry_price * (1 - sl_pct)
                    tp_price = entry_price * (1 + tp_pct)
                else:
                    sl_price = entry_price * (1 + sl_pct)
                    tp_price = entry_price * (1 - tp_pct)

                future_bars = history.iloc[i + 1:].reset_index(drop=True)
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

                attempts.append(
                    {
                        "created_at": created_at.isoformat(),
                        "currency": currency,
                        "horizon": HORIZON,
                        "signal": signal,
                        "lean_direction": signal,
                        "confidence": round(confidence, 6),
                        "raw_confidence": round(confidence, 6),
                        "adaptive_threshold": "",
                        "signal_strength": signal_strength,
                        "leverage": LEVERAGE_BY_STRENGTH.get(signal_strength, 1),
                        "proba_short": float(row.get("proba_short", 0) or 0),
                        "proba_hold": float(row.get("proba_hold", 0) or 0),
                        "proba_long": float(row.get("proba_long", 0) or 0),
                        "entry_price": round(entry_price, 10),
                        "sl_price": round(float(sl_price), 10),
                        "tp_price": round(float(tp_price), 10),
                        "adx_value": "" if adx_value is None or pd.isna(adx_value) else round(float(adx_value), 6),
                        "hmm_state": int(hmm_state),
                        "market_regime": regime,
                        "passed_filters": 1,
                        "skip_reason": "",
                        "gate_reason": "",
                        "order_placed": 0,
                        "validated_at": validated_at_iso,
                        "outcome": str(sim["outcome"]),
                        "virtual_pnl": round(float(sim["virtual_pnl"]), 6),
                        "bars_held": bars_held,
                        "source": "history_bootstrap",
                    }
                )
                cur_rows += 1

            self.stdout.write(f"  - готово: {cur_rows} записей")

        if not attempts:
            self.stdout.write(self.style.WARNING("Новых записей не сформировано."))
            return

        df_out = pd.DataFrame(attempts)
        df_out["created_at"] = pd.to_datetime(df_out["created_at"], utc=True, errors="coerce", format="mixed")
        df_out = df_out.dropna(subset=["created_at"]).sort_values(["created_at", "currency"]).reset_index(drop=True)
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

