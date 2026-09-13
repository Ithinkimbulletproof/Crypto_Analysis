"""Журнал попыток прогноза (``predictions/prediction_attempts.csv``) — одна схема.

Файл — общий канал между прогнозной и торговой половинами проекта: пишут в
него ``make_predictions`` (основной цикл), ``live_monitor`` (живой контур) и
``rebuild_prediction_attempts`` (пересборка истории), читают
``AdaptiveController``, ``SignalQualityGate`` и ``ConfidenceCalibrator``.
Схема из 28 колонок была продублирована в трёх писателях (три словарных
литерала подряд), а разбор типов и дат — в трёх читателях, каждый со своим
набором ``to_numeric``/``to_datetime``. Любая новая колонка требовала шести
согласованных правок, и рассинхрон читался бы только по пустым метрикам.

Здесь схема объявлена один раз:

* ``ATTEMPT_COLUMNS`` — порядок колонок CSV (он же порядок ключей строки);
* ``build_attempt_row`` — сборка одной строки с общими умолчаниями;
* ``read_attempts`` — чтение с единым приведением типов и дат.

Сама запись в файл и валидация исходов остаются в командах: этот модуль
даёт только схему и разбор.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_analysis.trading.strategy_config import ATTEMPTS_CSV_PATH, LEVERAGE_BY_STRENGTH

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Схема
# ---------------------------------------------------------------------

#: Текстовые колонки. Пустая строка — «значения нет».
ATTEMPT_TEXT_COLUMNS: tuple[str, ...] = (
    "currency",
    "horizon",
    "signal",
    "lean_direction",
    "signal_strength",
    "market_regime",
    "skip_reason",
    "gate_reason",
    "outcome",
    "source",
)

#: Числовые колонки. В CSV могут быть пустыми — читаются как NaN.
ATTEMPT_NUMERIC_COLUMNS: tuple[str, ...] = (
    "confidence",
    "raw_confidence",
    "adaptive_threshold",
    "leverage",
    "proba_short",
    "proba_hold",
    "proba_long",
    "entry_price",
    "sl_price",
    "tp_price",
    "adx_value",
    "hmm_state",
    "passed_filters",
    "order_placed",
    "virtual_pnl",
    "bars_held",
)

#: Колонки-метки времени. Пишутся в ISO-8601 с зоной UTC.
ATTEMPT_DATETIME_COLUMNS: tuple[str, ...] = ("created_at", "validated_at")

#: Порядок колонок в CSV. Совпадает с историческим порядком ключей в
#: make_predictions / live_monitor / rebuild_prediction_attempts, поэтому
#: уже накопленный файл дописывается без перестановки колонок.
ATTEMPT_COLUMNS: tuple[str, ...] = (
    "created_at",
    "currency",
    "horizon",
    "signal",
    "lean_direction",
    "confidence",
    "raw_confidence",
    "adaptive_threshold",
    "signal_strength",
    "leverage",
    "proba_short",
    "proba_hold",
    "proba_long",
    "entry_price",
    "sl_price",
    "tp_price",
    "adx_value",
    "hmm_state",
    "market_regime",
    "passed_filters",
    "skip_reason",
    "gate_reason",
    "order_placed",
    "validated_at",
    "outcome",
    "virtual_pnl",
    "bars_held",
    "source",
)

#: Значения колонки ``outcome``, при которых строку журнала можно считать
#: ПРОВЕРЕННОЙ: позиция дошла до конца, и ``virtual_pnl`` — настоящий
#: результат, а не заготовка. Достижение TP переводит сделку в трейлинг,
#: поэтому строки live/make_predictions имеют outcome TRAILING, а не TP;
#: "TP" оставлен для строк, записанных до объединения симуляторов.
#:
#: Словарь один на весь проект: по нему фильтруют и отчёт
#: ``analyze_prediction_attempts``, и расчёт IC в ``check_alpha_decay``.
#: Разъехавшиеся копии означали бы, что две команды считают разное подмножество
#: одного файла и отвечают на один вопрос разными числами.
VALIDATED_OUTCOMES: tuple[str, ...] = ("SL", "TP", "TRAILING", "TIMEOUT")


def _iso(value: Any) -> str:
    """Метка времени в ISO-8601. Пустое значение → пустая строка."""
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return ""
    return pd.Timestamp(value).isoformat()


def _number_or_blank(value: Any) -> Any:
    """Число или пустая строка — так исторически пишется «нет значения»."""
    if value is None or value == "":
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        return value
    return value


def build_attempt_row(
    *,
    currency: str,
    horizon: str,
    signal: str,
    source: str,
    created_at: Any = None,
    lean_direction: str | None = None,
    confidence: Any = "",
    raw_confidence: Any = "",
    adaptive_threshold: Any = "",
    signal_strength: str = "weak",
    leverage: int | None = None,
    proba_short: Any = "",
    proba_hold: Any = "",
    proba_long: Any = "",
    entry_price: Any = "",
    sl_price: Any = "",
    tp_price: Any = "",
    adx_value: Any = None,
    hmm_state: Any = -1,
    market_regime: str = "",
    passed_filters: int | None = None,
    skip_reason: str | None = "",
    gate_reason: str | None = "",
    order_placed: int = 0,
    validated_at: Any = "",
    outcome: str = "",
    virtual_pnl: Any = "",
    bars_held: Any = "",
) -> dict[str, Any]:
    """Собрать одну строку журнала попыток.

    Умолчания повторяют то, что три писателя делали у себя построчно:

    * ``created_at`` — текущий момент в UTC (ISO-8601), если не передан;
      ``pd.Timestamp`` приводится к ISO-строке;
    * ``lean_direction`` — сам ``signal``, если направление не уточняли
      (так делает пересборка истории);
    * ``leverage`` — ``LEVERAGE_BY_STRENGTH[signal_strength]`` (дефолт 1);
    * ``passed_filters`` — ``0`` при непустом ``skip_reason``, иначе ``1``;
    * ``adx_value`` — пустая строка, если ADX не посчитан (``None``/NaN);
    * ``skip_reason`` / ``gate_reason`` — ``None`` превращается в пустую
      строку (в CSV это одно и то же, но в памяти строка удобнее).

    Округление НЕ выполняется: пересборка истории округляет цены и
    вероятности сама, а живой контур пишет значения как есть — если
    округлять здесь, историческая и живая половины файла разойдутся.

    Returns:
        dict с ключами ровно ``ATTEMPT_COLUMNS`` и в том же порядке.
    """
    reason = skip_reason or ""
    row: dict[str, Any] = {
        "created_at": _iso(created_at) or pd.Timestamp.now(tz="UTC").isoformat(),
        "currency": currency,
        "horizon": horizon,
        "signal": signal,
        "lean_direction": lean_direction if lean_direction else signal,
        "confidence": confidence,
        "raw_confidence": raw_confidence,
        "adaptive_threshold": adaptive_threshold,
        "signal_strength": signal_strength,
        "leverage": (
            int(leverage) if leverage is not None else LEVERAGE_BY_STRENGTH.get(signal_strength, 1)
        ),
        "proba_short": proba_short,
        "proba_hold": proba_hold,
        "proba_long": proba_long,
        "entry_price": entry_price,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "adx_value": _number_or_blank(adx_value),
        "hmm_state": hmm_state,
        "market_regime": market_regime,
        "passed_filters": (
            int(passed_filters) if passed_filters is not None else (0 if reason else 1)
        ),
        "skip_reason": reason,
        "gate_reason": gate_reason or "",
        "order_placed": int(order_placed),
        "validated_at": _iso(validated_at),
        "outcome": outcome or "",
        "virtual_pnl": virtual_pnl,
        "bars_held": bars_held,
        "source": source,
    }
    return {col: row[col] for col in ATTEMPT_COLUMNS}


def empty_attempts_frame() -> pd.DataFrame:
    """Пустой кадр (0 строк) со всеми ``ATTEMPT_COLUMNS`` в правильном порядке.

    То, что ``read_attempts`` возвращает вместо исключения на отсутствующем
    или битом файле. Даты — ``datetime64[ns, UTC]``, текстовые — ``object``;
    числовые на пустом кадре получаются ``int64`` (``pd.to_numeric`` нечего
    приводить), поэтому проверяйте наличие данных через ``df.empty``, а не
    через dtype.
    """
    return _coerce_attempt_types(pd.DataFrame(columns=list(ATTEMPT_COLUMNS)))


def _coerce_attempt_types(df: pd.DataFrame) -> pd.DataFrame:
    """Привести типы колонок журнала: числа, даты (UTC), строки.

    Отсутствующие колонки создаются пустыми — читателю не нужно проверять
    наличие каждой перед обращением. Нечитаемые значения становятся NaN/NaT,
    исключение не поднимается: в файле копятся строки из разных версий кода.
    """
    out = df.copy()

    for col in ATTEMPT_DATETIME_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NaT
        out[col] = pd.to_datetime(out[col], utc=True, errors="coerce", format="mixed")

    for col in ATTEMPT_NUMERIC_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in ATTEMPT_TEXT_COLUMNS:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)

    extra = [c for c in out.columns if c not in ATTEMPT_COLUMNS]
    return out[[*ATTEMPT_COLUMNS, *extra]]


def read_attempts(path: str | Path = ATTEMPTS_CSV_PATH) -> pd.DataFrame:
    """Прочитать журнал попыток с единым приведением типов.

    Отсутствующий, пустой или нечитаемый файл — НЕ ошибка: возвращается
    пустой кадр с полным набором колонок. Так вызывающий гейт/калибратор
    получает один и тот же интерфейс и в первый запуск, и после сбоя
    записи, и ему не нужен собственный ``try/except`` вокруг чтения.

    Типы после чтения:
        * ``created_at`` / ``validated_at`` — ``datetime64[ns, UTC]``
          (нераспознанное значение → ``NaT``);
        * числовые колонки — результат ``pd.to_numeric``: ``float64``,
          если в колонке есть хоть одно пустое значение (оно станет
          ``NaN``), иначе ``int64`` для целых колонок (``hmm_state``,
          ``passed_filters``, ``order_placed``, ``leverage``). Ровно так
          же типизировали три прежних читателя, поэтому опирайтесь на
          ``pd.isna``, а не на ``dtype``;
        * текстовые колонки — ``str`` (пропуск → пустая строка ``""``,
          НЕ ``"nan"`` и НЕ ``"unknown"``).

    Колонки, которых нет в ``ATTEMPT_COLUMNS``, сохраняются и уезжают
    в хвост кадра — старые файлы с лишними полями не теряют данные.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        logger.warning("[ATTEMPTS] файл не найден: %s — работаем на пустой истории", csv_path)
        return empty_attempts_frame()
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        logger.warning("[ATTEMPTS] не удалось прочитать %s: %s", csv_path, e)
        return empty_attempts_frame()
    if df.empty:
        return empty_attempts_frame()
    return _coerce_attempt_types(df)


__all__ = [
    "ATTEMPT_COLUMNS",
    "ATTEMPT_DATETIME_COLUMNS",
    "ATTEMPT_NUMERIC_COLUMNS",
    "ATTEMPT_TEXT_COLUMNS",
    "VALIDATED_OUTCOMES",
    "build_attempt_row",
    "empty_attempts_frame",
    "read_attempts",
]
