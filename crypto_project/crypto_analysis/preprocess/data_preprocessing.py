"""
Расчёт технических индикаторов по MarketData и запись их в IndicatorData.

Логирование настраивается централизованно в settings.LOGGING — basicConfig
здесь не вызываем, чтобы не переопределять конфигурацию всего процесса.
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import django
import numpy as np
import pandas as pd
import ta
from django.db import transaction
from django.utils import timezone

from crypto_analysis.preprocess.dataset_stitching import ensure_utc_series

logger = logging.getLogger(__name__)

#: Сколько дней истории грузим в память для расчёта индикаторов — ровно столько,
#: сколько скачивает загрузчик (data_fetcher.HISTORY_DAYS). Раньше здесь стояло
#: 2000 дней при 2190 скачиваемых, и у самой старой части MarketData индикаторов
#: не появлялось никогда.
HISTORY_LOAD_DAYS = 365 * 6
#: Прогрев самых длинных окон (SMA 100 / EMA 100 на часовых данных) с запасом.
#: За эти дни индикаторы считаются, но в датасет попадают уже «прогретыми».
INDICATOR_WARMUP_DAYS = 90
#: Перекрытие при досчёте: пересчитываем хвост, чтобы окна не начинались с нуля.
INDICATOR_OVERLAP_DAYS = 60
#: Размер пачки вставки в IndicatorData.
INSERT_BATCH = 10_000


def initialize_django():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "crypto_project.settings")
    django.setup()


def process_crypto_group(args):
    """
    Вычисляет индикаторы для одной монеты и возвращает DataFrame
    в формате (cryptocurrency, date, indicator_name, value) — готовый к вставке.
    Никакой проверки дублей здесь не делаем: bulk_create(ignore_conflicts=True)
    на уровне БД быстрее, чем Python-level set lookup по миллионам строк.
    """
    crypto, data, overlap_period, calc_start_date = args

    from crypto_analysis.models import IndicatorData

    last_indicator = (
        IndicatorData.objects.filter(cryptocurrency=crypto)
        .order_by("-date")
        .values_list("date", flat=True)
        .first()
    )
    if last_indicator:
        data_calc = data[data["date"] > (last_indicator - overlap_period)]
    else:
        data_calc = data[data["date"] >= calc_start_date]

    if data_calc.empty:
        return pd.DataFrame()

    indicators = calculate_indicators(data_calc)
    indicators = indicators.dropna(subset=["value"])
    indicators["cryptocurrency"] = crypto
    indicators.rename(columns={"indicator": "indicator_name"}, inplace=True)
    return indicators[["cryptocurrency", "date", "indicator_name", "value"]]


def preprocess_data():
    from crypto_analysis.models import IndicatorData, MarketData

    start_date = timezone.now() - timedelta(days=HISTORY_LOAD_DAYS)
    market_data = MarketData.objects.filter(date__gte=start_date).order_by("cryptocurrency", "date")
    if not market_data.exists():
        logger.info("Данных в MarketData не найдено.")
        return
    df = pd.DataFrame.from_records(
        market_data.values(
            "cryptocurrency",
            "date",
            "close_price",
            "volume",
            "open_price",
            "high_price",
            "low_price",
        )
    )
    df["date"] = pd.to_datetime(df["date"])
    logger.info(f"Загружено {len(df)} записей из MarketData.")
    # Первые INDICATOR_WARMUP_DAYS уходят на прогрев длинных окон, поэтому
    # считаем индикаторы не с самого начала загруженной истории.
    calc_start_date = timezone.now() - timedelta(days=HISTORY_LOAD_DAYS - INDICATOR_WARMUP_DAYS)
    grouped = list(df.groupby("cryptocurrency"))
    overlap_period = timedelta(days=INDICATOR_OVERLAP_DAYS)

    all_frames = []
    with ProcessPoolExecutor(max_workers=4, initializer=initialize_django) as executor:
        args = [(crypto, data, overlap_period, calc_start_date) for crypto, data in grouped]
        results = executor.map(process_crypto_group, args)
        all_frames.extend(frame for frame in results if frame is not None and not frame.empty)

    if not all_frames:
        logger.info("Нет новых индикаторов для вставки.")
        return

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.replace([np.inf, -np.inf], np.nan).dropna(subset=["value"])

    logger.info(f"Всего записей для вставки: {len(combined)}")

    total = len(combined)
    inserted = 0

    for start in range(0, total, INSERT_BATCH):
        chunk = combined.iloc[start : start + INSERT_BATCH]
        objs = [
            IndicatorData(
                cryptocurrency=row.cryptocurrency,
                date=row.date,
                indicator_name=row.indicator_name,
                value=row.value,
            )
            for row in chunk.itertuples(index=False)
        ]
        with transaction.atomic():
            IndicatorData.objects.bulk_create(
                objs,
                batch_size=INSERT_BATCH,
                ignore_conflicts=True,
            )
        inserted += len(objs)

    logger.info(f"Новые записи сохранены в БД: отправлено {inserted} из {total}.")


def calculate_indicators(data):
    close = data["close_price"]
    high = data["high_price"]
    low = data["low_price"]
    volume = data["volume"]

    indicators = pd.DataFrame(index=data.index)
    indicators["date"] = data["date"]

    indicators["RSI 14"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    macd_indicator = ta.trend.MACD(close)
    indicators["MACD"] = macd_indicator.macd()
    indicators["MACD Signal"] = macd_indicator.macd_signal()
    indicators["MACD Hist"] = macd_indicator.macd_diff()

    indicators["SMA 20"] = ta.trend.SMAIndicator(close, window=20).sma_indicator()
    indicators["EMA 50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()

    bb = ta.volatility.BollingerBands(close, window=20)
    indicators["BBANDS Upper"] = bb.bollinger_hband()
    indicators["BBANDS Middle"] = bb.bollinger_mavg()
    indicators["BBANDS Lower"] = bb.bollinger_lband()

    indicators["ATR 14"] = ta.volatility.AverageTrueRange(
        high, low, close, window=14
    ).average_true_range()

    stoch = ta.momentum.StochasticOscillator(high, low, close, window=14)
    indicators["STOCH SlowK"] = stoch.stoch()
    indicators["STOCH SlowD"] = stoch.stoch_signal()

    indicators["VWAP"] = calculate_vwap(data)
    indicators["Momentum 10"] = close - close.shift(10)
    indicators["ROC 10"] = ta.momentum.ROCIndicator(close, window=10).roc()
    indicators["CCI 20"] = ta.trend.CCIIndicator(high, low, close, window=20).cci()
    indicators["Williams %R 14"] = ta.momentum.WilliamsRIndicator(
        high, low, close, lbp=14
    ).williams_r()
    indicators["Parabolic SAR"] = ta.trend.PSARIndicator(high, low, close).psar()
    indicators["ADX 14"] = ta.trend.ADXIndicator(high, low, close, window=14).adx()
    indicators["Volatility 20"] = close.rolling(window=20).std()
    indicators["Rolling Min 20"] = close.rolling(window=20).min()
    indicators["Rolling Max 20"] = close.rolling(window=20).max()
    mean20 = close.rolling(window=20).mean()
    std20 = close.rolling(window=20).std()
    indicators["Z-Score 20"] = (close - mean20) / std20

    indicators["SMA 5"] = ta.trend.SMAIndicator(close, window=5).sma_indicator()
    indicators["SMA 50"] = ta.trend.SMAIndicator(close, window=50).sma_indicator()
    indicators["SMA 100"] = ta.trend.SMAIndicator(close, window=100).sma_indicator()
    indicators["EMA 10"] = ta.trend.EMAIndicator(close, window=10).ema_indicator()
    indicators["EMA 100"] = ta.trend.EMAIndicator(close, window=100).ema_indicator()

    indicators["Close Diff 1"] = close.diff(1)
    indicators["Close Pct Change 1"] = close.pct_change(1, fill_method=None)
    indicators["Volume Diff 1"] = volume.diff(1)
    indicators["Volume Pct Change 1"] = volume.pct_change(1, fill_method=None)

    indicators_long = indicators.melt(id_vars=["date"], var_name="indicator", value_name="value")
    indicators_long["date"] = ensure_utc_series(pd.to_datetime(indicators_long["date"]))

    indicators_long["value"] = indicators_long["value"].replace([np.inf, -np.inf], np.nan)
    return indicators_long


def calculate_vwap(data):
    data = data.copy()
    data["date_col"] = data["date"].dt.date
    typical_price = (data["high_price"] + data["low_price"] + data["close_price"]) / 3
    data["tp_vol"] = typical_price * data["volume"]
    data["cum_tp_vol"] = data.groupby("date_col")["tp_vol"].cumsum()
    data["cum_vol"] = data.groupby("date_col")["volume"].cumsum()
    return data["cum_tp_vol"] / data["cum_vol"]
