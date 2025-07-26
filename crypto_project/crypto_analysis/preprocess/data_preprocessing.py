import ta
import logging
import pandas as pd
import numpy as np
import os
import django
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from django.utils.timezone import make_aware
from django.db import transaction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def initialize_django():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "crypto_project.settings")
    django.setup()


def process_crypto_group(args):
    from crypto_analysis.models import IndicatorData

    crypto, data, overlap_period, calc_start_date = args
    last_indicator = (
        IndicatorData.objects.filter(cryptocurrency=crypto).order_by("-date").first()
    )
    if last_indicator:
        last_date = last_indicator.date
        data_calc = data[data["date"] > (last_date - overlap_period)]
    else:
        data_calc = data[data["date"] >= calc_start_date]
    if data_calc.empty:
        return []
    indicators = calculate_indicators(data_calc)
    indicators = indicators.dropna(subset=["value"])
    existing_keys = set(
        IndicatorData.objects.filter(
            cryptocurrency=crypto, date__in=data_calc["date"].unique()
        ).values_list("date", "indicator_name")
    )
    new_entries = []
    for _, row in indicators.iterrows():
        key = (row["date"], row["indicator"])
        if key not in existing_keys:
            new_entries.append(
                dict(
                    cryptocurrency=crypto,
                    date=row["date"],
                    indicator_name=row["indicator"],
                    value=row["value"],
                )
            )
    return new_entries


def preprocess_data():
    from crypto_analysis.models import MarketData, IndicatorData

    start_date = make_aware(datetime.now() - timedelta(days=2000))
    market_data = MarketData.objects.filter(date__gte=start_date).order_by(
        "cryptocurrency", "date"
    )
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
    calc_start_date = make_aware(datetime.now() - timedelta(days=1900))
    grouped = list(df.groupby("cryptocurrency"))
    overlap_period = timedelta(days=60)
    all_new_entries = []
    with ProcessPoolExecutor(max_workers=4, initializer=initialize_django) as executor:
        args = [
            (crypto, data, overlap_period, calc_start_date) for crypto, data in grouped
        ]
        results = executor.map(process_crypto_group, args)
        for new_entries_for_crypto in results:
            all_new_entries.extend(new_entries_for_crypto)
    logger.info(f"Всего новых записей для вставки: {len(all_new_entries)}")
    if all_new_entries:
        objs = [IndicatorData(**entry) for entry in all_new_entries]
        with transaction.atomic():
            IndicatorData.objects.bulk_create(objs, batch_size=1000)
        logger.info("Новые записи успешно сохранены в БД.")


def calculate_indicators(data):
    indicators = pd.DataFrame(index=data.index)
    indicators["date"] = data["date"]
    indicators["RSI 14"] = ta.momentum.RSIIndicator(
        data["close_price"], window=14
    ).rsi()
    macd_indicator = ta.trend.MACD(data["close_price"])
    indicators["MACD"] = macd_indicator.macd()
    indicators["MACD Signal"] = macd_indicator.macd_signal()
    indicators["MACD Hist"] = macd_indicator.macd_diff()
    indicators["SMA 20"] = ta.trend.SMAIndicator(
        data["close_price"], window=20
    ).sma_indicator()
    indicators["EMA 50"] = ta.trend.EMAIndicator(
        data["close_price"], window=50
    ).ema_indicator()
    bb_indicator = ta.volatility.BollingerBands(data["close_price"], window=20)
    indicators["BBANDS Upper"] = bb_indicator.bollinger_hband()
    indicators["BBANDS Middle"] = bb_indicator.bollinger_mavg()
    indicators["BBANDS Lower"] = bb_indicator.bollinger_lband()
    indicators["ATR 14"] = ta.volatility.AverageTrueRange(
        data["high_price"], data["low_price"], data["close_price"], window=14
    ).average_true_range()
    stoch_indicator = ta.momentum.StochasticOscillator(
        data["high_price"], data["low_price"], data["close_price"], window=14
    )
    indicators["STOCH SlowK"] = stoch_indicator.stoch()
    indicators["STOCH SlowD"] = stoch_indicator.stoch_signal()
    indicators["VWAP"] = calculate_vwap(data)

    indicators["Momentum 10"] = data["close_price"] - data["close_price"].shift(10)
    indicators["ROC 10"] = ta.momentum.ROCIndicator(
        data["close_price"], window=10
    ).roc()
    indicators["CCI 20"] = ta.trend.CCIIndicator(
        data["high_price"], data["low_price"], data["close_price"], window=20
    ).cci()
    indicators["Williams %R 14"] = ta.momentum.WilliamsRIndicator(
        data["high_price"], data["low_price"], data["close_price"], lbp=14
    ).williams_r()
    indicators["Parabolic SAR"] = ta.trend.PSARIndicator(
        data["high_price"], data["low_price"], data["close_price"]
    ).psar()
    indicators["ADX 14"] = ta.trend.ADXIndicator(
        data["high_price"], data["low_price"], data["close_price"], window=14
    ).adx()
    indicators["Volatility 20"] = data["close_price"].rolling(window=20).std()
    indicators["Rolling Min 20"] = data["close_price"].rolling(window=20).min()
    indicators["Rolling Max 20"] = data["close_price"].rolling(window=20).max()
    indicators["Z-Score 20"] = (
        data["close_price"] - data["close_price"].rolling(window=20).mean()
    ) / data["close_price"].rolling(window=20).std()
    indicators["SMA 5"] = ta.trend.SMAIndicator(
        data["close_price"], window=5
    ).sma_indicator()
    indicators["SMA 50"] = ta.trend.SMAIndicator(
        data["close_price"], window=50
    ).sma_indicator()
    indicators["SMA 100"] = ta.trend.SMAIndicator(
        data["close_price"], window=100
    ).sma_indicator()
    indicators["EMA 10"] = ta.trend.EMAIndicator(
        data["close_price"], window=10
    ).ema_indicator()
    indicators["EMA 100"] = ta.trend.EMAIndicator(
        data["close_price"], window=100
    ).ema_indicator()

    indicators["Close Diff 1"] = data["close_price"].diff(1)
    indicators["Close Pct Change 1"] = data["close_price"].pct_change(1)
    indicators["Volume Diff 1"] = data["volume"].diff(1)
    indicators["Volume Pct Change 1"] = data["volume"].pct_change(1)

    indicators_long = indicators.melt(
        id_vars=["date"], var_name="indicator", value_name="value"
    )

    indicators_long["date"] = pd.to_datetime(indicators_long["date"])
    if indicators_long["date"].dt.tz is None:
        indicators_long["date"] = indicators_long["date"].dt.tz_localize("UTC")

    indicators_long["value"] = indicators_long["value"].replace(
        [np.inf, -np.inf], np.nan
    )

    return indicators_long


def calculate_vwap(data):
    data = data.copy()
    data['date_col'] = data['date'].dt.date
    typical_price = (data["high_price"] + data["low_price"] + data["close_price"]) / 3

    data['tp_vol'] = typical_price * data['volume']
    data['cum_tp_vol'] = data.groupby('date_col')['tp_vol'].cumsum()
    data['cum_vol'] = data.groupby('date_col')['volume'].cumsum()
    
    vwap = data['cum_tp_vol'] / data['cum_vol']
    return vwap
