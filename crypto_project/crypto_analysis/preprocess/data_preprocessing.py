import ta
import logging
import pandas as pd
from django.db import transaction
from datetime import datetime, timedelta
from django.utils.timezone import make_aware
from crypto_analysis.models import MarketData, IndicatorData

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def preprocess_data():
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
    grouped = df.groupby("cryptocurrency")
    new_entries = []

    overlap_period = timedelta(days=60)

    for crypto, data in grouped:
        logger.info(f"Обрабатываем {crypto}: всего записей = {len(data)}")
        last_indicator = (
            IndicatorData.objects.filter(cryptocurrency=crypto)
            .order_by("-date")
            .first()
        )
        if last_indicator:
            last_date = last_indicator.date
            logger.info(
                f"Для {crypto} индикаторы уже рассчитаны до {last_date}. Используем перекрытие: {overlap_period}."
            )
            data_calc = data[data["date"] > (last_date - overlap_period)]
        else:
            logger.info(
                f"Для {crypto} индикаторы ещё не вычислялись, используем данные с {calc_start_date}."
            )
            data_calc = data[data["date"] >= calc_start_date]

        logger.info(f"Для {crypto} используется {len(data_calc)} записей для расчёта.")
        if data_calc.empty:
            logger.info(f"Для {crypto} нет новых записей для расчёта. Пропускаем.")
            continue

        indicators = calculate_indicators(data_calc)
        indicators = indicators.dropna(subset=["value"])
        logger.info(
            f"Для {crypto} получено {len(indicators)} валидных записей индикаторов."
        )

        existing_keys = set(
            IndicatorData.objects.filter(
                cryptocurrency=crypto, date__in=data_calc["date"].unique()
            ).values_list("date", "indicator_name")
        )

        for _, row in indicators.iterrows():
            key = (row["date"], row["indicator"])
            if key not in existing_keys:
                new_entries.append(
                    IndicatorData(
                        cryptocurrency=crypto,
                        date=row["date"],
                        indicator_name=row["indicator"],
                        value=row["value"],
                    )
                )

    logger.info(f"Всего новых записей для вставки: {len(new_entries)}")
    if new_entries:
        with transaction.atomic():
            IndicatorData.objects.bulk_create(new_entries, batch_size=1000)
        logger.info("Новые записи успешно сохранены в БД.")


def calculate_indicators(data):
    indicators = pd.DataFrame()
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

    indicators["Momentum 10"] = ta.momentum.MomentumIndicator(
        data["close_price"], window=10
    ).momentum()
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

    indicators_long = indicators.reset_index().melt(
        id_vars=["index"], var_name="indicator", value_name="value"
    )
    indicators_long = indicators_long.rename(columns={"index": "date"})
    return indicators_long


def calculate_vwap(data):
    typical_price = (data["high_price"] + data["low_price"] + data["close_price"]) / 3
    vwap = (typical_price * data["volume"]).cumsum() / data["volume"].cumsum()
    return vwap
