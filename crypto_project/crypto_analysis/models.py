from django.db import models


class MarketData(models.Model):
    cryptocurrency = models.CharField(max_length=50)
    date = models.DateTimeField()
    open_price = models.FloatField()
    high_price = models.FloatField()
    low_price = models.FloatField()
    close_price = models.FloatField()
    volume = models.FloatField()

    class Meta:
        unique_together = ("cryptocurrency", "date")

    def __str__(self):
        return f"{self.cryptocurrency} | {self.date} | Close: {self.close_price:.2f}"


class IndicatorData(models.Model):
    cryptocurrency = models.CharField(max_length=50)
    date = models.DateTimeField()
    indicator_name = models.CharField(max_length=100)
    value = models.FloatField()

    class Meta:
        unique_together = ("cryptocurrency", "date", "indicator_name")
        indexes = [
            models.Index(fields=["cryptocurrency", "date"]),
        ]

    def __str__(self):
        return f"{self.cryptocurrency} - {self.indicator_name} - {self.date}"


class CryptoPrediction(models.Model):
    symbol = models.CharField(max_length=20)
    current_price = models.FloatField(null=True, blank=True)
    price_1h = models.FloatField(null=True, blank=True)
    price_24h = models.FloatField(null=True, blank=True)
    change_percent_1h = models.FloatField(null=True, blank=True)
    change_percent_24h = models.FloatField(null=True, blank=True)
    prediction_date = models.DateTimeField(auto_now_add=True)
    confidence = models.FloatField(default=0.9)

    def __str__(self):
        return f"{self.symbol} | {self.prediction_date}"


# ============================================================
# Модели для автономной торговой системы
# ============================================================

class TradeRecord(models.Model):
    """Журнал каждой сделки — реальной или виртуальной (paper trading)."""

    DIRECTION_CHOICES = [("LONG", "Long"), ("SHORT", "Short")]
    STRENGTH_CHOICES = [
        ("weak", "Слабый (1 модель)"),
        ("strong", "Сильный (2 модели)"),
        ("very_strong", "Очень сильный (3 модели)"),
    ]
    EXIT_REASON_CHOICES = [
        ("SL", "Стоп-лосс"),
        ("TP", "Тейк-профит"),
        ("TRAILING", "Трейлинг-стоп"),
        ("TIMEOUT", "Таймаут"),
        ("MANUAL", "Ручное закрытие"),
        ("SIGNAL", "Противоположный сигнал"),
    ]
    REGIME_CHOICES = [
        ("trending_up", "Тренд вверх"),
        ("trending_down", "Тренд вниз"),
        ("ranging", "Боковик"),
        ("volatile", "Высокая волатильность"),
        ("transition", "Переходный"),
    ]

    # Идентификация
    currency = models.CharField(max_length=50, db_index=True)
    horizon = models.CharField(max_length=10)  # "1h" или "24h"
    direction = models.CharField(max_length=5, choices=DIRECTION_CHOICES)
    is_paper = models.BooleanField(default=True, help_text="Paper trading или реальная сделка")

    # Параметры сигнала
    signal_strength = models.CharField(max_length=15, choices=STRENGTH_CHOICES)
    confidence = models.FloatField()
    agreement_ratio = models.FloatField(default=0.0)
    adx_value = models.FloatField(null=True, blank=True)
    num_agreeing_models = models.IntegerField(default=0)

    # Цены и время
    entry_price = models.FloatField()
    exit_price = models.FloatField(null=True, blank=True)
    entry_time = models.DateTimeField()
    exit_time = models.DateTimeField(null=True, blank=True)

    # SL/TP
    sl_price = models.FloatField()
    tp_price = models.FloatField()
    sl_percent = models.FloatField()  # В долях (0.02 = 2%)
    tp_percent = models.FloatField()  # В долях (0.025 = 2.5%)

    # Результат
    pnl_percent = models.FloatField(null=True, blank=True)  # В процентах (-1.5 = -1.5%)
    pnl_absolute = models.FloatField(null=True, blank=True)
    exit_reason = models.CharField(max_length=10, choices=EXIT_REASON_CHOICES, null=True, blank=True)
    bars_held = models.IntegerField(null=True, blank=True)

    # Расходы
    fees_paid = models.FloatField(default=0.0)
    funding_paid = models.FloatField(default=0.0)

    # Контекст рынка
    market_regime = models.CharField(max_length=20, choices=REGIME_CHOICES, null=True, blank=True)
    atr_at_entry = models.FloatField(null=True, blank=True)
    volatility_at_entry = models.FloatField(null=True, blank=True)

    # Версия модели
    model_version = models.CharField(max_length=64, null=True, blank=True,
                                     help_text="Хэш модели для отслеживания переобучений")

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-entry_time"]
        indexes = [
            models.Index(fields=["currency", "entry_time"]),
            models.Index(fields=["currency", "horizon"]),
            models.Index(fields=["exit_reason"]),
            models.Index(fields=["created_at"]),
        ]

    def __str__(self):
        pnl = f"{self.pnl_percent:+.2f}%" if self.pnl_percent is not None else "open"
        return f"{self.currency} {self.direction} {self.horizon} | {pnl} | {self.entry_time}"

    @property
    def is_open(self):
        return self.exit_price is None

    @property
    def is_winner(self):
        return self.pnl_percent is not None and self.pnl_percent > 0


class PerformanceSnapshot(models.Model):
    """Снимок метрик производительности — создаётся каждые N часов."""

    currency = models.CharField(max_length=50, db_index=True)
    timestamp = models.DateTimeField(db_index=True)

    # Win Rate за разные периоды
    win_rate_24h = models.FloatField(null=True, blank=True)
    win_rate_7d = models.FloatField(null=True, blank=True)
    win_rate_30d = models.FloatField(null=True, blank=True)

    # Суммарный PnL
    total_pnl_24h = models.FloatField(null=True, blank=True)
    total_pnl_7d = models.FloatField(null=True, blank=True)
    total_pnl_30d = models.FloatField(null=True, blank=True)

    # Риск-метрики
    max_drawdown_7d = models.FloatField(null=True, blank=True)
    sharpe_7d = models.FloatField(null=True, blank=True)
    profit_factor_7d = models.FloatField(null=True, blank=True)

    # SL/TP статистика
    sl_hit_rate = models.FloatField(null=True, blank=True)
    tp_hit_rate = models.FloatField(null=True, blank=True)
    timeout_rate = models.FloatField(null=True, blank=True)

    # Количество сделок
    trades_count_24h = models.IntegerField(default=0)
    trades_count_7d = models.IntegerField(default=0)

    # Текущий режим рынка
    current_regime = models.CharField(max_length=20, null=True, blank=True)

    # Degradation score (0-1)
    degradation_score = models.FloatField(default=0.0)

    class Meta:
        ordering = ["-timestamp"]
        indexes = [
            models.Index(fields=["currency", "timestamp"]),
        ]

    def __str__(self):
        return f"{self.currency} | {self.timestamp} | deg={self.degradation_score:.2f}"


class ModelHealth(models.Model):
    """Состояние здоровья модели — отслеживает деградацию и необходимость переобучения."""

    ALERT_LEVELS = [
        ("ok", "OK"),
        ("warning", "Предупреждение"),
        ("critical", "Критическое"),
        ("stopped", "Остановлено"),
    ]

    currency = models.CharField(max_length=50, db_index=True)
    horizon = models.CharField(max_length=10)
    timestamp = models.DateTimeField(auto_now_add=True)

    # Основная метрика деградации (0-1, чем выше — тем хуже)
    degradation_score = models.FloatField(default=0.0)
    alert_level = models.CharField(max_length=10, choices=ALERT_LEVELS, default="ok")

    # Составляющие degradation_score
    rolling_win_rate = models.FloatField(null=True, blank=True)
    consecutive_losses = models.IntegerField(default=0)
    drawdown_7d = models.FloatField(null=True, blank=True)
    regime_changed = models.BooleanField(default=False)
    profit_factor = models.FloatField(null=True, blank=True)
    confidence_accuracy = models.FloatField(null=True, blank=True)

    # Рекомендации
    retrain_recommended = models.BooleanField(default=False)
    retrain_reason = models.TextField(null=True, blank=True)
    reduce_position = models.BooleanField(default=False)
    stop_trading = models.BooleanField(default=False)

    class Meta:
        ordering = ["-timestamp"]
        indexes = [
            models.Index(fields=["currency", "horizon", "timestamp"]),
        ]

    def __str__(self):
        return f"{self.currency}/{self.horizon} | deg={self.degradation_score:.2f} | {self.alert_level}"


class DerivativesData(models.Model):
    """Деривативные данные: фандинг, OI, long/short ratio (Bybit)."""
    cryptocurrency = models.CharField(max_length=50)
    date = models.DateTimeField()
    funding_rate = models.FloatField(null=True, blank=True)
    open_interest = models.FloatField(null=True, blank=True)
    long_ratio = models.FloatField(null=True, blank=True)
    short_ratio = models.FloatField(null=True, blank=True)

    class Meta:
        unique_together = ("cryptocurrency", "date")
        indexes = [
            models.Index(fields=["cryptocurrency", "date"]),
        ]

    def __str__(self):
        return f"{self.cryptocurrency} | {self.date} | FR={self.funding_rate}"


class LiquidationData(models.Model):
    """Данные ликвидаций (собираются в реальном времени через WebSocket)."""
    symbol = models.CharField(max_length=50, db_index=True)
    timestamp = models.DateTimeField(db_index=True)
    side = models.CharField(max_length=5)       # "Buy" / "Sell"
    size = models.FloatField()                   # кол-во монет
    price = models.FloatField()

    class Meta:
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.symbol} {self.side} {self.size}@{self.price} | {self.timestamp}"


class BinanceLiquidationData(models.Model):
    """Ликвидации с Binance Futures (cross-exchange coverage)."""
    symbol = models.CharField(max_length=50, db_index=True)
    timestamp = models.DateTimeField(db_index=True)
    side = models.CharField(max_length=5)       # "BUY" / "SELL"
    size = models.FloatField()
    price = models.FloatField()

    class Meta:
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"BN {self.symbol} {self.side} {self.size}@{self.price} | {self.timestamp}"


class TakerBuySellData(models.Model):
    """Taker Buy/Sell Volume с Binance Futures (бесплатный endpoint)."""
    symbol = models.CharField(max_length=50)
    timestamp = models.DateTimeField()
    buy_sell_ratio = models.FloatField()
    buy_volume = models.FloatField()
    sell_volume = models.FloatField()

    class Meta:
        unique_together = ("symbol", "timestamp")
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.symbol} | {self.timestamp} | ratio={self.buy_sell_ratio:.3f}"


class EstimatedLiquidationLevel(models.Model):
    """
    Расчётные уровни ликвидаций на основе текущей цены и типичных leverage.
    Обновляются периодически (каждые 15 мин), хранят snapshot кластеров.
    """
    symbol = models.CharField(max_length=50)
    timestamp = models.DateTimeField()
    current_price = models.FloatField()

    # Уровни ликвидаций LONG позиций (цены ниже текущей)
    long_liq_5x = models.FloatField(help_text="Estimated liq price for 5x LONG")
    long_liq_10x = models.FloatField(help_text="Estimated liq price for 10x LONG")
    long_liq_25x = models.FloatField(help_text="Estimated liq price for 25x LONG")
    long_liq_50x = models.FloatField(help_text="Estimated liq price for 50x LONG")
    long_liq_100x = models.FloatField(help_text="Estimated liq price for 100x LONG")

    # Уровни ликвидаций SHORT позиций (цены выше текущей)
    short_liq_5x = models.FloatField(help_text="Estimated liq price for 5x SHORT")
    short_liq_10x = models.FloatField(help_text="Estimated liq price for 10x SHORT")
    short_liq_25x = models.FloatField(help_text="Estimated liq price for 25x SHORT")
    short_liq_50x = models.FloatField(help_text="Estimated liq price for 50x SHORT")
    short_liq_100x = models.FloatField(help_text="Estimated liq price for 100x SHORT")

    # Расстояние до ближайшего крупного кластера (%)
    nearest_long_cluster_pct = models.FloatField(
        null=True, blank=True,
        help_text="Distance to nearest long liq cluster as % of price"
    )
    nearest_short_cluster_pct = models.FloatField(
        null=True, blank=True,
        help_text="Distance to nearest short liq cluster as % of price"
    )

    class Meta:
        unique_together = ("symbol", "timestamp")
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.symbol} | {self.timestamp} | price={self.current_price:.2f}"


class OrderbookSnapshot(models.Model):
    """
    Агрегированные microstructure features из orderbook (Bybit WS, depth 50).
    Сохраняются каждые ~60 секунд. Это real-time данные, которые нельзя скачать задним числом.
    """
    symbol = models.CharField(max_length=50)
    timestamp = models.DateTimeField()

    mid_price = models.FloatField()
    best_bid = models.FloatField()
    best_ask = models.FloatField()
    spread_bps = models.FloatField(help_text="Spread in basis points")

    # A1 (16.06.2026): best-level size для Cont-Kukanov OFI (L2-дельты не
    # бэкфиллятся). Nullable — старые снимки их не имеют.
    best_bid_size = models.FloatField(null=True, blank=True,
                                      help_text="Size at best bid (USD)")
    best_ask_size = models.FloatField(null=True, blank=True,
                                      help_text="Size at best ask (USD)")

    # Imbalance signals (самые предиктивные, IC 0.05-0.065)
    imbalance_top1 = models.FloatField(help_text="(bid1-ask1)/(bid1+ask1)")
    imbalance_top5 = models.FloatField(help_text="Same across top 5 levels")
    imbalance_top10 = models.FloatField(help_text="Same across top 10 levels")

    # Microprice — size-weighted fair value deviation
    microprice_bias = models.FloatField(help_text="Microprice - midprice")

    # Depth metrics
    total_bid_depth = models.FloatField(help_text="Total USD on bid side")
    total_ask_depth = models.FloatField(help_text="Total USD on ask side")
    depth_gradient = models.FloatField(help_text="top5_imbalance - top10_imbalance")

    # Wall detection
    max_single_bid = models.FloatField(help_text="Largest single bid level (USD)")
    max_single_ask = models.FloatField(help_text="Largest single ask level (USD)")

    class Meta:
        unique_together = ("symbol", "timestamp")
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.symbol} | {self.timestamp} | imb1={self.imbalance_top1:+.3f}"


class SentimentData(models.Model):
    """
    Sentiment данные из бесплатных источников.
    Собираются периодически (каждые 15-60 мин).
    """
    symbol = models.CharField(max_length=50, help_text="Crypto symbol or 'GLOBAL'")
    timestamp = models.DateTimeField()
    source = models.CharField(max_length=30, help_text="lunarcrush / fear_greed / news")

    sentiment_score = models.FloatField(
        help_text="Normalized score: -1 (bearish) to +1 (bullish)"
    )
    volume_score = models.FloatField(
        null=True, blank=True,
        help_text="Social/news volume (higher = more attention)"
    )
    raw_value = models.FloatField(
        null=True, blank=True,
        help_text="Original value before normalization"
    )

    class Meta:
        unique_together = ("symbol", "timestamp", "source")
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
            models.Index(fields=["source", "timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.symbol} {self.source} | {self.timestamp} | {self.sentiment_score:+.3f}"


class CrossAssetData(models.Model):
    """
    Macro / cross-asset показатели: BTC dominance, DXY, VIX, S&P500, Gold.
    Собираются периодически (каждые 15-60 мин) из бесплатных API.
    """
    timestamp = models.DateTimeField(unique=True)

    # BTC dominance (CoinGecko free API)
    btc_dominance = models.FloatField(null=True, blank=True, help_text="BTC market cap %")
    total_crypto_mcap = models.FloatField(null=True, blank=True, help_text="Total crypto market cap USD")

    # ETH/BTC ratio (из OHLCV)
    eth_btc_ratio = models.FloatField(null=True, blank=True)

    # Macro indicators (yfinance)
    spx_price = models.FloatField(null=True, blank=True, help_text="S&P 500")
    dxy_price = models.FloatField(null=True, blank=True, help_text="Dollar Index")
    vix_price = models.FloatField(null=True, blank=True, help_text="VIX (fear index)")
    gold_price = models.FloatField(null=True, blank=True, help_text="Gold futures")
    us10y_yield = models.FloatField(null=True, blank=True, help_text="10Y Treasury yield")

    class Meta:
        indexes = [
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        dom = f"BTC.D={self.btc_dominance:.1f}%" if self.btc_dominance else "no BTC.D"
        return f"{self.timestamp} | {dom}"


class AdaptiveSLTPConfig(models.Model):
    """Адаптивные SL/TP множители — обновляются на основе истории сделок."""

    currency = models.CharField(max_length=50)
    horizon = models.CharField(max_length=10)
    signal_strength = models.CharField(max_length=15)

    # ATR-множители
    sl_multiplier = models.FloatField(help_text="SL = ATR * sl_multiplier")
    tp_multiplier = models.FloatField(help_text="TP = ATR * tp_multiplier")

    # Итоговые SL/TP в процентах (после применения ATR)
    sl_percent = models.FloatField(help_text="Текущий SL в долях (0.02 = 2%)")
    tp_percent = models.FloatField(help_text="Текущий TP в долях (0.025 = 2.5%)")

    # Метрика, по которой оптимизировали
    optimization_metric = models.CharField(max_length=30, default="profit_factor")
    optimization_value = models.FloatField(null=True, blank=True)

    # Сколько сделок использовано для оптимизации
    trades_used = models.IntegerField(default=0)

    # Границы безопасности
    sl_min = models.FloatField(default=0.005)   # 0.5%
    sl_max = models.FloatField(default=0.05)    # 5%
    tp_min = models.FloatField(default=0.003)   # 0.3%
    tp_max = models.FloatField(default=0.08)    # 8%

    updated_at = models.DateTimeField(auto_now=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ("currency", "horizon", "signal_strength")
        ordering = ["-updated_at"]

    def __str__(self):
        return (f"{self.currency}/{self.horizon}/{self.signal_strength} | "
                f"SL={self.sl_percent*100:.1f}% TP={self.tp_percent*100:.1f}%")


class NewsHeadline(models.Model):
    """
    Сырые заголовки крипто-новостей из RSS для будущего FinBERT NLP анализа.
    Собираются каждые 15-30 мин, хранятся как есть (без обработки).
    """
    source = models.CharField(max_length=30, db_index=True)
    published_at = models.DateTimeField(db_index=True)
    collected_at = models.DateTimeField(auto_now_add=True)

    title = models.TextField()
    url = models.URLField(max_length=500, unique=True)
    summary = models.TextField(blank=True, default="")

    symbols_mentioned = models.CharField(
        max_length=200, blank=True, default="",
        help_text="Comma-separated symbols detected in title, e.g. BTC,ETH,SOL"
    )

    class Meta:
        indexes = [
            models.Index(fields=["source", "published_at"]),
            models.Index(fields=["published_at"]),
        ]
        ordering = ["-published_at"]

    def __str__(self):
        return f"[{self.source}] {self.published_at:%Y-%m-%d %H:%M} | {self.title[:80]}"


# ============================================================
# Фаза 0: Расширенный сбор данных (real-time, нельзя получить задним числом)
# ============================================================

class TradeAggregate(models.Model):
    """
    Per-minute aggregate сырых сделок (Bybit publicTrade WS).
    Используется для VPIN, whale vs retail анализа, order-flow imbalance.
    Это real-time данные, которые НЕЛЬЗЯ получить задним числом после 30 дней.
    """
    symbol = models.CharField(max_length=50)
    timestamp = models.DateTimeField(help_text="Minute-aligned UTC timestamp")

    num_trades = models.IntegerField(default=0)
    total_volume_usd = models.FloatField(default=0.0)

    # Taker direction (market buy vs market sell)
    taker_buy_volume_usd = models.FloatField(default=0.0)
    taker_sell_volume_usd = models.FloatField(default=0.0)
    taker_buy_ratio = models.FloatField(
        default=0.5,
        help_text="taker_buy / (taker_buy + taker_sell), 0..1"
    )

    # Whale vs retail segmentation
    whale_volume_usd = models.FloatField(
        default=0.0, help_text="Сумма сделок >= $10k"
    )
    whale_count = models.IntegerField(default=0)
    retail_volume_usd = models.FloatField(
        default=0.0, help_text="Сумма сделок < $1k"
    )
    retail_count = models.IntegerField(default=0)

    # Intensity / order flow
    max_trade_usd = models.FloatField(default=0.0, help_text="Крупнейшая сделка минуты")
    avg_trade_usd = models.FloatField(default=0.0)

    # Price range within the minute (tighter than 1m OHLCV, fills gaps)
    price_open = models.FloatField(null=True, blank=True)
    price_high = models.FloatField(null=True, blank=True)
    price_low = models.FloatField(null=True, blank=True)
    price_close = models.FloatField(null=True, blank=True)

    class Meta:
        unique_together = ("symbol", "timestamp")
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return (f"{self.symbol} | {self.timestamp:%Y-%m-%d %H:%M} | "
                f"vol=${self.total_volume_usd:,.0f} whales={self.whale_count}")


class DollarBar(models.Model):
    """
    Dollar bar — OHLCV-бар переменной длительности с фиксированным $USD volume.
    Формируется из raw trades по накоплению total_volume_usd >= threshold.
    Лучше time-bars для волатильных рынков (López de Prado, Advances in Financial ML).
    Порог индивидуален для пары: BTCUSDT=$500k, ETHUSDT=$250k, альты=$50k–$100k.
    """
    symbol = models.CharField(max_length=50)
    start_ts = models.DateTimeField(help_text="First trade timestamp")
    end_ts = models.DateTimeField(help_text="Last trade timestamp (bar close)")
    dollar_threshold_usd = models.FloatField(help_text="Target $ volume that closed the bar")

    open_price = models.FloatField()
    high_price = models.FloatField()
    low_price = models.FloatField()
    close_price = models.FloatField()
    volume_coins = models.FloatField()
    volume_usd = models.FloatField()

    buy_volume_usd = models.FloatField(default=0.0)
    sell_volume_usd = models.FloatField(default=0.0)
    num_trades = models.IntegerField(default=0)
    duration_sec = models.FloatField(help_text="end_ts - start_ts in seconds")

    class Meta:
        unique_together = ("symbol", "start_ts")
        indexes = [
            models.Index(fields=["symbol", "end_ts"]),
            models.Index(fields=["end_ts"]),
        ]
        ordering = ["-end_ts"]

    def __str__(self):
        return (f"{self.symbol} DBar | {self.end_ts:%m-%d %H:%M} | "
                f"close={self.close_price:.2f} dur={self.duration_sec:.0f}s")


class OnchainData(models.Model):
    """
    On-chain / macro-crypto метрики из бесплатных источников.
    Универсальная схема (metric_name, value) — добавление новых метрик
    не требует миграций.

    Sources (бесплатные, без платных ключей):
      - coingecko_global:  btc_dominance, eth_dominance, total_mcap, total_volume_24h,
                           defi_tvl_usd, defi_dominance_pct
      - defillama_stables: stable_mcap_total, usdt_supply, usdc_supply, dai_supply,
                           stable_mcap_change_7d_pct
      - farside_etf:       btc_etf_net_flow_usd_daily, btc_etf_aum_usd (spot BTC ETF сумма)
      - blockchair_btc:    btc_hashrate_ths, btc_difficulty, btc_mempool_tx_count,
                           btc_avg_tx_fee_sat, btc_tx_count_24h
      - blockchair_eth:    eth_gas_price_gwei, eth_tx_count_24h, eth_median_fee_usd
      - mempool_space:     btc_mempool_vsize, btc_fee_fast_sat_vb, btc_block_hashrate_ths
      - coingecko_coin:    <SYMBOL>_circulating_supply, <SYMBOL>_total_supply
    """
    symbol = models.CharField(
        max_length=50,
        default="GLOBAL",
        db_index=True,
        help_text="Base symbol (BTC/ETH/…) or 'GLOBAL' for macro metrics"
    )
    timestamp = models.DateTimeField(db_index=True)
    source = models.CharField(max_length=40, db_index=True)
    metric_name = models.CharField(max_length=80, db_index=True)

    value = models.FloatField(help_text="Normalized/canonical numeric value")
    raw_value = models.FloatField(
        null=True, blank=True,
        help_text="Original unscaled value before transformation (if any)"
    )

    class Meta:
        unique_together = ("symbol", "timestamp", "source", "metric_name")
        indexes = [
            models.Index(fields=["symbol", "metric_name", "timestamp"]),
            models.Index(fields=["source", "timestamp"]),
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.symbol}|{self.metric_name}@{self.timestamp:%m-%d %H:%M}={self.value}"


class WallEvent(models.Model):
    """
    Жизненный цикл крупной стены в orderbook (lifecycle tracking).
    Спавн → исчезновение. Если за время жизни цена дошла до уровня и wall исчез —
    исполнен (was_filled=True). Если цена ушла прочь и wall отменён — спуфинг
    (was_filled=False). Используется для spoof_detector (Фаза 6.5).

    Правила детекции (конфиг в wall_tracker.py):
      - size_usd > WALL_MIN_USD (default $500k для BTC, $200k для альтов)
      - wall сохраняется > WALL_MIN_LIFETIME_SEC (default 5s, иначе шум)
      - spawn признаётся, когда price-level появился с size ≥ порога
      - disappear — уровень удалён или size упал < 25% исходного
    """
    symbol = models.CharField(max_length=50, db_index=True)
    side = models.CharField(max_length=4, help_text="bid | ask")
    price = models.FloatField()

    spawned_at = models.DateTimeField(db_index=True)
    disappeared_at = models.DateTimeField(null=True, blank=True)
    duration_sec = models.FloatField(null=True, blank=True)

    initial_size_usd = models.FloatField()
    peak_size_usd = models.FloatField()

    mid_at_spawn = models.FloatField()
    distance_from_mid_bps_at_spawn = models.FloatField(
        help_text="(price - mid) / mid * 10000, signed: negative for bids, positive for asks"
    )

    was_filled = models.BooleanField(
        null=True, blank=True,
        help_text="True if price reached wall before it disappeared (executed). "
                  "False if wall cancelled without price reaching it (spoof). "
                  "None while still active."
    )
    min_distance_bps = models.FloatField(
        null=True, blank=True,
        help_text="Минимальное расстояние цены до стены за время её жизни (bps)"
    )

    class Meta:
        indexes = [
            models.Index(fields=["symbol", "spawned_at"]),
            models.Index(fields=["symbol", "was_filled"]),
            models.Index(fields=["spawned_at"]),
        ]
        ordering = ["-spawned_at"]

    def __str__(self):
        status = "active" if self.disappeared_at is None else (
            "filled" if self.was_filled else "spoof"
        )
        return (f"{self.symbol} {self.side}@{self.price:.2f} "
                f"${self.initial_size_usd:,.0f} [{status}]")


class FundingRatePrecise(models.Model):
    """
    Точные funding rates с нескольких бирж + predicted rate на следующий цикл.
    В отличие от DerivativesData (снимок), здесь фиксируем ТОЧНОЕ время
    исполнения funding (funding_time) — нужно для Funding Cycle Alignment (Фаза 2.3).

    Биржи (все бесплатные, без auth):
      bybit:   /v5/market/funding/history
      binance: /fapi/v1/premiumIndex и /fapi/v1/fundingRate
      okx:     /api/v5/public/funding-rate + /api/v5/public/funding-rate-history
    """
    exchange = models.CharField(max_length=20, db_index=True)
    symbol = models.CharField(max_length=50, db_index=True)
    funding_time = models.DateTimeField(
        db_index=True,
        help_text="Точное UTC-время применения funding (e.g. 00:00 / 08:00 / 16:00)"
    )
    funding_rate = models.FloatField(help_text="Фактический applied rate (fraction, e.g. 0.0001 = 0.01%)")

    predicted_rate = models.FloatField(
        null=True, blank=True,
        help_text="Предсказанный rate на следующий цикл (если биржа отдаёт)"
    )
    next_funding_time = models.DateTimeField(null=True, blank=True)
    mark_price_at_funding = models.FloatField(null=True, blank=True)

    collected_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ("exchange", "symbol", "funding_time")
        indexes = [
            models.Index(fields=["exchange", "symbol", "funding_time"]),
            models.Index(fields=["symbol", "funding_time"]),
        ]
        ordering = ["-funding_time"]

    def __str__(self):
        rate_pct = self.funding_rate * 100
        return (f"{self.exchange} {self.symbol} @ {self.funding_time:%m-%d %H:%M} "
                f"rate={rate_pct:+.4f}%")


class GoogleTrendsData(models.Model):
    """
    Retail attention proxy через Google Trends (pytrends, бесплатно).
    Weekly / daily interest по ключевым словам: bitcoin, ethereum, solana,
    "buy crypto", "crypto crash" и т.д.

    Шкала: 0–100 относительно пика в запрошенном диапазоне.
    """
    keyword = models.CharField(max_length=60, db_index=True)
    region = models.CharField(max_length=10, default="", help_text="'' = worldwide")
    timestamp = models.DateTimeField(db_index=True, help_text="Период (daily/weekly start)")
    interval = models.CharField(
        max_length=10,
        default="daily",
        help_text="daily | weekly | hourly"
    )

    interest_value = models.FloatField(help_text="0..100 relative interest")
    change_pct_1w = models.FloatField(
        null=True, blank=True,
        help_text="Изменение относительно значения неделю назад, %"
    )

    class Meta:
        unique_together = ("keyword", "region", "timestamp", "interval")
        indexes = [
            models.Index(fields=["keyword", "timestamp"]),
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        region = self.region or "WW"
        return (f"GT {self.keyword}@{region} {self.timestamp:%Y-%m-%d} "
                f"= {self.interest_value:.0f}")


class CoinGeckoAdjustedVolume(models.Model):
    """
    Daily adjusted volume по CoinGecko — для wash-volume фильтра (Фаза 1.0-D).

    CoinGecko алгоритм отсеивает подозрительные (wash-trading) биржи при
    аггрегации volume. `volume_adjusted_usd` = их "очищенный" объём,
    `volume_raw_usd` — суммарный с всех бирж. ratio = raw / adjusted:
        ≈ 1.0     → чистый рынок, можно использовать raw volume
        1.2 – 2.0 → средний уровень wash (типично для mid/lower-mid альтов)
        > 2.0     → существенный wash, фича volume должна использовать
                    adjusted или модель обучится на "фантомных" объёмах

    Данные копятся DAILY (нет необходимости чаще — у CoinGecko free tier
    почасовые обновления сглаживаются в суточный отчёт).

    ПОЧЕМУ ЖИВОЕ НАКОПЛЕНИЕ КРИТИЧНО: CoinGecko `/coins/{id}/market_chart`
    на free-tier отдаёт только ~90 дней истории. Старше — pro-only.
    Поэтому без нашего live-сбора данные старше 3-х месяцев теряются.
    """
    symbol   = models.CharField(max_length=50, db_index=True,
                                help_text="BTC/USDT, ETH/USDT и т.д. (как в CRYPTOPAIRS)")
    cg_id    = models.CharField(max_length=60, db_index=True,
                                help_text="CoinGecko coin_id: bitcoin, ethereum, solana, ...")
    date     = models.DateField(db_index=True, help_text="UTC date (daily granularity)")

    volume_raw_usd      = models.FloatField(null=True, blank=True)
    volume_adjusted_usd = models.FloatField(null=True, blank=True)
    wash_ratio          = models.FloatField(
        null=True, blank=True,
        help_text="raw / adjusted. NULL если один из них неизвестен"
    )

    price_usd            = models.FloatField(null=True, blank=True,
                                             help_text="Цена на момент суточного среза")
    market_cap_usd       = models.FloatField(null=True, blank=True)

    anomaly_exchange_count = models.IntegerField(
        null=True, blank=True,
        help_text="Сколько бирж у пары помечены is_anomaly=true в CoinGecko tickers"
    )
    stale_exchange_count   = models.IntegerField(
        null=True, blank=True,
        help_text="Сколько бирж помечены is_stale=true"
    )

    collected_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ("symbol", "date")
        indexes = [
            models.Index(fields=["symbol", "date"]),
            models.Index(fields=["cg_id", "date"]),
        ]
        ordering = ["-date", "symbol"]

    def __str__(self):
        ratio_str = f"{self.wash_ratio:.2f}" if self.wash_ratio is not None else "?"
        return f"{self.symbol} {self.date} wash={ratio_str}"


# ============================================================
# Фаза 1.0: Data Quality Pipeline
# ============================================================

class DataQualityEvent(models.Model):
    """
    Единый лог всех аномалий, обнаруженных DataQualityValidator:
    пропуски баров, ценовые outliers, дубли timestamps, расхождения
    между биржами, stale-data, подозрительные wash-volume.

    Все пайплайны (fetch → preprocess → train → inference) пишут сюда
    события. `compute_quality_score()` считает совокупный балл 0..1
    за lookback_days для каждого symbol и блокирует ретрейн ниже 0.90.
    """

    EVENT_TYPE_CHOICES = [
        ("gap",                  "gap — пропуск бара/свечи"),
        ("outlier_price",        "outlier_price — ценовой outlier (IQR/Z)"),
        ("outlier_volume",       "outlier_volume — объёмный outlier"),
        ("timestamp_duplicate",  "timestamp_duplicate — дубликат timestamp"),
        ("timestamp_non_monotonic", "timestamp_non_monotonic — порядок нарушен"),
        ("timestamp_tz_naive",   "timestamp_tz_naive — timezone не задана"),
        ("cross_exchange_drift", "cross_exchange_drift — расхождение между биржами"),
        ("stale_data",           "stale_data — коллектор не пишет > N минут"),
        ("wash_volume_suspect",  "wash_volume_suspect — volume_raw / adjusted > threshold"),
        ("schema_anomaly",       "schema_anomaly — отсутствуют ожидаемые поля"),
    ]

    SEVERITY_CHOICES = [
        ("info",     "info"),
        ("warning",  "warning"),
        ("critical", "critical"),
    ]

    event_type   = models.CharField(max_length=32, choices=EVENT_TYPE_CHOICES, db_index=True)
    severity     = models.CharField(max_length=10, choices=SEVERITY_CHOICES, default="warning",
                                    db_index=True)
    symbol       = models.CharField(max_length=50, blank=True, default="", db_index=True,
                                    help_text="Символ или '' если событие не привязано к паре")
    source_table = models.CharField(max_length=50, db_index=True,
                                    help_text="Имя Django-модели: MarketData, OrderbookSnapshot, …")
    timestamp    = models.DateTimeField(
        db_index=True,
        help_text="UTC время бара/среза, к которому относится событие "
                  "(а не время детекции — оно в detected_at)",
    )
    detected_at  = models.DateTimeField(auto_now_add=True, db_index=True,
                                        help_text="Когда валидатор обнаружил проблему")

    details      = models.JSONField(default=dict, blank=True,
                                    help_text="Payload: {expected_delta, actual_delta, value, z_score, …}")

    auto_fixed   = models.BooleanField(default=False,
                                       help_text="Пропуск заполнен forward-fill / outlier заменён interpolation")
    blocks_training = models.BooleanField(default=False, db_index=True,
                                          help_text="Если True — ретрейн моделей не должен стартовать")
    resolved_at  = models.DateTimeField(null=True, blank=True,
                                        help_text="Если событие закрыто (ручное подтверждение или auto)")

    class Meta:
        indexes = [
            models.Index(fields=["event_type", "detected_at"]),
            models.Index(fields=["symbol", "detected_at"]),
            models.Index(fields=["source_table", "detected_at"]),
            models.Index(fields=["severity", "blocks_training"]),
        ]
        ordering = ["-detected_at"]

    def __str__(self):
        sym = self.symbol or "-"
        return (f"[{self.severity}] {self.event_type} | {self.source_table} "
                f"{sym} @ {self.timestamp:%Y-%m-%d %H:%M}")


# ============================================================
# Фаза 1.1: Model Registry + Walk-Forward Reports + Retrain Log
# ============================================================

class ModelVersion(models.Model):
    """
    Реестр всех версий моделей (champion / challenger / archived / rejected).
    Каждая запись = один снимок обученной модели для конкретной
    (currency, horizon, model_type). Связана с файлами в `models/` и
    backup'ами в `models/backup/` через `artifacts_path`.

    Смена champion происходит атомарно при успешном прохождении
    ValidationGate в walk_forward.py. Предыдущий champion становится
    'archived', новый — 'champion'. При rollback — обратно.

    model_type: какая модель в стеке. stacking — финальный meta-learner,
    xgb/lgb/catboost — base learners в стеке.
    """

    STATUS_CHOICES = [
        ("candidate", "candidate — обучена, идёт валидация"),
        ("champion",  "champion — активная production версия"),
        ("challenger","challenger — shadow-режим (Фаза 6.1)"),
        ("archived",  "archived — бывший champion, заменён"),
        ("rejected",  "rejected — не прошла ValidationGate"),
        ("rolled_back","rolled_back — откачена после деградации"),
    ]

    MODEL_TYPE_CHOICES = [
        ("xgb",           "XGBoost"),
        ("lgb",           "LightGBM"),
        ("catboost",      "CatBoost"),
        ("stacking",      "Stacking meta-learner"),
        ("multi_stacking","Multi-stacking"),
        ("lstm",          "BiLSTM+Attention"),
        ("logreg",        "LogisticRegression"),
        ("hmm",           "HMM regime router"),
        ("meta",          "Meta-labeling secondary (Фаза 3.3)"),
    ]

    BACKTEST_VALIDITY_CHOICES = [
        ("ok",              "ok — бэктест отражает live-инференс"),
        ("pre_parity_fix",  "pre_parity_fix — до Фазы 1.4, данные неконсистентные"),
        ("pending_rebacktest","pending_rebacktest — нужна переоценка"),
        ("stale_features",  "stale_features — feature set устарел после freeze bump"),
    ]

    currency   = models.CharField(max_length=20, db_index=True,
                                  help_text="BTC/USDT и т.п. (формат CRYPTOPAIRS)")
    horizon    = models.CharField(max_length=10, db_index=True,
                                  help_text="12h / 24h / 4h / 7d")
    model_type = models.CharField(max_length=20, choices=MODEL_TYPE_CHOICES, db_index=True)

    version_hash   = models.CharField(max_length=32, db_index=True,
                                      help_text="compute_model_version() hash файлов")
    feature_freeze_version = models.CharField(max_length=32, blank=True, default="",
                                              db_index=True,
                                              help_text="Версия feature set (Фаза 3.0.5). "
                                                        "При bump'е все старые модели получают "
                                                        "backtest_validity='stale_features'")

    status       = models.CharField(max_length=16, choices=STATUS_CHOICES,
                                    default="candidate", db_index=True)
    backtest_validity = models.CharField(max_length=24, choices=BACKTEST_VALIDITY_CHOICES,
                                         default="ok", db_index=True)

    trained_at   = models.DateTimeField(db_index=True, help_text="Момент окончания обучения")
    promoted_at  = models.DateTimeField(null=True, blank=True, db_index=True,
                                        help_text="Когда стала champion")
    archived_at  = models.DateTimeField(null=True, blank=True,
                                        help_text="Когда заменена новой версией")

    artifacts_path = models.CharField(max_length=512, blank=True, default="",
                                      help_text="Абсолютный путь к .pkl / backup-папке")
    meta_json_path = models.CharField(max_length=512, blank=True, default="",
                                      help_text="Путь к *_meta.json с feature_columns + обучающими параметрами")

    train_rows       = models.IntegerField(null=True, blank=True)
    train_start_date = models.DateTimeField(null=True, blank=True)
    train_end_date   = models.DateTimeField(null=True, blank=True)

    f1_weighted      = models.FloatField(null=True, blank=True)
    long_precision   = models.FloatField(null=True, blank=True)
    short_precision  = models.FloatField(null=True, blank=True)
    cscv_overfit_prob = models.FloatField(null=True, blank=True)

    hyperparams    = models.JSONField(default=dict, blank=True,
                                      help_text="Окончательные hyperparams модели")
    feature_columns = models.JSONField(default=list, blank=True,
                                       help_text="Список колонок, на которых обучена")

    parent_version = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.SET_NULL,
        related_name="successors",
        help_text="Предыдущий champion для этой (currency, horizon, model_type)"
    )

    notes = models.TextField(blank=True, default="")

    class Meta:
        indexes = [
            models.Index(fields=["currency", "horizon", "model_type", "status"]),
            models.Index(fields=["status", "trained_at"]),
            models.Index(fields=["feature_freeze_version", "status"]),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["currency", "horizon", "model_type", "version_hash"],
                name="uniq_modelversion_hash",
            ),
        ]
        ordering = ["-trained_at"]

    def __str__(self):
        return (f"{self.model_type} {self.currency} {self.horizon} "
                f"[{self.status}] {self.version_hash[:8]} "
                f"@ {self.trained_at:%Y-%m-%d %H:%M}")


class WalkForwardResult(models.Model):
    """
    Полные метрики одного walk-forward прогона, ранее сохранявшиеся
    только в `models/wf_reports/*.json`. Дублируем в БД для:
      * queryability (SELECT MAX(f1) WHERE currency=… AND trained_at>…)
      * связки с ModelVersion (версия вышла → этот отчёт подписал gate)
      * trend-анализа метрик по времени (SHAP drift будет использовать)

    Один прогон wf может породить несколько WalkForwardResult,
    если в prognоз включены разные model_types (xgb, lgb, stacking).
    """

    RECOMMENDATION_CHOICES = [
        ("deploy", "deploy — gate passed, можно в production"),
        ("reject", "reject — gate failed, не использовать"),
        ("review", "review — marginal, нужно ручное подтверждение"),
    ]

    currency   = models.CharField(max_length=20, db_index=True)
    horizon    = models.CharField(max_length=10, db_index=True)
    model_type = models.CharField(max_length=20, default="stacking", db_index=True)

    model_version = models.ForeignKey(
        ModelVersion, null=True, blank=True, on_delete=models.SET_NULL,
        related_name="wf_results",
    )

    timestamp = models.DateTimeField(db_index=True,
                                     help_text="Момент окончания wf-прогона")
    n_folds   = models.IntegerField(null=True, blank=True)
    train_size = models.IntegerField(null=True, blank=True,
                                     help_text="Строк в train-части (до last fold)")
    test_size  = models.IntegerField(null=True, blank=True,
                                     help_text="Строк в out-of-fold test")

    f1_weighted       = models.FloatField(null=True, blank=True)
    accuracy          = models.FloatField(null=True, blank=True)
    long_precision    = models.FloatField(null=True, blank=True)
    long_recall       = models.FloatField(null=True, blank=True)
    short_precision   = models.FloatField(null=True, blank=True)
    short_recall      = models.FloatField(null=True, blank=True)
    long_count        = models.IntegerField(null=True, blank=True)
    short_count       = models.IntegerField(null=True, blank=True)
    hold_count        = models.IntegerField(null=True, blank=True)

    cscv_overfit_probability = models.FloatField(null=True, blank=True,
                                                 help_text="Combinatorial Symmetric CV overfit prob")
    information_coefficient  = models.FloatField(null=True, blank=True,
                                                 help_text="IC 30d (Фаза 3.1) — NULL до её внедрения")
    psi_max_feature          = models.FloatField(null=True, blank=True,
                                                 help_text="Максимальный PSI по фичам")

    gate_passed      = models.BooleanField(default=False, db_index=True)
    gate_reasons     = models.JSONField(default=list, blank=True,
                                        help_text="Список reasons при reject")
    recommendation   = models.CharField(max_length=10, choices=RECOMMENDATION_CHOICES,
                                        default="review", db_index=True)

    report_path = models.CharField(max_length=512, blank=True, default="",
                                   help_text="Путь к *.json отчёту на диске")
    raw_metrics = models.JSONField(default=dict, blank=True,
                                   help_text="Полный dict метрик из save_wf_report")

    class Meta:
        indexes = [
            models.Index(fields=["currency", "horizon", "-timestamp"]),
            models.Index(fields=["gate_passed", "-timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        gate = "PASS" if self.gate_passed else "FAIL"
        f1 = f"{self.f1_weighted:.3f}" if self.f1_weighted is not None else "?"
        return (f"WF {self.currency} {self.horizon} {self.model_type} "
                f"f1={f1} [{gate}] @ {self.timestamp:%Y-%m-%d %H:%M}")


class RetrainEvent(models.Model):
    """
    Лог auto-retrain циклов: запуск → результат → действие.

    Один event описывает полный попыточный цикл AutoRetrainer:
        trigger (возраст модели / drift / ручной) →
        backup → train → validate →
        action (promoted | rejected | rolled_back | failed).

    Связывается с ModelVersion (новая версия, если promoted) и с
    WalkForwardResult (отчёт, на основании которого принято решение).
    """

    TRIGGER_CHOICES = [
        ("age",            "age — модели старше max_model_age_hours"),
        ("scheduled",      "scheduled — регулярный retrain-interval"),
        ("drift",          "drift — SHAP/IC/PSI alert (Фаза 3.1)"),
        ("degradation",    "degradation — live-performance ниже порога"),
        ("manual",         "manual — вызван вручную"),
        ("feature_freeze_bump", "feature_freeze_bump — обновлён feature set"),
    ]

    ACTION_CHOICES = [
        ("promoted",     "promoted — новая модель заменила champion"),
        ("rejected",     "rejected — ValidationGate не прошёл, champion не изменился"),
        ("rolled_back",  "rolled_back — новую откатили по деградации"),
        ("failed",       "failed — ошибка в процессе"),
        ("blocked",      "blocked — не стартовали из-за data-quality gate"),
    ]

    currency   = models.CharField(max_length=20, db_index=True)
    horizon    = models.CharField(max_length=10, db_index=True)

    trigger    = models.CharField(max_length=32, choices=TRIGGER_CHOICES, db_index=True)
    action     = models.CharField(max_length=16, choices=ACTION_CHOICES, db_index=True)

    started_at  = models.DateTimeField(db_index=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    duration_sec = models.FloatField(null=True, blank=True)

    previous_version = models.ForeignKey(
        ModelVersion, null=True, blank=True, on_delete=models.SET_NULL,
        related_name="superseded_by_events",
        help_text="Champion ДО этого события",
    )
    new_version = models.ForeignKey(
        ModelVersion, null=True, blank=True, on_delete=models.SET_NULL,
        related_name="created_by_event",
        help_text="Новая версия (если обучилась)",
    )
    wf_result = models.ForeignKey(
        WalkForwardResult, null=True, blank=True, on_delete=models.SET_NULL,
        related_name="retrain_events",
    )

    backup_tag   = models.CharField(max_length=32, blank=True, default="",
                                    help_text="Тег backup'а (YYYYMMDD_HHMMSS)")
    backup_path  = models.CharField(max_length=512, blank=True, default="")

    reasons      = models.JSONField(default=list, blank=True,
                                    help_text="Причины rejection / rollback")
    error_message = models.TextField(blank=True, default="")

    data_quality_score = models.FloatField(null=True, blank=True,
                                           help_text="compute_quality_score() на момент старта")

    class Meta:
        indexes = [
            models.Index(fields=["currency", "horizon", "-started_at"]),
            models.Index(fields=["action", "-started_at"]),
            models.Index(fields=["trigger", "-started_at"]),
        ]
        ordering = ["-started_at"]

    def __str__(self):
        dur = f"{self.duration_sec:.0f}s" if self.duration_sec else "?s"
        return (f"Retrain {self.currency} {self.horizon} "
                f"[{self.trigger}→{self.action}] {dur} "
                f"@ {self.started_at:%Y-%m-%d %H:%M}")


class CoinbasePremium(models.Model):
    """
    Coinbase Premium Index (Группа A3, 16.06.2026) — прокси спроса
    институционалов США. premium_bps = (Coinbase USD price − offshore USDT
    price) / offshore × 10000. Считается self-computed через ccxt (Coinbase
    public fetch_ticker, без ключа) минус уже собираемая offshore-цена.

    ПОЧЕМУ ЖИВОЕ НАКОПЛЕНИЕ КРИТИЧНО: premium — point-in-time величина,
    не бэкфиллится (исторический спред Coinbase↔offshore по тикам не
    восстановить). Поэтому копим с момента запуска коллектора.
    """
    symbol = models.CharField(max_length=20, db_index=True,
                              help_text="BTC/USDT, ETH/USDT, SOL/USDT")
    timestamp = models.DateTimeField(db_index=True)

    coinbase_price = models.FloatField(null=True, blank=True,
                                       help_text="Coinbase USD spot price")
    offshore_price = models.FloatField(null=True, blank=True,
                                       help_text="Bybit/Binance USDT price")
    premium_bps = models.FloatField(null=True, blank=True,
                                    help_text="(cb − offshore)/offshore × 1e4")

    class Meta:
        unique_together = ("symbol", "timestamp")
        indexes = [
            models.Index(fields=["symbol", "timestamp"]),
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        p = f"{self.premium_bps:.1f}bps" if self.premium_bps is not None else "—"
        return f"CBprem {self.symbol} {self.timestamp:%Y-%m-%d %H:%M} = {p}"


class DeribitOptionsData(models.Model):
    """
    Deribit options-implied (Группа A4/C2, 16.06.2026) — публичный API, без ключа.
    Только BTC/ETH (SOL опционов на Deribit нет).

    * dvol — DVOL implied-vol индекс (30d annualized vol, %). БЭКФИЛЛИТСЯ до 2021
      (public/get_volatility_index_data).
    * skew_25d — 25-delta risk reversal proxy (OTM put IV − OTM call IV, vol pts),
      ближняя экспирация. LIVE-only (book summary).
    * put_call_oi_ratio — Σ put OI / Σ call OI (ближняя экспирация). LIVE-only.

    Forward-looking risk pricing — ортогонально backward-realized vol (ATR/wavelet).
    """
    currency = models.CharField(max_length=10, db_index=True, help_text="BTC | ETH")
    timestamp = models.DateTimeField(db_index=True)

    dvol = models.FloatField(null=True, blank=True,
                             help_text="DVOL implied vol index (annualized %)")
    skew_25d = models.FloatField(null=True, blank=True,
                                 help_text="25d risk reversal proxy (put IV − call IV)")
    put_call_oi_ratio = models.FloatField(null=True, blank=True,
                                          help_text="Σ put OI / Σ call OI (near expiry)")

    class Meta:
        unique_together = ("currency", "timestamp")
        indexes = [
            models.Index(fields=["currency", "timestamp"]),
            models.Index(fields=["timestamp"]),
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        d = f"DVOL={self.dvol:.1f}" if self.dvol is not None else "no DVOL"
        return f"Deribit {self.currency} {self.timestamp:%Y-%m-%d %H:%M} {d}"


class MinerData(models.Model):
    """
    Bitcoin miner / network economics (Группа C1, 16.06.2026) — mempool.space +
    blockchain.info, бесплатно, без ключа. GLOBAL BTC-метрика (раздаётся всем
    парам как макро-фон).

    hashrate/difficulty БЭКФИЛЛЯТСЯ (история на годы); mempool/fees — live-only
    (медленные daily-метрики, gaps от non-24/7 не критичны).
    """
    timestamp = models.DateTimeField(unique=True, db_index=True)

    hashrate = models.FloatField(null=True, blank=True, help_text="Network hashrate (H/s)")
    difficulty = models.FloatField(null=True, blank=True)
    mempool_vbytes = models.FloatField(null=True, blank=True,
                                       help_text="Mempool size (vbytes)")
    mempool_total_fee = models.FloatField(null=True, blank=True,
                                          help_text="Pending fees (BTC)")
    fee_fastest = models.FloatField(null=True, blank=True,
                                    help_text="Recommended fastest fee (sat/vB)")

    class Meta:
        indexes = [models.Index(fields=["timestamp"])]
        ordering = ["-timestamp"]

    def __str__(self):
        h = f"{self.hashrate:.2e}H/s" if self.hashrate else "no hashrate"
        return f"Miner {self.timestamp:%Y-%m-%d %H:%M} {h}"


class DriftEvent(models.Model):
    """
    Лог событий Alpha Decay & Drift (Фаза 3.7). Два класса диагностик:
    performance drift (ic_decay / psi_shift / change_point) и structural drift
    (shap_drift / mda). Пишется командой `check_alpha_decay`; severity
    warn/alarm/stop — сигнал к shallow-retune / halt (врезка в live — позже).
    """

    DRIFT_TYPE_CHOICES = [
        ("ic_decay",     "ic_decay — падение Information Coefficient"),
        ("psi_shift",    "psi_shift — сдвиг распределения фичи (PSI)"),
        ("shap_drift",   "shap_drift — структурный сдвиг важностей (SHAP)"),
        ("change_point", "change_point — слом ряда IC (PELT)"),
        ("mda",          "mda — вклад фичи (permutation importance)"),
    ]

    SEVERITY_CHOICES = [
        ("ok",    "ok"),
        ("warn",  "warn"),
        ("alarm", "alarm"),
        ("stop",  "stop"),
    ]

    drift_type    = models.CharField(max_length=20, choices=DRIFT_TYPE_CHOICES, db_index=True)
    severity      = models.CharField(max_length=10, choices=SEVERITY_CHOICES, default="ok",
                                     db_index=True)
    symbol        = models.CharField(max_length=50, blank=True, default="", db_index=True)
    horizon       = models.CharField(max_length=10, blank=True, default="")
    feature       = models.CharField(max_length=100, blank=True, default="",
                                     help_text="Фича для psi/shap/mda; '' для ic/change_point")
    metric_value  = models.FloatField(null=True, blank=True,
                                      help_text="IC / PSI / Kendall-τ / MDA — значение метрики")
    threshold     = models.FloatField(null=True, blank=True, help_text="Порог, который сработал")
    n_samples     = models.IntegerField(null=True, blank=True, help_text="Размер выборки метрики")
    window_start  = models.DateTimeField(null=True, blank=True)
    window_end    = models.DateTimeField(null=True, blank=True)
    model_version = models.CharField(max_length=64, blank=True, default="",
                                     help_text="FEATURE_FREEZE_VERSION / hash модели baseline")
    detected_at   = models.DateTimeField(auto_now_add=True, db_index=True)
    details       = models.JSONField(default=dict, blank=True,
                                     help_text="Payload: reasons, per-feature PSI, change-points, …")

    class Meta:
        indexes = [
            models.Index(fields=["drift_type", "detected_at"]),
            models.Index(fields=["symbol", "detected_at"]),
            models.Index(fields=["severity", "detected_at"]),
        ]
        ordering = ["-detected_at"]

    def __str__(self):
        sym = self.symbol or "-"
        return (f"[{self.severity}] {self.drift_type} | {sym} {self.horizon} "
                f"@ {self.detected_at:%Y-%m-%d %H:%M}")
