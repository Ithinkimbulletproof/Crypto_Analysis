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
            models.Index(fields=["cryptocurrency", "indicator_name"]),
            models.Index(fields=["date", "indicator_name"]),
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
