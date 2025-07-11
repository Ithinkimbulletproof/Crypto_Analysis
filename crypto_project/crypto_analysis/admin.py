from django.contrib import admin
from .models import (
    MarketData,
    IndicatorData,
    CryptoPrediction,
)


@admin.register(MarketData)
class MarketDataAdmin(admin.ModelAdmin):
    list_display = ("cryptocurrency", "date", "open_price", "close_price", "volume")
    list_filter = ("cryptocurrency", "date")
    search_fields = ("cryptocurrency",)


@admin.register(IndicatorData)
class IndicatorDataAdmin(admin.ModelAdmin):
    list_display = ("cryptocurrency", "indicator_name", "date", "value")
    list_filter = ("cryptocurrency", "indicator_name")
    search_fields = ("cryptocurrency", "indicator_name")


@admin.register(CryptoPrediction)
class CryptoPredictionAdmin(admin.ModelAdmin):
    list_display = (
        "symbol",
        "current_price",
        "price_1h",
        "price_24h",
        "change_percent_1h",
        "change_percent_24h",
        "prediction_date",
        "confidence",
    )
    list_filter = ("symbol", "prediction_date")
    search_fields = ("symbol",)
